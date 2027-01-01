"""Train a MONAI 3D U-Net baseline on genuine BraTS ground-truth masks.

Uses exact preprocessing/normalization from tumor_segmentation_3d.py so training
and inference never diverge. Designed for Google Colab GPU execution.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from tumor_segmentation_3d import (
    CLINICAL_DISCLAIMER,
    DEFAULT_CHANNELS,
    DEFAULT_DROPOUT,
    DEFAULT_NORM,
    DEFAULT_NUM_RES_UNITS,
    DEFAULT_PATCH_SIZE,
    DEFAULT_STRIDES,
    DEFAULT_THRESHOLD,
    INTERPOLATION_ORDER,
    MODALITIES,
    REGION_NAMES,
    TARGET_SPACING_MM,
    BratsDataError,
    build_brats_unet,
    build_combined_loss,
    load_brats_manifest,
    load_prepared_case,
    predict_brats_volume,
    tumor_region_metrics,
)


def _patch_tuple(values: list[int]) -> tuple[int, int, int]:
    if len(values) != 3 or any(value < 16 or value % 8 != 0 for value in values):
        raise argparse.ArgumentTypeError("Patch dimensions must be three positive multiples of 8 (>= 16).")
    return (int(values[0]), int(values[1]), int(values[2]))


def _crop_and_augment(
    image: np.ndarray,
    regions: np.ndarray,
    patch_size: tuple[int, int, int],
    rng: np.random.Generator,
    foreground_bias: float = 0.75,
    modality_dropout_prob: float = 0.0,
    augment: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad if needed, sample a foreground-biased 3D patch, and apply safe augmentations."""
    spatial = image.shape[1:]
    padding = [(0, 0)] + [(0, max(0, patch_size[axis] - spatial[axis])) for axis in range(3)]
    if any(hi > 0 for _, hi in padding[1:]):
        image = np.pad(image, padding, mode="constant")
        regions = np.pad(regions, padding, mode="constant")

    padded_shape = image.shape[1:]
    starts: list[int]
    if rng.random() < foreground_bias and np.any(regions[0] > 0):
        fg = np.argwhere(regions[0] > 0)
        center = fg[int(rng.integers(len(fg)))]
        starts = [
            min(max(int(center[axis]) - patch_size[axis] // 2, 0), padded_shape[axis] - patch_size[axis])
            for axis in range(3)
        ]
    else:
        starts = [
            int(rng.integers(0, padded_shape[axis] - patch_size[axis] + 1))
            for axis in range(3)
        ]
    crop = (slice(None),) + tuple(slice(starts[axis], starts[axis] + patch_size[axis]) for axis in range(3))
    patch_img = image[crop].copy()
    patch_lbl = regions[crop].copy()
    if not augment:
        return np.ascontiguousarray(patch_img, dtype=np.float32), np.ascontiguousarray(patch_lbl, dtype=np.float32)

    # Random spatial flips along each anatomical axis.
    for axis in (1, 2, 3):
        if rng.random() < 0.5:
            patch_img = np.flip(patch_img, axis=axis)
            patch_lbl = np.flip(patch_lbl, axis=axis)

    # Mild intensity scale/shift augmentation on nonzero foreground voxels only.
    for ch in range(patch_img.shape[0]):
        fg_mask = patch_img[ch] != 0
        if not fg_mask.any():
            continue
        if rng.random() < 0.5:
            scale = float(rng.uniform(0.9, 1.1))
            shift = float(rng.uniform(-0.1, 0.1))
            patch_img[ch][fg_mask] = patch_img[ch][fg_mask] * scale + shift

    # Optional modality dropout so the model learns robustness to missing MRI sequences.
    # Always preserve at least one modality.
    if modality_dropout_prob > 0.0:
        drop_mask = rng.random(patch_img.shape[0]) < modality_dropout_prob
        if drop_mask.all():
            drop_mask[int(rng.integers(patch_img.shape[0]))] = False
        for ch, drop in enumerate(drop_mask):
            if drop:
                patch_img[ch] = 0.0

    return np.ascontiguousarray(patch_img, dtype=np.float32), np.ascontiguousarray(patch_lbl, dtype=np.float32)


def _make_dataset(
    records: list[dict[str, Any]],
    patch_size: tuple[int, int, int],
    patches_per_volume: int,
    seed: int,
    cache_volumes: bool,
    modality_dropout_prob: float,
):
    import torch
    from torch.utils.data import Dataset

    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if cache_volumes:
        for idx, record in enumerate(records):
            prepared, _ = load_prepared_case(
                Path(record["image_path"]),
                Path(record["metadata_path"]),
                label_path=Path(record["label_path"]),
            )
            cache[idx] = (prepared["image"], prepared["regions"])

    class BratsPatchDataset(Dataset):
        epoch = 0

        def __len__(self) -> int:
            return len(records) * patches_per_volume

        def __getitem__(self, index: int):
            rec_idx = index // patches_per_volume
            if rec_idx in cache:
                image, regions = cache[rec_idx]
            else:
                record = records[rec_idx]
                prepared, _ = load_prepared_case(
                    Path(record["image_path"]),
                    Path(record["metadata_path"]),
                    label_path=Path(record["label_path"]),
                )
                image, regions = prepared["image"], prepared["regions"]
            worker = torch.utils.data.get_worker_info()
            worker_seed = int(worker.seed) if worker else seed
            rng = np.random.default_rng(np.random.SeedSequence((seed, self.epoch, index, worker_seed)))
            patch_img, patch_lbl = _crop_and_augment(
                image,
                regions,
                patch_size,
                rng,
                modality_dropout_prob=modality_dropout_prob,
            )
            return torch.from_numpy(patch_img), torch.from_numpy(patch_lbl)

    return BratsPatchDataset()


def _make_bank_dataset(records, bank_root, patch_size, patches_per_volume, seed, modality_dropout_prob):
    """Read precomputed, normalized patches without loading whole MRI volumes into RAM."""
    import torch
    from torch.utils.data import Dataset

    class PatchBankDataset(Dataset):
        epoch = 0

        def __len__(self):
            return len(records) * patches_per_volume

        def __getitem__(self, index):
            record = records[index // patches_per_volume]
            rng = np.random.default_rng(np.random.SeedSequence((seed, self.epoch, index)))
            stem = record["subject_key"]
            image_file = bank_root / (stem + ".images.npy")
            if image_file.exists():
                images = np.load(image_file, mmap_mode="r", allow_pickle=False)
                labels = np.load(bank_root / (stem + ".regions.npy"), mmap_mode="r", allow_pickle=False)
                patch_index = (self.epoch - 1 + index % patches_per_volume) % len(images)
                image = images[patch_index].astype(np.float32)
                regions = labels[patch_index].astype(np.float32)
            else:
                with np.load(bank_root / (stem + ".npz"), allow_pickle=False) as bank:
                    images, labels = bank["images"], bank["regions"]
                patch_index = (self.epoch - 1 + index % patches_per_volume) % len(images)
                image = images[patch_index].astype(np.float32)
                regions = labels[patch_index].astype(np.float32)
            if tuple(image.shape[1:]) != tuple(patch_size):
                raise BratsDataError("Patch bank size does not match --patch-size.")
            image, regions = _crop_and_augment(
                image, regions, patch_size, rng, modality_dropout_prob=modality_dropout_prob
            )
            return torch.from_numpy(image), torch.from_numpy(regions)

    return PatchBankDataset()


def _validation_predictions(model, record, args, device):
    import torch

    if args.patch_bank:
        with np.load(args.patch_bank / (record["subject_key"] + ".npz"), allow_pickle=False) as bank:
            images, regions = bank["images"], bank["regions"]
        with torch.inference_mode():
            for image, truth in zip(images[:args.validation_patches_per_subject], regions[:args.validation_patches_per_subject]):
                if tuple(image.shape[1:]) != tuple(args.patch_size):
                    raise BratsDataError("Patch bank size does not match --patch-size.")
                logits = model(torch.from_numpy(image[None].astype(np.float32)).to(device))
                yield (torch.sigmoid(logits)[0].cpu().numpy() >= DEFAULT_THRESHOLD), truth.astype(bool), None
    else:
        prepared, _ = load_prepared_case(
            Path(record["image_path"]), Path(record["metadata_path"]), label_path=Path(record["label_path"])
        )
        _, prediction = predict_brats_volume(
            model, prepared["image"], args.patch_size, device, threshold=DEFAULT_THRESHOLD, overlap=0.5
        )
        spacing = tuple(float(v) for v in np.linalg.norm(prepared["resampled_affine"][:3, :3], axis=0))
        yield prediction, prepared["regions"].astype(bool), spacing


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def train(args: argparse.Namespace) -> Path:
    import torch
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    records = load_brats_manifest(args.manifest, args.data_root)
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "validation"]
    if not train_records or not val_records:
        raise BratsDataError("Both train and validation splits must contain BraTS cases.")

    train_subjects = {r["subject_key"] for r in train_records}
    val_subjects = {r["subject_key"] for r in val_records}
    if train_subjects & val_subjects:
        raise BratsDataError("Subject leakage detected between training and validation splits.")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    use_amp = bool(args.amp and device == "cuda")

    channels = tuple(DEFAULT_CHANNELS)
    model = build_brats_unet(
        channels=channels,
        strides=DEFAULT_STRIDES,
        num_res_units=DEFAULT_NUM_RES_UNITS,
        norm=DEFAULT_NORM,
        dropout=DEFAULT_DROPOUT,
    ).to(device)
    criterion = build_combined_loss(dice_weight=args.dice_weight, bce_weight=1.0 - args.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device == "cuda" else None

    if args.patch_bank:
        train_dataset = _make_bank_dataset(
            train_records, args.patch_bank, args.patch_size, args.patches_per_volume,
            args.seed, args.modality_dropout_prob,
        )
    else:
        train_dataset = _make_dataset(
            train_records, args.patch_size, args.patches_per_volume, args.seed,
            cache_volumes=args.cache_volumes, modality_dropout_prob=args.modality_dropout_prob,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device == "cuda",
    )

    config: dict[str, Any] = {
        "architecture": "MONAI 3D UNet",
        "task": "BraTS 3D brain tumour segmentation",
        "spatial_dims": 3,
        "in_channels": len(MODALITIES),
        "out_channels": len(REGION_NAMES),
        "channels": list(channels),
        "strides": list(DEFAULT_STRIDES),
        "num_res_units": DEFAULT_NUM_RES_UNITS,
        "norm": DEFAULT_NORM,
        "dropout": DEFAULT_DROPOUT,
        "patch_size": list(args.patch_size),
        "target_spacing_mm": list(TARGET_SPACING_MM),
        "interpolation_order": INTERPOLATION_ORDER,
        "normalization": "per-modality z-score on nonzero foreground voxels",
        "modalities": list(MODALITIES),
        "required_modalities": list(MODALITIES),
        "regions": list(REGION_NAMES),
        "threshold": DEFAULT_THRESHOLD,
        "loss": f"{args.dice_weight:.2f}*Dice + {1.0 - args.dice_weight:.2f}*BCE",
        "modality_dropout_prob": float(args.modality_dropout_prob),
        "missing_modality_training_enabled": bool(args.modality_dropout_prob > 0.0),
        "label_provenance": sorted({str(r["label_provenance"]) for r in train_records}),
        "dataset_name": train_records[0]["dataset"],
        "checkpoint_provenance": {
            "dataset": train_records[0]["dataset"],
            "label_provenance": sorted({str(r["label_provenance"]) for r in train_records}),
            "training_script": "train_brats_3d.py",
            "preprocessing": "RAS canonicalization, target 1 mm isotropic spacing, zero-preserving per-modality z-score",
            "clinical_status": "research only; not clinically validated",
        },
        "seed": args.seed,
        "validation_scope": "fixed sampled patches" if args.patch_bank else "full volumes",
        "clinical_status": CLINICAL_DISCLAIMER,
    }

    best_val_dice = -1.0
    history: list[dict[str, Any]] = []
    checkpoint_path = args.output
    history_path = checkpoint_path.with_name(checkpoint_path.stem + "_history.json")

    for epoch in range(1, args.epochs + 1):
        train_dataset.epoch = epoch
        model.train()
        epoch_losses: list[float] = []
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        scheduler.step()

        mean_loss = float(np.mean(epoch_losses))
        current_lr = float(optimizer.param_groups[0]["lr"])
        row: dict[str, Any] = {"epoch": epoch, "train_loss": mean_loss, "learning_rate": current_lr}

        should_validate = (epoch % args.val_interval == 0) or (epoch == args.epochs) or (epoch == 1)
        if should_validate:
            model.eval()
            val_dice: list[float] = []
            val_iou: list[float] = []
            val_hd95: list[float] = []
            region_dice: dict[str, list[float]] = {name: [] for name in REGION_NAMES}

            for record in val_records:
                for pred_regions, truth, spacing_mm in _validation_predictions(model, record, args, device):
                    metrics = tumor_region_metrics(pred_regions, truth, spacing_mm=spacing_mm)
                    if metrics["macro_dice"] is not None:
                        val_dice.append(float(metrics["macro_dice"]))
                    if metrics["macro_iou"] is not None:
                        val_iou.append(float(metrics["macro_iou"]))
                    if metrics["macro_hd95_mm"] is not None:
                        val_hd95.append(float(metrics["macro_hd95_mm"]))
                    for name in REGION_NAMES:
                        entry = metrics["regions"].get(name)
                        if entry is not None:
                            region_dice[name].append(float(entry["dice"]))

            mean_dice = float(np.mean(val_dice)) if val_dice else 0.0
            mean_iou = float(np.mean(val_iou)) if val_iou else 0.0
            mean_hd95 = float(np.mean(val_hd95)) if val_hd95 else None
            row.update({
                "val_macro_dice": mean_dice,
                "val_macro_iou": mean_iou,
                "val_macro_hd95_mm": mean_hd95,
                "val_region_dice": {
                    name: float(np.mean(vals)) if vals else None for name, vals in region_dice.items()
                },
            })
            hd95_str = f"{mean_hd95:.2f}mm" if mean_hd95 is not None else "n/a"
            print(
                f"Epoch {epoch:03d}/{args.epochs} loss={mean_loss:.4f} "
                f"val_dice={mean_dice:.4f} val_iou={mean_iou:.4f} val_hd95={hd95_str} "
                f"WT={row['val_region_dice']['WT']} TC={row['val_region_dice']['TC']} ET={row['val_region_dice']['ET']}"
            )
            if mean_dice > best_val_dice:
                best_val_dice = mean_dice
                _write_checkpoint(
                    checkpoint_path,
                    {
                        "model_state_dict": model.state_dict(),
                        "config": config,
                        "epoch": epoch,
                        "validation_macro_dice": mean_dice,
                        "validation_macro_iou": mean_iou,
                        "validation_macro_hd95_mm": mean_hd95,
                        "validation_region_dice": row["val_region_dice"],
                    },
                )
                checkpoint_path.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            **config,
                            "best_epoch": epoch,
                            "validation_macro_dice": mean_dice,
                            "validation_macro_iou": mean_iou,
                            "validation_macro_hd95_mm": mean_hd95,
                            "validation_region_dice": row["val_region_dice"],
                            "training_subject_count": len(train_subjects),
                            "validation_subject_count": len(val_subjects),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        else:
            print(f"Epoch {epoch:03d}/{args.epochs} loss={mean_loss:.4f} lr={current_lr:.2e}")

        history.append(row)
        history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

        if args.save_every > 0 and epoch % args.save_every == 0:
            periodic_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_epoch{epoch:03d}{checkpoint_path.suffix}")
            _write_checkpoint(
                periodic_path,
                {"model_state_dict": model.state_dict(), "config": config, "epoch": epoch},
            )

    return checkpoint_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Prepared BraTS JSONL manifest.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root directory of prepared dataset.")
    parser.add_argument("--output", type=Path, default=Path("brats_3d_unet.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, nargs=3, default=list(DEFAULT_PATCH_SIZE), metavar=("X", "Y", "Z"))
    parser.add_argument("--patches-per-volume", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--dice-weight", type=float, default=0.5, help="Weight on Dice loss (1-w on BCE).")
    parser.add_argument("--val-interval", type=int, default=5, help="Validate every N epochs.")
    parser.add_argument("--save-every", type=int, default=0, help="Save periodic snapshot every N epochs (0=off).")
    parser.add_argument("--modality-dropout-prob", type=float, default=0.0, help="Per-channel dropout prob [0, 1).")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-volumes", action="store_true", help="Cache preprocessed volumes in RAM (Colab speed).")
    parser.add_argument("--patch-bank", type=Path, help="Use precomputed normalized subject patches for training and sampled validation.")
    parser.add_argument("--validation-patches-per-subject", type=int, default=2, help="Number of fixed bank patches per validation subject.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    args = parser.parse_args()
    try:
        args.patch_size = _patch_tuple(args.patch_size)
        if not (0.0 <= args.dice_weight <= 1.0):
            raise BratsDataError("--dice-weight must be between 0 and 1.")
        if not (0.0 <= args.modality_dropout_prob < 1.0):
            raise BratsDataError("--modality-dropout-prob must be in [0, 1).")
        if args.epochs < 1 or args.batch_size < 1 or args.patches_per_volume < 1 or args.val_interval < 1 or args.validation_patches_per_subject < 1:
            raise BratsDataError("epochs, batch-size, patches-per-volume, and val-interval must be positive.")
        checkpoint = train(args)
    except (BratsDataError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Best 3D BraTS checkpoint saved to {checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
