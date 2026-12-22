"""Train a MONAI 3D U-Net on authorized anatomical segmentation labels."""

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from anatomical_segmentation import (
    LABEL_IDS,
    MODEL_CHANNELS,
    MODEL_STRIDES,
    STRUCTURE_LABELS,
    AnatomicalDataError,
    build_monai_model,
    evaluate_volume,
    load_anatomical_manifest,
    make_training_dataset,
    torch_masked_dice_ce_loss,
)


def _validate_label_provenance(records: list[dict[str, Any]], allow_derived: bool) -> None:
    derived_records = [
        record for record in records
        if str(record["label_provenance"]).strip().lower() not in {
            "expert", "manual", "manual ground truth", "expert ground truth"
        }
    ]
    if derived_records and not allow_derived:
        examples = ", ".join(
            f"{record['dataset']}:{record['subject_key']}={record['label_provenance']}"
            for record in derived_records[:5]
        )
        raise AnatomicalDataError(
            "Training includes algorithmic/atlas-derived labels. Treat these as pseudo-labels, not expert truth. "
            f"Review provenance and pass --allow-derived-labels only if this use is authorized. Examples: {examples}"
        )


def _patch_tuple(values: list[int]) -> tuple[int, int, int]:
    if len(values) != 3 or any(value < 8 or value % 8 for value in values):
        raise argparse.ArgumentTypeError("Patch dimensions must be three positive multiples of 8.")
    return tuple(values)


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def train(args: argparse.Namespace) -> Path:
    import torch
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    records = load_anatomical_manifest(args.manifest, args.data_root)
    _validate_label_provenance(records, args.allow_derived_labels)
    train_records = [record for record in records if record["split"] == "train"]
    validation_records = [record for record in records if record["split"] == "validation"]
    if not train_records or not validation_records:
        raise AnatomicalDataError("Training and validation splits must both contain anatomical scans.")
    train_subjects = {record["subject_key"] for record in train_records}
    validation_subjects = {record["subject_key"] for record in validation_records}
    if train_subjects & validation_subjects:
        raise AnatomicalDataError("Subject leakage detected between training and validation.")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    use_amp = bool(args.amp and device == "cuda")
    model = build_monai_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device == "cuda" else None
    train_data = make_training_dataset(
        train_records,
        args.patch_size,
        args.patches_per_volume,
        args.seed,
        cache_volumes=args.cache_volumes,
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device == "cuda",
    )

    best_validation_dice = -1.0
    checkpoint_path = args.output
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = torch_masked_dice_ce_loss(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = torch_masked_dice_ce_loss(logits, labels)
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        validation_scores: list[float] = []
        for record in validation_records:
            metrics = evaluate_volume(
                model,
                Path(record["image_path"]),
                Path(record["label_path"]),
                Path(record["metadata_path"]),
                args.patch_size,
                device,
            )
            if metrics["macro_dice"] is not None:
                validation_scores.append(float(metrics["macro_dice"]))
        if not validation_scores:
            raise AnatomicalDataError("Validation set has no evaluable target structures.")
        validation_dice = float(np.mean(validation_scores))
        mean_loss = float(np.mean(losses))
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={mean_loss:.4f} validation_macro_dice={validation_dice:.4f}"
        )

        if validation_dice > best_validation_dice:
            best_validation_dice = validation_dice
            config = {
                "architecture": "MONAI 3D UNet",
                "spatial_dims": 3,
                "in_channels": 1,
                "out_channels": len(LABEL_IDS),
                "channels": list(MODEL_CHANNELS),
                "strides": list(MODEL_STRIDES),
                "patch_size": list(args.patch_size),
                "target_spacing_mm": [1.0, 1.0, 1.0],
                "normalization": "z-score nonzero voxels per volume",
                "source_modality": "T1",
                "label_ids_by_class_index": list(LABEL_IDS),
                "label_names_by_class_index": [STRUCTURE_LABELS[label_id] for label_id in LABEL_IDS],
                "label_provenance": sorted({record["label_provenance"] for record in train_records}),
                "seed": args.seed,
            }
            _write_checkpoint(
                checkpoint_path,
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "validation_macro_dice": validation_dice,
                },
            )
            checkpoint_path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        **config,
                        "epoch": epoch,
                        "validation_macro_dice": validation_dice,
                        "training_subject_count": len(train_subjects),
                        "validation_subject_count": len(validation_subjects),
                        "dataset_name": train_records[0]["dataset"],
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
    return checkpoint_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Prepared JSONL manifest.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing prepared volumes.")
    parser.add_argument("--output", type=Path, default=Path("anatomical_unet.pt"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--patch-size", type=int, nargs=3, default=(128, 128, 128), metavar=("X", "Y", "Z"))
    parser.add_argument("--patches-per-volume", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    parser.add_argument(
        "--cache-volumes",
        action="store_true",
        help="Preload and resample training volumes into RAM once (faster on Colab when cohort fits in memory).",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA automatic mixed precision during training.",
    )
    parser.add_argument(
        "--allow-derived-labels",
        action="store_true",
        help="Acknowledge that FreeSurfer/SynthSeg/atlas labels are pseudo-labels, not expert ground truth.",
    )
    args = parser.parse_args()
    try:
        args.patch_size = _patch_tuple(args.patch_size)
        if args.epochs < 1 or args.batch_size < 1 or args.patches_per_volume < 1 or args.workers < 0:
            raise AnatomicalDataError("Epochs, batch size, and patches per volume must be positive; workers cannot be negative.")
        checkpoint = train(args)
    except (AnatomicalDataError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Best checkpoint saved to {checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
