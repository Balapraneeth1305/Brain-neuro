"""Train a research-only MONAI 3D U-Net for INSTANCE CT hemorrhage segmentation."""

from __future__ import annotations

import argparse
import math
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np

from instance_ct_segmentation import (
    ARCHITECTURE_NAME,
    CLINICAL_LIMITATION,
    DEFAULT_CHANNELS,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_FOREGROUND_PATCH_PROBABILITY,
    DEFAULT_NUM_RES_UNITS,
    DEFAULT_PATCH_SIZE,
    DEFAULT_STRIDES,
    DEFAULT_THRESHOLD,
    LABEL_METADATA,
    TASK_NAME,
    InstanceCTError,
    build_dice_bce_loss,
    build_instance_ct_unet,
    evaluate_records,
    load_instance_ct_checkpoint,
    load_instance_ct_manifest,
    make_training_dataset,
    manifest_sha256,
    write_checkpoint_atomic,
    write_json_atomic,
)


def _patch_tuple(values: list[int]) -> tuple[int, int, int]:
    if len(values) != 3 or any(value < 16 for value in values):
        raise argparse.ArgumentTypeError("Patch dimensions must be three integers >= 16.")
    if values[0] % 8 or values[1] % 8 or values[2] % 2:
        raise argparse.ArgumentTypeError("Patch X/Y dimensions must be multiples of 8; Z must be even.")
    return int(values[0]), int(values[1]), int(values[2])


def _resolve_device(torch, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise InstanceCTError("CUDA was requested but no CUDA-enabled PyTorch device is available.")
    return requested


def _model_config(channels: tuple[int, ...]) -> dict[str, Any]:
    return {
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": 1,
        "channels": list(channels),
        "strides": [list(stride) for stride in DEFAULT_STRIDES],
        "num_res_units": DEFAULT_NUM_RES_UNITS,
        "normalization": "INSTANCE",
        "anisotropic_downsampling": True,
    }


def train(args: argparse.Namespace) -> Path:
    import monai
    import torch
    from torch.utils.data import DataLoader

    if args.epochs < 1 or args.batch_size < 1 or args.patches_per_volume < 1:
        raise InstanceCTError("Epochs, batch size, and patches per volume must be positive.")
    if args.workers < 0 or args.validation_every < 1:
        raise InstanceCTError("Workers cannot be negative and validation interval must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise InstanceCTError("Learning rate must be a positive finite value.")
    if not 0 <= args.foreground_probability <= 1:
        raise InstanceCTError("Foreground sampling probability must be in [0, 1].")
    if not 0 <= args.threshold <= 1:
        raise InstanceCTError("Inference threshold must be in [0, 1].")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    records, preparation, preprocessing = load_instance_ct_manifest(args.manifest, args.data_root)
    train_records = [record for record in records if record["split"] == "train"]
    validation_records = [record for record in records if record["split"] == "validation"]
    train_subjects = {record["subject_key"] for record in train_records}
    validation_subjects = {record["subject_key"] for record in validation_records}
    if train_subjects.intersection(validation_subjects):
        raise InstanceCTError("Subject leakage detected between training and validation cases.")

    device = _resolve_device(torch, args.device)
    use_amp = bool(args.amp and device == "cuda")
    channels = tuple(args.channels)
    model_config = _model_config(channels)
    model = build_instance_ct_unet(
        channels=channels,
        strides=DEFAULT_STRIDES,
        num_res_units=DEFAULT_NUM_RES_UNITS,
    ).to(device)
    criterion = build_dice_bce_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=min(args.learning_rate, 1e-6),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device == "cuda" else None
    train_dataset = make_training_dataset(
        train_records,
        args.patch_size,
        args.patches_per_volume,
        args.seed,
        foreground_probability=args.foreground_probability,
        cache_volumes=args.cache_volumes,
    )
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device == "cuda",
        generator=generator,
    )

    training_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patches_per_volume": args.patches_per_volume,
        "patch_size": list(args.patch_size),
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW",
        "weight_decay": 1e-5,
        "loss": "0.5 * MONAI DiceLoss(sigmoid=True) + 0.5 * BCEWithLogitsLoss",
        "foreground_patch_probability": args.foreground_probability,
        "augmentation": [
            "random flips on in-plane axes X and Y",
            "small intensity contrast/offset perturbation within normalized CT window",
        ],
        "threshold": args.threshold,
        "seed": args.seed,
        "device": device,
        "amp": use_amp,
    }
    provenance = {
        "dataset": "INSTANCE_2022",
        "official_split_used": "labelled train only",
        "training_case_ids": sorted(record["subject_key"] for record in train_records),
        "validation_case_ids": sorted(record["subject_key"] for record in validation_records),
        "training_case_count": len(train_records),
        "validation_case_count": len(validation_records),
        "manifest_sha256": manifest_sha256(args.manifest),
        "challenge_terms_reviewed": preparation["challenge_terms_reviewed"],
        "hu_attestation": preparation["intensity_units"],
        "subject_key_basis": preparation.get("subject_key_basis"),
        "training_script": "train_instance_ct.py",
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "monai_version": str(monai.__version__),
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "clinical_limitation": CLINICAL_LIMITATION,
    }
    checkpoint_path: Path = args.output
    history_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_history.json")
    metadata_path = checkpoint_path.with_suffix(".json")
    best_validation_dice = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        train_dataset.epoch = epoch
        model.train()
        losses: list[float] = []
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, masks)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        row: dict[str, Any] = {
            "epoch": epoch,
            "training_loss": float(np.mean(losses)),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }

        should_validate = (
            epoch % args.validation_every == 0 or epoch == 1 or epoch == args.epochs
        )
        if should_validate:
            validation = evaluate_records(
                model,
                validation_records,
                args.patch_size,
                device,
                threshold=args.threshold,
            )
            mean_dice = validation["mean_metrics"]["dice"]
            if mean_dice is None:
                raise InstanceCTError("Full-volume validation did not produce a Dice score.")
            row["validation_full_volume"] = validation["mean_metrics"]
            row["validation_case_count"] = validation["case_count"]
            print(
                f"Epoch {epoch}/{args.epochs} loss={row['training_loss']:.4f} "
                f"val_dice={mean_dice:.4f} "
                f"precision={validation['mean_metrics']['precision']:.4f} "
                f"recall={validation['mean_metrics']['recall']:.4f} "
                f"abs_volume_error_ml={validation['mean_metrics']['absolute_volume_error_ml']:.4f}"
            )
            if float(mean_dice) > best_validation_dice:
                best_validation_dice = float(mean_dice)
                best_epoch = epoch
                payload = {
                    "format_version": 1,
                    "task": TASK_NAME,
                    "architecture": ARCHITECTURE_NAME,
                    "model_config": model_config,
                    "preprocessing": preprocessing,
                    "label_metadata": {
                        "label_values": LABEL_METADATA,
                        "output_channels": 1,
                        "threshold": args.threshold,
                        "positive_class": "intracranial_hemorrhage",
                    },
                    "training": training_config,
                    "provenance": provenance,
                    "epoch": epoch,
                    "validation_full_volume_metrics": validation["mean_metrics"],
                    "model_state_dict": model.state_dict(),
                }
                write_checkpoint_atomic(checkpoint_path, payload)
                write_json_atomic(
                    metadata_path,
                    {key: value for key, value in payload.items() if key != "model_state_dict"},
                )

        history.append(row)
        write_json_atomic(
            history_path,
            {
                "task": TASK_NAME,
                "training": training_config,
                "provenance": provenance,
                "best_epoch": best_epoch,
                "best_validation_dice": best_validation_dice if best_epoch else None,
                "epochs": history,
            },
        )

    if best_epoch == 0:
        raise InstanceCTError("Training completed without selecting a full-volume validation checkpoint.")

    loaded_model, payload = load_instance_ct_checkpoint(checkpoint_path, device)
    if payload["preprocessing"] != preprocessing:
        raise InstanceCTError("Saved checkpoint preprocessing metadata failed its post-save compatibility check.")
    prediction_dir = checkpoint_path.parent / "predictions" / "validation"
    validation_report = evaluate_records(
        loaded_model,
        validation_records,
        args.patch_size,
        device,
        threshold=float(payload["label_metadata"]["threshold"]),
        prediction_dir=prediction_dir,
    )
    validation_report.update(
        {
            "checkpoint": str(checkpoint_path),
            "best_epoch": int(payload["epoch"]),
            "clinical_limitation": CLINICAL_LIMITATION,
        }
    )
    write_json_atomic(checkpoint_path.parent / "validation_metrics.json", validation_report)
    print(f"Saved best INSTANCE CT checkpoint to {checkpoint_path}")
    print(f"Saved patient-space validation masks to {prediction_dir}")
    return checkpoint_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Combined prepared INSTANCE JSONL manifest.")
    parser.add_argument("--data-root", type=Path, required=True, help="Prepared dataset root.")
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=DEFAULT_PATCH_SIZE,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--patches-per-volume", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--foreground-probability", type=float, default=DEFAULT_FOREGROUND_PATCH_PROBABILITY)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--validation-every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channels", type=int, nargs=4, default=DEFAULT_CHANNELS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision.")
    parser.add_argument("--cache-volumes", action="store_true", help="Cache training cases in RAM.")
    args = parser.parse_args()
    try:
        args.patch_size = _patch_tuple(args.patch_size)
        if any(value < 4 for value in args.channels) or len(args.channels) != 4:
            raise InstanceCTError("--channels must contain four values, each at least 4.")
        train(args)
    except (InstanceCTError, RuntimeError, OSError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
