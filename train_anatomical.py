"""Train a MONAI 3D U-Net on authorized anatomical segmentation labels."""

import argparse
import hashlib
import json
import math
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np

from anatomical_segmentation import (
    FOREGROUND_PATCH_PROBABILITY,
    LABEL_IDS,
    MODEL_CHANNELS,
    MODEL_NUM_RES_UNITS,
    MODEL_STRIDES,
    SPACING_MM,
    STRUCTURE_LABELS,
    AnatomicalDataError,
    build_monai_model,
    evaluate_volume,
    load_anatomical_manifest,
    make_training_dataset,
    torch_masked_dice_ce_loss,
)

DEFAULT_CHECKPOINT_PATH = Path("research_checkpoints") / "anatomical_unet.pt"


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


def _validate_license_attestations(records: list[dict[str, Any]]) -> None:
    label_sources = {
        record["label_source"]
        for record in records
        if isinstance(record.get("label_source"), str)
    }
    if len(label_sources) > 1:
        raise AnatomicalDataError("Train one anatomical label source per manifest.")

    for record in records:
        label_source = record.get("label_source")
        source_is_attested = isinstance(label_source, str) and label_source in {
            "Mindboggle-101",
            "OASIS-TRT-20",
        }
        if record.get("dataset") == "Mindboggle-101" and not source_is_attested:
            raise AnatomicalDataError(
                f"{record['subject_key']}: Mindboggle-101 records require the licensed anatomy-pair preparation manifest."
            )
        if not source_is_attested:
            continue
        expected_licenses = {
            "image_license": "CC-BY-4.0",
            "label_license": "Apache-2.0" if label_source == "OASIS-TRT-20" else "CC-BY-4.0",
        }
        for field, expected_spdx in expected_licenses.items():
            license_record = record.get(field)
            if (
                not isinstance(license_record, dict)
                or license_record.get("verified") is not True
                or license_record.get("spdx_id") != expected_spdx
            ):
                raise AnatomicalDataError(
                    f"{record['subject_key']}: prepared {label_source} training data requires a verified "
                    f"{expected_spdx} {field} attestation."
                )
        if (
            label_source == "OASIS-TRT-20"
            and record.get("oasis_cross_dataset_terms_verified") is not True
        ):
            raise AnatomicalDataError(
                f"{record['subject_key']}: OASIS-TRT training requires verified cross-dataset-use terms."
            )


def _patch_tuple(values: list[int]) -> tuple[int, int, int]:
    if len(values) != 3 or any(value < 16 or value % 8 for value in values):
        raise argparse.ArgumentTypeError("Patch dimensions must be three multiples of 8 and at least 16.")
    return tuple(values)


def _write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def train(args: argparse.Namespace) -> Path:
    import torch
    import monai
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    records = load_anatomical_manifest(args.manifest, args.data_root)
    _validate_license_attestations(records)
    _validate_label_provenance(records, args.allow_derived_labels)
    train_records = [record for record in records if record["split"] == "train"]
    validation_records = [record for record in records if record["split"] == "validation"]
    test_records = [record for record in records if record["split"] == "test"]
    if not train_records or not validation_records:
        raise AnatomicalDataError("Training and validation splits must both contain anatomical scans.")
    train_subjects = {record["subject_key"] for record in train_records}
    validation_subjects = {record["subject_key"] for record in validation_records}
    test_subjects = {record["subject_key"] for record in test_records}
    if (
        train_subjects & validation_subjects
        or train_subjects & test_subjects
        or validation_subjects & test_subjects
    ):
        raise AnatomicalDataError("Subject leakage detected across training, validation, and test splits.")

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

    checkpoint_path = args.output
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_history.json")
    manifest_sha256 = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    label_provenance = sorted({str(record["label_provenance"]) for record in train_records})
    oasis_records = [
        record for record in records if record.get("label_source") == "OASIS-TRT-20"
    ]
    config: dict[str, Any] = {
        "architecture": "MONAI 3D UNet",
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": len(LABEL_IDS),
        "channels": list(MODEL_CHANNELS),
        "strides": list(MODEL_STRIDES),
        "num_res_units": MODEL_NUM_RES_UNITS,
        "patch_size": list(args.patch_size),
        "target_spacing_mm": list(SPACING_MM),
        "normalization": "z-score nonzero voxels per volume",
        "source_modality": "T1",
        "label_ids_by_class_index": list(LABEL_IDS),
        "label_names_by_class_index": [STRUCTURE_LABELS[label_id] for label_id in LABEL_IDS],
        "label_provenance": label_provenance,
        "seed": args.seed,
    }
    training_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patches_per_volume": args.patches_per_volume,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW",
        "weight_decay": 1e-5,
        "loss": "0.5*multiclass_dice + 0.5*cross_entropy",
        "ignore_index": 255,
        "foreground_patch_probability": FOREGROUND_PATCH_PROBABILITY,
        "augmentation": [
            "random flips on all spatial axes with left/right class remapping",
            "foreground intensity scale [0.9, 1.1] and shift [-0.1, 0.1]",
        ],
        "workers": args.workers,
        "amp": use_amp,
        "seed": args.seed,
    }
    provenance = {
        "dataset_name": train_records[0]["dataset"],
        "label_source": sorted(
            {str(record["label_source"]) for record in train_records if record.get("label_source")}
        ),
        "label_kind": sorted({str(record["label_kind"]) for record in train_records}),
        "label_provenance": label_provenance,
        "manifest_sha256": manifest_sha256,
        "training_subject_count": len(train_subjects),
        "validation_subject_count": len(validation_subjects),
        "held_out_test_subject_count": len(test_subjects),
        "derived_label_acknowledged": args.allow_derived_labels,
        "oasis_cross_dataset_terms_verified": (
            all(record.get("oasis_cross_dataset_terms_verified") is True for record in oasis_records)
            if oasis_records
            else None
        ),
        "training_script": "train_anatomical.py",
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "monai_version": str(monai.__version__),
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "platform": platform.platform(),
        "clinical_status": "Research training only; not clinically validated.",
    }

    best_validation_dice = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, args.epochs + 1):
        train_data.epoch = epoch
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
        per_structure_scores: dict[str, list[float]] = {
            str(label_id): [] for label_id in LABEL_IDS[1:]
        }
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
            for label_id in LABEL_IDS[1:]:
                structure_metrics = metrics["classes"].get(str(label_id))
                if structure_metrics is not None:
                    per_structure_scores[str(label_id)].append(
                        float(structure_metrics["dice"])
                    )
        if not validation_scores:
            raise AnatomicalDataError("Validation set has no evaluable target structures.")
        validation_dice = float(np.mean(validation_scores))
        mean_loss = float(np.mean(losses))
        validation_structure_dice = {
            label_id: float(np.mean(scores)) if scores else None
            for label_id, scores in per_structure_scores.items()
        }
        row = {
            "epoch": epoch,
            "train_loss": mean_loss,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "validation_macro_dice": validation_dice,
            "validation_per_structure_dice": validation_structure_dice,
        }
        history.append(row)
        history_payload = {
            "config": config,
            "training": training_config,
            "provenance": provenance,
            "epochs": history,
        }
        _write_json(history_path, history_payload)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={mean_loss:.4f} validation_macro_dice={validation_dice:.4f}"
        )

        if validation_dice > best_validation_dice:
            best_validation_dice = validation_dice
            best_epoch = epoch
            _write_checkpoint(
                checkpoint_path,
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "training": training_config,
                    "provenance": provenance,
                    "epoch": epoch,
                    "validation_macro_dice": validation_dice,
                    "validation_per_structure_dice": validation_structure_dice,
                    "training_history": history,
                },
            )
            _write_json(
                checkpoint_path.with_suffix(".json"),
                {
                    "config": config,
                    "training": training_config,
                    "provenance": provenance,
                    "best_epoch": best_epoch,
                    "validation_macro_dice": validation_dice,
                    "validation_per_structure_dice": validation_structure_dice,
                    "history_file": history_path.name,
                },
            )
    if best_epoch == 0:
        raise AnatomicalDataError("Training completed without selecting a validation checkpoint.")
    return checkpoint_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Prepared JSONL manifest.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing prepared volumes.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Research checkpoint path; the application production default remains separate.",
    )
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
        if (
            args.epochs < 1
            or args.batch_size < 1
            or args.patches_per_volume < 1
            or args.workers < 0
            or not math.isfinite(args.learning_rate)
            or args.learning_rate <= 0
        ):
            raise AnatomicalDataError(
                "Epochs, batch size, patches per volume, and learning rate must be positive; "
                "workers cannot be negative."
            )
        checkpoint = train(args)
    except (AnatomicalDataError, RuntimeError, OSError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    print(f"Best checkpoint saved to {checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
