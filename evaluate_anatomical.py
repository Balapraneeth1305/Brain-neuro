"""Evaluate the held-out test split against the manifest's reference labels."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anatomical_segmentation import (
    LABEL_IDS,
    STRUCTURE_LABELS,
    AnatomicalDataError,
    evaluate_volume,
    load_anatomical_manifest,
)
from infer_anatomical import load_model


def evaluate_test_split(
    manifest_path: Path,
    data_root: Path,
    checkpoint_path: Path,
    output_path: Path,
    force_cpu: bool = False,
) -> dict[str, Any]:
    records = load_anatomical_manifest(manifest_path, data_root)
    test_records = [record for record in records if record["split"] == "test"]
    if not test_records:
        raise AnatomicalDataError("No held-out test records were found.")
    test_subjects = {record["subject_key"] for record in test_records}
    train_subjects = {
        record["subject_key"] for record in records
        if record["split"] in {"train", "validation"}
    }
    if test_subjects & train_subjects:
        raise AnatomicalDataError("Subject leakage detected between test and train/validation.")

    device = "cuda" if torch.cuda.is_available() and not force_cpu else "cpu"
    model, config = load_model(checkpoint_path, device)
    patch_size = tuple(int(value) for value in config["patch_size"])
    per_subject = []
    for record in test_records:
        metrics = evaluate_volume(
            model,
            Path(record["image_path"]),
            Path(record["label_path"]),
            Path(record["metadata_path"]),
            patch_size,
            device,
        )
        metrics["subject_key"] = record["subject_key"]
        metrics["dataset"] = record["dataset"]
        per_subject.append(metrics)

    subject_dice = [item["macro_dice"] for item in per_subject if item["macro_dice"] is not None]
    subject_iou = [item["macro_iou"] for item in per_subject if item["macro_iou"] is not None]
    subject_hd95 = [item["macro_hd95_mm"] for item in per_subject if item.get("macro_hd95_mm") is not None]
    subject_assd = [item["macro_assd_mm"] for item in per_subject if item.get("macro_assd_mm") is not None]

    per_structure_summary: dict[str, Any] = {}
    for class_id in LABEL_IDS[1:]:
        key = str(class_id)
        entries = [
            item["classes"][key]
            for item in per_subject
            if item["classes"].get(key) is not None
        ]
        if not entries:
            per_structure_summary[key] = None
            continue
        hd95_values = [entry["hd95_mm"] for entry in entries if entry.get("hd95_mm") is not None]
        assd_values = [entry["assd_mm"] for entry in entries if entry.get("assd_mm") is not None]
        vol_errors = [
            entry["absolute_volume_error_mm3"]
            for entry in entries
            if entry.get("absolute_volume_error_mm3") is not None
        ]
        per_structure_summary[key] = {
            "name": STRUCTURE_LABELS[class_id],
            "count": len(entries),
            "mean_dice": float(np.mean([entry["dice"] for entry in entries])),
            "mean_iou": float(np.mean([entry["iou"] for entry in entries])),
            "mean_precision": float(np.mean([entry["precision"] for entry in entries])),
            "mean_recall": float(np.mean([entry["recall"] for entry in entries])),
            "mean_hd95_mm": float(np.mean(hd95_values)) if hd95_values else None,
            "mean_assd_mm": float(np.mean(assd_values)) if assd_values else None,
            "mean_absolute_volume_error_mm3": float(np.mean(vol_errors)) if vol_errors else None,
        }

    report = {
        "checkpoint": str(checkpoint_path),
        "dataset": test_records[0]["dataset"],
        "test_subject_count": len(test_subjects),
        "test_session_count": len(test_records),
        "mean_subject_macro_dice": float(np.mean(subject_dice)) if subject_dice else None,
        "mean_subject_macro_iou": float(np.mean(subject_iou)) if subject_iou else None,
        "mean_subject_macro_hd95_mm": float(np.mean(subject_hd95)) if subject_hd95 else None,
        "mean_subject_macro_assd_mm": float(np.mean(subject_assd)) if subject_assd else None,
        "per_structure_summary": per_structure_summary,
        "per_subject": per_subject,
        "interpretation": (
            "Metrics compare predictions with the supplied reference labels. "
            "For FreeSurfer/SynthSeg/atlas labels this measures agreement with derived pseudo-labels, not expert accuracy."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("anatomical_test_metrics.json"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    try:
        report = evaluate_test_split(
            args.manifest,
            args.data_root,
            args.checkpoint,
            args.output,
            force_cpu=args.cpu,
        )
    except (AnatomicalDataError, RuntimeError, OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"Held-out subjects={report['test_subject_count']} "
        f"mean_dice={report['mean_subject_macro_dice']} "
        f"mean_iou={report['mean_subject_macro_iou']} "
        f"mean_hd95_mm={report['mean_subject_macro_hd95_mm']} "
        f"mean_assd_mm={report['mean_subject_macro_assd_mm']}"
    )
    print(f"Saved metrics to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
