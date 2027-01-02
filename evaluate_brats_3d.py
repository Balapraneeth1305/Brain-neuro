"""Evaluate a trained 3D BraTS MONAI U-Net on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tumor_segmentation_3d import (
    CLINICAL_DISCLAIMER,
    DEFAULT_THRESHOLD,
    MODALITIES,
    REGION_NAMES,
    BratsDataError,
    calculate_tumor_volumes,
    load_brats_checkpoint,
    load_brats_manifest,
    load_postprocessing_config,
    load_prepared_case,
    predict_brats_volume,
    tumor_region_metrics,
)


def evaluate_split(
    manifest_path: Path,
    data_root: Path,
    checkpoint_path: Path,
    output_path: Path,
    split: str = "test",
    drop_modalities: tuple[str, ...] = (),
    threshold: float = DEFAULT_THRESHOLD,
    force_cpu: bool = False,
    postprocessing: dict[str, Any] | Path | None = None,
    probability_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint on one subject-disjoint split (test or validation)."""
    if split not in {"test", "validation"}:
        raise BratsDataError("Evaluation split must be 'test' or 'validation'.")
    records = load_brats_manifest(manifest_path, data_root)
    eval_records = [r for r in records if r["split"] == split]
    if not eval_records:
        raise BratsDataError(f"No held-out BraTS {split} records found.")
    eval_subjects = {r["subject_key"] for r in eval_records}
    other_subjects = {
        r["subject_key"] for r in records if r["split"] != split
    }
    if eval_subjects & other_subjects:
        raise BratsDataError(
            f"Subject leakage detected between {split} and other splits."
        )

    device = "cuda" if torch.cuda.is_available() and not force_cpu else "cpu"
    model, config = load_brats_checkpoint(checkpoint_path, device)
    patch_size = tuple(int(v) for v in config["patch_size"])
    target_spacing = tuple(float(v) for v in config["target_spacing_mm"])
    interp_order = int(config["interpolation_order"])
    if postprocessing is None:
        resolved_postprocessing = load_postprocessing_config(base_threshold=threshold)
    elif isinstance(postprocessing, Path):
        resolved_postprocessing = load_postprocessing_config(postprocessing, base_threshold=threshold)
    else:
        from tumor_segmentation_3d import normalize_postprocessing_config

        resolved_postprocessing = normalize_postprocessing_config(postprocessing, base_threshold=threshold)

    if probability_cache_dir is not None:
        probability_cache_dir.mkdir(parents=True, exist_ok=True)

    per_subject: list[dict[str, Any]] = []
    region_stats: dict[str, dict[str, list[float]]] = {
        name: {"dice": [], "iou": [], "hd95_mm": [], "abs_vol_err_cm3": []}
        for name in REGION_NAMES
    }

    for record in eval_records:
        print(f"Evaluating {split} subject {record['subject_key']}", flush=True)
        prepared, _ = load_prepared_case(
            Path(record["image_path"]),
            Path(record["metadata_path"]),
            label_path=Path(record["label_path"]),
            target_spacing_mm=target_spacing,
            interpolation_order=interp_order,
            drop_modalities=drop_modalities,
        )
        cache_path = (
            probability_cache_dir / f"{record['subject_key']}.npz"
            if probability_cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.is_file():
            cached = np.load(cache_path)
            probabilities = cached["probs"].astype(np.float32)
            reference_regions = cached["ref"].astype(bool)
            spacing_mm = tuple(float(v) for v in cached["spacing"])
            if reference_regions.shape != prepared["regions"].shape:
                raise BratsDataError(
                    f"Cached validation probabilities shape mismatch for {record['subject_key']}."
                )
        else:
            probabilities, _ = predict_brats_volume(
                model,
                prepared["image"],
                patch_size,
                device,
                threshold=threshold,
                overlap=0.5,
                postprocessing={"thresholds": {name: 1e-6 for name in REGION_NAMES}, "hierarchy_mode": "none"},
            )
            spacing_mm = tuple(
                float(v) for v in np.linalg.norm(prepared["resampled_affine"][:3, :3], axis=0)
            )
            reference_regions = prepared["regions"].astype(bool)
            if cache_path is not None:
                np.savez_compressed(
                    cache_path,
                    probs=probabilities.astype(np.float16),
                    ref=reference_regions.astype(np.uint8),
                    spacing=np.asarray(spacing_mm, dtype=np.float64),
                )
        pred_regions = predict_brats_volume_postprocess(
            probabilities,
            threshold=threshold,
            postprocessing=resolved_postprocessing,
        )
        metrics = tumor_region_metrics(pred_regions, reference_regions, spacing_mm=spacing_mm)
        volumes = calculate_tumor_volumes(pred_regions, prepared["resampled_affine"])
        per_subject.append({
            "subject_key": record["subject_key"],
            "dataset": record["dataset"],
            "modalities_provided": prepared["modalities_provided"],
            "modalities_missing": prepared["modalities_missing"],
            "metrics": metrics,
            "predicted_volumes_cm3": volumes["hierarchical_volumes_cm3"],
            "disjoint_volumes_cm3": volumes["disjoint_volumes_cm3"],
        })
        print(f"  Full-volume macro Dice: {metrics['macro_dice']}", flush=True)
        for name in REGION_NAMES:
            entry = metrics["regions"].get(name)
            if entry is None:
                continue
            region_stats[name]["dice"].append(float(entry["dice"]))
            region_stats[name]["iou"].append(float(entry["iou"]))
            if entry.get("hd95_mm") is not None:
                region_stats[name]["hd95_mm"].append(float(entry["hd95_mm"]))
            if entry.get("absolute_volume_error_cm3") is not None:
                region_stats[name]["abs_vol_err_cm3"].append(float(entry["absolute_volume_error_cm3"]))

    summary_by_region: dict[str, dict[str, float | int | None]] = {}
    for name, bucket in region_stats.items():
        summary_by_region[name] = {
            "count": len(bucket["dice"]),
            "mean_dice": float(np.mean(bucket["dice"])) if bucket["dice"] else None,
            "std_dice": float(np.std(bucket["dice"])) if bucket["dice"] else None,
            "mean_iou": float(np.mean(bucket["iou"])) if bucket["iou"] else None,
            "mean_hd95_mm": float(np.mean(bucket["hd95_mm"])) if bucket["hd95_mm"] else None,
            "mean_absolute_volume_error_cm3": (
                float(np.mean(bucket["abs_vol_err_cm3"])) if bucket["abs_vol_err_cm3"] else None
            ),
        }

    macro_dice = [s["metrics"]["macro_dice"] for s in per_subject if s["metrics"]["macro_dice"] is not None]
    macro_iou = [s["metrics"]["macro_iou"] for s in per_subject if s["metrics"]["macro_iou"] is not None]
    macro_hd95 = [s["metrics"]["macro_hd95_mm"] for s in per_subject if s["metrics"]["macro_hd95_mm"] is not None]

    report = {
        "checkpoint": str(checkpoint_path),
        "dataset": eval_records[0]["dataset"],
        "split": split,
        "subject_count": len(eval_subjects),
        "test_subject_count": len(eval_subjects) if split == "test" else None,
        "dropped_modalities": list(drop_modalities),
        "threshold": threshold,
        "postprocessing": resolved_postprocessing,
        "mean_subject_macro_dice": float(np.mean(macro_dice)) if macro_dice else None,
        "mean_subject_macro_iou": float(np.mean(macro_iou)) if macro_iou else None,
        "mean_subject_macro_hd95_mm": float(np.mean(macro_hd95)) if macro_hd95 else None,
        "summary_by_region": summary_by_region,
        "per_subject": per_subject,
        "clinical_status": CLINICAL_DISCLAIMER,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def predict_brats_volume_postprocess(
    probabilities: np.ndarray,
    threshold: float,
    postprocessing: dict[str, Any],
) -> np.ndarray:
    """Apply the shared binary post-processing without re-running the network."""
    from tumor_segmentation_3d import apply_brats_postprocessing

    return apply_brats_postprocessing(probabilities, threshold=threshold, config=postprocessing)


def evaluate_test_split(
    manifest_path: Path,
    data_root: Path,
    checkpoint_path: Path,
    output_path: Path,
    drop_modalities: tuple[str, ...] = (),
    threshold: float = DEFAULT_THRESHOLD,
    force_cpu: bool = False,
    postprocessing: dict[str, Any] | Path | None = None,
    probability_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Backward-compatible wrapper for held-out test evaluation."""
    return evaluate_split(
        manifest_path,
        data_root,
        checkpoint_path,
        output_path,
        split="test",
        drop_modalities=drop_modalities,
        threshold=threshold,
        force_cpu=force_cpu,
        postprocessing=postprocessing,
        probability_cache_dir=probability_cache_dir,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("brats_3d_test_metrics.json"))
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--drop-modality", action="append", choices=MODALITIES, default=[])
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--postprocessing-config", type=Path)
    parser.add_argument("--probability-cache-dir", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    try:
        report = evaluate_split(
            args.manifest,
            args.data_root,
            args.checkpoint,
            args.output,
            split=args.split,
            drop_modalities=tuple(args.drop_modality),
            threshold=args.threshold,
            force_cpu=args.cpu,
            postprocessing=args.postprocessing_config,
            probability_cache_dir=args.probability_cache_dir,
        )
    except (BratsDataError, RuntimeError, OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"Split={report['split']} subjects={report['subject_count']} "
        f"macro_dice={report['mean_subject_macro_dice']} "
        f"macro_iou={report['mean_subject_macro_iou']} "
        f"macro_hd95_mm={report['mean_subject_macro_hd95_mm']}"
    )
    for region, stats in report["summary_by_region"].items():
        print(
            f"  {region}: Dice={stats['mean_dice']} IoU={stats['mean_iou']} "
            f"HD95={stats['mean_hd95_mm']}mm VolErr={stats['mean_absolute_volume_error_cm3']}cm3"
        )
    print(f"Saved report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
