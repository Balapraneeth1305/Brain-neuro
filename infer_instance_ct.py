"""Run full-volume inference and save source-space NIfTI masks for prepared INSTANCE cases."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from instance_ct_segmentation import (
    CLINICAL_LIMITATION,
    InstanceCTError,
    evaluate_records,
    load_instance_ct_checkpoint,
    load_instance_ct_manifest,
    write_json_atomic,
)


def run_inference(
    checkpoint_path: Path,
    manifest_path: Path,
    data_root: Path,
    output_dir: Path,
    split: str = "validation",
    device: str = "auto",
) -> dict:
    if split not in {"train", "validation"}:
        raise InstanceCTError("Inference split must be 'train' or 'validation'; no labelled challenge test is available.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise InstanceCTError("CUDA was requested but no CUDA-enabled PyTorch device is available.")

    records, _, preprocessing = load_instance_ct_manifest(manifest_path, data_root)
    selected = [record for record in records if record["split"] == split]
    if not selected:
        raise InstanceCTError(f"Manifest has no cases for split {split!r}.")
    model, checkpoint = load_instance_ct_checkpoint(checkpoint_path, device)
    if checkpoint["preprocessing"] != preprocessing:
        raise InstanceCTError(
            "Checkpoint and prepared dataset preprocessing metadata differ; refusing incompatible inference."
        )
    patch_size = tuple(int(value) for value in checkpoint["training"]["patch_size"])
    threshold = float(checkpoint["label_metadata"]["threshold"])
    output_dir.mkdir(parents=True, exist_ok=True)
    report = evaluate_records(
        model,
        selected,
        patch_size,
        device,
        threshold=threshold,
        prediction_dir=output_dir / "predictions",
    )
    report.update(
        {
            "checkpoint": str(checkpoint_path.resolve()),
            "split": split,
            "threshold": threshold,
            "clinical_limitation": CLINICAL_LIMITATION,
        }
    )
    write_json_atomic(output_dir / "metrics.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        report = run_inference(
            args.checkpoint,
            args.manifest,
            args.data_root,
            args.output_dir,
            split=args.split,
            device=args.device,
        )
    except (InstanceCTError, RuntimeError, OSError) as error:
        parser.error(str(error))
    print(
        f"Saved {report['case_count']} patient-space masks under "
        f"{args.output_dir / 'predictions'}."
    )
    print(f"Mean full-volume validation Dice: {report['mean_metrics']['dice']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
