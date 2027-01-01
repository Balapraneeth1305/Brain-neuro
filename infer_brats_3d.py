"""Run 3D BraTS brain tumour segmentation inference using identical training preprocessing."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from tumor_segmentation_3d import (
    CLINICAL_DISCLAIMER,
    DEFAULT_THRESHOLD,
    MODALITIES,
    BratsDataError,
    build_fastapi_prediction_payload,
    calculate_tumor_volumes,
    load_brats_checkpoint,
    load_individual_modality_paths,
    load_prepared_case,
    predict_brats_volume,
    regions_to_brats_label_map,
    restore_regions_to_source,
    save_brats_nifti_mask,
    tumor_region_metrics,
    validate_checkpoint_missing_modality_support,
)


def _sidecar_json_path(path: Path) -> Path:
    name = path.name
    for suffix in (".nii.gz", ".nii", ".mgz", ".mgh"):
        if name.lower().endswith(suffix):
            return path.with_name(name[: -len(suffix)] + ".json")
    return path.with_suffix(".json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Prepared 4D channel-last BraTS NIfTI stack.")
    parser.add_argument("--t1", type=Path, help="Individual 3D T1 NIfTI file.")
    parser.add_argument("--t1ce", type=Path, help="Individual 3D T1ce/T1Gd NIfTI file.")
    parser.add_argument("--t2", type=Path, help="Individual 3D T2 NIfTI file.")
    parser.add_argument("--flair", type=Path, help="Individual 3D FLAIR NIfTI file.")
    parser.add_argument("--metadata", type=Path, help="Metadata sidecar JSON (required with --input).")
    parser.add_argument("--ground-truth", type=Path, help="Optional genuine BraTS {0,1,2,4} mask for metrics.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output discrete BraTS {0,1,2,4} NIfTI path.")
    parser.add_argument("--save-wt-tc-et", type=Path, help="Optional 4D (WT,TC,ET) binary NIfTI output path.")
    parser.add_argument("--fastapi-json", type=Path, help="Optional FastAPI-compatible JSON payload output.")
    parser.add_argument("--threshold", type=float, default=None, help="Override checkpoint probability threshold.")
    parser.add_argument("--allow-missing-modalities", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    try:
        device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        model, config = load_brats_checkpoint(args.checkpoint, device)
        patch_size = tuple(int(v) for v in config["patch_size"])
        target_spacing = tuple(float(v) for v in config["target_spacing_mm"])
        interp_order = int(config["interpolation_order"])
        threshold = float(args.threshold if args.threshold is not None else config.get("threshold", DEFAULT_THRESHOLD))

        modality_paths = {
            "T1": args.t1,
            "T1ce": args.t1ce,
            "T2": args.t2,
            "FLAIR": args.flair,
        }
        provided_paths = {k: v for k, v in modality_paths.items() if v is not None}
        if args.input is not None and provided_paths:
            raise BratsDataError("Use either --input (4D stack) OR individual --t1/--t1ce/--t2/--flair flags, not both.")
        if args.input is None and not provided_paths:
            raise BratsDataError("Provide either --input (4D stack) or at least one of --t1, --t1ce, --t2, --flair.")

        if args.input is not None:
            if args.metadata is None:
                raise BratsDataError("--metadata is required when using prepared 4D --input.")
            prepared, source_image = load_prepared_case(
                args.input,
                args.metadata,
                label_path=args.ground_truth,
                target_spacing_mm=target_spacing,
                interpolation_order=interp_order,
            )
            raw_4d = np.asanyarray(source_image.dataobj)
            meta = json.loads(args.metadata.read_text(encoding="utf-8"))
            source_modalities = {
                name: np.asarray(raw_4d[..., idx], dtype=np.float32)
                for idx, name in enumerate(meta["modalities_in_channel_order"])
                if name in MODALITIES
            }
        else:
            prepared, source_image = load_individual_modality_paths(
                provided_paths,
                label_path=args.ground_truth,
                target_spacing_mm=target_spacing,
                interpolation_order=interp_order,
                allow_missing_modalities=args.allow_missing_modalities,
            )
            source_modalities = {
                name: np.asanyarray(nib.load(str(path)).dataobj, dtype=np.float32)
                for name, path in provided_paths.items()
            }

        validate_checkpoint_missing_modality_support(config, source_modalities.keys())
        if prepared["modalities_missing"] and not config.get("missing_modality_training_enabled", False):
            print(
                "WARNING: Modalities missing "
                f"({', '.join(prepared['modalities_missing'])}) and this checkpoint was trained without "
                "modality dropout. Zero-filled channels may significantly degrade predictions."
            )

        probs_canon, regions_canon = predict_brats_volume(
            model,
            prepared["image"],
            patch_size,
            device,
            threshold=threshold,
            overlap=0.5,
        )
        probs_src = restore_regions_to_source(probs_canon, prepared["resampled_affine"], source_image)
        regions_src = restore_regions_to_source(regions_canon, prepared["resampled_affine"], source_image)
        label_map_src = regions_to_brats_label_map(regions_src, enforce_hierarchy=True)

        save_brats_nifti_mask(label_map_src, source_image, args.output, dtype=np.uint8)
        if args.save_wt_tc_et is not None:
            wt_tc_et_channel_last = np.moveaxis(regions_src.astype(np.uint8), 0, -1)
            save_brats_nifti_mask(wt_tc_et_channel_last, source_image, args.save_wt_tc_et, dtype=np.uint8)

        volumes = calculate_tumor_volumes(regions_src, source_image.affine)
        metrics = None
        if args.ground_truth is not None and "regions" in prepared:
            spacing_mm = tuple(float(v) for v in np.linalg.norm(prepared["resampled_affine"][:3, :3], axis=0))
            metrics = tumor_region_metrics(
                regions_canon,
                prepared["regions"].astype(bool),
                spacing_mm=spacing_mm,
            )

        sidecar = {
            "model": config,
            "output_mask": str(args.output),
            "source_shape_xyz": [int(v) for v in source_image.shape[:3]],
            "source_affine": np.asarray(source_image.affine).tolist(),
            "source_axis_codes": list(nib.aff2axcodes(source_image.affine)),
            "modalities_provided": prepared["modalities_provided"],
            "modalities_missing": prepared["modalities_missing"],
            "threshold": threshold,
            "volumes": volumes,
            "metrics_vs_ground_truth": metrics,
            "clinical_status": CLINICAL_DISCLAIMER,
        }
        sidecar_path = _sidecar_json_path(args.output)
        sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")

        if args.fastapi_json is not None:
            payload = build_fastapi_prediction_payload(
                analysis_id=str(uuid.uuid4()),
                modality_arrays_source=source_modalities,
                region_masks_source=regions_src,
                probabilities_source=probs_src,
                source_affine=np.asarray(source_image.affine, dtype=np.float64),
                modalities_provided=prepared["modalities_provided"],
                modalities_missing=prepared["modalities_missing"],
                model_version=args.checkpoint.name,
                metrics=metrics,
            )
            args.fastapi_json.parent.mkdir(parents=True, exist_ok=True)
            args.fastapi_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Saved FastAPI-compatible JSON payload to {args.fastapi_json}")

    except (BratsDataError, nib.filebasedimages.ImageFileError, RuntimeError, OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Saved BraTS mask to {args.output}")
    print(f"Volumes (cm^3): {volumes['hierarchical_volumes_cm3']} | Disjoint: {volumes['disjoint_volumes_cm3']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
