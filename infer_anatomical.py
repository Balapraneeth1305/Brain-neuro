"""Run anatomical segmentation and optionally export source-space PLY surfaces."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from anatomical_segmentation import (
    LABEL_IDS,
    MODEL_CHANNELS,
    MODEL_NUM_RES_UNITS,
    MODEL_STRIDES,
    SPACING_MM,
    STRUCTURE_LABELS,
    AnatomicalDataError,
    build_monai_model,
    export_structure_meshes,
    infer_volume,
    restore_prediction_to_source,
    save_source_space_mask,
    structure_volume_summary,
)


def _sidecar_path(output_path: Path) -> Path:
    name = output_path.name
    for suffix in (".nii.gz", ".nii", ".mgz", ".mgh"):
        if name.lower().endswith(suffix):
            return output_path.with_name(name[: -len(suffix)] + ".json")
    return output_path.with_suffix(".json")


def load_model(checkpoint_path: Path, device: str):
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, TypeError) as error:
        raise AnatomicalDataError(f"Could not safely load model checkpoint {checkpoint_path}: {error}") from error
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise AnatomicalDataError("Checkpoint is missing its model configuration.")
    config = checkpoint["config"]
    try:
        label_ids = tuple(config.get("label_ids_by_class_index", ()))
        label_names = tuple(config.get("label_names_by_class_index", ()))
        channels = tuple(config.get("channels", ()))
        strides = tuple(config.get("strides", ()))
        patch_size = tuple(int(value) for value in config.get("patch_size", ()))
        spacing = tuple(float(value) for value in config.get("target_spacing_mm", ()))
    except (TypeError, ValueError, OverflowError) as error:
        raise AnatomicalDataError("Checkpoint configuration contains invalid architecture or preprocessing values.") from error
    expected_label_names = tuple(STRUCTURE_LABELS[label_id] for label_id in LABEL_IDS)
    if label_ids != LABEL_IDS or label_names != expected_label_names:
        raise AnatomicalDataError("Checkpoint label mapping is incompatible with this inference code.")
    if (
        config.get("architecture") != "MONAI 3D UNet"
        or config.get("spatial_dims", 3) != 3
        or config.get("num_res_units", MODEL_NUM_RES_UNITS) != MODEL_NUM_RES_UNITS
        or channels != MODEL_CHANNELS
        or strides != MODEL_STRIDES
        or config.get("in_channels") != 1
        or config.get("out_channels") != len(LABEL_IDS)
        or len(patch_size) != 3
        or any(value < 16 or value % 8 for value in patch_size)
        or spacing != SPACING_MM
        or config.get("normalization") != "z-score nonzero voxels per volume"
        or config.get("source_modality") != "T1"
    ):
        raise AnatomicalDataError(
            "Checkpoint architecture or preprocessing does not match the supported 3D MONAI U-Net."
        )
    model = build_monai_model().to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (KeyError, RuntimeError) as error:
        raise AnatomicalDataError(f"Checkpoint weights do not match model architecture: {error}") from error
    model.eval()
    return model, config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="3D NIfTI or prepared channel-last NIfTI.")
    parser.add_argument("--metadata", type=Path, help="Preprocessing sidecar for prepared channel-last input.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Source-space anatomical label NIfTI.")
    parser.add_argument("--mesh-dir", type=Path, help="Optional directory for per-structure RAS-mm PLY meshes.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()
    try:
        device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        model, config = load_model(args.checkpoint, device)
        patch_size = tuple(int(value) for value in config.get("patch_size", (128, 128, 128)))
        if len(patch_size) != 3 or any(value < 16 or value % 8 for value in patch_size):
            raise AnatomicalDataError("Checkpoint has an invalid patch size.")
        if args.metadata is None and nib.load(str(args.input)).ndim == 4:
            raise AnatomicalDataError("Prepared 4D input requires its metadata sidecar to locate the T1 channel.")
        metadata_path = args.metadata or args.input
        canonical_prediction, source_image, resampled_affine = infer_volume(
            model,
            args.input,
            metadata_path,
            patch_size,
            device,
        )
        source_prediction = restore_prediction_to_source(
            canonical_prediction,
            resampled_affine,
            source_image,
        )
        save_source_space_mask(source_prediction, source_image, args.output)
        volume_summary = structure_volume_summary(source_prediction, source_image.affine)
        sidecar = {
            "model": config,
            "input_file": str(args.input),
            "output_mask": str(args.output),
            "source_shape_xyz": [int(size) for size in source_image.shape[:3]],
            "source_affine": np.asarray(source_image.affine).tolist(),
            "source_axis_codes": list(nib.aff2axcodes(source_image.affine)),
            "output_labels": {
                str(label_id): STRUCTURE_LABELS[label_id]
                for label_id in LABEL_IDS
                if label_id in np.unique(source_prediction)
            },
            "structure_summary": volume_summary,
            "clinical_status": "Research segmentation; requires independent expert review.",
        }
        _sidecar_path(args.output).write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
        if args.mesh_dir:
            meshes = export_structure_meshes(source_prediction, source_image.affine, args.mesh_dir)
            print(f"Exported {len(meshes)} structure meshes to {args.mesh_dir}")
    except (AnatomicalDataError, nib.filebasedimages.ImageFileError, RuntimeError, OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved source-space anatomical mask to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
