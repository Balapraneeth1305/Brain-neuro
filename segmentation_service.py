"""Thread-safe orchestration service for 3D anatomical and BraTS tumour segmentation."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable

import nibabel as nib
import numpy as np

logger = logging.getLogger("neurotwin.segmentation")

BASE_DIR = Path(__file__).parent
MODEL_TUMOR_PATH = Path(os.getenv("MODEL_3D_PATH", str(BASE_DIR / "brats_3d_unet.pt")))
MODEL_TUMOR_VERSION = os.getenv("MODEL_3D_VERSION", MODEL_TUMOR_PATH.name)
MODEL_ANATOMY_PATH = Path(os.getenv("MODEL_ANATOMY_PATH", str(BASE_DIR / "anatomical_unet.pt")))
MODEL_ANATOMY_VERSION = os.getenv("MODEL_ANATOMY_VERSION", MODEL_ANATOMY_PATH.name)

CLINICAL_DISCLAIMER = (
    "Research segmentation output only. Not cleared or validated for clinical diagnosis, "
    "surgical planning, or treatment decisions."
)

_TUMOR_LOCK = threading.Lock()
_ANATOMY_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}


class ServiceUnavailableError(RuntimeError):
    """Raised when a requested model checkpoint or ML runtime dependency is unavailable."""


def get_model_availability() -> dict[str, dict[str, Any]]:
    """Report checkpoint availability without importing torch/monai or loading weights."""
    return {
        "tumor_3d": {
            "available": MODEL_TUMOR_PATH.is_file(),
            "checkpoint": MODEL_TUMOR_PATH.name,
            "version": MODEL_TUMOR_VERSION,
        },
        "anatomy_3d": {
            "available": MODEL_ANATOMY_PATH.is_file(),
            "checkpoint": MODEL_ANATOMY_PATH.name,
            "version": MODEL_ANATOMY_VERSION,
        },
    }


def _select_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_tumor_model() -> tuple[Any, dict[str, Any], str]:
    device = _select_device()
    with _TUMOR_LOCK:
        if "tumor" in _MODEL_CACHE:
            model, cfg = _MODEL_CACHE["tumor"]
            return model, cfg, device
        if not MODEL_TUMOR_PATH.is_file():
            raise ServiceUnavailableError(
                f"3D BraTS tumour checkpoint not found ({MODEL_TUMOR_PATH.name}). Set MODEL_3D_PATH."
            )
        from tumor_segmentation_3d import load_brats_checkpoint

        try:
            model, cfg = load_brats_checkpoint(MODEL_TUMOR_PATH, device)
        except (ImportError, RuntimeError, ValueError) as error:
            raise ServiceUnavailableError(f"3D BraTS model unavailable: {error}") from error
        _MODEL_CACHE["tumor"] = (model, cfg)
        return model, cfg, device


def _load_anatomy_model() -> tuple[Any, dict[str, Any], str]:
    device = _select_device()
    with _ANATOMY_LOCK:
        if "anatomy" in _MODEL_CACHE:
            model, cfg = _MODEL_CACHE["anatomy"]
            return model, cfg, device
        if not MODEL_ANATOMY_PATH.is_file():
            raise ServiceUnavailableError(
                f"3D anatomical checkpoint not found ({MODEL_ANATOMY_PATH.name}). Set MODEL_ANATOMY_PATH."
            )
        from infer_anatomical import load_model

        try:
            model, cfg = load_model(MODEL_ANATOMY_PATH, device)
        except (ImportError, RuntimeError, ValueError) as error:
            raise ServiceUnavailableError(f"3D anatomical model unavailable: {error}") from error
        _MODEL_CACHE["anatomy"] = (model, cfg)
        return model, cfg, device


def run_tumor_segmentation(
    modality_paths: dict[str, Path],
    artifact_dir: Path,
    ground_truth_path: Path | None = None,
) -> dict[str, Any]:
    """Preprocess, infer, save source-space masks, and compute physical tumour volumes."""
    from tumor_segmentation_3d import (
        DEFAULT_THRESHOLD,
        calculate_tumor_volumes,
        load_individual_modality_paths,
        predict_brats_volume,
        regions_to_brats_label_map,
        restore_regions_to_source,
        save_brats_nifti_mask,
        tumor_region_metrics,
    )

    model, config, device = _load_tumor_model()
    target_spacing = tuple(float(v) for v in config["target_spacing_mm"])
    interp_order = int(config["interpolation_order"])
    patch_size = tuple(int(v) for v in config["patch_size"])
    threshold = float(config.get("threshold", DEFAULT_THRESHOLD))

    prepared, source_image = load_individual_modality_paths(
        modality_paths,
        label_path=ground_truth_path,
        target_spacing_mm=target_spacing,
        interpolation_order=interp_order,
        allow_missing_modalities=True,
    )
    with _TUMOR_LOCK:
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

    artifact_dir.mkdir(parents=True, exist_ok=True)
    mask_path = artifact_dir / "tumor_brats_mask.nii.gz"
    regions_path = artifact_dir / "tumor_wt_tc_et.nii.gz"
    save_brats_nifti_mask(label_map_src, source_image, mask_path, dtype=np.uint8)
    save_brats_nifti_mask(
        np.moveaxis(regions_src.astype(np.uint8), 0, -1),
        source_image,
        regions_path,
        dtype=np.uint8,
    )

    volumes = calculate_tumor_volumes(regions_src, np.asarray(source_image.affine, dtype=np.float64))
    wt_mask = label_map_src > 0
    confidence = float(probs_src.max(axis=0)[wt_mask].mean()) if wt_mask.any() else None

    metrics = None
    if ground_truth_path is not None and "regions" in prepared:
        spacing_mm = tuple(float(v) for v in np.linalg.norm(prepared["resampled_affine"][:3, :3], axis=0))
        metrics = tumor_region_metrics(regions_canon, prepared["regions"].astype(bool), spacing_mm=spacing_mm)

    warnings: list[str] = []
    if prepared["modalities_missing"] and not config.get("missing_modality_training_enabled", False):
        warnings.append(
            f"Missing modalities ({', '.join(prepared['modalities_missing'])}) were zero-filled; "
            "the 3D BraTS checkpoint was trained without modality dropout."
        )

    return {
        "model_version": MODEL_TUMOR_VERSION,
        "warnings": warnings,
        "artifacts": {
            "tumor_mask": mask_path.name,
            "tumor_regions_wt_tc_et": regions_path.name,
        },
        "metrics": metrics,
        "results": {
            "tumor_detected": volumes["tumor_detected"],
            "confidence": round(confidence, 4) if confidence is not None else None,
            "total_volume_cm3": volumes["total_volume_cm3"],
            "hierarchical_volumes_cm3": volumes["hierarchical_volumes_cm3"],
            "hierarchical_volumes_mm3": volumes["hierarchical_volumes_mm3"],
            "disjoint_volumes_cm3": volumes["disjoint_volumes_cm3"],
            "disjoint_volumes_mm3": volumes["disjoint_volumes_mm3"],
            "voxel_spacing_mm": volumes["voxel_spacing_mm"],
            "voxel_volume_mm3": volumes["voxel_volume_mm3"],
            "centroid_voxel": volumes["centroid_voxel"],
            "centroid_world_mm": volumes["centroid_world_mm"],
            "modalities_provided": prepared["modalities_provided"],
            "modalities_missing": prepared["modalities_missing"],
            "threshold": threshold,
            "label_encoding": {"0": "background", "1": "NCR/NET", "2": "edema", "4": "enhancing_tumor"},
        },
    }


def run_anatomy_segmentation(
    t1_path: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    """Preprocess, infer, save source-space anatomical mask, and compute structure volumes."""
    from anatomical_segmentation import (
        infer_volume,
        restore_prediction_to_source,
        save_source_space_mask,
        structure_volume_summary,
    )

    model, config, device = _load_anatomy_model()
    patch_size = tuple(int(v) for v in config.get("patch_size", (128, 128, 128)))
    with _ANATOMY_LOCK:
        canonical_pred, source_image, resampled_affine = infer_volume(
            model,
            t1_path,
            t1_path,
            patch_size,
            device,
        )
    source_pred = restore_prediction_to_source(canonical_pred, resampled_affine, source_image)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    mask_path = artifact_dir / "anatomy_mask.nii.gz"
    save_source_space_mask(source_pred, source_image, mask_path)

    structure_summary = structure_volume_summary(source_pred, np.asarray(source_image.affine, dtype=np.float64))
    total_mm3 = sum(item["volume_mm3"] for item in structure_summary.values())
    return {
        "model_version": MODEL_ANATOMY_VERSION,
        "warnings": [],
        "artifacts": {
            "anatomy_mask": mask_path.name,
        },
        "results": {
            "detected_structure_count": len(structure_summary),
            "total_segmented_volume_cm3": round(total_mm3 / 1000.0, 4),
            "total_segmented_volume_mm3": round(total_mm3, 3),
            "structures": structure_summary,
            "source_axis_codes": list(nib.aff2axcodes(source_image.affine)),
            "label_vocabulary": "FreeSurfer aseg IDs (subset of 25 structures + background)",
        },
    }


def execute_volumetric_pipeline(
    *,
    task: str,
    modality_paths: dict[str, Path],
    artifact_dir: Path,
    ground_truth_path: Path | None = None,
    tumor_runner: Callable[..., dict[str, Any]] | None = None,
    anatomy_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run tumour, anatomy, or both pipelines and aggregate structured results."""
    t_runner = tumor_runner or run_tumor_segmentation
    a_runner = anatomy_runner or run_anatomy_segmentation

    output: dict[str, Any] = {
        "tumor_results": None,
        "anatomy_results": None,
        "metrics": None,
        "artifacts": {},
        "model_versions": {},
        "warnings": [],
    }

    if task in {"tumor", "both"}:
        tumor_out = t_runner(modality_paths, artifact_dir, ground_truth_path=ground_truth_path)
        output["tumor_results"] = tumor_out["results"]
        output["metrics"] = tumor_out.get("metrics")
        output["artifacts"].update(tumor_out.get("artifacts", {}))
        output["model_versions"]["tumor"] = tumor_out["model_version"]
        output["warnings"].extend(tumor_out.get("warnings", []))

    if task in {"anatomy", "both"}:
        if "T1" not in modality_paths:
            raise ValueError("Anatomical segmentation requires a T1-weighted NIfTI volume.")
        anatomy_out = a_runner(modality_paths["T1"], artifact_dir)
        output["anatomy_results"] = anatomy_out["results"]
        output["artifacts"].update(anatomy_out.get("artifacts", {}))
        output["model_versions"]["anatomy"] = anatomy_out["model_version"]
        output["warnings"].extend(anatomy_out.get("warnings", []))

    anatomy_mask_file = output["artifacts"].get("anatomy_mask")
    tumor_mask_file = output["artifacts"].get("tumor_mask")
    anatomy_mask_path = (artifact_dir / anatomy_mask_file) if anatomy_mask_file else None
    tumor_mask_path = (artifact_dir / tumor_mask_file) if tumor_mask_file else None
    if (anatomy_mask_path and anatomy_mask_path.is_file()) or (tumor_mask_path and tumor_mask_path.is_file()):
        from mesh_reconstruction import build_patient_scene_meshes

        manifest = build_patient_scene_meshes(
            output_dir=artifact_dir,
            anatomy_mask_path=anatomy_mask_path if (anatomy_mask_path and anatomy_mask_path.is_file()) else None,
            tumor_mask_path=tumor_mask_path if (tumor_mask_path and tumor_mask_path.is_file()) else None,
        )
        output["artifacts"]["scene_manifest"] = "scene_manifest.json"
        for struct in manifest.get("structures", []):
            output["artifacts"][f"mesh_{struct['id']}"] = struct["mesh_file"]

    return output
