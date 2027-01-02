"""Thread-safe orchestration service for 3D anatomical and BraTS tumour segmentation."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterable

import nibabel as nib
import numpy as np

logger = logging.getLogger("neurotwin.segmentation")

BASE_DIR = Path(__file__).parent
MODEL_TUMOR_PATH = Path(os.getenv("MODEL_3D_PATH", str(BASE_DIR / "brats_3d_unet.pt")))
MODEL_TUMOR_VERSION = os.getenv("MODEL_3D_VERSION", MODEL_TUMOR_PATH.name)
MODEL_ANATOMY_PATH = Path(os.getenv("MODEL_ANATOMY_PATH", str(BASE_DIR / "anatomical_unet.pt")))
MODEL_ANATOMY_VERSION = os.getenv("MODEL_ANATOMY_VERSION", MODEL_ANATOMY_PATH.name)
MODEL_ICH_PATH = Path(os.getenv("MODEL_ICH_PATH", str(BASE_DIR / "research_checkpoints" / "instance_ct_ich_unet.pt")))
MODEL_ICH_VERSION = os.getenv("MODEL_ICH_VERSION", MODEL_ICH_PATH.name)

CLINICAL_DISCLAIMER = (
    "Research segmentation output only. Not cleared or validated for clinical diagnosis, "
    "surgical planning, or treatment decisions."
)

_TUMOR_LOCK = threading.Lock()
_ANATOMY_LOCK = threading.Lock()
_ICH_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}


class ServiceUnavailableError(RuntimeError):
    """Raised when a requested model checkpoint or ML runtime dependency is unavailable."""


def get_model_availability() -> dict[str, dict[str, Any]]:
    """Report checkpoint availability and scope without importing torch/monai or loading weights."""
    from brain_envelope import template_paths
    from importlib.util import find_spec

    template, mask = template_paths()
    context_ready = template.is_file() and mask.is_file() and find_spec("SimpleITK") is not None
    ich_ready = MODEL_ICH_PATH.is_file()
    tumor_ready = MODEL_TUMOR_PATH.is_file()
    anatomy_ready = MODEL_ANATOMY_PATH.is_file()
    try:
        from tumor_segmentation_3d import DEFAULT_POSTPROCESSING_PATH
        postprocessing_path = str(DEFAULT_POSTPROCESSING_PATH)
    except Exception:
        postprocessing_path = "tumor_postprocessing.json"
    return {
        "brain_context": {
            "available": context_ready,
            "checkpoint": "OASIS-30 template",
            "version": "OASIS-30 affine",
            "configured_path": str(template),
            "template_mask_path": str(mask),
            "required_modalities": ["T1"],
            "status_message": (
                "Approximate atlas-aligned brain surface context; it is not a validated brain segmentation or skull-stripping model."
                if context_ready
                else "Brain surface context unavailable: OASIS-30 template/mask or SimpleITK is missing."
            ),
            "unavailable_reason": None if context_ready else "Brain context requires the OASIS template and SimpleITK.",
        },
        "ich_ct": {
            "available": ich_ready,
            "checkpoint": MODEL_ICH_PATH.name,
            "version": MODEL_ICH_VERSION,
            "configured_path": str(MODEL_ICH_PATH),
            "required_modalities": ["CT"],
            "modality_scope": "Binary CT intracranial haemorrhage only. MRI inputs are rejected; no tumour detection or X-ray support.",
            "requires_hu_confirmation": True,
            "status_message": (
                "Trained CT haemorrhage checkpoint present. Research use only; inspect its held-out evaluation before use."
                if ich_ready
                else "No trained CT haemorrhage checkpoint configured. Training requires authorised labelled INSTANCE 2022 NCCT "
                     "pairs (train/data + train/label), HU attestation, and challenge terms review."
            ),
            "validation_status": (
                "Checkpoint file present; no clinical validation is implied." if ich_ready
                else "Not trained or evaluated locally; labelled INSTANCE 2022 data are required."
            ),
            "preparation_command": (
                "python prepare_instance_2022.py --dataset-root <authorised_INSTANCE_2022_root> "
                "--output-root <prepared_instance> --confirm-hu --confirm-challenge-terms"
            ),
            "unavailable_reason": None if ich_ready else "Set MODEL_ICH_PATH to a trained INSTANCE CT checkpoint.",
        },
        "tumor_3d": {
            "available": tumor_ready,
            "checkpoint": MODEL_TUMOR_PATH.name,
            "version": MODEL_TUMOR_VERSION,
            "configured_path": str(MODEL_TUMOR_PATH),
            "required_modalities": ["T1", "T1ce", "T2", "FLAIR"],
            "modality_scope": "MRI tumour segmentation only; CT inputs are rejected.",
            "postprocessing_config_path": postprocessing_path,
            "status_message": (
                "3D BraTS research checkpoint present. Inputs must be co-registered, skull-stripped T1/T1ce/T2/FLAIR; "
                "skull-containing raw MRI is not validated."
                if tumor_ready
                else "3D BraTS tumour checkpoint missing. Standard preprocessing does not skull-strip raw MRI."
            ),
            "validation_status": "Research segmentation output only; not clinically validated.",
            "raw_mri_preprocessing": "RAS canonicalization, target-spacing resampling, per-modality z-score; optional experimental atlas brain mask via TUMOR_APPLY_BRAIN_MASK=1.",
            "unavailable_reason": (
                None
                if tumor_ready
                else f"3D BraTS tumour checkpoint not found at {MODEL_TUMOR_PATH}. "
                     "Set MODEL_3D_PATH or mount it into the container read-only."
            ),
        },
        "anatomy_3d": {
            "available": anatomy_ready,
            "checkpoint": MODEL_ANATOMY_PATH.name,
            "version": MODEL_ANATOMY_VERSION,
            "configured_path": str(MODEL_ANATOMY_PATH),
            "required_modalities": ["T1"],
            "modality_scope": "MRI T1 anatomy segmentation only; CT inputs are rejected.",
            "status_message": (
                "3D anatomical research checkpoint present. Outputs are research estimates requiring expert review."
                if anatomy_ready
                else "No trained 3D anatomy checkpoint configured. Training requires patient-space multi-subject T1 + "
                     "verified DKT31 anatomy labels (e.g., Mindboggle-101 or documented OASIS-TRT propagation); "
                     "the single OASIS template and atlas label map alone are not a training cohort."
            ),
            "validation_status": (
                "Checkpoint file present; no clinical validation is implied." if anatomy_ready
                else "Not trained or evaluated locally; labelled multi-subject T1 anatomy data are required."
            ),
            "preparation_command": (
                "python prepare_anatomical_pairs.py --manifest <raw_pairs.jsonl> "
                "--input-root <source_root> --output-root <prepared_anatomy> --dry-run"
            ),
            "unavailable_reason": (
                None
                if anatomy_ready
                else f"3D anatomical checkpoint not found at {MODEL_ANATOMY_PATH}. "
                     "Set MODEL_ANATOMY_PATH or mount it into the container read-only."
            ),
        },
    }


def _select_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_ich_model():
    device = _select_device()
    with _ICH_LOCK:
        if "ich" in _MODEL_CACHE:
            model, config = _MODEL_CACHE["ich"]
            return model, config, device
        if not MODEL_ICH_PATH.is_file():
            raise ServiceUnavailableError("CT haemorrhage checkpoint missing. Set MODEL_ICH_PATH.")
        from instance_ct_segmentation import load_instance_ct_checkpoint
        try:
            model, config = load_instance_ct_checkpoint(MODEL_ICH_PATH, device)
        except (ImportError, RuntimeError, ValueError) as error:
            raise ServiceUnavailableError(f"CT haemorrhage model unavailable: {error}") from error
        _MODEL_CACHE["ich"] = (model, config)
        return model, config, device


def run_ich_segmentation(ct_path: Path, artifact_dir: Path) -> dict[str, Any]:
    """Run the INSTANCE model using its recorded CT window and spacing."""
    from nibabel.processing import resample_to_output
    from prepare_instance_2022 import _load_nifti, _validate_ct_hu, _spatial_metadata, window_normalize_ct
    from instance_ct_segmentation import predict_volume, save_patient_space_prediction

    model, checkpoint, device = _load_ich_model()
    contract = checkpoint["preprocessing"]
    window = contract["window"]
    source, hu = _load_nifti(ct_path, "CT volume")
    _validate_ct_hu(hu, "uploaded CT", True)
    image = nib.Nifti1Image(hu, source.affine)
    image.header.set_xyzt_units("mm")
    resampled = resample_to_output(nib.as_closest_canonical(image),
                                   voxel_sizes=tuple(contract["target_spacing_mm"]), order=1)
    normalized = window_normalize_ct(np.asanyarray(resampled.dataobj), window["center_hu"], window["width_hu"])
    threshold = float(checkpoint["label_metadata"]["threshold"])
    patch = tuple(int(v) for v in checkpoint["training"]["patch_size"])
    with _ICH_LOCK:
        _, prediction = predict_volume(model, normalized, patch, device, threshold=threshold)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    mask_path = artifact_dir / "ich_mask.nii.gz"
    save_patient_space_prediction(prediction, resampled.affine, {"source_geometry": _spatial_metadata(source)}, mask_path)
    restored = nib.load(str(mask_path))
    count = int(np.count_nonzero(np.asanyarray(restored.dataobj)))
    voxel_mm3 = abs(float(np.linalg.det(restored.affine[:3, :3])))
    return {
        "model_version": MODEL_ICH_VERSION,
        "warnings": [
            "CT haemorrhage segmentation is research only and is a separate model from MRI tumour "
            "segmentation. It does not detect tumours, does not support MRI inputs, and has not been "
            "clinically validated."
        ],
        "artifacts": {"ich_mask": mask_path.name},
        "results": {"hemorrhage_detected": count > 0, "voxel_count": count,
                    "volume_mm3": round(count * voxel_mm3, 3),
                    "volume_cm3": round(count * voxel_mm3 / 1000, 4), "threshold": threshold,
                    "window": window, "target_spacing_mm": list(contract["target_spacing_mm"])},
    }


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


def validate_tumor_inference_modalities(provided_modalities: Iterable[str]) -> None:
    """Validate incomplete tumour inputs against the loaded checkpoint contract."""
    from tumor_segmentation_3d import (
        BratsDataError,
        validate_checkpoint_missing_modality_support,
    )

    try:
        _, config, _ = _load_tumor_model()
        validate_checkpoint_missing_modality_support(config, provided_modalities)
    except BratsDataError as error:
        raise ServiceUnavailableError(str(error)) from error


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
        load_postprocessing_config,
        predict_brats_volume,
        regions_to_brats_label_map,
        restore_regions_to_source,
        save_brats_nifti_mask,
        tumor_region_metrics,
        validate_checkpoint_missing_modality_support,
    )

    model, config, device = _load_tumor_model()
    target_spacing = tuple(float(v) for v in config["target_spacing_mm"])
    interp_order = int(config["interpolation_order"])
    patch_size = tuple(int(v) for v in config["patch_size"])
    threshold = float(config.get("threshold", DEFAULT_THRESHOLD))
    postprocessing = load_postprocessing_config(base_threshold=threshold)
    validate_checkpoint_missing_modality_support(
        config,
        modality_paths.keys(),
    )

    apply_brain_mask = os.getenv("TUMOR_APPLY_BRAIN_MASK", "").strip().lower() in {"1", "true", "yes"}
    brain_mask = None
    brain_envelope_source = None
    brain_envelope_error: str | None = None
    if apply_brain_mask and "T1" in modality_paths:
        from brain_envelope import estimate_brain_envelope
        try:
            brain_mask, brain_envelope_source = estimate_brain_envelope(modality_paths["T1"])
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            brain_envelope_error = str(error)

    prepared, source_image = load_individual_modality_paths(
        modality_paths,
        label_path=ground_truth_path,
        target_spacing_mm=target_spacing,
        interpolation_order=interp_order,
        allow_missing_modalities=True,
        brain_mask=brain_mask,
    )
    with _TUMOR_LOCK:
        probs_canon, regions_canon = predict_brats_volume(
            model,
            prepared["image"],
            patch_size,
            device,
            threshold=threshold,
            overlap=0.5,
            postprocessing=postprocessing,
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

    warnings: list[str] = [
        "The tumour model expects co-registered, skull-stripped T1/T1ce/T2/FLAIR MRI. "
        "Standard preprocessing resamples to target spacing and z-scores intensities without "
        "skull-stripping; skull-containing raw scans are not validated."
    ]
    if prepared["brain_mask_applied"]:
        warnings.append(
            "An experimental atlas-derived brain mask (OASIS-30 affine registration of T1) was applied "
            "before normalization. It is approximate and has not been validated on labelled raw MRI."
        )
    elif brain_envelope_error is not None:
        warnings.append(
            f"Requested experimental brain masking was skipped because the brain envelope could not be "
            f"generated: {brain_envelope_error}"
        )
    if prepared["modalities_missing"] and not config.get("missing_modality_training_enabled", False):
        warnings.append(
            f"Missing modalities ({', '.join(prepared['modalities_missing'])}) were zero-filled; "
            "the 3D BraTS checkpoint was trained without modality dropout."
        )
    artifacts = {"tumor_mask": mask_path.name, "tumor_regions_wt_tc_et": regions_path.name}
    if "T1" in modality_paths:
        from brain_envelope import estimate_brain_envelope, save_brain_envelope
        if brain_mask is not None and brain_envelope_source is not None:
            envelope = brain_mask
            envelope_source = brain_envelope_source
        elif brain_envelope_error is not None:
            envelope = None
            envelope_source = None
        else:
            try:
                envelope, envelope_source = estimate_brain_envelope(modality_paths["T1"])
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                warnings.append(f"Brain context could not be generated: {error}")
                envelope = None
                envelope_source = None
        if envelope is not None and envelope_source is not None:
            try:
                envelope_path = artifact_dir / "brain_envelope.nii.gz"
                save_brain_envelope(envelope, envelope_source, envelope_path)
                artifacts["brain_envelope"] = envelope_path.name
                warnings.append("Brain surface is an approximate atlas-aligned context. Review alignment with the scan.")
            except (OSError, ValueError) as error:
                warnings.append(f"Brain context could not be saved: {error}")
    elif brain_envelope_error is not None:
        warnings.append(f"Brain context could not be generated: {brain_envelope_error}")

    source_affine = np.asarray(source_image.affine, dtype=np.float64)
    source_spacing = [float(v) for v in np.linalg.norm(source_affine[:3, :3], axis=0)]
    resampled_spacing = [
        float(v) for v in np.linalg.norm(np.asarray(prepared["resampled_affine"])[:3, :3], axis=0)
    ]
    preprocessing_summary = {
        "pipeline": (
            "RAS canonicalization -> resample to target spacing -> optional atlas brain mask -> "
            "per-modality zero-preserving z-score"
        ),
        "target_spacing_mm": [float(v) for v in target_spacing],
        "interpolation_order": interp_order,
        "normalization": "per-modality z-score on nonzero foreground voxels",
        "skull_stripping": "experimental_atlas_affine_mask" if prepared["brain_mask_applied"] else "none",
        "brain_mask_applied": bool(prepared["brain_mask_applied"]),
        "modalities_provided": prepared["modalities_provided"],
        "modalities_missing": prepared["modalities_missing"],
        "source_shape_xyz": [int(v) for v in source_image.shape[:3]],
        "source_axis_codes": list(nib.aff2axcodes(source_affine)),
        "source_voxel_spacing_mm": source_spacing,
        "preprocessed_shape_xyz": [int(v) for v in prepared["resampled_shape"]],
        "preprocessed_voxel_spacing_mm": resampled_spacing,
    }

    return {
        "model_version": MODEL_TUMOR_VERSION,
        "warnings": warnings,
        "artifacts": artifacts,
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
            "postprocessing": postprocessing,
            "preprocessing": preprocessing_summary,
            "tumor_subtype": None,
            "tumor_subtype_status": "Not determined by this segmentation model",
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
        "warnings": [
            "3D anatomical segmentation is a research estimate. Review structure boundaries and labels "
            "against the source T1 before any downstream use; no clinical validation is implied."
        ],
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
        "ich_results": None,
        "metrics": None,
        "artifacts": {},
        "model_versions": {},
        "warnings": [],
    }

    if task == "ich":
        if "CT" not in modality_paths:
            raise ValueError("CT haemorrhage segmentation requires a CT volume.")
        ich_out = run_ich_segmentation(modality_paths["CT"], artifact_dir)
        output["ich_results"] = ich_out["results"]
        output["artifacts"].update(ich_out["artifacts"])
        output["model_versions"]["ich"] = ich_out["model_version"]
        output["warnings"].extend(ich_out.get("warnings", []))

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
    ich_file = output["artifacts"].get("ich_mask")
    ich_mask_path = artifact_dir / ich_file if ich_file else None
    brain_file = output["artifacts"].get("brain_envelope")
    brain_mask_path = artifact_dir / brain_file if brain_file else None
    if (anatomy_mask_path and anatomy_mask_path.is_file()) or (tumor_mask_path and tumor_mask_path.is_file()) or (ich_mask_path and ich_mask_path.is_file()):
        from mesh_reconstruction import build_patient_scene_meshes

        manifest = build_patient_scene_meshes(
            output_dir=artifact_dir,
            anatomy_mask_path=anatomy_mask_path if (anatomy_mask_path and anatomy_mask_path.is_file()) else None,
            tumor_mask_path=tumor_mask_path if (tumor_mask_path and tumor_mask_path.is_file()) else None,
            ich_mask_path=ich_mask_path,
            brain_mask_path=brain_mask_path,
        )
        output["artifacts"]["scene_manifest"] = "scene_manifest.json"
        for struct in manifest.get("structures", []):
            output["artifacts"][f"mesh_{struct['id']}"] = struct["mesh_file"]

    return output
