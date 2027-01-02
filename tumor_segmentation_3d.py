"""3D BraTS brain tumour segmentation core: shared preprocessing, model, loss, metrics, and I/O.

Used identically by training, evaluation, CLI inference, and the FastAPI backend
so preprocessing and normalization never drift between training and serving.

Research pipeline only — not validated for clinical diagnosis.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output

MODALITIES = ("T1", "T1ce", "T2", "FLAIR")
REGION_NAMES = ("WT", "TC", "ET")  # Whole Tumour, Tumour Core, Enhancing Tumour
DISJOINT_REGION_NAMES = ("Necrotic core", "Edema", "Enhancing")
DISJOINT_REGION_COLORS = (
    (30, 144, 255),   # Label 1: NCR/NET
    (255, 200, 0),    # Label 2: Edema
    (200, 30, 58),    # Label 4: Enhancing tumour
)
VALID_BRATS_LABELS = (0, 1, 2, 4)

TARGET_SPACING_MM = (1.0, 1.0, 1.0)
INTERPOLATION_ORDER = 1  # Trilinear: avoids cubic ringing on skull-stripped BraTS boundaries
DEFAULT_PATCH_SIZE = (128, 128, 128)
DEFAULT_CHANNELS = (32, 64, 128, 256)
DEFAULT_STRIDES = (2, 2, 2)
DEFAULT_NUM_RES_UNITS = 2
DEFAULT_NORM = "INSTANCE"
DEFAULT_DROPOUT = 0.1
DEFAULT_THRESHOLD = 0.5
# Inference post-processing defaults. Validation-driven overrides are stored in
# tumor_postprocessing.json next to this module (or TUMOR_POSTPROCESSING_CONFIG).
DEFAULT_POSTPROCESSING: dict[str, Any] = {
    "thresholds": {"WT": 0.55, "TC": 0.4, "ET": 0.5},
    "enforce_hierarchy": True,
    "hierarchy_mode": "intersection",
    "min_component_voxels": {"WT": 100, "TC": 100, "ET": 0},
    "fill_holes": {"WT": True, "TC": True, "ET": False},
}
POSTPROCESSING_CONFIG_ENV = "TUMOR_POSTPROCESSING_CONFIG"
DEFAULT_POSTPROCESSING_PATH = Path(__file__).with_name("tumor_postprocessing.json")
CLINICAL_DISCLAIMER = (
    "Research segmentation output only. Not cleared or validated for clinical diagnosis, "
    "surgical planning, or treatment decisions."
)


class BratsDataError(ValueError):
    """Raised when a BraTS scan, mask, manifest, or checkpoint violates its contract."""


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    except (OSError, json.JSONDecodeError) as error:
        raise BratsDataError(f"Could not read JSONL manifest {path}: {error}") from error
    if not records or any(not isinstance(record, dict) for record in records):
        raise BratsDataError("Manifest must contain JSON objects, one scan per line.")
    return records


def load_brats_manifest(path: Path, data_root: Path) -> list[dict[str, Any]]:
    """Load and validate prepared BraTS tumour-task manifest records."""
    records = _read_manifest(path)
    root = data_root.resolve()
    seen: set[tuple[str, str, str]] = set()
    subject_splits: dict[str, str] = {}
    selected: list[dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        if record.get("task") != "tumor":
            continue
        required = (
            "dataset",
            "subject_key",
            "session_id",
            "split",
            "label_kind",
            "label_provenance",
            "image_path",
            "label_path",
            "metadata_path",
        )
        missing = [field for field in required if not record.get(field)]
        if missing:
            raise BratsDataError(f"Manifest record {index} is missing: {', '.join(missing)}.")
        if record["label_kind"] != "brats_124":
            raise BratsDataError(
                f"Manifest record {index}: BraTS training requires label_kind='brats_124', "
                f"got {record['label_kind']!r}."
            )
        if record["split"] not in {"train", "validation", "test"}:
            raise BratsDataError(f"Manifest record {index} has an invalid split {record['split']!r}.")
        key = (str(record["dataset"]), str(record["subject_key"]), str(record["session_id"]))
        if key in seen:
            raise BratsDataError(f"Manifest record {index} duplicates dataset/subject/session.")
        seen.add(key)

        subject = str(record["subject_key"])
        previous_split = subject_splits.setdefault(subject, str(record["split"]))
        if previous_split != record["split"]:
            raise BratsDataError(f"Subject leakage detected: {subject} appears in multiple splits.")

        resolved: dict[str, str] = {}
        for field in ("image_path", "label_path", "metadata_path"):
            candidate = (root / Path(str(record[field]))).resolve()
            if not candidate.is_relative_to(root):
                raise BratsDataError(f"Manifest record {index} path escapes data root.")
            if not candidate.is_file():
                raise BratsDataError(f"Manifest record {index} file does not exist: {candidate}.")
            resolved[field] = str(candidate)
        selected.append({**record, **resolved})

    if not selected:
        raise BratsDataError("Manifest contains no BraTS tumor-task records.")
    splits = {record["split"] for record in selected}
    if splits != {"train", "validation", "test"}:
        raise BratsDataError("BraTS manifest must contain train, validation, and test subjects.")
    return selected


def load_nifti(path: Path, description: str) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    """Load a NIfTI image and validate finite data and invertible 4x4 affine."""
    try:
        image = nib.load(str(path))
        data = np.asanyarray(image.dataobj)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        raise BratsDataError(f"Could not load {description} '{path}': {error}") from error
    if data.size == 0 or not np.isfinite(data).all():
        raise BratsDataError(f"{description} is empty or contains non-finite values: {path}.")
    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or abs(float(np.linalg.det(affine[:3, :3]))) < 1e-8:
        raise BratsDataError(f"{description} has an invalid or singular affine: {path}.")
    return image, data


def require_mm_units(image: nib.spatialimages.SpatialImage, description: str) -> None:
    if image.header.__class__.__name__ == "MGHHeader":
        return
    units = image.header.get_xyzt_units()[0]
    if units != "mm":
        raise BratsDataError(f"{description} must declare millimeter ('mm') spatial units; got {units!r}.")


def validate_brats_label_array(labels: np.ndarray) -> np.ndarray:
    """Validate genuine BraTS integer labels {0, 1, 2, 4}."""
    values = np.asarray(labels)
    if values.ndim != 3:
        raise BratsDataError(f"BraTS label mask must be 3D, got shape {values.shape}.")
    if not np.isfinite(values).all() or not np.allclose(values, np.rint(values), atol=1e-5, rtol=0):
        raise BratsDataError("BraTS label mask must contain finite integer values.")
    rounded = np.rint(values).astype(np.int64)
    unique = set(np.unique(rounded).tolist())
    if not unique.issubset(VALID_BRATS_LABELS):
        raise BratsDataError(
            f"Invalid BraTS label values {sorted(unique)}; expected a subset of {list(VALID_BRATS_LABELS)}."
        )
    return rounded.astype(np.uint8)


def brats_label_to_regions(labels: np.ndarray) -> np.ndarray:
    """Encode a 3D BraTS {0,1,2,4} mask into 3 hierarchical binary channels: (WT, TC, ET)."""
    validated = validate_brats_label_array(labels)
    wt = (validated == 1) | (validated == 2) | (validated == 4)
    tc = (validated == 1) | (validated == 4)
    et = validated == 4
    return np.stack((wt, tc, et), axis=0).astype(np.float32)


def regions_to_brats_label_map(region_masks: np.ndarray, enforce_hierarchy: bool = True) -> np.ndarray:
    """Convert binary (3, X, Y, Z) [WT, TC, ET] masks into a discrete BraTS {0, 1, 2, 4} mask.

    When enforce_hierarchy=True: ET implies TC, and TC implies WT, guaranteeing
    consistent non-overlapping sub-regions:
        - label 2 (Edema):          WT & ~TC
        - label 1 (Necrotic core):  TC & ~ET
        - label 4 (Enhancing):      ET
    """
    masks = np.asarray(region_masks, dtype=bool)
    if masks.ndim != 4 or masks.shape[0] != 3:
        raise BratsDataError(f"Expected region masks with shape (3, X, Y, Z), got {masks.shape}.")
    wt, tc, et = masks[0], masks[1], masks[2]
    if enforce_hierarchy:
        tc = tc | et
        wt = wt | tc
    label_map = np.zeros(wt.shape, dtype=np.uint8)
    label_map[wt & ~tc] = 2
    label_map[tc & ~et] = 1
    label_map[et] = 4
    return label_map


def normalize_postprocessing_config(
    config: dict[str, Any] | None = None,
    base_threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Validate and fill a BraTS post-processing configuration.

    Thresholds are per region (WT, TC, ET), components are filtered by 3D
    6-connected voxel count, and hierarchical consistency can be applied as
    ``intersection`` (children restricted to parents), ``union`` (parents
    expanded to contain children, as in the exported label map), or ``none``.
    """
    if not math.isfinite(base_threshold) or not 0.0 < base_threshold < 1.0:
        raise BratsDataError("Base threshold must be a finite value between 0 and 1.")
    source = dict(config or {})
    thresholds_source = source.get("thresholds")
    if thresholds_source is None:
        scalar = source.get("threshold", base_threshold)
        if not isinstance(scalar, (int, float)) or isinstance(scalar, bool):
            raise BratsDataError("postprocessing 'threshold' must be a number.")
        thresholds_source = {name: float(scalar) for name in REGION_NAMES}
    if not isinstance(thresholds_source, dict):
        raise BratsDataError("postprocessing 'thresholds' must be an object keyed by WT, TC, ET.")
    thresholds: dict[str, float] = {}
    for name in REGION_NAMES:
        value = thresholds_source.get(name, base_threshold)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BratsDataError(f"postprocessing threshold for {name} must be numeric.")
        value = float(value)
        if not math.isfinite(value) or not 0.0 < value < 1.0:
            raise BratsDataError(f"postprocessing threshold for {name} must be between 0 and 1.")
        thresholds[name] = value

    hierarchy_mode = source.get("hierarchy_mode")
    if hierarchy_mode is None:
        hierarchy_mode = "intersection" if source.get("enforce_hierarchy", True) else "none"
    if hierarchy_mode not in {"intersection", "union", "none"}:
        raise BratsDataError("postprocessing hierarchy_mode must be intersection, union, or none.")

    min_components = source.get("min_component_voxels", {})
    fill_holes = source.get("fill_holes", {})
    if not isinstance(min_components, dict) or not isinstance(fill_holes, dict):
        raise BratsDataError("min_component_voxels and fill_holes must be objects keyed by region.")
    normalized_min: dict[str, int] = {}
    normalized_fill: dict[str, bool] = {}
    for name in REGION_NAMES:
        minimum = min_components.get(name, 0)
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
            raise BratsDataError(f"min_component_voxels for {name} must be a non-negative integer.")
        normalized_min[name] = minimum
        fill_value = fill_holes.get(name, False)
        if not isinstance(fill_value, bool):
            raise BratsDataError(f"fill_holes for {name} must be a boolean.")
        normalized_fill[name] = fill_value
    return {
        "thresholds": thresholds,
        "enforce_hierarchy": hierarchy_mode != "none",
        "hierarchy_mode": hierarchy_mode,
        "min_component_voxels": normalized_min,
        "fill_holes": normalized_fill,
    }


def load_postprocessing_config(
    path: Path | None = None,
    base_threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Load a validated post-processing JSON config.

    If no explicit path is given, ``TUMOR_POSTPROCESSING_CONFIG`` is consulted,
    then ``tumor_postprocessing.json`` beside this module. Missing files fall
    back to documented defaults.
    """
    candidate = path
    if candidate is None:
        env_value = os.getenv(POSTPROCESSING_CONFIG_ENV, "").strip()
        candidate = Path(env_value) if env_value else DEFAULT_POSTPROCESSING_PATH
    candidate = Path(candidate)
    if not candidate.is_file():
        if path is not None:
            raise BratsDataError(f"Post-processing config not found: {candidate}.")
        return normalize_postprocessing_config(None, base_threshold=base_threshold)
    try:
        raw = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BratsDataError(f"Could not read post-processing config {candidate}: {error}") from error
    if not isinstance(raw, dict):
        raise BratsDataError("Post-processing config must be a JSON object.")
    return normalize_postprocessing_config(raw, base_threshold=base_threshold)


def apply_brats_postprocessing(
    probabilities: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Convert region probabilities (3, X, Y, Z) to binary masks with validation-tuned cleanup."""
    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.ndim != 4 or probs.shape[0] != len(REGION_NAMES):
        raise BratsDataError(
            f"Expected region probabilities shaped (3, X, Y, Z), got {probs.shape}."
        )
    if not np.isfinite(probs).all():
        raise BratsDataError("Region probabilities contain non-finite values.")
    settings = normalize_postprocessing_config(config, base_threshold=threshold)
    from scipy import ndimage

    masks = [
        probs[index] >= settings["thresholds"][name]
        for index, name in enumerate(REGION_NAMES)
    ]
    structure = ndimage.generate_binary_structure(3, 1)
    for index, name in enumerate(REGION_NAMES):
        mask = masks[index]
        if settings["fill_holes"][name] and mask.any():
            mask = ndimage.binary_fill_holes(mask)
        minimum = settings["min_component_voxels"][name]
        if minimum > 1 and mask.any():
            labels, count = ndimage.label(mask, structure=structure)
            if count:
                sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
                keep = np.zeros(count + 1, dtype=bool)
                keep[1:] = sizes >= minimum
                mask = keep[labels]
        masks[index] = mask.astype(bool)

    mode = settings["hierarchy_mode"]
    if mode == "intersection":
        masks[1] &= masks[0]
        masks[2] &= masks[1]
    elif mode == "union":
        masks[1] |= masks[2]
        masks[0] |= masks[1]
    return np.stack(masks, axis=0).astype(bool)


def normalize_modality_volume(volume: np.ndarray, allow_empty: bool = False) -> np.ndarray:
    """Per-modality zero-preserving z-score normalization on nonzero foreground voxels.

    Matches MONAI NormalizeIntensity(nonzero=True, channel_wise=True).
    """
    values = np.asarray(volume, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise BratsDataError("MRI modality must be a finite 3D volume.")
    foreground = values != 0
    if not foreground.any():
        if allow_empty:
            return np.zeros(values.shape, dtype=np.float32)
        raise BratsDataError("MRI modality volume is all zero.")
    mean = float(values[foreground].mean(dtype=np.float64))
    std = float(values[foreground].std(dtype=np.float64))
    if not math.isfinite(std) or std <= 1e-8:
        if allow_empty:
            return np.zeros(values.shape, dtype=np.float32)
        raise BratsDataError("MRI modality foreground has no usable intensity variation.")
    normalized = np.zeros(values.shape, dtype=np.float32)
    normalized[foreground] = (values[foreground] - mean) / std
    return normalized


def _is_canonical_target_spacing(
    image: nib.spatialimages.SpatialImage,
    target_spacing: tuple[float, float, float],
) -> bool:
    axcodes = nib.aff2axcodes(image.affine)
    spacing = np.linalg.norm(np.asarray(image.affine, dtype=np.float64)[:3, :3], axis=0)
    return axcodes == ("R", "A", "S") and bool(np.allclose(spacing, target_spacing, atol=1e-3, rtol=0))


def _canonicalize_and_resample_image(
    data: np.ndarray,
    affine: np.ndarray,
    header: nib.spatialimages.SpatialImage | Any,
    target_spacing: tuple[float, float, float] = TARGET_SPACING_MM,
    interpolation_order: int = INTERPOLATION_ORDER,
) -> tuple[np.ndarray, np.ndarray]:
    image = nib.Nifti1Image(data.astype(np.float32, copy=False), affine, header=header)
    if _is_canonical_target_spacing(image, target_spacing):
        return np.asanyarray(image.dataobj, dtype=np.float32), np.asarray(image.affine, dtype=np.float64)
    canonical = nib.as_closest_canonical(image)
    resampled = resample_to_output(canonical, voxel_sizes=target_spacing, order=interpolation_order)
    return np.asanyarray(resampled.dataobj, dtype=np.float32), np.asarray(resampled.affine, dtype=np.float64)


def _canonicalize_and_resample_label(
    label_data: np.ndarray,
    label_affine: np.ndarray,
    reference_shape: tuple[int, int, int],
    reference_affine: np.ndarray,
    target_spacing: tuple[float, float, float] = TARGET_SPACING_MM,
) -> np.ndarray:
    label_image = nib.Nifti1Image(label_data.astype(np.int16, copy=False), label_affine)
    if (
        label_image.shape == reference_shape
        and _is_canonical_target_spacing(label_image, target_spacing)
        and np.allclose(label_image.affine, reference_affine, atol=1e-3, rtol=0)
    ):
        return validate_brats_label_array(np.asanyarray(label_image.dataobj))
    canonical = nib.as_closest_canonical(label_image)
    resampled = resample_from_to(canonical, (reference_shape, reference_affine), order=0)
    return validate_brats_label_array(np.asanyarray(resampled.dataobj))


def _resample_brain_mask_to_reference(
    brain_mask: np.ndarray,
    brain_mask_affine: np.ndarray,
    reference_shape: tuple[int, int, int],
    reference_affine: np.ndarray,
) -> np.ndarray:
    mask = np.asarray(brain_mask)
    if mask.ndim != 3:
        raise BratsDataError(f"Brain mask must be 3D, got shape {mask.shape}.")
    if not np.isfinite(mask).all():
        raise BratsDataError("Brain mask contains non-finite values.")
    mask_affine = np.asarray(brain_mask_affine, dtype=np.float64)
    if (
        mask_affine.shape != (4, 4)
        or not np.isfinite(mask_affine).all()
        or abs(float(np.linalg.det(mask_affine[:3, :3]))) < 1e-8
    ):
        raise BratsDataError("Brain mask must have a finite invertible 4x4 affine.")
    mask_image = nib.Nifti1Image((mask > 0).astype(np.uint8), mask_affine)
    if (
        tuple(int(dim) for dim in mask.shape) == tuple(int(dim) for dim in reference_shape)
        and np.allclose(mask_affine, reference_affine, atol=1e-3, rtol=0)
    ):
        result = mask > 0
    else:
        canonical = nib.as_closest_canonical(mask_image)
        resampled = resample_from_to(canonical, (reference_shape, reference_affine), order=0)
        result = np.asanyarray(resampled.dataobj) > 0
    if not result.any():
        raise BratsDataError("Brain mask does not overlap the preprocessed MRI grid.")
    return result


def preprocess_modality_dict(
    modality_arrays: dict[str, np.ndarray],
    source_image: nib.spatialimages.SpatialImage,
    label_array: np.ndarray | None = None,
    label_affine: np.ndarray | None = None,
    target_spacing_mm: tuple[float, float, float] = TARGET_SPACING_MM,
    interpolation_order: int = INTERPOLATION_ORDER,
    allow_missing_modalities: bool = False,
    brain_mask: np.ndarray | None = None,
    brain_mask_affine: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unified preprocessing used identically by training, evaluation, CLI, and FastAPI.

    Steps:
        1. Canonicalize to closest RAS and resample to target isotropic spacing (exact
           pass-through when already RAS at target spacing).
        2. Optionally apply a source-space brain mask (nearest-neighbor resampled) before
           normalization. This experimental option is intended for skull-containing
           research scans; it is not required for skull-stripped BraTS-style inputs.
        3. Per-modality zero-preserving z-score normalization on nonzero voxels.
        4. Zero-fill any missing modalities (only if allow_missing_modalities=True).
        5. Resample ground-truth label mask with nearest-neighbor (order=0) if supplied.
    """
    present = [name for name in MODALITIES if name in modality_arrays and modality_arrays[name] is not None]
    missing = [name for name in MODALITIES if name not in present]
    if not present:
        raise BratsDataError("At least one BraTS MRI modality (T1, T1ce, T2, or FLAIR) is required.")
    if missing and not allow_missing_modalities:
        raise BratsDataError(
            f"Missing required BraTS modalities: {', '.join(missing)}. "
            "Pass allow_missing_modalities=True only if the model supports missing channels."
        )

    source_affine = np.asarray(source_image.affine, dtype=np.float64)
    channels: list[np.ndarray] = []
    resampled_shape: tuple[int, int, int] | None = None
    resampled_affine: np.ndarray | None = None
    modality_mask = np.zeros(len(MODALITIES), dtype=np.float32)

    # First pass: determine canonical resampled shape & affine from the first present modality.
    first_name = present[0]
    first_resampled, first_affine = _canonicalize_and_resample_image(
        modality_arrays[first_name],
        source_affine,
        source_image.header,
        target_spacing=target_spacing_mm,
        interpolation_order=interpolation_order,
    )
    resampled_shape = tuple(int(dim) for dim in first_resampled.shape)
    resampled_affine = first_affine

    target_brain_mask: np.ndarray | None = None
    if brain_mask is not None:
        mask_values = np.asarray(brain_mask)
        if mask_values.ndim != 3 or mask_values.shape != source_image.shape[:3]:
            raise BratsDataError(
                f"Brain mask shape {mask_values.shape} must match source MRI shape {source_image.shape[:3]}."
            )
        target_brain_mask = _resample_brain_mask_to_reference(
            mask_values,
            source_affine if brain_mask_affine is None else brain_mask_affine,
            resampled_shape,
            resampled_affine,
        )

    for idx, name in enumerate(MODALITIES):
        if name not in modality_arrays or modality_arrays[name] is None:
            channels.append(np.zeros(resampled_shape, dtype=np.float32))
            continue
        modality_mask[idx] = 1.0
        if name == first_name:
            vol = first_resampled
        else:
            raw = np.asarray(modality_arrays[name], dtype=np.float32)
            if raw.shape != source_image.shape[:3]:
                raise BratsDataError(
                    f"Modality {name} shape {raw.shape} does not match reference shape {source_image.shape[:3]}."
                )
            vol, _ = _canonicalize_and_resample_image(
                raw,
                source_affine,
                source_image.header,
                target_spacing=target_spacing_mm,
                interpolation_order=interpolation_order,
            )
        if target_brain_mask is not None:
            vol = np.where(target_brain_mask, vol, 0.0).astype(np.float32, copy=False)
        channels.append(normalize_modality_volume(vol, allow_empty=False))

    stacked = np.stack(channels, axis=0).astype(np.float32)  # (4, X, Y, Z)
    result: dict[str, Any] = {
        "image": stacked,
        "resampled_affine": resampled_affine,
        "resampled_shape": resampled_shape,
        "modality_mask": modality_mask,
        "modalities_provided": present,
        "modalities_missing": missing,
        "brain_mask_applied": target_brain_mask is not None,
        "brain_mask_voxels": int(target_brain_mask.sum()) if target_brain_mask is not None else None,
    }
    if label_array is not None:
        if label_affine is None:
            label_affine = source_affine
        raw_labels = validate_brats_label_array(label_array)
        if raw_labels.shape != source_image.shape[:3]:
            raise BratsDataError(
                f"Label shape {raw_labels.shape} does not match image shape {source_image.shape[:3]}."
            )
        resampled_labels = _canonicalize_and_resample_label(
            raw_labels,
            np.asarray(label_affine, dtype=np.float64),
            resampled_shape,
            resampled_affine,
            target_spacing=target_spacing_mm,
        )
        result["label_map"] = resampled_labels
        result["regions"] = brats_label_to_regions(resampled_labels)
    return result


def load_prepared_case(
    image_path: Path,
    metadata_path: Path,
    label_path: Path | None = None,
    target_spacing_mm: tuple[float, float, float] = TARGET_SPACING_MM,
    interpolation_order: int = INTERPOLATION_ORDER,
    drop_modalities: tuple[str, ...] = (),
) -> tuple[dict[str, Any], nib.spatialimages.SpatialImage]:
    """Load a prepared 4D channel-last NIfTI BraTS stack and preprocess it."""
    image, raw = load_nifti(image_path, "BraTS MRI stack")
    require_mm_units(image, "BraTS MRI stack")
    if raw.ndim != 4:
        raise BratsDataError(f"Prepared BraTS stack must be 4D channel-last, got shape {raw.shape}.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        channel_order = list(metadata["modalities_in_channel_order"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise BratsDataError(f"Could not read channel order from metadata {metadata_path}: {error}") from error
    if tuple(channel_order) != MODALITIES:
        raise BratsDataError(
            "Prepared BraTS modality order mismatch: "
            f"expected {list(MODALITIES)}, got {channel_order}. "
            "Rebuild the prepared manifest with T1, T1ce, T2, FLAIR channel ordering."
        )
    if raw.shape[-1] != len(channel_order):
        raise BratsDataError("MRI channel count does not match metadata sidecar.")

    dropped = set(drop_modalities)
    modality_arrays: dict[str, np.ndarray] = {}
    for ch_idx, name in enumerate(channel_order):
        if name in MODALITIES and name not in dropped:
            modality_arrays[name] = np.asarray(raw[..., ch_idx], dtype=np.float32)

    label_data = None
    label_affine = None
    if label_path is not None:
        label_img, label_raw = load_nifti(label_path, "BraTS segmentation mask")
        require_mm_units(label_img, "BraTS segmentation mask")
        if label_raw.shape != raw.shape[:3] or not np.allclose(image.affine, label_img.affine, atol=1e-4, rtol=0):
            raise BratsDataError("BraTS MRI and label mask must share identical spatial shape and affine.")
        label_data = label_raw
        label_affine = np.asarray(label_img.affine, dtype=np.float64)

    prepared = preprocess_modality_dict(
        modality_arrays,
        image,
        label_array=label_data,
        label_affine=label_affine,
        target_spacing_mm=target_spacing_mm,
        interpolation_order=interpolation_order,
        allow_missing_modalities=bool(dropped),
    )
    return prepared, image


def load_individual_modality_paths(
    modality_paths: dict[str, Path],
    label_path: Path | None = None,
    target_spacing_mm: tuple[float, float, float] = TARGET_SPACING_MM,
    interpolation_order: int = INTERPOLATION_ORDER,
    allow_missing_modalities: bool = True,
    brain_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], nib.spatialimages.SpatialImage]:
    """Load individual 3D NIfTI modality files, validate co-registration, and preprocess."""
    valid_paths = {name: Path(path) for name, path in modality_paths.items() if name in MODALITIES and path is not None}
    if not valid_paths:
        raise BratsDataError("Provide at least one modality file among T1, T1ce, T2, FLAIR.")

    reference_image: nib.spatialimages.SpatialImage | None = None
    modality_arrays: dict[str, np.ndarray] = {}
    for name in MODALITIES:
        if name not in valid_paths:
            continue
        image, data = load_nifti(valid_paths[name], f"{name} MRI")
        require_mm_units(image, f"{name} MRI")
        if data.ndim != 3:
            raise BratsDataError(f"{name} MRI must be 3D, got shape {data.shape}.")
        if reference_image is None:
            reference_image = image
        elif data.shape != reference_image.shape[:3] or not np.allclose(image.affine, reference_image.affine, atol=1e-4, rtol=0):
            raise BratsDataError(
                f"{name} MRI does not match the spatial shape/affine of the reference modality. "
                "Co-register modalities before running 3D BraTS inference."
            )
        modality_arrays[name] = np.asarray(data, dtype=np.float32)

    assert reference_image is not None
    label_data = None
    label_affine = None
    if label_path is not None:
        label_img, label_raw = load_nifti(label_path, "BraTS ground-truth mask")
        require_mm_units(label_img, "BraTS ground-truth mask")
        if label_raw.shape != reference_image.shape[:3] or not np.allclose(
            label_img.affine, reference_image.affine, atol=1e-4, rtol=0
        ):
            raise BratsDataError("Ground-truth mask does not match image spatial shape and affine.")
        label_data = label_raw
        label_affine = np.asarray(label_img.affine, dtype=np.float64)

    prepared = preprocess_modality_dict(
        modality_arrays,
        reference_image,
        label_array=label_data,
        label_affine=label_affine,
        target_spacing_mm=target_spacing_mm,
        interpolation_order=interpolation_order,
        allow_missing_modalities=allow_missing_modalities,
        brain_mask=brain_mask,
    )
    return prepared, reference_image


def restore_regions_to_source(
    canonical_regions: np.ndarray,
    resampled_affine: np.ndarray,
    source_image: nib.spatialimages.SpatialImage,
) -> np.ndarray:
    """Restore (3, X, Y, Z) canonical binary/probability region masks back to source voxel axes."""
    arr = np.asarray(canonical_regions)
    if arr.ndim != 4 or arr.shape[0] != 3:
        raise BratsDataError(f"Expected (3, X, Y, Z) array, got {arr.shape}.")
    source_shape = tuple(int(dim) for dim in source_image.shape[:3])
    source_affine = np.asarray(source_image.affine, dtype=np.float64)
    if (
        tuple(int(dim) for dim in arr.shape[1:]) == source_shape
        and np.allclose(resampled_affine, source_affine, atol=1e-3, rtol=0)
    ):
        return arr

    is_bool = arr.dtype == bool
    source_canonical = nib.as_closest_canonical(source_image)
    source_orientation = nib.orientations.io_orientation(source_affine)
    canonical_orientation = nib.orientations.io_orientation(source_canonical.affine)
    inverse_transform = nib.orientations.ornt_transform(canonical_orientation, source_orientation)

    restored_channels: list[np.ndarray] = []
    for channel in range(3):
        channel_data = arr[channel].astype(np.uint8 if is_bool else np.float32)
        order = 0 if is_bool else 1
        img = nib.Nifti1Image(channel_data, np.asarray(resampled_affine, dtype=np.float64))
        resampled = resample_from_to(img, (source_canonical.shape[:3], source_canonical.affine), order=order)
        reoriented = nib.orientations.apply_orientation(np.asanyarray(resampled.dataobj), inverse_transform)
        restored_channels.append(reoriented.astype(bool) if is_bool else reoriented.astype(np.float32))
    return np.stack(restored_channels, axis=0)


def save_brats_nifti_mask(
    data: np.ndarray,
    source_image: nib.spatialimages.SpatialImage,
    output_path: Path,
    dtype: np.dtype[Any] | type[np.integer[Any]] = np.uint8,
) -> None:
    """Save a 3D or 4D segmentation mask preserving the source image's affine, qform/sform, and mm units."""
    affine = np.asarray(source_image.affine, dtype=np.float64)
    if source_image.header.__class__.__name__ == "MGHHeader":
        header = nib.Nifti1Header()
        header.set_data_dtype(dtype)
        header.set_xyzt_units("mm")
        output = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine, header=header)
        output.set_qform(affine, code=1)
        output.set_sform(affine, code=1)
    else:
        header = source_image.header.copy()
        header.set_data_dtype(dtype)
        output = nib.Nifti1Image(np.asarray(data, dtype=dtype), affine, header=header)
        if hasattr(header, "get_qform"):
            qform, qcode = header.get_qform(coded=True)
            sform, scode = header.get_sform(coded=True)
            if qform is not None:
                output.set_qform(qform, int(qcode))
            if sform is not None:
                output.set_sform(sform, int(scode))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(output_path))


def calculate_tumor_volumes(
    region_masks: np.ndarray,
    affine: np.ndarray,
) -> dict[str, Any]:
    """Calculate exact physical tumour volumes (mm^3 and cm^3) from the NIfTI affine."""
    masks = np.asarray(region_masks, dtype=bool)
    if masks.ndim != 4 or masks.shape[0] != 3:
        raise BratsDataError(f"Expected (3, X, Y, Z) region masks, got {masks.shape}.")
    affine_matrix = np.asarray(affine, dtype=np.float64)
    if affine_matrix.shape != (4, 4) or not np.isfinite(affine_matrix).all():
        raise BratsDataError("Affine must be finite and 4x4.")
    voxel_volume_mm3 = abs(float(np.linalg.det(affine_matrix[:3, :3])))
    if voxel_volume_mm3 < 1e-8:
        raise BratsDataError("Affine matrix is singular; cannot compute physical volume.")
    spacing_mm = [float(value) for value in np.linalg.norm(affine_matrix[:3, :3], axis=0)]

    label_map = regions_to_brats_label_map(masks, enforce_hierarchy=True)
    wt_mask = label_map > 0
    tc_mask = (label_map == 1) | (label_map == 4)
    et_mask = label_map == 4
    ncr_mask = label_map == 1
    ed_mask = label_map == 2

    def _vol_cm3(mask: np.ndarray) -> float:
        return round(float(int(mask.sum()) * voxel_volume_mm3 / 1000.0), 4)

    def _vol_mm3(mask: np.ndarray) -> float:
        return round(float(int(mask.sum()) * voxel_volume_mm3), 3)

    coords = np.argwhere(wt_mask)
    centroid_voxel = coords.mean(axis=0).tolist() if len(coords) else None
    centroid_world_mm = (
        [float(value) for value in nib.affines.apply_affine(affine_matrix, coords.mean(axis=0))]
        if len(coords)
        else None
    )

    return {
        "voxel_spacing_mm": spacing_mm,
        "voxel_volume_mm3": voxel_volume_mm3,
        "tumor_detected": bool(len(coords) > 0),
        "whole_tumor_voxels": int(wt_mask.sum()),
        "hierarchical_volumes_cm3": {
            "WT": _vol_cm3(wt_mask),
            "TC": _vol_cm3(tc_mask),
            "ET": _vol_cm3(et_mask),
        },
        "hierarchical_volumes_mm3": {
            "WT": _vol_mm3(wt_mask),
            "TC": _vol_mm3(tc_mask),
            "ET": _vol_mm3(et_mask),
        },
        "disjoint_volumes_cm3": {
            "Necrotic core": _vol_cm3(ncr_mask),
            "Edema": _vol_cm3(ed_mask),
            "Enhancing": _vol_cm3(et_mask),
        },
        "disjoint_volumes_mm3": {
            "Necrotic core": _vol_mm3(ncr_mask),
            "Edema": _vol_mm3(ed_mask),
            "Enhancing": _vol_mm3(et_mask),
        },
        "total_volume_cm3": _vol_cm3(wt_mask),
        "centroid_voxel": centroid_voxel,
        "centroid_world_mm": centroid_world_mm,
    }


def _hd95_mm(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> float | None:
    if not pred_mask.any() or not ref_mask.any():
        return None
    from scipy.ndimage import binary_erosion, generate_binary_structure
    from scipy.spatial import cKDTree

    spacing = np.asarray(spacing_mm, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise BratsDataError("spacing_mm must contain three positive finite values.")
    connectivity = generate_binary_structure(3, 1)
    pred_surface = pred_mask & ~binary_erosion(pred_mask, structure=connectivity, border_value=0)
    ref_surface = ref_mask & ~binary_erosion(ref_mask, structure=connectivity, border_value=0)
    pred_pts = np.argwhere(pred_surface).astype(np.float64) * spacing
    ref_pts = np.argwhere(ref_surface).astype(np.float64) * spacing
    if not len(pred_pts) or not len(ref_pts):
        return None
    d_pred, _ = cKDTree(ref_pts).query(pred_pts)
    d_ref, _ = cKDTree(pred_pts).query(ref_pts)
    return float(np.percentile(np.concatenate((d_pred, d_ref)), 95))


def tumor_region_metrics(
    pred_regions: np.ndarray,
    ref_regions: np.ndarray,
    spacing_mm: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Compute Dice, IoU, precision, recall, HD95 (mm), and physical volume error for WT, TC, ET."""
    pred = np.asarray(pred_regions, dtype=bool)
    ref = np.asarray(ref_regions, dtype=bool)
    if pred.shape != ref.shape or pred.ndim != 4 or pred.shape[0] != 3:
        raise BratsDataError(f"Expected matching (3, X, Y, Z) boolean masks, got {pred.shape} vs {ref.shape}.")
    voxel_vol_mm3 = (
        float(spacing_mm[0] * spacing_mm[1] * spacing_mm[2]) if spacing_mm is not None else None
    )

    regions: dict[str, dict[str, float | int | None] | None] = {}
    dice_vals: list[float] = []
    iou_vals: list[float] = []
    hd95_vals: list[float] = []

    for idx, name in enumerate(REGION_NAMES):
        p = pred[idx]
        r = ref[idx]
        p_count = int(p.sum())
        r_count = int(r.sum())
        if p_count == 0 and r_count == 0:
            regions[name] = None
            continue
        intersection = int(np.logical_and(p, r).sum())
        union = p_count + r_count - intersection
        dice = 2.0 * intersection / (p_count + r_count)
        iou = intersection / union
        precision = intersection / p_count if p_count else 0.0
        recall = intersection / r_count if r_count else 0.0
        hd95 = _hd95_mm(p, r, spacing_mm) if spacing_mm is not None else None

        pred_cm3 = (p_count * voxel_vol_mm3 / 1000.0) if voxel_vol_mm3 is not None else None
        ref_cm3 = (r_count * voxel_vol_mm3 / 1000.0) if voxel_vol_mm3 is not None else None
        abs_err_cm3 = abs(pred_cm3 - ref_cm3) if (pred_cm3 is not None and ref_cm3 is not None) else None
        signed_err_cm3 = (pred_cm3 - ref_cm3) if (pred_cm3 is not None and ref_cm3 is not None) else None

        regions[name] = {
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "hd95_mm": hd95,
            "prediction_voxels": p_count,
            "reference_voxels": r_count,
            "prediction_volume_cm3": round(pred_cm3, 4) if pred_cm3 is not None else None,
            "reference_volume_cm3": round(ref_cm3, 4) if ref_cm3 is not None else None,
            "absolute_volume_error_cm3": round(abs_err_cm3, 4) if abs_err_cm3 is not None else None,
            "signed_volume_error_cm3": round(signed_err_cm3, 4) if signed_err_cm3 is not None else None,
        }
        dice_vals.append(dice)
        iou_vals.append(iou)
        if hd95 is not None:
            hd95_vals.append(hd95)

    return {
        "regions": regions,
        "macro_dice": float(np.mean(dice_vals)) if dice_vals else None,
        "macro_iou": float(np.mean(iou_vals)) if iou_vals else None,
        "macro_hd95_mm": float(np.mean(hd95_vals)) if hd95_vals else None,
        "evaluated_region_count": len(dice_vals),
    }


def _png_data_url(image: np.ndarray) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _gray_uint8(channel: np.ndarray) -> np.ndarray:
    nz = channel != 0
    if not nz.any():
        return np.zeros(channel.shape, dtype=np.uint8)
    low, high = np.percentile(channel[nz], 1), np.percentile(channel[nz], 99.5)
    scaled = np.clip((channel - low) / (high - low + 1e-8), 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)


def build_fastapi_prediction_payload(
    *,
    analysis_id: str,
    modality_arrays_source: dict[str, np.ndarray],
    region_masks_source: np.ndarray,
    probabilities_source: np.ndarray,
    source_affine: np.ndarray,
    modalities_provided: list[str],
    modalities_missing: list[str],
    model_version: str,
    metrics: dict[str, Any] | None = None,
    max_points: int = 4000,
    max_slices: int = 200,
) -> dict[str, Any]:
    """Build a JSON payload compatible with the NeuroTwin-3D FastAPI /predict response contract."""
    label_map = regions_to_brats_label_map(region_masks_source, enforce_hierarchy=True)
    volumes = calculate_tumor_volumes(region_masks_source, source_affine)
    wt_mask = label_map > 0
    depth = label_map.shape[2]

    max_prob = probabilities_source.max(axis=0)
    confidence = float(max_prob[wt_mask].mean()) if wt_mask.any() else None

    rng = np.random.default_rng(0)
    coords = np.argwhere(wt_mask)
    if len(coords) > max_points:
        coords = coords[rng.choice(len(coords), max_points, replace=False)]

    # Select axial slices: prioritize all tumour-bearing slices, otherwise evenly sampled slices.
    tumor_z = [int(z) for z in range(depth) if wt_mask[:, :, z].any()]
    if len(tumor_z) > max_slices:
        selected_z = np.linspace(tumor_z[0], tumor_z[-1], max_slices, dtype=int).tolist()
    elif tumor_z:
        selected_z = tumor_z
    else:
        selected_z = [depth // 2]

    slices: list[dict[str, Any]] = []
    for z in selected_z:
        lbl_slice = label_map[:, :, z]
        overlay = np.zeros((*lbl_slice.shape, 4), dtype=np.uint8)
        for ch_idx, brats_id in enumerate((1, 2, 4)):
            overlay[lbl_slice == brats_id] = (*DISJOINT_REGION_COLORS[ch_idx], 170)
        heatmap = np.zeros((*lbl_slice.shape, 4), dtype=np.uint8)
        heatmap[..., 0], heatmap[..., 1], heatmap[..., 2] = 255, 40, 60
        heatmap[..., 3] = (np.clip(max_prob[:, :, z], 0.0, 1.0) * 200).astype(np.uint8)

        images_b64: dict[str, str] = {}
        for mod in MODALITIES:
            if mod in modality_arrays_source:
                images_b64[mod] = _png_data_url(_gray_uint8(modality_arrays_source[mod][:, :, z]))
        slices.append({
            "name": f"slice_{z:03d}",
            "slice_index": int(z),
            "images": images_b64,
            "mask_overlay": _png_data_url(overlay),
            "heatmap": _png_data_url(heatmap),
            "tumor_pixels": int((lbl_slice > 0).sum()),
        })

    dice_summary = None
    if metrics is not None:
        dice_summary = {
            name: round(float(entry["dice"]), 4)
            for name, entry in metrics["regions"].items()
            if entry is not None and entry.get("dice") is not None
        } or None

    return {
        "analysis_id": analysis_id,
        "slice_count": len(slices),
        "volume_shape_xyz": [int(dim) for dim in label_map.shape],
        "tumor_detected": volumes["tumor_detected"],
        "confidence": round(confidence, 4) if confidence is not None else None,
        "volume_cm3": volumes["total_volume_cm3"],
        "volume_breakdown_cm3": volumes["disjoint_volumes_cm3"],
        "hierarchical_volumes_cm3": volumes["hierarchical_volumes_cm3"],
        "voxel_spacing_mm": volumes["voxel_spacing_mm"],
        "voxel_volume_mm3": volumes["voxel_volume_mm3"],
        "dice_vs_ground_truth": dice_summary,
        "metrics_vs_ground_truth": metrics,
        "tumor_centroid": volumes["centroid_voxel"],
        "tumor_centroid_world_mm": volumes["centroid_world_mm"],
        "tumor_points": coords.tolist(),
        "image_size": [int(label_map.shape[0]), int(label_map.shape[1])],
        "modalities": list(MODALITIES),
        "modalities_provided": modalities_provided,
        "modalities_missing": modalities_missing,
        "regions": list(DISJOINT_REGION_NAMES),
        "hierarchical_regions": list(REGION_NAMES),
        "model_version": model_version,
        "clinical_status": CLINICAL_DISCLAIMER,
        "slices": slices,
    }


def build_brats_unet(
    channels: tuple[int, ...] = DEFAULT_CHANNELS,
    strides: tuple[int, ...] = DEFAULT_STRIDES,
    num_res_units: int = DEFAULT_NUM_RES_UNITS,
    norm: str = DEFAULT_NORM,
    dropout: float = DEFAULT_DROPOUT,
):
    """Build the MONAI 3D U-Net baseline for 4-modality BraTS -> (WT, TC, ET) segmentation."""
    try:
        from monai.networks.nets import UNet
    except ImportError as error:
        raise RuntimeError("MONAI is required. Install requirements-brats3d.txt before running the 3D model.") from error
    return UNet(
        spatial_dims=3,
        in_channels=len(MODALITIES),
        out_channels=len(REGION_NAMES),
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        norm=norm,
        dropout=dropout,
    )


def build_combined_loss(dice_weight: float = 0.5, bce_weight: float = 0.5):
    """MONAI soft Dice loss + PyTorch BCEWithLogitsLoss for overlapping (WT, TC, ET) targets."""
    import torch.nn.functional as functional
    from monai.losses import DiceLoss

    dice_fn = DiceLoss(
        to_onehot_y=False,
        sigmoid=True,
        squared_pred=True,
        smooth_nr=1e-5,
        smooth_dr=1e-5,
        batch=False,
    )

    def _loss(logits, targets):
        dice = dice_fn(logits, targets)
        bce = functional.binary_cross_entropy_with_logits(logits, targets)
        return dice_weight * dice + bce_weight * bce

    return _loss


def validate_checkpoint_missing_modality_support(
    config: dict[str, Any],
    provided_modalities: Iterable[str],
) -> tuple[bool, list[str]]:
    """Require explicit checkpoint support before accepting incomplete MRI inputs."""
    provided = set(provided_modalities)
    missing = [name for name in MODALITIES if name not in provided]
    supported = config.get("missing_modality_training_enabled") is True
    if missing and not supported:
        raise BratsDataError(
            "Incomplete BraTS modalities: missing "
            f"{', '.join(missing)}. This checkpoint does not explicitly declare "
            "missing-modality training support. Upload T1, T1ce, T2, and FLAIR "
            "for this checkpoint."
        )
    return supported, missing


def load_brats_checkpoint(checkpoint_path: Path, device: str):
    """Safely load a self-describing 3D BraTS MONAI U-Net checkpoint."""
    import torch

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, TypeError) as error:
        raise BratsDataError(f"Could not safely load 3D BraTS checkpoint '{checkpoint_path}': {error}") from error
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise BratsDataError("Checkpoint is missing its required 'config' dictionary.")
    config = checkpoint["config"]
    if tuple(config.get("modalities", ())) != MODALITIES:
        raise BratsDataError(f"Checkpoint modalities mismatch: expected {MODALITIES}.")
    if tuple(config.get("required_modalities", config.get("modalities", ()))) != MODALITIES:
        raise BratsDataError(
            f"Checkpoint required modalities mismatch: expected {MODALITIES}. "
            "The checkpoint must declare T1, T1ce, T2, and FLAIR ordering."
        )
    missing_support = config.get("missing_modality_training_enabled")
    if missing_support is not None and not isinstance(missing_support, bool):
        raise BratsDataError("Checkpoint missing_modality_training_enabled must be a boolean.")
    if tuple(config.get("regions", ())) != REGION_NAMES:
        raise BratsDataError(f"Checkpoint regions mismatch: expected {REGION_NAMES}.")
    model = build_brats_unet(
        channels=tuple(int(v) for v in config.get("channels", DEFAULT_CHANNELS)),
        strides=tuple(int(v) for v in config.get("strides", DEFAULT_STRIDES)),
        num_res_units=int(config.get("num_res_units", DEFAULT_NUM_RES_UNITS)),
        norm=str(config.get("norm", DEFAULT_NORM)),
        dropout=float(config.get("dropout", DEFAULT_DROPOUT)),
    ).to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (KeyError, RuntimeError) as error:
        raise BratsDataError(f"Checkpoint weights do not match model architecture: {error}") from error
    model.eval()
    return model, config


def predict_brats_volume(
    model,
    preprocessed_image: np.ndarray,
    patch_size: tuple[int, int, int],
    device: str,
    threshold: float = DEFAULT_THRESHOLD,
    overlap: float = 0.5,
    postprocessing: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run MONAI sliding-window inference on a preprocessed (4, X, Y, Z) array.

    Returns:
        (probabilities, binary_regions), both shaped (3, X, Y, Z) in [WT, TC, ET] order.
        Binary regions are produced by ``apply_brats_postprocessing``.
    """
    import torch
    from monai.inferers import sliding_window_inference

    original_shape = tuple(int(dim) for dim in preprocessed_image.shape[1:])
    padding = [(0, 0)] + [(0, max(0, patch_size[axis] - original_shape[axis])) for axis in range(3)]
    padded = np.pad(preprocessed_image, padding, mode="constant")
    tensor = torch.from_numpy(padded[None]).to(device)
    with torch.inference_mode():
        logits = sliding_window_inference(
            tensor,
            roi_size=patch_size,
            sw_batch_size=1,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
        )
        probs = torch.sigmoid(logits)[0].cpu().numpy()
    crop = (slice(None),) + tuple(slice(0, original_shape[axis]) for axis in range(3))
    probs = probs[crop].astype(np.float32)
    regions = apply_brats_postprocessing(probs, threshold=threshold, config=postprocessing)
    return probs, regions
