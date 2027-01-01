"""Prepare labelled INSTANCE 2022 NCCT cases without mixing in unlabelled evaluation data."""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output


DATASET_NAME = "INSTANCE_2022"
IMAGE_SUBDIRECTORY = Path("train") / "data"
LABEL_SUBDIRECTORY = Path("train") / "label"
EVALUATION_SUBDIRECTORY = Path("evaluation")
DEFAULT_TARGET_SPACING_MM = (0.45, 0.45, 5.0)
DEFAULT_WINDOW_CENTER_HU = 40.0
DEFAULT_WINDOW_WIDTH_HU = 80.0
MIN_PLAUSIBLE_HU = -4096.0
MAX_PLAUSIBLE_HU = 8192.0
SUPPORTED_NIFTI_SUFFIXES = (".nii.gz", ".nii")


class InstancePreparationError(ValueError):
    """Raised when an INSTANCE input violates its split, intensity, label, or geometry contract."""


def _nifti_stem(path: Path) -> str:
    name = path.name.lower()
    for suffix in SUPPORTED_NIFTI_SUFFIXES:
        if name.endswith(suffix):
            return path.name[: -len(suffix)]
    raise InstancePreparationError(f"Expected a NIfTI file, got {path.name!r}.")


def _list_nifti_files(directory: Path, required: bool) -> list[Path]:
    if not directory.is_dir():
        if required:
            raise InstancePreparationError(f"Required dataset directory is missing: {directory}.")
        return []
    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.name.lower().endswith(SUPPORTED_NIFTI_SUFFIXES)
    )
    return files


def _case_id_from_stem(stem: str, low: int, high: int, split_name: str) -> str:
    if not stem.isdigit():
        raise InstancePreparationError(
            f"{split_name} case ID {stem!r} is not a numeric INSTANCE case ID."
        )
    case_number = int(stem)
    if not low <= case_number <= high or stem != f"{case_number:03d}":
        raise InstancePreparationError(
            f"{split_name} case ID {stem!r} must be a zero-padded ID from {low:03d} to {high:03d}."
        )
    return stem


def _index_nifti_files(
    paths: list[Path],
    low: int,
    high: int,
    split_name: str,
) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in paths:
        stem = _nifti_stem(path)
        case_id = _case_id_from_stem(stem, low, high, split_name)
        if case_id in indexed:
            raise InstancePreparationError(
                f"Multiple {split_name} NIfTI files use case ID {case_id}."
            )
        indexed[case_id] = path
    return indexed


def _discover_cases(dataset_root: Path) -> tuple[list[tuple[str, Path, Path]], list[str], int]:
    image_dir = dataset_root / IMAGE_SUBDIRECTORY
    label_dir = dataset_root / LABEL_SUBDIRECTORY
    image_files = _index_nifti_files(_list_nifti_files(image_dir, True), 1, 100, "labelled training")
    label_files = _index_nifti_files(_list_nifti_files(label_dir, True), 1, 100, "training label")
    missing_labels = sorted(set(image_files) - set(label_files))
    missing_images = sorted(set(label_files) - set(image_files))
    if missing_labels or missing_images:
        raise InstancePreparationError(
            "Training images and masks must pair by exact case ID. "
            f"Images without masks: {missing_labels}; masks without images: {missing_images}."
        )
    if len(image_files) < 2:
        raise InstancePreparationError(
            "At least two labelled official training cases are required for train/validation splits."
        )

    evaluation_dir = dataset_root / EVALUATION_SUBDIRECTORY
    evaluation_data_dir = evaluation_dir / "data"
    if evaluation_data_dir.is_dir():
        evaluation_files = _list_nifti_files(evaluation_data_dir, False)
    else:
        evaluation_files = _list_nifti_files(evaluation_dir, False)
    evaluation_cases = _index_nifti_files(evaluation_files, 101, 130, "unlabelled evaluation")
    evaluation_label_dir = evaluation_dir / "label"
    ignored_evaluation_labels = len(_list_nifti_files(evaluation_label_dir, False))

    paired_cases = [
        (case_id, image_files[case_id], label_files[case_id])
        for case_id in sorted(image_files)
    ]
    return paired_cases, sorted(evaluation_cases), ignored_evaluation_labels


def _spatial_metadata(image: nib.spatialimages.SpatialImage) -> dict[str, Any]:
    affine = np.asarray(image.affine, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    units = image.header.get_xyzt_units()[0]
    return {
        "shape_xyz": [int(size) for size in image.shape[:3]],
        "affine": affine.tolist(),
        "axis_codes": list(nib.aff2axcodes(affine)),
        "spatial_units": units,
        "voxel_spacing_mm": [float(value) for value in spacing],
        "qform": (
            None
            if image.header.get_qform(coded=True)[0] is None
            else np.asarray(image.header.get_qform(coded=True)[0]).tolist()
        ),
        "qform_code": int(image.header.get_qform(coded=True)[1]),
        "sform": (
            None
            if image.header.get_sform(coded=True)[0] is None
            else np.asarray(image.header.get_sform(coded=True)[0]).tolist()
        ),
        "sform_code": int(image.header.get_sform(coded=True)[1]),
    }


def _load_nifti(path: Path, description: str) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    try:
        image = nib.load(str(path))
        data = image.get_fdata(dtype=np.float32)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        raise InstancePreparationError(f"Could not read {description} {path}: {error}") from error
    if data.ndim != 3 or not data.size:
        raise InstancePreparationError(f"{description} must be a non-empty 3D volume, got {data.shape}.")
    if not np.isfinite(data).all():
        raise InstancePreparationError(f"{description} contains non-finite values.")
    affine = np.asarray(image.affine, dtype=np.float64)
    if (
        affine.shape != (4, 4)
        or not np.isfinite(affine).all()
        or abs(float(np.linalg.det(affine[:3, :3]))) < 1e-8
    ):
        raise InstancePreparationError(f"{description} has an invalid or singular affine.")
    qform, qcode = image.header.get_qform(coded=True)
    sform, scode = image.header.get_sform(coded=True)
    if (
        qcode
        and scode
        and not np.allclose(qform, sform, atol=1e-3, rtol=0)
    ):
        raise InstancePreparationError(f"{description} has conflicting coded qform and sform transforms.")
    if image.header.get_xyzt_units()[0] != "mm":
        raise InstancePreparationError(
            f"{description} must declare millimeter spatial units; got "
            f"{image.header.get_xyzt_units()[0]!r}."
        )
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise InstancePreparationError(f"{description} has invalid voxel spacing.")
    return image, data


def _effective_nifti_scaling(
    image: nib.spatialimages.SpatialImage,
    scaled_data: np.ndarray,
    description: str,
) -> dict[str, float]:
    proxy = image.dataobj
    slope = float(getattr(proxy, "slope", 1.0) or 1.0)
    intercept = float(getattr(proxy, "inter", 0.0) or 0.0)
    if not math.isfinite(slope) or slope == 0 or not math.isfinite(intercept):
        raise InstancePreparationError(
            f"{description} has invalid NIfTI intensity scaling: slope={slope}, intercept={intercept}."
        )
    if not hasattr(proxy, "get_unscaled"):
        raise InstancePreparationError(
            f"{description} does not expose stored voxel values for scaling verification."
        )
    unscaled = np.asanyarray(proxy.get_unscaled()).astype(np.float32, copy=False)
    expected = unscaled * slope + intercept
    if not np.allclose(scaled_data, expected, atol=1e-3, rtol=1e-5):
        raise InstancePreparationError(
            f"{description} values do not match the NIfTI slope/intercept scaling."
        )
    return {"slope": slope, "intercept": intercept}


def _validate_ct_hu(ct_hu: np.ndarray, case_id: str, confirm_hu: bool) -> None:
    if not confirm_hu:
        raise InstancePreparationError(
            "NIfTI does not encode Hounsfield units. Confirm the INSTANCE release's CT scaling "
            "and rerun with --confirm-hu."
        )
    minimum = float(np.min(ct_hu))
    maximum = float(np.max(ct_hu))
    if minimum < MIN_PLAUSIBLE_HU or maximum > MAX_PLAUSIBLE_HU:
        raise InstancePreparationError(
            f"Case {case_id} scaled values [{minimum:.1f}, {maximum:.1f}] are outside the "
            f"configured plausibility range [{MIN_PLAUSIBLE_HU:.0f}, {MAX_PLAUSIBLE_HU:.0f}] HU."
        )
    if minimum >= -100 or maximum <= 80:
        raise InstancePreparationError(
            f"Case {case_id} scaled values [{minimum:.1f}, {maximum:.1f}] do not look like "
            "a full-range head CT in HU; check the conversion slope/intercept."
        )


def window_normalize_ct(
    ct_hu: np.ndarray,
    center_hu: float = DEFAULT_WINDOW_CENTER_HU,
    width_hu: float = DEFAULT_WINDOW_WIDTH_HU,
) -> np.ndarray:
    """Apply the fixed-contract brain window, then scale clipped HU values to [0, 1]."""
    if not math.isfinite(center_hu) or not math.isfinite(width_hu) or width_hu <= 0:
        raise InstancePreparationError("CT window center must be finite and width must be positive.")
    values = np.asarray(ct_hu, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise InstancePreparationError("CT windowing requires a finite 3D HU volume.")
    low = center_hu - width_hu / 2
    high = center_hu + width_hu / 2
    return ((np.clip(values, low, high) - low) / (high - low)).astype(np.float32)


def preprocess_ct_pair(
    image_path: Path,
    label_path: Path,
    case_id: str,
    target_spacing_mm: tuple[float, float, float] = DEFAULT_TARGET_SPACING_MM,
    window_center_hu: float = DEFAULT_WINDOW_CENTER_HU,
    window_width_hu: float = DEFAULT_WINDOW_WIDTH_HU,
    confirm_hu: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if len(target_spacing_mm) != 3 or any(
        not math.isfinite(value) or value <= 0 for value in target_spacing_mm
    ):
        raise InstancePreparationError("Target spacing must contain three positive finite millimeter values.")
    image, ct_hu = _load_nifti(image_path, "CT volume")
    label_image, raw_labels = _load_nifti(label_path, "hemorrhage mask")
    if image.shape != label_image.shape or not np.allclose(
        image.affine,
        label_image.affine,
        atol=1e-4,
        rtol=0,
    ):
        raise InstancePreparationError(
            f"Case {case_id} CT and mask must have identical shape and affine before resampling."
        )
    if not np.allclose(raw_labels, np.rint(raw_labels), atol=1e-5, rtol=0):
        raise InstancePreparationError(f"Case {case_id} mask must contain integer label values.")
    labels = np.rint(raw_labels).astype(np.int64)
    label_values = sorted(int(value) for value in np.unique(labels))
    if not set(label_values).issubset({0, 1}):
        raise InstancePreparationError(
            f"Case {case_id} mask values must be a subset of {{0, 1}}, got {label_values}."
        )

    scaling = _effective_nifti_scaling(image, ct_hu, f"Case {case_id} CT")
    _validate_ct_hu(ct_hu, case_id, confirm_hu)
    source_geometry = _spatial_metadata(image)
    raw_hu_range = [float(np.min(ct_hu)), float(np.max(ct_hu))]

    ct_image = nib.Nifti1Image(ct_hu, image.affine)
    ct_image.header.set_xyzt_units("mm")
    canonical_ct = nib.as_closest_canonical(ct_image)
    canonical_labels = nib.as_closest_canonical(
        nib.Nifti1Image(labels.astype(np.uint8), label_image.affine)
    )
    try:
        resampled_ct = resample_to_output(
            canonical_ct,
            voxel_sizes=target_spacing_mm,
            order=1,
        )
        resampled_labels = resample_from_to(
            canonical_labels,
            (resampled_ct.shape, resampled_ct.affine),
            order=0,
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        raise InstancePreparationError(f"Case {case_id} could not be resampled: {error}") from error

    windowed_ct = window_normalize_ct(
        np.asanyarray(resampled_ct.dataobj),
        center_hu=window_center_hu,
        width_hu=window_width_hu,
    )
    resampled_mask_values = np.asanyarray(resampled_labels.dataobj)
    if not np.isfinite(resampled_mask_values).all() or not np.allclose(
        resampled_mask_values,
        np.rint(resampled_mask_values),
        atol=1e-5,
        rtol=0,
    ):
        raise InstancePreparationError(f"Case {case_id} nearest-neighbor mask resampling produced invalid values.")
    mask = np.rint(resampled_mask_values).astype(np.uint8)
    if not set(np.unique(mask).tolist()).issubset({0, 1}):
        raise InstancePreparationError(
            f"Case {case_id} resampled mask contains labels other than background/ICH."
        )

    output_geometry = {
        "shape_xyz": [int(size) for size in resampled_ct.shape],
        "affine": np.asarray(resampled_ct.affine, dtype=np.float64).tolist(),
        "axis_codes": list(nib.aff2axcodes(resampled_ct.affine)),
        "voxel_spacing_mm": [
            float(value)
            for value in np.linalg.norm(np.asarray(resampled_ct.affine)[:3, :3], axis=0)
        ],
    }
    audit = {
        "case_id": case_id,
        "official_split": "train",
        "source_image": image_path.name,
        "source_mask": label_path.name,
        "source_geometry": source_geometry,
        "preprocessed_geometry": output_geometry,
        "intensity_units": "HU (operator-confirmed; NIfTI has no HU unit field)",
        "nifti_intensity_scaling": scaling,
        "scaled_hu_range": raw_hu_range,
        "window": {
            "name": "brain",
            "center_hu": float(window_center_hu),
            "width_hu": float(window_width_hu),
            "lower_hu": float(window_center_hu - window_width_hu / 2),
            "upper_hu": float(window_center_hu + window_width_hu / 2),
            "normalization": "clip then linear scale to [0, 1]",
        },
        "target_spacing_mm": [float(value) for value in target_spacing_mm],
        "image_interpolation_order": 1,
        "mask_interpolation": "nearest",
        "source_mask_values": label_values,
        "resampled_mask_values": sorted(int(value) for value in np.unique(mask)),
    }
    return windowed_ct, mask, np.asarray(resampled_ct.affine, dtype=np.float64), audit


def restore_instance_mask_to_source(
    prediction: np.ndarray,
    prediction_affine: np.ndarray,
    source_image: nib.spatialimages.SpatialImage,
) -> nib.Nifti1Image:
    """Return a binary prediction on the original CT shape, affine, and NIfTI spatial units."""
    values = np.asarray(prediction)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise InstancePreparationError("Prediction must be a finite 3D mask.")
    if not np.allclose(values, np.rint(values), atol=1e-5, rtol=0):
        raise InstancePreparationError("Prediction mask must contain integer values.")
    labels = np.rint(values).astype(np.int64)
    if not set(np.unique(labels).tolist()).issubset({0, 1}):
        raise InstancePreparationError("Prediction mask values must be a subset of {0, 1}.")
    if len(source_image.shape) != 3 or source_image.header.get_xyzt_units()[0] != "mm":
        raise InstancePreparationError("Source CT must be a 3D image with millimeter units.")
    prediction_affine = np.asarray(prediction_affine, dtype=np.float64)
    if prediction_affine.shape != (4, 4) or not np.isfinite(prediction_affine).all():
        raise InstancePreparationError("Prediction affine must be a finite 4x4 matrix.")
    prediction_image = nib.Nifti1Image(labels.astype(np.uint8), prediction_affine)
    restored = resample_from_to(
        prediction_image,
        (source_image.shape, source_image.affine),
        order=0,
    )
    restored_labels = np.rint(np.asanyarray(restored.dataobj)).astype(np.uint8)
    header = source_image.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_xyzt_units("mm")
    output = nib.Nifti1Image(restored_labels, source_image.affine, header=header)
    qform, qcode = source_image.header.get_qform(coded=True)
    sform, scode = source_image.header.get_sform(coded=True)
    output.set_qform(source_image.affine if qform is None else qform, int(qcode) or 1)
    output.set_sform(source_image.affine if sform is None else sform, int(scode) or 1)
    return output


def assign_instance_splits(
    case_ids: list[str],
    seed: int = 42,
    validation_fraction: float = 0.2,
) -> dict[str, str]:
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise InstancePreparationError("Validation fraction must be greater than 0 and less than 1.")
    if len(case_ids) < 2 or len(set(case_ids)) != len(case_ids):
        raise InstancePreparationError("At least two unique labelled training case IDs are required.")
    shuffled = sorted(case_ids)
    random.Random(seed).shuffle(shuffled)
    validation_count = min(len(shuffled) - 1, max(1, int(round(len(shuffled) * validation_fraction))))
    validation_ids = set(shuffled[:validation_count])
    return {
        case_id: "validation" if case_id in validation_ids else "train"
        for case_id in case_ids
    }


def _save_nifti(data: np.ndarray, affine: np.ndarray, path: Path, is_mask: bool) -> None:
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8 if is_mask else np.float32)
    header.set_xyzt_units("mm")
    output = nib.Nifti1Image(data, affine, header=header)
    output.set_qform(affine, code=1)
    output.set_sform(affine, code=1)
    nib.save(output, str(path))


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def prepare_instance_dataset(
    dataset_root: Path,
    output_root: Path,
    seed: int = 42,
    validation_fraction: float = 0.2,
    target_spacing_mm: tuple[float, float, float] = DEFAULT_TARGET_SPACING_MM,
    window_center_hu: float = DEFAULT_WINDOW_CENTER_HU,
    window_width_hu: float = DEFAULT_WINDOW_WIDTH_HU,
    confirm_hu: bool = False,
    confirm_challenge_terms: bool = False,
) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    output_root = output_root.resolve()
    if not confirm_hu:
        raise InstancePreparationError(
            "Verify that the downloaded INSTANCE NIfTI scaling produces HU and pass --confirm-hu."
        )
    if not confirm_challenge_terms:
        raise InstancePreparationError(
            "Review the current INSTANCE download agreement and pass --confirm-challenge-terms."
        )
    if not dataset_root.is_dir():
        raise InstancePreparationError(f"Dataset root does not exist or is not a directory: {dataset_root}.")
    if output_root.exists():
        raise InstancePreparationError(f"Output directory already exists: {output_root}.")
    if output_root == dataset_root or output_root.is_relative_to(dataset_root):
        raise InstancePreparationError("Output directory must be outside the source dataset root.")
    if len(target_spacing_mm) != 3 or any(
        not math.isfinite(value) or value <= 0 for value in target_spacing_mm
    ):
        raise InstancePreparationError("Target spacing must contain three positive finite millimeter values.")
    if not math.isfinite(window_center_hu) or not math.isfinite(window_width_hu) or window_width_hu <= 0:
        raise InstancePreparationError("CT window center must be finite and width must be positive.")

    cases, evaluation_case_ids, ignored_evaluation_labels = _discover_cases(dataset_root)
    assignments = assign_instance_splits(
        [case_id for case_id, _, _ in cases],
        seed=seed,
        validation_fraction=validation_fraction,
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}.build-", dir=output_root.parent) as temporary:
        staging_root = Path(temporary) / "prepared"
        prepared_records: list[dict[str, Any]] = []
        case_audits: list[dict[str, Any]] = []
        for case_id, image_path, label_path in cases:
            image, mask, affine, audit = preprocess_ct_pair(
                image_path,
                label_path,
                case_id,
                target_spacing_mm=target_spacing_mm,
                window_center_hu=window_center_hu,
                window_width_hu=window_width_hu,
                confirm_hu=True,
            )
            split = assignments[case_id]
            relative_dir = Path(split) / "ct_ich" / DATASET_NAME
            image_output = staging_root / relative_dir / f"{case_id}_ct.nii.gz"
            label_output = staging_root / relative_dir / f"{case_id}_ich.nii.gz"
            metadata_output = staging_root / relative_dir / f"{case_id}_metadata.json"
            image_output.parent.mkdir(parents=True, exist_ok=True)
            _save_nifti(image, affine, image_output, is_mask=False)
            _save_nifti(mask, affine, label_output, is_mask=True)

            audit.update(
                {
                    "internal_split": split,
                    "hu_attestation_confirmed": True,
                    "challenge_terms_reviewed": True,
                }
            )
            metadata_output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            record = {
                "dataset": DATASET_NAME,
                "subject_key": f"INSTANCE2022-{case_id}",
                "subject_key_basis": "official challenge case ID; one subject per case is assumed",
                "session_id": "ses-01",
                "task": "ct_ich",
                "modality": "CT",
                "official_split": "train",
                "split": split,
                "image_path": image_output.relative_to(staging_root).as_posix(),
                "label_path": label_output.relative_to(staging_root).as_posix(),
                "metadata_path": metadata_output.relative_to(staging_root).as_posix(),
                "label_kind": "binary_ich",
                "label_provenance": "INSTANCE 2022 official training reference",
                "intensity_units": "HU",
                "window_center_hu": float(window_center_hu),
                "window_width_hu": float(window_width_hu),
                "target_spacing_mm": [float(value) for value in target_spacing_mm],
            }
            prepared_records.append(record)
            case_audits.append(audit)

        ordered_records = sorted(prepared_records, key=lambda record: (record["split"], record["subject_key"]))
        _write_jsonl(staging_root / "manifest.jsonl", ordered_records)
        for split in ("train", "validation"):
            _write_jsonl(
                staging_root / f"{split}.jsonl",
                [record for record in ordered_records if record["split"] == split],
            )
        split_subjects = {
            split: sorted(record["subject_key"] for record in ordered_records if record["split"] == split)
            for split in ("train", "validation")
        }
        preparation = {
            "dataset": DATASET_NAME,
            "official_supervised_source": "train/data paired with train/label only",
            "official_evaluation_case_ids_excluded": evaluation_case_ids,
            "official_evaluation_case_count_excluded": len(evaluation_case_ids),
            "evaluation_label_files_ignored": ignored_evaluation_labels,
            "seed": seed,
            "validation_fraction": validation_fraction,
            "subject_key_basis": "official challenge case ID; verify one subject per case in release metadata",
            "split_subject_counts": {split: len(subjects) for split, subjects in split_subjects.items()},
            "split_subjects": split_subjects,
            "target_spacing_mm": [float(value) for value in target_spacing_mm],
            "interpolation": {"CT": "linear", "labels": "nearest"},
            "windowing": {
                "name": "brain",
                "center_hu": float(window_center_hu),
                "width_hu": float(window_width_hu),
                "normalization": "clip then linear scale to [0, 1]",
            },
            "intensity_units": "HU, explicitly confirmed by operator and checked for NIfTI scaling/plausible range",
            "challenge_terms_reviewed": True,
            "source_dataset_root": str(dataset_root),
            "generated_manifests": ["manifest.jsonl", "train.jsonl", "validation.jsonl"],
            "case_audits": case_audits,
        }
        (staging_root / "preparation.json").write_text(
            json.dumps(preparation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_root.replace(output_root)

    return {
        "output_root": str(output_root),
        "labelled_training_cases": len(cases),
        "train_subject_count": len(split_subjects["train"]),
        "validation_subject_count": len(split_subjects["validation"]),
        "excluded_unlabelled_evaluation_cases": len(evaluation_case_ids),
        "generated_manifests": ["manifest.jsonl", "train.jsonl", "validation.jsonl"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--target-spacing-mm",
        type=float,
        nargs=3,
        default=DEFAULT_TARGET_SPACING_MM,
        metavar=("X", "Y", "Z"),
        help="Default is the published INSTANCE median spacing: 0.45 0.45 5.0 mm.",
    )
    parser.add_argument("--window-center-hu", type=float, default=DEFAULT_WINDOW_CENTER_HU)
    parser.add_argument("--window-width-hu", type=float, default=DEFAULT_WINDOW_WIDTH_HU)
    parser.add_argument(
        "--confirm-hu",
        action="store_true",
        help="Attest that the official NIfTI values, after slope/intercept scaling, are in HU.",
    )
    parser.add_argument(
        "--confirm-challenge-terms",
        action="store_true",
        help="Attest that the current INSTANCE download agreement permits this local research use.",
    )
    args = parser.parse_args()
    try:
        result = prepare_instance_dataset(
            args.dataset_root,
            args.output_root,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
            target_spacing_mm=tuple(args.target_spacing_mm),
            window_center_hu=args.window_center_hu,
            window_width_hu=args.window_width_hu,
            confirm_hu=args.confirm_hu,
            confirm_challenge_terms=args.confirm_challenge_terms,
        )
    except (InstancePreparationError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
