"""Validate, preprocess, and split locally acquired brain MRI datasets."""

import argparse
import json
import math
import random
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


BRATS_MODALITIES = {"T1", "T1ce", "T2", "FLAIR"}
SUPPORTED_TASKS = {"anatomy", "tumor"}
SUPPORTED_LABEL_KINDS = {
    "brats_124",
    "freesurfer_aseg",
    "manual_anatomical",
    "synthseg",
    "atlas_propagated",
}
SUPPORTED_EXTENSIONS = (".nii", ".nii.gz", ".mgz", ".mgh")


class DatasetValidationError(ValueError):
    """Raised when an input manifest or medical image violates the data contract."""


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as manifest:
            for line_number, line in enumerate(manifest, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise DatasetValidationError(
                        f"Manifest line {line_number} is not valid JSON: {error.msg}."
                    ) from error
                if not isinstance(record, dict):
                    raise DatasetValidationError(f"Manifest line {line_number} must be a JSON object.")
                records.append(record)
    except OSError as error:
        raise DatasetValidationError(f"Could not read manifest {path}: {error}") from error

    if not records:
        raise DatasetValidationError("The manifest contains no scan records.")
    return records


def _validate_record_metadata(record: dict[str, Any], index: int) -> None:
    required = ("dataset", "subject_key", "session_id", "task", "modalities", "label_path", "label_kind")
    missing = [field for field in required if field not in record or record[field] in (None, "")]
    if missing:
        raise DatasetValidationError(f"Record {index}: missing required fields: {', '.join(missing)}.")

    for field in ("dataset", "subject_key", "session_id"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise DatasetValidationError(f"Record {index}: '{field}' must be a non-empty string.")

    if record["task"] not in SUPPORTED_TASKS:
        raise DatasetValidationError(
            f"Record {index}: task must be one of {sorted(SUPPORTED_TASKS)}."
        )
    if record["label_kind"] not in SUPPORTED_LABEL_KINDS:
        raise DatasetValidationError(
            f"Record {index}: label_kind must be one of {sorted(SUPPORTED_LABEL_KINDS)}."
        )
    if record["task"] == "tumor" and record["label_kind"] != "brats_124":
        raise DatasetValidationError(f"Record {index}: tumor task requires BraTS labels encoded as 0/1/2/4.")
    if record["task"] == "anatomy" and record["label_kind"] == "brats_124":
        raise DatasetValidationError(f"Record {index}: BraTS tumor labels cannot be used as anatomy labels.")

    modalities = record["modalities"]
    if not isinstance(modalities, dict) or not modalities:
        raise DatasetValidationError(f"Record {index}: modalities must be a non-empty object.")
    if any(not isinstance(name, str) or not name.strip() for name in modalities):
        raise DatasetValidationError(f"Record {index}: modality names must be non-empty strings.")
    if any(not isinstance(value, str) or not value.strip() for value in modalities.values()):
        raise DatasetValidationError(f"Record {index}: every modality path must be a non-empty string.")

    if record["task"] == "tumor" and set(modalities) != BRATS_MODALITIES:
        raise DatasetValidationError(
            f"Record {index}: tumor inputs require exactly {sorted(BRATS_MODALITIES)}."
        )
    if record["task"] == "anatomy" and "T1" not in modalities:
        raise DatasetValidationError(f"Record {index}: anatomy inputs require a T1 modality.")


def _resolve_input(path_value: str, input_root: Path, record_index: int) -> Path:
    path = Path(path_value)
    resolved = (path if path.is_absolute() else input_root / path).resolve()
    if not resolved.is_file():
        raise DatasetValidationError(f"Record {record_index}: input file does not exist: {path_value}.")
    if not resolved.name.lower().endswith(SUPPORTED_EXTENSIONS):
        raise DatasetValidationError(
            f"Record {record_index}: expected NIfTI or FreeSurfer MGH/MGZ input, got {resolved.name}."
        )
    return resolved


def _load_volume(path: Path, record_index: int, description: str) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    try:
        image = nib.load(str(path))
        data = np.asanyarray(image.dataobj)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        raise DatasetValidationError(
            f"Record {record_index}: could not read {description} '{path.name}': {error}"
        ) from error

    if data.ndim != 3:
        raise DatasetValidationError(
            f"Record {record_index}: {description} must be 3D, got shape {data.shape}."
        )
    if data.size == 0 or not np.isfinite(data).all():
        raise DatasetValidationError(f"Record {record_index}: {description} is empty or contains non-finite values.")

    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise DatasetValidationError(f"Record {record_index}: {description} has an invalid affine.")
    if abs(float(np.linalg.det(affine[:3, :3]))) < 1e-8:
        raise DatasetValidationError(f"Record {record_index}: {description} has a singular affine.")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise DatasetValidationError(f"Record {record_index}: {description} has invalid voxel spacing.")
    return image, data


def _same_space(
    reference: nib.spatialimages.SpatialImage,
    candidate: nib.spatialimages.SpatialImage,
) -> bool:
    return reference.shape == candidate.shape and np.allclose(
        reference.affine, candidate.affine, atol=1e-4, rtol=0
    )


def _normalize_nonzero(data: np.ndarray, record_index: int, modality: str) -> np.ndarray:
    normalized = data.astype(np.float32, copy=True)
    mask = normalized != 0
    if not mask.any():
        raise DatasetValidationError(
            f"Record {record_index}: modality {modality} is all zero and cannot be z-score normalized."
        )
    values = normalized[mask]
    mean = float(values.mean(dtype=np.float64))
    standard_deviation = float(values.std(dtype=np.float64))
    if not math.isfinite(standard_deviation) or standard_deviation <= 1e-8:
        raise DatasetValidationError(
            f"Record {record_index}: modality {modality} has no usable intensity variation."
        )
    normalized[mask] = (values - mean) / standard_deviation
    return normalized


def _validate_label(data: np.ndarray, label_kind: str, record_index: int) -> np.ndarray:
    if not np.isfinite(data).all() or not np.allclose(data, np.rint(data), atol=1e-5, rtol=0):
        raise DatasetValidationError(f"Record {record_index}: segmentation labels must be finite integers.")
    labels = np.rint(data).astype(np.int64)
    if np.any(labels < 0) or np.any(labels > np.iinfo(np.int32).max):
        raise DatasetValidationError(f"Record {record_index}: segmentation labels are outside the supported range.")
    unique_labels = np.unique(labels)
    if label_kind == "brats_124" and not set(unique_labels.tolist()).issubset({0, 1, 2, 4}):
        raise DatasetValidationError(
            f"Record {record_index}: BraTS labels must be a subset of {{0, 1, 2, 4}}."
        )
    return labels.astype(np.int32)


def _safe_component(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", value):
        raise DatasetValidationError(
            "Dataset, subject, and session identifiers must be 1-100 safe filename characters."
        )
    return value


def _geometry_metadata(image: nib.spatialimages.SpatialImage) -> dict[str, Any]:
    affine = np.asarray(image.affine, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if image.header.__class__.__name__ == "MGHHeader":
        spatial_units = "mm"
    else:
        spatial_units = image.header.get_xyzt_units()[0]
    qform = image.header.get_qform(coded=True) if hasattr(image.header, "get_qform") else (None, 0)
    sform = image.header.get_sform(coded=True) if hasattr(image.header, "get_sform") else (None, 0)
    return {
        "shape_xyz": [int(size) for size in image.shape],
        "affine": affine.tolist(),
        "voxel_spacing_in_header_units": spacing.tolist(),
        "spatial_units": spatial_units,
        "voxel_spacing_mm": spacing.tolist() if spatial_units == "mm" else None,
        "axis_codes": list(nib.aff2axcodes(affine)),
        "source_header": image.header.__class__.__name__,
        "qform": None if qform[0] is None else np.asarray(qform[0]).tolist(),
        "qform_code": int(qform[1]),
        "sform": None if sform[0] is None else np.asarray(sform[0]).tolist(),
        "sform_code": int(sform[1]),
    }


def _save_nifti(data: np.ndarray, reference: nib.spatialimages.SpatialImage, path: Path, is_label: bool) -> None:
    header = nib.Nifti1Header()
    header.set_data_dtype(np.int32 if is_label else np.float32)
    output = nib.Nifti1Image(data, np.asarray(reference.affine), header=header)
    output.set_qform(reference.affine, code=1)
    output.set_sform(reference.affine, code=1)
    units = "mm" if reference.header.__class__.__name__ == "MGHHeader" else reference.header.get_xyzt_units()[0]
    output.header.set_xyzt_units(units)
    nib.save(output, str(path))


def assign_subject_splits(
    records: list[dict[str, Any]],
    seed: int = 42,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> dict[str, str]:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise DatasetValidationError("Train and validation fractions must each be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise DatasetValidationError("Train and validation fractions must sum to less than 1.")

    subjects = sorted({str(record["subject_key"]) for record in records})
    if len(subjects) < 3:
        raise DatasetValidationError("At least three unique subject_key values are required for train/val/test splits.")

    fractions = (train_fraction, validation_fraction, 1 - train_fraction - validation_fraction)
    exact_counts = [fraction * len(subjects) for fraction in fractions]
    counts = [math.floor(value) for value in exact_counts]
    for index in sorted(range(3), key=lambda item: exact_counts[item] - counts[item], reverse=True):
        if sum(counts) == len(subjects):
            break
        counts[index] += 1
    for empty_index in (index for index, count in enumerate(counts) if count == 0):
        donor = max((index for index, count in enumerate(counts) if count > 1), key=lambda index: counts[index])
        counts[donor] -= 1
        counts[empty_index] += 1

    random.Random(seed).shuffle(subjects)
    train_end = counts[0]
    validation_end = train_end + counts[1]
    assignments = {
        **{subject: "train" for subject in subjects[:train_end]},
        **{subject: "validation" for subject in subjects[train_end:validation_end]},
        **{subject: "test" for subject in subjects[validation_end:]},
    }
    return assignments


def _prepare_record(
    record: dict[str, Any],
    record_index: int,
    input_root: Path,
    output_directory: Path,
    split: str,
    normalization: str,
) -> dict[str, Any]:
    _validate_record_metadata(record, record_index)
    if normalization not in {"none", "zscore_nonzero"}:
        raise DatasetValidationError("Normalization must be 'none' or 'zscore_nonzero'.")

    loaded_modalities: dict[str, tuple[nib.spatialimages.SpatialImage, np.ndarray, Path]] = {}
    reference_image: nib.spatialimages.SpatialImage | None = None
    prepared_channels: list[np.ndarray] = []
    modality_order = (
        ("T1", "T1ce", "T2", "FLAIR")
        if record["task"] == "tumor"
        else tuple(sorted(record["modalities"]))
    )
    for modality in modality_order:
        path = _resolve_input(record["modalities"][modality], input_root, record_index)
        image, data = _load_volume(path, record_index, f"{modality} image")
        if reference_image is not None and not _same_space(reference_image, image):
            raise DatasetValidationError(
                f"Record {record_index}: modality {modality} does not match the first modality's shape and affine. "
                "Register/resample explicitly before preparation; this pipeline never silently resamples."
            )
        if reference_image is None:
            reference_image = image
        channel = data.astype(np.float32)
        if normalization == "zscore_nonzero":
            channel = _normalize_nonzero(channel, record_index, modality)
        prepared_channels.append(channel)
        loaded_modalities[modality] = (image, data, path)

    if reference_image is None:
        raise DatasetValidationError(f"Record {record_index}: no input image was loaded.")

    label_path = _resolve_input(record["label_path"], input_root, record_index)
    label_image, label_data = _load_volume(label_path, record_index, "segmentation")
    if not _same_space(reference_image, label_image):
        raise DatasetValidationError(
            f"Record {record_index}: segmentation does not match image shape and affine. "
            "Register/resample labels explicitly with nearest-neighbor interpolation before preparation."
        )
    labels = _validate_label(label_data, record["label_kind"], record_index)

    dataset = _safe_component(record["dataset"])
    subject = _safe_component(record["subject_key"])
    session = _safe_component(record["session_id"])
    task = record["task"]
    base = output_directory / split / task / dataset
    base.mkdir(parents=True, exist_ok=True)
    stem = f"{subject}_{session}"
    image_path = base / f"{stem}_images.nii.gz"
    label_output_path = base / f"{stem}_labels.nii.gz"
    stacked = np.stack(prepared_channels, axis=-1).astype(np.float32, copy=False)
    _save_nifti(stacked, reference_image, image_path, is_label=False)
    _save_nifti(labels, reference_image, label_output_path, is_label=True)

    metadata = {
        "dataset": record["dataset"],
        "subject_key": record["subject_key"],
        "session_id": record["session_id"],
        "task": task,
        "split": split,
        "modalities_in_channel_order": list(modality_order),
        "label_kind": record["label_kind"],
        "label_provenance": record.get("label_provenance", "unspecified"),
        "normalization": normalization,
        "geometry": _geometry_metadata(reference_image),
        "label_values": np.unique(labels).tolist(),
        "source_file_names": {
            **{name: details[2].name for name, details in loaded_modalities.items()},
            "label": label_path.name,
        },
        "outputs": {
            "images": image_path.relative_to(output_directory).as_posix(),
            "labels": label_output_path.relative_to(output_directory).as_posix(),
        },
    }
    metadata_path = base / f"{stem}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {
        "dataset": record["dataset"],
        "subject_key": record["subject_key"],
        "session_id": record["session_id"],
        "task": task,
        "split": split,
        "label_kind": record["label_kind"],
        "label_provenance": record.get("label_provenance", "unspecified"),
        "image_path": image_path.relative_to(output_directory).as_posix(),
        "label_path": label_output_path.relative_to(output_directory).as_posix(),
        "metadata_path": metadata_path.relative_to(output_directory).as_posix(),
    }


def prepare_dataset(
    manifest_path: Path,
    input_root: Path,
    output_root: Path,
    seed: int = 42,
    normalization: str = "none",
) -> list[dict[str, Any]]:
    manifest_path = manifest_path.resolve()
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if not input_root.is_dir():
        raise DatasetValidationError(f"Input root does not exist or is not a directory: {input_root}.")
    if output_root.exists():
        raise DatasetValidationError(f"Output directory already exists; choose an empty new path: {output_root}.")
    if output_root == input_root or output_root.is_relative_to(input_root):
        raise DatasetValidationError("Output directory must be outside the input dataset root.")

    records = _read_manifest(manifest_path)
    seen_sessions: set[tuple[str, str, str, str]] = set()
    for index, record in enumerate(records, start=1):
        _validate_record_metadata(record, index)
        key = (record["dataset"], record["subject_key"], record["session_id"], record["task"])
        if key in seen_sessions:
            raise DatasetValidationError(f"Record {index}: duplicate dataset/subject/session/task entry.")
        seen_sessions.add(key)

    splits = assign_subject_splits(records, seed=seed)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent))
    completed = False
    try:
        prepared_records = [
            _prepare_record(
                record,
                index,
                input_root,
                staging_root,
                splits[record["subject_key"]],
                normalization,
            )
            for index, record in enumerate(records, start=1)
        ]
        split_manifest = "".join(json.dumps(item, sort_keys=True) + "\n" for item in prepared_records)
        (staging_root / "manifest.jsonl").write_text(split_manifest, encoding="utf-8")
        staging_root.replace(output_root)
        completed = True
    finally:
        if not completed:
            shutil.rmtree(staging_root, ignore_errors=True)
    return prepared_records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate local MRI manifests, preserve image geometry, and create subject-level splits."
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Input JSONL manifest.")
    parser.add_argument("--input-root", required=True, type=Path, help="Root for relative image paths.")
    parser.add_argument("--output-root", required=True, type=Path, help="New output directory; must not exist.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic subject split seed (default: 42).")
    parser.add_argument(
        "--normalization",
        choices=("none", "zscore_nonzero"),
        default="none",
        help="Intensity transform applied independently per modality and volume.",
    )
    args = parser.parse_args()

    try:
        results = prepare_dataset(
            args.manifest,
            args.input_root,
            args.output_root,
            seed=args.seed,
            normalization=args.normalization,
        )
    except DatasetValidationError as error:
        parser.error(str(error))
    print(f"Prepared {len(results)} scans into {args.output_root}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
