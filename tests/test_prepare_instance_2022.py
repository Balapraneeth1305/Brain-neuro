import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from prepare_instance_2022 import (
    InstancePreparationError,
    preprocess_ct_pair,
    prepare_instance_dataset,
    restore_instance_mask_to_source,
    window_normalize_ct,
)


def _write_volume(
    path: Path,
    data: np.ndarray,
    affine: np.ndarray,
    *,
    slope: float = 1.0,
    intercept: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = nib.Nifti1Header()
    header.set_data_dtype(data.dtype)
    header.set_xyzt_units("mm")
    image = nib.Nifti1Image(data, affine, header=header)
    image.header.set_slope_inter(slope, intercept)
    nib.save(image, str(path))


def _synthetic_case(root: Path, case_id: str, *, label_value: int = 1) -> tuple[Path, Path, np.ndarray]:
    affine = np.array(
        [
            [-0.6, 0.0, 0.0, 12.0],
            [0.0, 0.6, 0.0, -4.0],
            [0.0, 0.0, 5.0, 20.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    stored_values = np.resize(
        np.array([-1000, 100, 520, 540, 1000], dtype=np.int16),
        (8, 8, 8),
    )
    labels = np.zeros((8, 8, 8), dtype=np.uint8)
    labels[2:5, 2:5, 2:4] = label_value
    image_path = root / "train" / "data" / f"{case_id}.nii.gz"
    label_path = root / "train" / "label" / f"{case_id}.nii.gz"
    _write_volume(image_path, stored_values, affine, slope=2.0, intercept=-1000.0)
    _write_volume(label_path, labels, affine)
    return image_path, label_path, affine


def test_window_normalization_uses_ct_brain_window() -> None:
    values = np.array([[[-1000.0, 0.0, 40.0, 80.0, 1000.0]]], dtype=np.float32)

    normalized = window_normalize_ct(values)

    np.testing.assert_allclose(normalized, [[[0.0, 0.0, 0.5, 1.0, 1.0]]])


def test_preprocessing_checks_nifti_hu_scaling_and_restores_source_geometry(tmp_path: Path) -> None:
    image_path, label_path, source_affine = _synthetic_case(tmp_path, "001")
    image, source_data = nib.load(str(image_path)), nib.load(str(label_path))

    prepared_ct, prepared_mask, prepared_affine, audit = preprocess_ct_pair(
        image_path,
        label_path,
        "001",
        confirm_hu=True,
    )

    assert audit["nifti_intensity_scaling"] == {"slope": 2.0, "intercept": -1000.0}
    assert audit["scaled_hu_range"] == [-3000.0, 1000.0]
    assert audit["mask_interpolation"] == "nearest"
    assert audit["source_geometry"]["voxel_spacing_mm"] == pytest.approx([0.6, 0.6, 5.0])
    assert audit["preprocessed_geometry"]["voxel_spacing_mm"] == pytest.approx([0.45, 0.45, 5.0])
    assert prepared_ct.dtype == np.float32
    assert prepared_ct.min() >= 0 and prepared_ct.max() <= 1
    assert set(np.unique(prepared_mask).tolist()).issubset({0, 1})
    assert prepared_mask.sum() > 0

    restored = restore_instance_mask_to_source(prepared_mask, prepared_affine, image)
    assert restored.shape == source_data.shape
    np.testing.assert_allclose(restored.affine, source_affine, atol=1e-5)
    assert restored.header.get_xyzt_units()[0] == "mm"
    assert set(np.unique(restored.get_fdata()).tolist()).issubset({0.0, 1.0})
    assert restored.get_fdata().sum() > 0


def test_preprocessing_rejects_geometry_mismatch_and_nonbinary_labels(tmp_path: Path) -> None:
    image_path, label_path, affine = _synthetic_case(tmp_path, "001")
    shifted_affine = affine.copy()
    shifted_affine[0, 3] += 1
    label = nib.load(str(label_path)).get_fdata().astype(np.uint8)
    _write_volume(label_path, label, shifted_affine)
    with pytest.raises(InstancePreparationError, match="identical shape and affine"):
        preprocess_ct_pair(image_path, label_path, "001", confirm_hu=True)

    _write_volume(label_path, np.full((8, 8, 8), 2, dtype=np.uint8), affine)
    with pytest.raises(InstancePreparationError, match="subset of \\{0, 1\\}"):
        preprocess_ct_pair(image_path, label_path, "001", confirm_hu=True)


def test_preprocessing_rejects_conflicting_nifti_forms(tmp_path: Path) -> None:
    image_path, label_path, affine = _synthetic_case(tmp_path, "001")
    image = nib.load(str(image_path))
    header = image.header.copy()
    conflicting_qform = affine.copy()
    conflicting_qform[1, 3] += 2
    inconsistent = nib.Nifti1Image(image.get_fdata(dtype=np.float32), affine, header=header)
    inconsistent.set_qform(conflicting_qform, code=1)
    inconsistent.set_sform(affine, code=1)
    nib.save(inconsistent, str(image_path))

    with pytest.raises(InstancePreparationError, match="conflicting coded qform and sform"):
        preprocess_ct_pair(image_path, label_path, "001", confirm_hu=True)


def test_preprocessing_requires_hu_attestation_and_plausible_scaled_values(tmp_path: Path) -> None:
    image_path, label_path, _ = _synthetic_case(tmp_path, "001")
    with pytest.raises(InstancePreparationError, match="NIfTI does not encode Hounsfield units"):
        preprocess_ct_pair(image_path, label_path, "001")

    raw = np.full((8, 8, 8), 200, dtype=np.int16)
    affine = nib.load(str(image_path)).affine
    _write_volume(image_path, raw, affine)
    with pytest.raises(InstancePreparationError, match="do not look like a full-range head CT"):
        preprocess_ct_pair(image_path, label_path, "001", confirm_hu=True)


def test_dataset_preparation_pairs_only_official_training_and_excludes_evaluation(tmp_path: Path) -> None:
    dataset_root = tmp_path / "INSTANCE"
    for case_id in ("001", "002", "003"):
        _synthetic_case(dataset_root, case_id)
    evaluation_path = dataset_root / "evaluation" / "101.nii.gz"
    source_affine = nib.load(str(dataset_root / "train" / "data" / "001.nii.gz")).affine
    _write_volume(evaluation_path, np.zeros((8, 8, 8), dtype=np.int16), source_affine)
    output_root = tmp_path / "prepared"

    result = prepare_instance_dataset(
        dataset_root,
        output_root,
        confirm_hu=True,
        confirm_challenge_terms=True,
    )

    assert result["labelled_training_cases"] == 3
    assert result["excluded_unlabelled_evaluation_cases"] == 1
    train_records = [
        json.loads(line)
        for line in (output_root / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    validation_records = [
        json.loads(line)
        for line in (output_root / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(train_records) == 2
    assert len(validation_records) == 1
    assert {record["official_split"] for record in train_records + validation_records} == {"train"}
    assert not any("101" in record["subject_key"] for record in train_records + validation_records)
    assert {record["subject_key"] for record in train_records}.isdisjoint(
        record["subject_key"] for record in validation_records
    )
    report = json.loads((output_root / "preparation.json").read_text(encoding="utf-8"))
    assert report["official_evaluation_case_ids_excluded"] == ["101"]
    assert report["interpolation"] == {"CT": "linear", "labels": "nearest"}
    prepared_image = nib.load(str(output_root / train_records[0]["image_path"]))
    assert prepared_image.get_fdata().min() >= 0
    assert prepared_image.get_fdata().max() <= 1


def test_dataset_preparation_rejects_missing_pairs_and_output_inside_source(tmp_path: Path) -> None:
    dataset_root = tmp_path / "INSTANCE"
    image_path, _, _ = _synthetic_case(dataset_root, "001")
    second_image = dataset_root / "train" / "data" / "002.nii.gz"
    _write_volume(second_image, nib.load(str(image_path)).get_fdata().astype(np.int16), nib.load(str(image_path)).affine)
    with pytest.raises(InstancePreparationError, match="pair by exact case ID"):
        prepare_instance_dataset(
            dataset_root,
            tmp_path / "prepared",
            confirm_hu=True,
            confirm_challenge_terms=True,
        )

    _synthetic_case(dataset_root, "002")
    with pytest.raises(InstancePreparationError, match="outside the source dataset root"):
        prepare_instance_dataset(
            dataset_root,
            dataset_root / "prepared",
            confirm_hu=True,
            confirm_challenge_terms=True,
        )
