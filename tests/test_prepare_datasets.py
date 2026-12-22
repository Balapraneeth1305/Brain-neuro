import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from prepare_datasets import (
    DatasetValidationError,
    assign_subject_splits,
    prepare_dataset,
)


def _write_volume(path: Path, value: int, affine: np.ndarray, labels: bool = False) -> None:
    data = np.zeros((4, 5, 6), dtype=np.int16)
    if labels:
        data[1, 1, 1] = 1
        data[2, 2, 2] = 2
        data[3, 3, 3] = 4
    else:
        data[1:, 1:, 1:] = value
    image = nib.Nifti1Image(data, affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(path))


def _manifest_records(input_root: Path, count: int = 6) -> list[dict[str, object]]:
    affine = np.diag([1.0, 1.2, 2.0, 1.0])
    records: list[dict[str, object]] = []
    for subject_index in range(count):
        subject = f"sub-{subject_index:03d}"
        modalities: dict[str, str] = {}
        for channel_index, modality in enumerate(("T1", "T1ce", "T2", "FLAIR"), start=1):
            name = f"{subject}_{modality}.nii.gz"
            _write_volume(input_root / name, subject_index * 10 + channel_index, affine)
            modalities[modality] = name
        label_name = f"{subject}_seg.nii.gz"
        _write_volume(input_root / label_name, 0, affine, labels=True)
        records.append({
            "dataset": "BraTS2020",
            "subject_key": subject,
            "session_id": "ses-01",
            "task": "tumor",
            "modalities": modalities,
            "label_path": label_name,
            "label_kind": "brats_124",
            "label_provenance": "expert",
        })
    return records


def test_prepare_preserves_geometry_and_braTS_channel_order(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    records = _manifest_records(input_root)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output_root = tmp_path / "prepared"

    prepared = prepare_dataset(manifest_path, input_root, output_root, seed=7)

    entry = next(item for item in prepared if item["subject_key"] == "sub-000")
    image = nib.load(str(output_root / entry["image_path"]))
    label = nib.load(str(output_root / entry["label_path"]))
    expected_affine = np.diag([1.0, 1.2, 2.0, 1.0])
    assert image.shape == (4, 5, 6, 4)
    assert np.allclose(image.affine, expected_affine)
    assert np.allclose(label.affine, expected_affine)
    assert image.header.get_xyzt_units()[0] == "mm"
    assert np.array_equal(np.asanyarray(label.dataobj), np.asanyarray(nib.load(
        str(input_root / "sub-000_seg.nii.gz")
    ).dataobj))
    channels = np.asanyarray(image.dataobj)
    assert channels[1, 1, 1].tolist() == [1, 2, 3, 4]
    metadata = json.loads((output_root / entry["metadata_path"]).read_text(encoding="utf-8"))
    assert metadata["modalities_in_channel_order"] == ["T1", "T1ce", "T2", "FLAIR"]
    assert np.allclose(metadata["geometry"]["voxel_spacing_mm"], [1.0, 1.2, 2.0])


def test_rejects_misaligned_modalities_without_resampling(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    records = _manifest_records(input_root, count=3)
    misaligned_path = input_root / "sub-000_FLAIR.nii.gz"
    shifted_affine = np.diag([1.0, 1.2, 2.0, 1.0])
    shifted_affine[0, 3] = 2.0
    _write_volume(misaligned_path, 9, shifted_affine)
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output_root = tmp_path / "prepared"

    with pytest.raises(DatasetValidationError, match="never silently resamples"):
        prepare_dataset(manifest_path, input_root, output_root)

    assert not output_root.exists()
    assert not list(tmp_path.glob(".prepared.staging-*"))


def test_subject_sessions_share_a_deterministic_split() -> None:
    records = [
        {"subject_key": subject}
        for subject in ("A", "A", "B", "C", "D", "E", "F", "G", "H")
    ]

    first = assign_subject_splits(records, seed=42)
    second = assign_subject_splits(records, seed=42)

    assert first == second
    assert first["A"] in {"train", "validation", "test"}
    assert set(first.values()) == {"train", "validation", "test"}
    assert len(first) == 8


def test_rejects_non_brats_label_values(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    records = _manifest_records(input_root, count=3)
    invalid_labels = np.zeros((4, 5, 6), dtype=np.int16)
    invalid_labels[1, 1, 1] = 3
    invalid_path = input_root / "sub-000_seg.nii.gz"
    nib.save(nib.Nifti1Image(invalid_labels, np.diag([1.0, 1.2, 2.0, 1.0])), str(invalid_path))
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="BraTS labels must be a subset"):
        prepare_dataset(manifest_path, input_root, tmp_path / "prepared")


def test_anatomy_task_keeps_anatomical_labels_separate(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    affine = np.diag([0.8, 0.8, 1.5, 1.0])
    records: list[dict[str, object]] = []
    for subject_index in range(3):
        subject = f"oasis-{subject_index}"
        image_data = np.arange(120, dtype=np.float32).reshape((4, 5, 6)) + 1
        image_path = input_root / f"{subject}_T1.nii.gz"
        nib.save(nib.Nifti1Image(image_data, affine), str(image_path))
        label_data = np.zeros((4, 5, 6), dtype=np.int16)
        label_data[1:3, 1:3, 1:3] = 17
        label_path = input_root / f"{subject}_aseg.nii.gz"
        nib.save(nib.Nifti1Image(label_data, affine), str(label_path))
        records.append({
            "dataset": "OASIS-1",
            "subject_key": subject,
            "session_id": "ses-01",
            "task": "anatomy",
            "modalities": {"T1": image_path.name},
            "label_path": label_path.name,
            "label_kind": "freesurfer_aseg",
            "label_provenance": "FreeSurfer-derived",
        })
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    prepared = prepare_dataset(
        manifest_path,
        input_root,
        tmp_path / "prepared",
        normalization="zscore_nonzero",
    )

    entry = prepared[0]
    image = nib.load(str(tmp_path / "prepared" / entry["image_path"]))
    labels = np.asanyarray(nib.load(str(tmp_path / "prepared" / entry["label_path"])).dataobj)
    assert entry["task"] == "anatomy"
    assert image.shape == (4, 5, 6, 1)
    assert np.unique(labels).tolist() == [0, 17]
    normalized = np.asanyarray(image.dataobj)[..., 0]
    assert np.isclose(normalized.mean(), 0, atol=1e-6)
    assert np.isclose(normalized.std(), 1, atol=1e-6)


def test_accepts_freesurfer_mgz_inputs(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    affine = np.diag([1.0, 1.0, 1.2, 1.0])
    affine[:3, 3] = [-10, -12, -14]
    records: list[dict[str, object]] = []
    for subject_index in range(3):
        subject = f"fs-{subject_index}"
        image_data = np.arange(120, dtype=np.float32).reshape((4, 5, 6)) + 1
        image_path = input_root / f"{subject}_T1.mgz"
        nib.save(nib.MGHImage(image_data, affine), str(image_path))
        label_data = np.zeros((4, 5, 6), dtype=np.int16)
        label_data[1:3, 1:3, 1:3] = 17
        label_path = input_root / f"{subject}_aseg.mgz"
        nib.save(nib.MGHImage(label_data, affine), str(label_path))
        records.append({
            "dataset": "OASIS-1",
            "subject_key": subject,
            "session_id": "ses-01",
            "task": "anatomy",
            "modalities": {"T1": image_path.name},
            "label_path": label_path.name,
            "label_kind": "freesurfer_aseg",
            "label_provenance": "FreeSurfer-derived",
        })
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output_root = tmp_path / "prepared"

    prepared = prepare_dataset(manifest_path, input_root, output_root)

    entry = prepared[0]
    image = nib.load(str(output_root / entry["image_path"]))
    source = nib.load(str(input_root / records[0]["modalities"]["T1"]))
    assert image.header.get_xyzt_units()[0] == "mm"
    assert np.allclose(image.affine, source.affine, atol=1e-4, rtol=0)
