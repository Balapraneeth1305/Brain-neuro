import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from anatomical_segmentation import LABEL_TO_CLASS, load_anatomical_manifest
from prepare_anatomical_pairs import (
    AnatomicalPreparationError,
    prepare_anatomical_pairs,
)


def _write_volume(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, str(path))


def _write_manifest(
    root: Path,
    subject_count: int = 3,
    label_source: str = "Mindboggle-101",
) -> Path:
    affine = np.diag([1.5, 1.25, 2.0, 1.0])
    records = []
    for subject_index in range(subject_count):
        subject = f"mb-{subject_index:03d}"
        image_data = np.arange(8**3, dtype=np.float32).reshape((8, 8, 8)) + subject_index + 1
        label_data = np.zeros((8, 8, 8), dtype=np.int16)
        label_data[1:4, 1:4, 1:4] = 17
        label_data[5:7, 5:7, 5:7] = 1002
        image_name = f"{subject}_T1.nii.gz"
        label_name = f"{subject}_labels.nii.gz"
        _write_volume(root / image_name, image_data, affine)
        _write_volume(root / label_name, label_data, affine)

        record = {
            "dataset": "Mindboggle-101",
            "subject_key": subject,
            "session_id": "ses-01",
            "task": "anatomy",
            "modalities": {"T1": image_name},
            "label_path": label_name,
            "label_kind": "manual_anatomical",
            "label_provenance": "manual",
            "label_source": label_source,
            "label_schema": "mindboggle101_dkt31_aseg",
            "image_license": {
                "spdx_id": "CC-BY-4.0",
                "reference": "https://osf.io/nhtur/",
                "verified": True,
            },
            "label_license": {
                "spdx_id": "CC-BY-4.0",
                "reference": "https://api.osf.io/v2/nodes/nhtur/",
                "verified": True,
            },
        }
        if label_source == "OASIS-TRT-20":
            transform_name = f"{subject}_to_oasis.mat"
            (root / transform_name).write_text("synthetic transform placeholder", encoding="utf-8")
            record.update(
                {
                    "label_kind": "atlas_propagated",
                    "label_provenance": "OASIS-TRT-20 joint-fusion atlas propagated",
                    "label_schema": "oasis_trt20_dkt31_cma",
                    "label_license": {
                        "spdx_id": "Apache-2.0",
                        "reference": "https://osf.io/d2cmy/",
                        "verified": True,
                    },
                    "source_atlas_sha256": (
                        "e270e68eaa2d627a49b84e99a382ef782177d0935ffc122b7cc5bf561cd9f2c7"
                    ),
                    "oasis_cross_dataset_terms_verified": True,
                    "registration": {
                        "method": "synthetic test registration",
                        "transform_paths": [transform_name],
                        "label_interpolation": "nearest",
                        "template": "OASIS-30_Atropos_template",
                    },
                }
            )
        records.append(record)

    manifest_path = root / "raw_manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    return manifest_path


def test_dry_run_reports_geometry_mapping_and_subject_splits_without_writes(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    manifest_path = _write_manifest(input_root)
    output_root = tmp_path / "prepared"

    report = prepare_anatomical_pairs(
        manifest_path,
        input_root,
        output_root,
        seed=13,
        dry_run=True,
    )

    assert report["dry_run"] is True
    assert report["split_subject_counts"] == {"train": 1, "validation": 1, "test": 1}
    split_subjects = list(report["split_subjects"].values())
    assert all(len(subjects) == 1 for subjects in split_subjects)
    assert len({subjects[0] for subjects in split_subjects}) == 3
    for record in report["records"]:
        assert record["source_geometry"]["spatial_units"] == "mm"
        assert record["source_geometry"]["voxel_spacing_mm"] == [1.5, 1.25, 2.0]
        assert record["model_preprocessing_geometry"]["label_interpolation"] == "nearest"
        assert record["label_audit"]["known_excluded_label_ids"] == [1002]
        assert record["label_audit"]["unknown_label_ids"] == []
        assert record["label_audit"]["resampled_ignored_voxel_count"] > 0
    assert not output_root.exists()


def test_preparation_writes_subject_disjoint_split_manifests_and_preserves_source_ids(
    tmp_path: Path,
) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    manifest_path = _write_manifest(input_root)
    output_root = tmp_path / "prepared"

    result = prepare_anatomical_pairs(manifest_path, input_root, output_root, seed=13)

    assert result["dry_run"] is False
    assert {path.name for path in output_root.glob("*.jsonl")} == {
        "manifest.jsonl",
        "train.jsonl",
        "validation.jsonl",
        "test.jsonl",
    }
    manifests = {
        split: [
            json.loads(line)
            for line in (output_root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        for split in ("train", "validation", "test")
    }
    subject_sets = {
        split: {record["subject_key"] for record in records}
        for split, records in manifests.items()
    }
    assert all(len(subjects) == 1 for subjects in subject_sets.values())
    assert not (subject_sets["train"] & subject_sets["validation"])
    assert not (subject_sets["train"] & subject_sets["test"])
    assert not (subject_sets["validation"] & subject_sets["test"])
    for records in manifests.values():
        assert len(records) == 1
        assert records[0]["label_source"] == "Mindboggle-101"
        assert records[0]["label_schema"] == "mindboggle101_dkt31_aseg"

    all_records = [
        json.loads(line)
        for line in (output_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    loaded_records = load_anatomical_manifest(output_root / "manifest.jsonl", output_root)
    assert len(loaded_records) == 3
    assert {record["split"] for record in loaded_records} == {"train", "validation", "test"}
    prepared_labels = nib.load(str(output_root / all_records[0]["label_path"]))
    assert {0, 17, 1002}.issubset(set(np.unique(np.asanyarray(prepared_labels.dataobj)).tolist()))
    audit = json.loads((output_root / "label_audit.json").read_text(encoding="utf-8"))
    assert all(item["label_audit"]["known_excluded_label_ids"] == [1002] for item in audit["records"])


def test_unknown_ids_fail_by_default_and_remain_ignored_when_allowed(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    manifest_path = _write_manifest(input_root)
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    label_path = input_root / records[0]["label_path"]
    label_image = nib.load(str(label_path))
    labels = np.asanyarray(label_image.dataobj).copy()
    labels[0, 0, 0] = 9999
    _write_volume(label_path, labels, label_image.affine)
    output_root = tmp_path / "prepared"

    with pytest.raises(AnatomicalPreparationError, match="unknown label IDs \\[9999\\]"):
        prepare_anatomical_pairs(manifest_path, input_root, output_root, dry_run=True)
    report = prepare_anatomical_pairs(
        manifest_path,
        input_root,
        output_root,
        dry_run=True,
        allow_unknown_labels=True,
    )

    changed_subject = next(item for item in report["records"] if item["subject_key"] == "mb-000")
    assert changed_subject["label_audit"]["unknown_label_ids"] == [9999]
    assert changed_subject["label_audit"]["resampled_ignored_voxel_count"] > 0
    assert LABEL_TO_CLASS[17] in {
        item["application_class_index"]
        for item in changed_subject["label_audit"]["supported_label_mapping"]
    }
    assert not output_root.exists()


def test_rejects_patient_space_mismatch(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    manifest_path = _write_manifest(input_root)
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    label_path = input_root / records[0]["label_path"]
    label_image = nib.load(str(label_path))
    shifted_affine = label_image.affine.copy()
    shifted_affine[0, 3] += 2
    _write_volume(label_path, np.asanyarray(label_image.dataobj), shifted_affine)

    with pytest.raises(AnatomicalPreparationError, match="identical spatial shape and affine"):
        prepare_anatomical_pairs(
            manifest_path,
            input_root,
            tmp_path / "prepared",
            dry_run=True,
        )


def test_rejects_unverified_source_license(tmp_path: Path) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    manifest_path = _write_manifest(input_root)
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    records[0]["label_license"]["verified"] = False
    invalid_manifest = input_root / "invalid_license_manifest.jsonl"
    invalid_manifest.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(AnatomicalPreparationError, match="must confirm CC-BY-4.0"):
        prepare_anatomical_pairs(
            invalid_manifest,
            input_root,
            tmp_path / "prepared",
            dry_run=True,
        )


def test_oasis_atlas_labels_require_nearest_neighbor_and_registration_provenance(
    tmp_path: Path,
) -> None:
    input_root = tmp_path / "source"
    input_root.mkdir()
    manifest_path = _write_manifest(input_root, label_source="OASIS-TRT-20")

    report = prepare_anatomical_pairs(
        manifest_path,
        input_root,
        tmp_path / "prepared",
        dry_run=True,
    )
    assert report["label_source"] == "OASIS-TRT-20"
    assert all(
        item["label_audit"]["schema"] == "oasis_trt20_dkt31_cma"
        for item in report["records"]
    )

    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    label_path = input_root / records[0]["label_path"]
    label_image = nib.load(str(label_path))
    labels = np.asanyarray(label_image.dataobj).copy()
    labels[0, 0, 0] = 3
    _write_volume(label_path, labels, label_image.affine)
    unknown_manifest = input_root / "unknown_oasis_manifest.jsonl"
    unknown_manifest.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    with pytest.raises(AnatomicalPreparationError, match="unknown label IDs \\[3\\]"):
        prepare_anatomical_pairs(
            unknown_manifest,
            input_root,
            tmp_path / "prepared-unknown",
            dry_run=True,
        )

    records[0]["registration"]["label_interpolation"] = "linear"
    invalid_manifest = input_root / "invalid_oasis_manifest.jsonl"
    invalid_manifest.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    with pytest.raises(AnatomicalPreparationError, match="must be 'nearest'"):
        prepare_anatomical_pairs(
            invalid_manifest,
            input_root,
            tmp_path / "prepared-invalid",
            dry_run=True,
        )
