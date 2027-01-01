import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from anatomical_segmentation import (
    IGNORE_INDEX,
    AnatomicalDataError,
    LABEL_TO_CLASS,
    _pad_and_crop,
)
from prepare_datasets import prepare_dataset
from train_anatomical import (
    DEFAULT_CHECKPOINT_PATH,
    _validate_license_attestations,
    train,
)


class _ControlledRng:
    def __init__(self, random_values: list[float]) -> None:
        self.random_values = iter(random_values)

    def random(self) -> float:
        return next(self.random_values)

    def integers(self, low: int, high: int | None = None) -> int:
        return low if high is not None else 0

    @staticmethod
    def uniform(low: float, high: float) -> float:
        return max(low, high)


def test_prepared_dataset_training_requires_license_attestations() -> None:
    with pytest.raises(AnatomicalDataError, match="licensed anatomy-pair preparation manifest"):
        _validate_license_attestations(
            [{"dataset": "Mindboggle-101", "subject_key": "mb-pseudonymous"}]
        )

    record = {
        "dataset": "Mindboggle-101",
        "subject_key": "mb-pseudonymous",
        "label_source": "Mindboggle-101",
        "image_license": {"spdx_id": "CC-BY-4.0", "verified": True},
        "label_license": {"spdx_id": "CC-BY-4.0", "verified": False},
    }

    with pytest.raises(AnatomicalDataError, match="verified CC-BY-4.0 label_license attestation"):
        _validate_license_attestations([record])

    oasis_record = {
        "dataset": "Mindboggle-101",
        "subject_key": "mb-pseudonymous",
        "label_source": "OASIS-TRT-20",
        "image_license": {"spdx_id": "CC-BY-4.0", "verified": True},
        "label_license": {"spdx_id": "Apache-2.0", "verified": True},
        "oasis_cross_dataset_terms_verified": False,
    }
    with pytest.raises(AnatomicalDataError, match="cross-dataset-use terms"):
        _validate_license_attestations([oasis_record])


def test_anatomy_patch_sampler_targets_foreground_and_augments_without_mutating_cache() -> None:
    image = np.ones((32, 32, 32), dtype=np.float32)
    image[24, 24, 24] = 0
    labels = np.zeros((32, 32, 32), dtype=np.uint8)
    labels[30, 30, 30] = LABEL_TO_CLASS[17]
    original_image = image.copy()
    original_labels = labels.copy()

    patch_image, patch_labels = _pad_and_crop(
        image,
        labels,
        (8, 8, 8),
        _ControlledRng([0.0, 1.0, 1.0, 1.0, 0.0]),
    )

    assert patch_labels[6, 6, 6] == LABEL_TO_CLASS[17]
    assert patch_image[0, 0, 0] == 0
    assert patch_image[1, 1, 1] == pytest.approx(1.2)
    assert np.array_equal(image, original_image)
    assert np.array_equal(labels, original_labels)


def test_left_right_flip_swaps_anatomical_class_ids() -> None:
    image = np.arange(8, dtype=np.float32).reshape((2, 2, 2)) + 1
    labels = np.zeros((2, 2, 2), dtype=np.uint8)
    labels[0, 0, 0] = LABEL_TO_CLASS[17]
    labels[1, 1, 1] = LABEL_TO_CLASS[53]

    _, flipped_labels = _pad_and_crop(
        image,
        labels,
        (2, 2, 2),
        _ControlledRng([0.0, 0.0, 1.0, 1.0, 1.0]),
    )

    assert flipped_labels[1, 0, 0] == LABEL_TO_CLASS[53]
    assert flipped_labels[0, 1, 1] == LABEL_TO_CLASS[17]


def test_uniform_sampling_falls_back_when_random_crops_are_only_ignored_labels() -> None:
    image = np.ones((32, 32, 32), dtype=np.float32)
    labels = np.full((32, 32, 32), IGNORE_INDEX, dtype=np.uint8)
    labels[30, 30, 30] = LABEL_TO_CLASS[17]

    _, patch_labels = _pad_and_crop(
        image,
        labels,
        (8, 8, 8),
        _ControlledRng([1.0, 1.0, 1.0, 1.0, 1.0]),
    )

    assert np.count_nonzero(patch_labels == LABEL_TO_CLASS[17]) == 1
    assert np.count_nonzero(patch_labels != IGNORE_INDEX) == 1


def test_cpu_training_checkpoint_loads_in_application_and_evaluates_held_out_subject(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    from evaluate_anatomical import evaluate_test_split
    from infer_anatomical import load_model

    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    affine = np.eye(4)
    raw_records = []
    grid = np.indices((16, 16, 16), dtype=np.float32)
    for index in range(3):
        subject = f"smoke-{index}"
        image = 1.0 + grid[0] + 2.0 * grid[1] + 3.0 * grid[2] + index
        labels = np.zeros((16, 16, 16), dtype=np.int16)
        labels[3:8, 5:10, 5:10] = 17
        labels[8:13, 5:10, 5:10] = 53
        for name, data in (("T1", image.astype(np.float32)), ("labels", labels)):
            volume = nib.Nifti1Image(data, affine)
            volume.header.set_xyzt_units("mm")
            nib.save(volume, str(raw_root / f"{subject}_{name}.nii.gz"))
        raw_records.append(
            {
                "dataset": "synthetic-cpu-smoke",
                "subject_key": subject,
                "session_id": "ses-01",
                "task": "anatomy",
                "modalities": {"T1": f"{subject}_T1.nii.gz"},
                "label_path": f"{subject}_labels.nii.gz",
                "label_kind": "manual_anatomical",
                "label_provenance": "manual",
            }
        )

    raw_manifest = tmp_path / "raw.jsonl"
    raw_manifest.write_text(
        "".join(json.dumps(record) + "\n" for record in raw_records),
        encoding="utf-8",
    )
    data_root = tmp_path / "prepared"
    prepare_dataset(raw_manifest, raw_root, data_root, seed=31, normalization="none")
    manifest = data_root / "manifest.jsonl"
    checkpoint = tmp_path / "research" / "anatomy_smoke.pt"
    args = argparse.Namespace(
        manifest=manifest,
        data_root=data_root,
        output=checkpoint,
        epochs=1,
        batch_size=1,
        patch_size=(16, 16, 16),
        patches_per_volume=1,
        learning_rate=1e-4,
        workers=0,
        seed=31,
        cpu=True,
        cache_volumes=False,
        amp=False,
        allow_derived_labels=False,
    )

    assert DEFAULT_CHECKPOINT_PATH != Path("anatomical_unet.pt")
    assert train(args) == checkpoint
    model, config = load_model(checkpoint, "cpu")
    assert model.training is False
    assert config["architecture"] == "MONAI 3D UNet"
    assert config["label_ids_by_class_index"][LABEL_TO_CLASS[17]] == 17

    history = json.loads(
        checkpoint.with_name("anatomy_smoke_history.json").read_text(encoding="utf-8")
    )
    assert len(history["epochs"]) == 1
    assert history["epochs"][0]["validation_macro_dice"] is not None
    assert history["provenance"]["manifest_sha256"]
    assert history["epochs"][0]["validation_per_structure_dice"]["17"] is not None
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert checkpoint_data["provenance"]["manifest_sha256"] == history["provenance"]["manifest_sha256"]
    assert checkpoint_data["training_history"][0]["epoch"] == 1
    sidecar = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["config"]["label_names_by_class_index"][LABEL_TO_CLASS[17]] == "Left hippocampus"

    report = evaluate_test_split(
        manifest,
        data_root,
        checkpoint,
        tmp_path / "heldout_metrics.json",
        force_cpu=True,
    )
    assert report["test_subject_count"] == 1
    assert report["per_structure_summary"]["17"]["mean_dice"] is not None
    assert report["per_structure_summary"]["53"]["mean_dice"] is not None
    assert (tmp_path / "heldout_metrics.json").is_file()
