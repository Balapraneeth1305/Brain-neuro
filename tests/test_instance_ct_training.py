import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from infer_instance_ct import run_inference
from instance_ct_segmentation import (
    InstanceCTError,
    load_instance_ct_checkpoint,
    sample_training_patch,
    segmentation_metrics,
)
from prepare_instance_2022 import prepare_instance_dataset
from train_instance_ct import train


def _write_nifti(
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


def _make_synthetic_instance_dataset(root: Path) -> None:
    affine = np.diag([-0.45, 0.45, 5.0, 1.0])
    affine[0, 3] = 6.75
    stored_ct = np.resize(
        np.array([-1000, 100, 520, 540, 1000], dtype=np.int16),
        (16, 16, 16),
    )
    for number in (1, 2):
        case_id = f"{number:03d}"
        labels = np.zeros((16, 16, 16), dtype=np.uint8)
        labels[5:11, 6:10, 5:9] = 1
        _write_nifti(
            root / "train" / "data" / f"{case_id}.nii.gz",
            stored_ct,
            affine,
            slope=2.0,
            intercept=-1000.0,
        )
        _write_nifti(root / "train" / "label" / f"{case_id}.nii.gz", labels, affine)


def test_foreground_patch_sampler_targets_ich_without_mutating_volume() -> None:
    image = np.full((20, 20, 20), 0.5, dtype=np.float32)
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[18, 18, 18] = 1
    image_before, mask_before = image.copy(), mask.copy()

    patch_image, patch_mask = sample_training_patch(
        image,
        mask,
        (16, 16, 16),
        np.random.default_rng(7),
        foreground_probability=1.0,
        augment=False,
    )

    assert patch_image.shape == (1, 16, 16, 16)
    assert patch_mask.shape == (1, 16, 16, 16)
    assert patch_mask.sum() == 1
    assert np.array_equal(image, image_before)
    assert np.array_equal(mask, mask_before)


def test_binary_metrics_include_physical_volume_error_and_empty_cases() -> None:
    affine = np.diag([1.0, 1.0, 5.0, 1.0])
    truth = np.zeros((4, 4, 4), dtype=np.uint8)
    prediction = truth.copy()
    truth[0, 0, 0] = 1
    prediction[0, 0, 0] = 1

    metrics = segmentation_metrics(prediction, truth, affine)

    assert metrics["dice"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["reference_volume_ml"] == pytest.approx(0.005)
    assert metrics["absolute_volume_error_ml"] == 0.0
    empty = segmentation_metrics(np.zeros_like(truth), np.zeros_like(truth), affine)
    assert empty["dice"] == empty["precision"] == empty["recall"] == 1.0
    assert empty["relative_volume_error_percent"] is None


def test_cpu_smoke_training_checkpoint_load_and_patient_space_prediction(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("monai")
    raw_root = tmp_path / "raw"
    _make_synthetic_instance_dataset(raw_root)
    prepared_root = tmp_path / "prepared"
    prepare_instance_dataset(
        raw_root,
        prepared_root,
        confirm_hu=True,
        confirm_challenge_terms=True,
    )
    checkpoint = tmp_path / "research" / "instance_ct_smoke.pt"
    args = argparse.Namespace(
        manifest=prepared_root / "manifest.jsonl",
        data_root=prepared_root,
        output=checkpoint,
        epochs=1,
        batch_size=1,
        patch_size=(16, 16, 16),
        patches_per_volume=1,
        learning_rate=1e-4,
        foreground_probability=0.75,
        threshold=0.5,
        validation_every=1,
        workers=0,
        seed=42,
        channels=(4, 8, 16, 32),
        device="cpu",
        amp=False,
        cache_volumes=False,
    )

    assert train(args) == checkpoint
    model, payload = load_instance_ct_checkpoint(checkpoint, "cpu")
    assert model.training is False
    assert payload["task"] == "INSTANCE_2022_ICH"
    assert payload["architecture"] == "MONAI 3D UNet"
    assert payload["preprocessing"]["input_modality"] == "CT"
    assert payload["label_metadata"]["label_values"] == {
        "background": 0,
        "intracranial_hemorrhage": 1,
    }
    assert payload["validation_full_volume_metrics"]["dice"] is not None

    report_path = checkpoint.parent / "validation_metrics.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["case_count"] == 1
    assert all(
        report["mean_metrics"][name] is not None
        for name in ("dice", "precision", "recall", "absolute_volume_error_ml")
    )
    saved_prediction = Path(report["cases"][0]["prediction_path"])
    case_id = report["cases"][0]["subject_key"].rsplit("-", 1)[1]
    source_path = raw_root / "train" / "data" / f"{case_id}.nii.gz"
    source = nib.load(str(source_path))
    prediction = nib.load(str(saved_prediction))
    assert prediction.shape == source.shape
    np.testing.assert_allclose(prediction.affine, source.affine, atol=1e-5)
    assert prediction.header.get_xyzt_units()[0] == "mm"
    assert set(np.unique(prediction.get_fdata()).tolist()).issubset({0.0, 1.0})

    inference_report = run_inference(
        checkpoint,
        prepared_root / "manifest.jsonl",
        prepared_root,
        tmp_path / "repeated_inference",
        split="validation",
        device="cpu",
    )
    assert inference_report["case_count"] == 1
    assert Path(
        inference_report["cases"][0]["prediction_path"]
    ).is_file()


def test_checkpoint_loader_rejects_wrong_task(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    invalid = tmp_path / "not_instance_ct.pt"
    torch.save({"task": "BraTS"}, invalid)

    with pytest.raises(InstanceCTError, match="not a compatible INSTANCE 2022 ICH model"):
        load_instance_ct_checkpoint(invalid, "cpu")
