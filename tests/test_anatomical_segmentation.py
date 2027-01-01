import json
import sys
from types import ModuleType

import nibabel as nib
import numpy as np
import pytest

from anatomical_segmentation import (
    IGNORE_INDEX,
    AnatomicalDataError,
    LABEL_TO_CLASS,
    load_anatomical_manifest,
    map_anatomical_labels,
    normalize_mri,
    _prepare_pair,
    evaluate_volume,
    infer_volume,
    restore_prediction_to_source,
    save_source_space_mask,
    segmentation_metrics,
    structure_volume_summary,
)
from train_anatomical import _validate_label_provenance


def test_tracked_2d_checkpoint_is_rejected_by_anatomical_loader(tmp_path) -> None:
    pytest.importorskip("torch")
    from pathlib import Path

    checkpoint = Path(__file__).resolve().parent.parent / "best_unet_brats.pt"
    if not checkpoint.is_file():
        pytest.skip("Legacy 2D checkpoint is not present.")

    from infer_anatomical import load_model

    with pytest.raises(AnatomicalDataError, match="missing its model configuration"):
        load_model(checkpoint, "cpu")


def test_maps_selected_aseg_labels_and_ignores_other_structures() -> None:
    labels = np.array([[[0, 2, 3, 5, 17, 1002]]], dtype=np.int16)

    mapped = map_anatomical_labels(labels)

    assert mapped.tolist() == [[[0, LABEL_TO_CLASS[2], LABEL_TO_CLASS[3], IGNORE_INDEX, LABEL_TO_CLASS[17], IGNORE_INDEX]]]


def test_rejects_non_integer_or_nonfinite_anatomical_labels() -> None:
    with pytest.raises(AnatomicalDataError, match="finite integer"):
        map_anatomical_labels(np.array([[[1.5]]], dtype=np.float32))
    with pytest.raises(AnatomicalDataError, match="finite integer"):
        map_anatomical_labels(np.array([[[np.nan]]], dtype=np.float32))


def test_normalization_is_zero_preserving_and_z_scores_nonzero_voxels() -> None:
    volume = np.array([[[0, 1], [2, 3]]], dtype=np.float32)

    normalized = normalize_mri(volume)

    assert normalized[0, 0, 0] == 0
    assert np.isclose(normalized[volume != 0].mean(), 0, atol=1e-6)
    assert np.isclose(normalized[volume != 0].std(), 1, atol=1e-6)


def test_metrics_mask_ignored_labels_and_report_mm3_error() -> None:
    reference = np.array([[[0, 2, 2, -1]]], dtype=np.int16)
    prediction = np.array([[[0, 2, 0, 2]]], dtype=np.int16)

    metrics = segmentation_metrics(
        np.where(reference == -1, -1, prediction),
        reference,
        voxel_volume_mm3=2.0,
    )

    assert metrics["classes"]["2"]["dice"] == pytest.approx(2 / 3)
    assert metrics["classes"]["2"]["iou"] == pytest.approx(0.5)
    assert metrics["classes"]["2"]["absolute_volume_error_mm3"] == pytest.approx(2)
    assert metrics["macro_dice"] == pytest.approx(2 / 3)


def test_restores_reoriented_mask_to_source_voxel_axes() -> None:
    source_data = np.arange(24, dtype=np.int16).reshape((2, 3, 4))
    affine = np.array([
        [-1, 0, 0, 1],
        [0, 2, 0, -4],
        [0, 0, 3, 7],
        [0, 0, 0, 1],
    ], dtype=np.float64)
    source = nib.Nifti1Image(source_data, affine)
    canonical = nib.as_closest_canonical(source)

    restored = restore_prediction_to_source(
        np.asanyarray(canonical.dataobj),
        canonical.affine,
        source,
    )

    assert restored.shape == source_data.shape
    assert np.array_equal(restored, source_data)


def test_prepares_t1_from_channel_last_nifti_and_resamples_labels_nearest(tmp_path) -> None:
    shape = (6, 8, 4)
    affine = np.array([
        [-2.0, 0, 0, 10],
        [0, 1.5, 0, -6],
        [0, 0, 2.5, 4],
        [0, 0, 0, 1],
    ])
    t1 = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
    flair = np.full(shape, 1000, dtype=np.float32)
    image_path = tmp_path / "prepared_images.nii.gz"
    image = nib.Nifti1Image(np.stack([flair, t1], axis=-1), affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(image_path))
    label_data = np.zeros(shape, dtype=np.int16)
    label_data[1:4, 2:6, 1:3] = 17
    label_path = tmp_path / "prepared_labels.nii.gz"
    label = nib.Nifti1Image(label_data, affine)
    label.header.set_xyzt_units("mm")
    nib.save(label, str(label_path))
    metadata_path = tmp_path / "prepared_metadata.json"
    metadata_path.write_text(
        json.dumps({"modalities_in_channel_order": ["FLAIR", "T1"]}),
        encoding="utf-8",
    )

    image, labels, source, resampled_affine = _prepare_pair(image_path, label_path, metadata_path)

    spacing = np.linalg.norm(resampled_affine[:3, :3], axis=0)
    assert np.allclose(spacing, [1, 1, 1])
    assert image.ndim == 3 and labels.shape == image.shape
    assert np.unique(labels).tolist() == [0, LABEL_TO_CLASS[17]]
    assert source.shape == (*shape, 2)


def test_training_and_inference_use_identical_t1_preprocessing(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from anatomical_segmentation import LABEL_IDS

    shape = (8, 8, 8)
    affine = np.eye(4)
    image_data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
    image_path = tmp_path / "t1.nii.gz"
    image = nib.Nifti1Image(image_data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(image_path))

    label_data = np.zeros(shape, dtype=np.int16)
    label_data[2:5, 2:5, 2:5] = 2
    label_path = tmp_path / "aseg.nii.gz"
    label = nib.Nifti1Image(label_data, affine)
    label.header.set_xyzt_units("mm")
    nib.save(label, str(label_path))
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text("{}", encoding="utf-8")

    captured_inputs = []

    def capture_sliding_window_input(inputs, **kwargs):
        captured_inputs.append(inputs.detach().cpu().numpy()[0, 0].copy())
        return torch.zeros(
            (inputs.shape[0], len(LABEL_IDS), *inputs.shape[2:]),
            device=inputs.device,
        )

    monai_module = ModuleType("monai")
    inferers_module = ModuleType("monai.inferers")
    inferers_module.sliding_window_inference = capture_sliding_window_input
    monkeypatch.setitem(sys.modules, "monai", monai_module)
    monkeypatch.setitem(sys.modules, "monai.inferers", inferers_module)
    training_input, _, _, _ = _prepare_pair(image_path, label_path, metadata_path)
    infer_volume(None, image_path, metadata_path, shape, "cpu")
    evaluate_volume(None, image_path, label_path, metadata_path, shape, "cpu")

    assert np.array_equal(captured_inputs[0], training_input)
    assert np.array_equal(captured_inputs[1], training_input)


def test_derived_label_training_requires_explicit_acknowledgement() -> None:
    record = {
        "dataset": "OASIS-1",
        "subject_key": "sub-pseudonymous",
        "label_provenance": "FreeSurfer-derived",
    }

    with pytest.raises(AnatomicalDataError, match="pseudo-labels"):
        _validate_label_provenance([record], allow_derived=False)
    _validate_label_provenance([record], allow_derived=True)


def test_saved_mask_retains_source_affine_and_header_units(tmp_path) -> None:
    from anatomical_segmentation import save_source_space_mask

    affine = np.diag([0.8, 1.2, 1.5, 1])
    source = nib.Nifti1Image(np.zeros((3, 4, 5), dtype=np.float32), affine)
    source.header.set_xyzt_units("mm")
    source.set_qform(affine, code=2)
    source.set_sform(affine, code=3)
    output_path = tmp_path / "patient_anatomy.nii.gz"

    save_source_space_mask(np.full(source.shape, 17), source, output_path)

    saved = nib.load(str(output_path))
    assert saved.shape == source.shape
    assert np.allclose(saved.affine, affine)
    assert saved.header.get_xyzt_units()[0] == "mm"
    assert saved.header.get_qform(coded=True)[1] == 2
    assert saved.header.get_sform(coded=True)[1] == 3


def test_surface_distance_metrics_handle_perfect_shift_and_empty_masks() -> None:
    reference = np.zeros((10, 10, 10), dtype=np.int16)
    reference[2:5, 2:5, 2:5] = 17
    shifted = np.zeros((10, 10, 10), dtype=np.int16)
    shifted[3:6, 2:5, 2:5] = 17

    exact = segmentation_metrics(reference, reference, voxel_volume_mm3=2.0, spacing_mm=(2.0, 1.0, 1.0))
    assert exact["classes"]["17"]["dice"] == pytest.approx(1.0)
    assert exact["classes"]["17"]["hd95_mm"] == pytest.approx(0.0)
    assert exact["classes"]["17"]["assd_mm"] == pytest.approx(0.0)
    assert exact["macro_hd95_mm"] == pytest.approx(0.0)

    off_by_one = segmentation_metrics(shifted, reference, voxel_volume_mm3=2.0, spacing_mm=(2.0, 1.0, 1.0))
    assert off_by_one["classes"]["17"]["hd95_mm"] > 0.0
    assert off_by_one["classes"]["17"]["assd_mm"] > 0.0
    assert off_by_one["classes"]["17"]["hd95_mm"] == pytest.approx(2.0)

    empty_pred = np.zeros_like(reference)
    missing = segmentation_metrics(empty_pred, reference, voxel_volume_mm3=2.0, spacing_mm=(2.0, 1.0, 1.0))
    assert missing["classes"]["17"]["dice"] == pytest.approx(0.0)
    assert missing["classes"]["17"]["hd95_mm"] is None
    assert missing["classes"]["17"]["assd_mm"] is None
    assert missing["macro_hd95_mm"] is None


def test_structure_volume_summary_uses_affine_mm_geometry() -> None:
    mask = np.zeros((6, 6, 6), dtype=np.int16)
    mask[1:3, 2:4, 0:2] = 17
    affine = np.array([
        [2.0, 0.0, 0.0, 10.0],
        [0.0, 1.5, 0.0, -5.0],
        [0.0, 0.0, 3.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    summary = structure_volume_summary(mask, affine)

    assert list(summary) == ["17"]
    entry = summary["17"]
    assert entry["name"] == "Left hippocampus"
    assert entry["voxel_count"] == 8
    assert entry["volume_mm3"] == pytest.approx(8 * 2.0 * 1.5 * 3.0)
    assert entry["centroid_mm"] == pytest.approx([13.0, -1.25, 2.5])
    assert entry["bbox_voxel_min"] == [1, 2, 0]
    assert entry["bbox_voxel_max"] == [2, 3, 1]


def test_saved_mask_converts_mgh_source_to_nifti1_with_mm_units(tmp_path) -> None:
    affine = np.diag([1.0, 1.0, 1.2, 1.0])
    affine[:3, 3] = [-10.0, -12.0, -14.0]
    source = nib.MGHImage(np.zeros((3, 4, 5), dtype=np.float32), affine)
    output_path = tmp_path / "mgh_anatomy.nii.gz"

    save_source_space_mask(np.full(source.shape, 17, dtype=np.int16), source, output_path)

    saved = nib.load(str(output_path))
    assert saved.shape == source.shape
    assert np.allclose(saved.affine, affine, atol=1e-4, rtol=0)
    assert saved.header.get_xyzt_units()[0] == "mm"
    assert saved.header.get_qform(coded=True)[1] == 1
    assert saved.header.get_sform(coded=True)[1] == 1


def test_prepare_dataset_manifest_is_loadable_by_anatomical_pipeline(tmp_path) -> None:
    from prepare_datasets import prepare_dataset

    input_root = tmp_path / "source"
    input_root.mkdir()
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    records = []
    for index in range(3):
        subject = f"sub-{index:03d}"
        t1 = np.arange(64, dtype=np.float32).reshape((4, 4, 4)) + 1.0
        lbl = np.zeros((4, 4, 4), dtype=np.int16)
        lbl[1:3, 1:3, 1:3] = 17
        t1_img = nib.Nifti1Image(t1, affine)
        t1_img.header.set_xyzt_units("mm")
        lbl_img = nib.Nifti1Image(lbl, affine)
        lbl_img.header.set_xyzt_units("mm")
        nib.save(t1_img, str(input_root / f"{subject}_T1.nii.gz"))
        nib.save(lbl_img, str(input_root / f"{subject}_aseg.nii.gz"))
        records.append({
            "dataset": "OASIS-1",
            "subject_key": subject,
            "session_id": "ses-01",
            "task": "anatomy",
            "modalities": {"T1": f"{subject}_T1.nii.gz"},
            "label_path": f"{subject}_aseg.nii.gz",
            "label_kind": "freesurfer_aseg",
            "label_provenance": "FreeSurfer-derived",
        })
    raw_manifest = tmp_path / "raw_manifest.jsonl"
    raw_manifest.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    prepared_root = tmp_path / "prepared"

    prepare_dataset(raw_manifest, input_root, prepared_root, seed=42, normalization="none")
    loaded = load_anatomical_manifest(prepared_root / "manifest.jsonl", prepared_root)

    assert len(loaded) == 3
    assert {item["split"] for item in loaded} == {"train", "validation", "test"}
    assert all(item["label_kind"] == "freesurfer_aseg" for item in loaded)
    assert all(item["label_provenance"] == "FreeSurfer-derived" for item in loaded)
