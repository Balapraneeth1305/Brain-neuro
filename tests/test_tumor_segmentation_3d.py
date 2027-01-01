import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from prepare_datasets import prepare_dataset
from tumor_segmentation_3d import (
    DISJOINT_REGION_NAMES,
    MODALITIES,
    REGION_NAMES,
    BratsDataError,
    brats_label_to_regions,
    build_fastapi_prediction_payload,
    calculate_tumor_volumes,
    load_brats_manifest,
    load_individual_modality_paths,
    load_prepared_case,
    normalize_modality_volume,
    preprocess_modality_dict,
    regions_to_brats_label_map,
    restore_regions_to_source,
    save_brats_nifti_mask,
    tumor_region_metrics,
    validate_brats_label_array,
    validate_checkpoint_missing_modality_support,
)


def _save_nifti(path: Path, data: np.ndarray, affine: np.ndarray, units: str = "mm") -> nib.Nifti1Image:
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.header.set_xyzt_units(units)
    nib.save(img, str(path))
    return img


def test_brats_label_validation_and_hierarchy_roundtrip() -> None:
    mask = np.zeros((4, 4, 4), dtype=np.int16)
    mask[0, 0, 0] = 1  # NCR/NET
    mask[1, 1, 1] = 2  # Edema
    mask[2, 2, 2] = 4  # Enhancing

    regions = brats_label_to_regions(mask)
    assert regions.shape == (3, 4, 4, 4)
    # WT = {1, 2, 4}, TC = {1, 4}, ET = {4}
    assert regions[0].sum() == 3
    assert regions[1].sum() == 2
    assert regions[2].sum() == 1

    rebuilt = regions_to_brats_label_map(regions > 0.5, enforce_hierarchy=True)
    assert np.array_equal(rebuilt, mask.astype(np.uint8))


def test_brats_label_validation_rejects_invalid_values() -> None:
    bad = np.zeros((2, 2, 2), dtype=np.int16)
    bad[0, 0, 0] = 3
    with pytest.raises(BratsDataError, match="Invalid BraTS label values"):
        validate_brats_label_array(bad)

    with pytest.raises(BratsDataError, match="finite integer"):
        validate_brats_label_array(np.array([[[1.5]]], dtype=np.float32))


def test_regions_to_label_map_enforces_et_subset_of_tc_subset_of_wt() -> None:
    raw_regions = np.zeros((3, 2, 2, 2), dtype=bool)
    raw_regions[2, 0, 0, 0] = True  # ET only without WT/TC set
    rebuilt = regions_to_brats_label_map(raw_regions, enforce_hierarchy=True)
    assert rebuilt[0, 0, 0] == 4


def test_normalize_modality_volume_is_zero_preserving() -> None:
    vol = np.array([[[0.0, 10.0], [20.0, 30.0]]], dtype=np.float32)
    norm = normalize_modality_volume(vol)
    assert norm[0, 0, 0] == 0.0
    assert np.isclose(norm[vol != 0].mean(), 0.0, atol=1e-6)
    assert np.isclose(norm[vol != 0].std(), 1.0, atol=1e-6)

    with pytest.raises(BratsDataError, match="all zero"):
        normalize_modality_volume(np.zeros((2, 2, 2), dtype=np.float32))


def test_tracked_2d_checkpoint_is_rejected_by_3d_loader() -> None:
    pytest.importorskip("torch")
    checkpoint = Path(__file__).resolve().parent.parent / "best_unet_brats.pt"
    if not checkpoint.is_file():
        pytest.skip("Legacy 2D checkpoint is not present.")

    from tumor_segmentation_3d import load_brats_checkpoint

    with pytest.raises(BratsDataError, match="missing its required 'config'"):
        load_brats_checkpoint(checkpoint, "cpu")


def test_prepared_channel_order_must_match_brats_contract(tmp_path: Path) -> None:
    shape = (8, 8, 8)
    image = np.arange(np.prod(shape) * 4, dtype=np.float32).reshape((*shape, 4))
    label = np.zeros(shape, dtype=np.int16)
    affine = np.eye(4)
    image_path = tmp_path / "wrong_order.nii.gz"
    label_path = tmp_path / "labels.nii.gz"
    metadata_path = tmp_path / "metadata.json"

    img = nib.Nifti1Image(image, affine)
    img.header.set_xyzt_units("mm")
    lbl = nib.Nifti1Image(label, affine)
    lbl.header.set_xyzt_units("mm")
    nib.save(img, str(image_path))
    nib.save(lbl, str(label_path))
    metadata_path.write_text(
        json.dumps({"modalities_in_channel_order": ["T1", "T2", "T1ce", "FLAIR"]}),
        encoding="utf-8",
    )

    with pytest.raises(BratsDataError, match="modality order mismatch"):
        load_prepared_case(image_path, metadata_path, label_path=label_path)


def test_training_preprocessing_matches_individual_modality_inference(tmp_path: Path) -> None:
    shape = (8, 8, 8)
    affine = np.eye(4)
    grid = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    modalities = {
        name: (grid * (index + 1) + index * 100).astype(np.float32)
        for index, name in enumerate(MODALITIES)
    }
    for volume in modalities.values():
        volume[0, :, :] = 0

    modality_paths: dict[str, Path] = {}
    for name, volume in modalities.items():
        path = tmp_path / f"{name}.nii.gz"
        _save_nifti(path, volume, affine)
        modality_paths[name] = path

    image_path = tmp_path / "prepared_images.nii.gz"
    _save_nifti(image_path, np.stack([modalities[name] for name in MODALITIES], axis=-1), affine)
    metadata_path = tmp_path / "prepared_metadata.json"
    metadata_path.write_text(
        json.dumps({"modalities_in_channel_order": list(MODALITIES)}),
        encoding="utf-8",
    )

    training_input, _ = load_prepared_case(image_path, metadata_path)
    inference_input, _ = load_individual_modality_paths(modality_paths)

    assert training_input["modalities_provided"] == list(MODALITIES)
    assert inference_input["modalities_provided"] == list(MODALITIES)
    assert np.array_equal(training_input["image"], inference_input["image"])


def test_checkpoint_missing_modality_support_is_explicit_and_strict() -> None:
    no_dropout = {
        "missing_modality_training_enabled": False,
        "modality_dropout_prob": 0.0,
    }
    with pytest.raises(BratsDataError, match="does not explicitly declare"):
        validate_checkpoint_missing_modality_support(no_dropout, ("T1", "T1ce", "T2"))

    with_dropout = {
        "missing_modality_training_enabled": True,
        "modality_dropout_prob": 0.25,
    }
    supported, missing = validate_checkpoint_missing_modality_support(
        with_dropout,
        ("T1", "T1ce", "T2"),
    )
    assert supported is True
    assert missing == ["FLAIR"]


def test_preprocess_preserves_ras_1mm_identity_and_handles_missing_modality() -> None:
    affine = np.eye(4, dtype=np.float64)
    shape = (8, 8, 8)
    rng = np.random.default_rng(7)
    mods = {
        "T1": rng.uniform(1, 100, size=shape).astype(np.float32),
        "T1ce": rng.uniform(1, 100, size=shape).astype(np.float32),
        "FLAIR": rng.uniform(1, 100, size=shape).astype(np.float32),
    }
    label = np.zeros(shape, dtype=np.int16)
    label[2:4, 2:4, 2:4] = 4
    source = nib.Nifti1Image(mods["T1"], affine)
    source.header.set_xyzt_units("mm")

    with pytest.raises(BratsDataError, match="Missing required BraTS modalities: T2"):
        preprocess_modality_dict(mods, source, allow_missing_modalities=False)

    prepared = preprocess_modality_dict(
        mods,
        source,
        label_array=label,
        label_affine=affine,
        allow_missing_modalities=True,
    )
    assert prepared["image"].shape == (4, *shape)
    assert prepared["modalities_provided"] == ["T1", "T1ce", "FLAIR"]
    assert prepared["modalities_missing"] == ["T2"]
    assert prepared["modality_mask"].tolist() == [1.0, 1.0, 0.0, 1.0]
    assert np.all(prepared["image"][2] == 0.0)  # Missing T2 channel is zero-filled
    assert np.array_equal(prepared["resampled_affine"], affine)
    assert prepared["regions"].shape == (3, *shape)


def test_calculate_tumor_volumes_uses_anisotropic_voxel_spacing() -> None:
    affine = np.array([
        [0.8, 0.0, 0.0, -20.0],
        [0.0, 0.8, 0.0, -30.0],
        [0.0, 0.0, 1.5, 5.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    voxel_mm3 = 0.8 * 0.8 * 1.5  # 0.96 mm^3
    label_map = np.zeros((6, 6, 6), dtype=np.int16)
    label_map[1:3, 1:3, 1:3] = 2   # 8 voxels edema
    label_map[3, 1:3, 1:3] = 1     # 4 voxels NCR/NET
    label_map[4, 1:3, 1:3] = 4     # 4 voxels ET
    regions = brats_label_to_regions(label_map) > 0.5

    vols = calculate_tumor_volumes(regions, affine)

    assert vols["voxel_volume_mm3"] == pytest.approx(voxel_mm3)
    assert vols["voxel_spacing_mm"] == pytest.approx([0.8, 0.8, 1.5])
    assert vols["hierarchical_volumes_cm3"]["WT"] == pytest.approx(16 * voxel_mm3 / 1000.0, abs=1e-4)
    assert vols["hierarchical_volumes_cm3"]["TC"] == pytest.approx(8 * voxel_mm3 / 1000.0, abs=1e-4)
    assert vols["hierarchical_volumes_cm3"]["ET"] == pytest.approx(4 * voxel_mm3 / 1000.0, abs=1e-4)
    disjoint_sum = sum(vols["disjoint_volumes_cm3"].values())
    assert disjoint_sum == pytest.approx(vols["total_volume_cm3"], abs=1e-3)
    assert vols["centroid_world_mm"] is not None


def test_tumor_region_metrics_dice_iou_hd95_and_empty_handling() -> None:
    ref_lbl = np.zeros((12, 12, 12), dtype=np.int16)
    ref_lbl[3:6, 3:6, 3:6] = 2
    ref_lbl[4:6, 4:6, 4:6] = 1
    pred_lbl = ref_lbl.copy()
    pred_lbl[6:7, 3:6, 3:6] = 2  # extend edema only without overwriting TC

    ref_reg = brats_label_to_regions(ref_lbl) > 0.5
    pred_reg = brats_label_to_regions(pred_lbl) > 0.5
    metrics = tumor_region_metrics(pred_reg, ref_reg, spacing_mm=(1.0, 1.0, 2.0))

    assert metrics["regions"]["ET"] is None  # absent in both prediction and reference
    assert metrics["regions"]["WT"]["dice"] < 1.0
    assert metrics["regions"]["WT"]["iou"] < metrics["regions"]["WT"]["dice"]
    assert metrics["regions"]["WT"]["hd95_mm"] >= 0.0
    assert metrics["regions"]["TC"]["dice"] == pytest.approx(1.0)
    assert metrics["regions"]["TC"]["hd95_mm"] == pytest.approx(0.0)


def test_restore_regions_and_save_nifti_preserve_geometry(tmp_path: Path) -> None:
    affine = np.array([
        [-1.0, 0.0, 0.0, 10.0],
        [0.0, 2.0, 0.0, -5.0],
        [0.0, 0.0, 1.5, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    src_data = np.zeros((4, 5, 6), dtype=np.float32)
    src_data[1:3, 2:4, 1:3] = 50.0
    src_img = nib.Nifti1Image(src_data, affine)
    src_img.header.set_xyzt_units("mm")
    src_img.set_qform(affine, code=1)
    src_img.set_sform(affine, code=1)

    canonical_src = nib.as_closest_canonical(src_img)
    mask_canon = np.zeros((3, *canonical_src.shape), dtype=bool)
    mask_canon[0, 1, 2, 3] = True
    mask_canon[1, 1, 2, 3] = True
    restored = restore_regions_to_source(mask_canon, canonical_src.affine, src_img)
    assert restored.shape == (3, *src_data.shape)
    assert restored[0].sum() == 1
    assert restored[1].sum() == 1

    out_path = tmp_path / "pred_brats.nii.gz"
    label_map = regions_to_brats_label_map(restored)
    save_brats_nifti_mask(label_map, src_img, out_path, dtype=np.uint8)
    reloaded = nib.load(str(out_path))
    assert reloaded.shape == src_data.shape
    assert np.allclose(reloaded.affine, affine)
    assert reloaded.header.get_xyzt_units()[0] == "mm"


def test_load_individual_modality_paths_rejects_misaligned_modalities(tmp_path: Path) -> None:
    shape = (4, 4, 4)
    data = np.arange(64, dtype=np.float32).reshape(shape) + 1.0
    t1 = tmp_path / "t1.nii.gz"
    t2 = tmp_path / "t2.nii.gz"
    _save_nifti(t1, data, np.eye(4))
    shifted = np.eye(4)
    shifted[0, 3] = 5.0
    _save_nifti(t2, data, shifted)

    with pytest.raises(BratsDataError, match="does not match the spatial shape/affine"):
        load_individual_modality_paths({"T1": t1, "T2": t2})


def test_fastapi_payload_matches_backend_contract() -> None:
    shape = (8, 8, 6)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])
    rng = np.random.default_rng(0)
    modalities = {m: rng.uniform(1, 100, size=shape).astype(np.float32) for m in MODALITIES}
    lbl = np.zeros(shape, dtype=np.int16)
    lbl[2:5, 2:5, 2:4] = 2
    lbl[3:4, 3:4, 2:4] = 4
    regions = brats_label_to_regions(lbl) > 0.5
    probs = regions.astype(np.float32) * 0.9

    payload = build_fastapi_prediction_payload(
        analysis_id="test-123",
        modality_arrays_source=modalities,
        region_masks_source=regions,
        probabilities_source=probs,
        source_affine=affine,
        modalities_provided=list(MODALITIES),
        modalities_missing=[],
        model_version="brats_3d_unet.pt",
    )

    assert payload["analysis_id"] == "test-123"
    assert payload["tumor_detected"] is True
    assert payload["regions"] == list(DISJOINT_REGION_NAMES)
    assert payload["hierarchical_regions"] == list(REGION_NAMES)
    assert payload["modalities"] == list(MODALITIES)
    assert payload["slice_count"] == len(payload["slices"]) == 2
    assert payload["volume_cm3"] == pytest.approx(sum(payload["volume_breakdown_cm3"].values()), abs=1e-3)
    assert payload["voxel_spacing_mm"] == [1.0, 1.0, 2.0]
    assert payload["slices"][0]["mask_overlay"].startswith("data:image/png;base64,")
    assert "Not cleared or validated for clinical diagnosis" in payload["clinical_status"]


def test_prepare_dataset_brats_manifest_loads_in_3d_pipeline(tmp_path: Path) -> None:
    input_root = tmp_path / "src"
    input_root.mkdir()
    affine = np.eye(4, dtype=np.float64)
    records = []
    for idx in range(3):
        sub = f"BraTS20_{idx:03d}"
        mods = {}
        for ch_idx, mod in enumerate(MODALITIES, start=1):
            fname = f"{sub}_{mod}.nii.gz"
            _save_nifti(input_root / fname, np.arange(64, dtype=np.float32).reshape((4, 4, 4)) + ch_idx, affine)
            mods[mod] = fname
        seg = np.zeros((4, 4, 4), dtype=np.int16)
        seg[1, 1, 1] = 1
        seg[2, 2, 2] = 2
        seg[3, 3, 3] = 4
        seg_name = f"{sub}_seg.nii.gz"
        _save_nifti(input_root / seg_name, seg, affine)
        records.append({
            "dataset": "BraTS2020",
            "subject_key": sub,
            "session_id": "ses-01",
            "task": "tumor",
            "modalities": mods,
            "label_path": seg_name,
            "label_kind": "brats_124",
            "label_provenance": "expert",
        })
    raw_manifest = tmp_path / "manifest.jsonl"
    raw_manifest.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    out_root = tmp_path / "prepared"

    prepare_dataset(raw_manifest, input_root, out_root, seed=42, normalization="none")
    loaded = load_brats_manifest(out_root / "manifest.jsonl", out_root)
    assert len(loaded) == 3
    assert {r["split"] for r in loaded} == {"train", "validation", "test"}
    assert all(r["label_kind"] == "brats_124" for r in loaded)
