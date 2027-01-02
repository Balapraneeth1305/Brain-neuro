import hashlib
import io
import time
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from anatomical_segmentation import save_source_space_mask, structure_volume_summary
from database import Base
from medical_io import (
    MedicalValidationError,
    detect_modality_from_filename,
    sanitize_filename,
    validate_nifti_extension,
    validate_nifti_file_contents,
)
from models import ApiKey
from tumor_segmentation_3d import (
    brats_label_to_regions,
    calculate_tumor_volumes,
    regions_to_brats_label_map,
    save_brats_nifti_mask,
    tumor_region_metrics,
)
from volumetric_router import create_volumetric_router


def _make_nifti_bytes(
    data: np.ndarray,
    affine: np.ndarray,
    units: str = "mm",
    compressed: bool = True,
    tmp_path: Path | None = None,
    name: str = "scan",
) -> bytes:
    assert tmp_path is not None
    ext = ".nii.gz" if compressed else ".nii"
    path = tmp_path / f"{uuid.uuid4().hex}_{name}{ext}"
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.header.set_xyzt_units(units)
    nib.save(img, str(path))
    return path.read_bytes()


def _test_tumor_runner(
    modality_paths: dict[str, Path],
    artifact_dir: Path,
    ground_truth_path: Path | None = None,
) -> dict[str, Any]:
    """Geometry-faithful tumor runner for end-to-end backend testing without PyTorch/MONAI."""
    first_img = nib.load(str(next(iter(modality_paths.values()))))
    affine = np.asarray(first_img.affine, dtype=np.float64)
    shape = first_img.shape[:3]

    label_map = np.zeros(shape, dtype=np.uint8)
    label_map[1:4, 1:4, 1:3] = 2  # Edema
    label_map[2:4, 2:4, 1:3] = 1  # NCR/NET
    label_map[3, 3, 1:3] = 4      # Enhancing
    regions = brats_label_to_regions(label_map) > 0.5

    artifact_dir.mkdir(parents=True, exist_ok=True)
    mask_path = artifact_dir / "tumor_brats_mask.nii.gz"
    regions_path = artifact_dir / "tumor_wt_tc_et.nii.gz"
    save_brats_nifti_mask(label_map, first_img, mask_path, dtype=np.uint8)
    save_brats_nifti_mask(np.moveaxis(regions.astype(np.uint8), 0, -1), first_img, regions_path, dtype=np.uint8)

    volumes = calculate_tumor_volumes(regions, affine)
    metrics = None
    if ground_truth_path is not None:
        gt_data = np.asanyarray(nib.load(str(ground_truth_path)).dataobj)
        gt_regions = brats_label_to_regions(gt_data) > 0.5
        spacing = tuple(float(v) for v in np.linalg.norm(affine[:3, :3], axis=0))
        metrics = tumor_region_metrics(regions, gt_regions, spacing_mm=spacing)

    return {
        "model_version": "test-brats-3d",
        "warnings": [],
        "artifacts": {
            "tumor_mask": mask_path.name,
            "tumor_regions_wt_tc_et": regions_path.name,
        },
        "metrics": metrics,
        "results": {
            "tumor_detected": volumes["tumor_detected"],
            "total_volume_cm3": volumes["total_volume_cm3"],
            "hierarchical_volumes_cm3": volumes["hierarchical_volumes_cm3"],
            "disjoint_volumes_cm3": volumes["disjoint_volumes_cm3"],
            "voxel_spacing_mm": volumes["voxel_spacing_mm"],
            "voxel_volume_mm3": volumes["voxel_volume_mm3"],
            "centroid_world_mm": volumes["centroid_world_mm"],
        },
    }


def _test_anatomy_runner(t1_path: Path, artifact_dir: Path) -> dict[str, Any]:
    """Geometry-faithful anatomy runner for end-to-end backend testing without PyTorch/MONAI."""
    src_img = nib.load(str(t1_path))
    affine = np.asarray(src_img.affine, dtype=np.float64)
    mask = np.zeros(src_img.shape[:3], dtype=np.int16)
    mask[1:3, 1:3, 1:3] = 17  # Left hippocampus
    artifact_dir.mkdir(parents=True, exist_ok=True)
    mask_path = artifact_dir / "anatomy_mask.nii.gz"
    save_source_space_mask(mask, src_img, mask_path)
    summary = structure_volume_summary(mask, affine)
    return {
        "model_version": "test-anatomy-3d",
        "warnings": [],
        "artifacts": {"anatomy_mask": mask_path.name},
        "results": {
            "detected_structure_count": len(summary),
            "total_segmented_volume_cm3": round(sum(v["volume_mm3"] for v in summary.values()) / 1000.0, 4),
            "structures": summary,
        },
    }


@pytest.fixture()
def backend(tmp_path: Path):
    db_file = tmp_path / "test_backend.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    with SessionLocal() as db:
        key_a = ApiKey(
            name="owner-a",
            key_hash=hashlib.sha256(b"key-a").hexdigest(),
            is_active=True,
        )
        key_b = ApiKey(
            name="owner-b",
            key_hash=hashlib.sha256(b"key-b").hexdigest(),
            is_active=True,
        )
        db.add_all([key_a, key_b])
        db.commit()

    def get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def require_api_key(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        db=Depends(get_db),
    ) -> ApiKey:
        if not x_api_key:
            raise HTTPException(status_code=401, detail="Missing X-API-Key header.")
        digest = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
        api_key = db.scalar(select(ApiKey).where(ApiKey.key_hash == digest))
        if api_key is None:
            raise HTTPException(status_code=403, detail="Invalid API key.")
        return api_key

    storage_root = tmp_path / "storage"
    app = FastAPI()
    app.include_router(
        create_volumetric_router(
            require_api_key=require_api_key,
            get_db=get_db,
            session_factory_getter=lambda: SessionLocal,
            storage_root=storage_root,
            cleanup_inputs_after_analysis=True,
            tumor_runner=_test_tumor_runner,
            anatomy_runner=_test_anatomy_runner,
        )
    )
    client = TestClient(app)
    yield client, storage_root, engine
    engine.dispose()


def test_modality_detection_and_filename_sanitization() -> None:
    assert detect_modality_from_filename("BraTS20_001_t1ce.nii.gz") == "T1ce"
    assert detect_modality_from_filename("sub-01_ses-01_T1gd.nii.gz") == "T1ce"
    assert detect_modality_from_filename("sub-01_T1w.nii.gz") == "T1"
    assert detect_modality_from_filename("case01_t2.nii") == "T2"
    assert detect_modality_from_filename("case01_FLAIR.nii.gz") == "FLAIR"
    assert detect_modality_from_filename("case01_t1_t2.nii.gz") is None  # ambiguous
    assert detect_modality_from_filename("scan.nii.gz") is None
    assert sanitize_filename("../../evil/scan$.nii.gz") == "scan_.nii.gz"
    with pytest.raises(MedicalValidationError):
        validate_nifti_extension("malware.exe")


def test_nifti_content_validation_rejects_spoofed_files(tmp_path: Path) -> None:
    fake_gz = tmp_path / "fake.nii.gz"
    fake_gz.write_bytes(b"not really gzip data at all")
    with pytest.raises(MedicalValidationError, match="gzip"):
        validate_nifti_file_contents(fake_gz, ".nii.gz")

    fake_nii = tmp_path / "fake.nii"
    fake_nii.write_bytes(b"X" * 400)
    with pytest.raises(MedicalValidationError, match="NIfTI"):
        validate_nifti_file_contents(fake_nii, ".nii")


def test_full_upload_analyze_results_download_history_and_delete(backend, tmp_path: Path) -> None:
    client, storage_root, _ = backend
    headers_a = {"X-API-Key": "key-a"}
    headers_b = {"X-API-Key": "key-b"}

    affine = np.array([
        [-0.8, 0.0, 0.0, 12.0],
        [0.0, 0.9, 0.0, -8.0],
        [0.0, 0.0, 1.5, 4.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    shape = (8, 8, 6)
    rng = np.random.default_rng(1)
    vol_bytes = {
        m: _make_nifti_bytes(rng.uniform(1, 100, shape).astype(np.float32), affine, tmp_path=tmp_path, name=m)
        for m in ("T1", "T1ce", "T2", "FLAIR")
    }
    gt = np.zeros(shape, dtype=np.uint8)
    gt[1:4, 1:4, 1:3] = 2
    gt[2:4, 2:4, 1:3] = 1
    gt[3, 3, 1:3] = 4
    gt_bytes = _make_nifti_bytes(gt, affine, tmp_path=tmp_path, name="gt")

    # 1. Public models status endpoint reports model scope and data readiness
    status_resp = client.get("/api/v1/models/status")
    assert status_resp.status_code == 200
    status_payload = status_resp.json()
    assert status_payload["models"]["ich_ct"]["required_modalities"] == ["CT"]
    assert status_payload["readiness"] is not None
    assert "tumor_3d" in status_payload["readiness"]["models"]
    assert "multi-subject" in " ".join(status_payload["readiness"]["models"]["anatomy_3d"]["blockers"])

    # 2. Upload via generic filenames (auto modality detection) + ground truth
    upload_resp = client.post(
        "/api/v1/uploads",
        headers=headers_a,
        data={"patient_ref": "anon-001"},
        files=[
            ("files", ("sub01_T1.nii.gz", vol_bytes["T1"], "application/gzip")),
            ("files", ("sub01_T1ce.nii.gz", vol_bytes["T1ce"], "application/gzip")),
            ("files", ("sub01_T2.nii.gz", vol_bytes["T2"], "application/gzip")),
            ("files", ("sub01_FLAIR.nii.gz", vol_bytes["FLAIR"], "application/gzip")),
            ("ground_truth", ("sub01_seg.nii.gz", gt_bytes, "application/gzip")),
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text
    uploaded = upload_resp.json()
    analysis_id = uploaded["analysis_id"]
    assert uploaded["status"] == "uploaded"
    assert uploaded["modalities_provided"] == ["T1", "T1ce", "T2", "FLAIR"]
    assert uploaded["geometry"]["axis_codes"] == ["L", "A", "S"]

    # 3. Trigger both tumour + anatomy segmentation (queued for the background worker)
    run_resp = client.post(f"/api/v1/analyses/{analysis_id}/run?task=both", headers=headers_a)
    assert run_resp.status_code == 202, run_resp.text
    assert run_resp.json()["status"] in {"queued", "processing", "completed"}

    # 4. Wait for the background worker, then retrieve full structured results
    deadline = time.monotonic() + 10
    while True:
        status_resp = client.get(f"/api/v1/analyses/{analysis_id}", headers=headers_a)
        assert status_resp.status_code == 200, status_resp.text
        current_status = status_resp.json()["status"]
        if current_status in {"completed", "failed"}:
            break
        assert time.monotonic() < deadline, f"analysis stayed {current_status}"
        time.sleep(0.05)
    assert current_status == "completed", status_resp.text
    res_resp = client.get(f"/api/v1/analyses/{analysis_id}/results", headers=headers_a)
    assert res_resp.status_code == 200, res_resp.text
    results = res_resp.json()
    assert results["status"] == "completed"
    assert results["tumor_results"]["tumor_detected"] is True
    assert results["tumor_results"]["total_volume_cm3"] > 0
    assert results["anatomy_results"]["detected_structure_count"] == 1
    assert results["metrics_vs_ground_truth"]["macro_dice"] == pytest.approx(1.0)
    assert "tumor_mask" in results["artifacts"]
    assert "anatomy_mask" in results["artifacts"]
    assert "clinical_status" in results

    # Raw staged inputs were securely cleaned up after completion
    assert not (storage_root / analysis_id / "inputs").exists()

    # 5. Cross-owner isolation (key-b cannot read or download key-a's analysis)
    assert client.get(f"/api/v1/analyses/{analysis_id}", headers=headers_b).status_code == 404
    assert client.get(results["artifacts"]["tumor_mask"], headers=headers_b).status_code == 404

    # 6. Download generated mask and verify spatial metadata preservation
    dl_resp = client.get(results["artifacts"]["tumor_mask"], headers=headers_a)
    assert dl_resp.status_code == 200
    assert dl_resp.headers["x-content-type-options"] == "nosniff"
    saved_mask_path = tmp_path / "downloaded_tumor.nii.gz"
    saved_mask_path.write_bytes(dl_resp.content)
    reloaded = nib.load(str(saved_mask_path))
    assert reloaded.shape == shape
    assert np.allclose(reloaded.affine, affine, atol=1e-4)
    assert reloaded.header.get_xyzt_units()[0] == "mm"

    # 7. Path traversal blocked
    assert client.get(f"/api/v1/analyses/{analysis_id}/artifacts/..%2F..%2Fsecret", headers=headers_a).status_code in {400, 404}

    # 8. History endpoint lists the analysis
    hist = client.get("/api/v1/analyses?task=both&status=completed", headers=headers_a)
    assert hist.status_code == 200
    assert hist.json()["total"] == 1
    assert hist.json()["items"][0]["analysis_id"] == analysis_id

    # 9. Delete removes DB record and disk artifacts
    assert client.delete(f"/api/v1/analyses/{analysis_id}", headers=headers_a).status_code == 204
    assert client.get(f"/api/v1/analyses/{analysis_id}", headers=headers_a).status_code == 404
    assert not (storage_root / analysis_id).exists()


def test_single_step_wait_mode_and_validation_rejections(backend, tmp_path: Path) -> None:
    client, storage_root, _ = backend
    headers = {"X-API-Key": "key-a"}
    affine = np.eye(4, dtype=np.float64)
    data = np.arange(8 * 8 * 8, dtype=np.float32).reshape((8, 8, 8)) + 1.0
    t1_bytes = _make_nifti_bytes(data, affine, tmp_path=tmp_path, name="t1")

    # Wrong extension -> 415 and no leftover storage
    bad_ext = client.post(
        "/api/v1/uploads",
        headers=headers,
        files={"t1": ("bad.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 415

    # Missing T1 for anatomy task -> 400
    t2_only = client.post(
        "/api/v1/analyze-nifti?wait=true",
        headers=headers,
        data={"task": "anatomy"},
        files={"t2": ("sub_T2.nii.gz", t1_bytes, "application/gzip")},
    )
    assert t2_only.status_code == 400

    # Misaligned modalities -> 400
    shifted = np.eye(4, dtype=np.float64)
    shifted[0, 3] = 5.0
    t2_shifted = _make_nifti_bytes(data, shifted, tmp_path=tmp_path, name="t2_shift")
    misaligned = client.post(
        "/api/v1/uploads",
        headers=headers,
        files={
            "t1": ("t1.nii.gz", t1_bytes, "application/gzip"),
            "t2": ("t2.nii.gz", t2_shifted, "application/gzip"),
        },
    )
    assert misaligned.status_code == 400
    assert "Co-register" in misaligned.json()["detail"]

    # Single-step synchronous wait=true succeeds and preserves event loop thread safety
    sync_resp = client.post(
        "/api/v1/analyze-nifti?wait=true",
        headers=headers,
        data={"task": "anatomy", "patient_ref": "anon-002"},
        files={"t1": ("sub_T1.nii.gz", t1_bytes, "application/gzip")},
    )
    assert sync_resp.status_code == 200, sync_resp.text
    assert sync_resp.json()["status"] == "completed"
    assert sync_resp.json()["anatomy_results"]["detected_structure_count"] == 1


def test_failed_uploads_require_auth_and_return_user_facing_messages(backend, tmp_path: Path) -> None:
    client, storage_root, _ = backend
    affine = np.eye(4, dtype=np.float64)
    data = np.arange(8 * 8 * 8, dtype=np.float32).reshape((8, 8, 8)) + 1.0
    valid = _make_nifti_bytes(data, affine, tmp_path=tmp_path, name="t1")

    missing_key = client.post(
        "/api/v1/uploads",
        files={"t1": ("T1.nii.gz", valid, "application/gzip")},
    )
    assert missing_key.status_code == 401
    assert missing_key.json()["detail"] == "Missing X-API-Key header."

    invalid_key = client.post(
        "/api/v1/uploads",
        headers={"X-API-Key": "not-a-real-key"},
        files={"t1": ("T1.nii.gz", valid, "application/gzip")},
    )
    assert invalid_key.status_code == 403
    assert invalid_key.json()["detail"] == "Invalid API key."

    headers = {"X-API-Key": "key-a"}
    bad_extension = client.post(
        "/api/v1/uploads",
        headers=headers,
        files={"t1": ("notes.txt", b"not a scan", "text/plain")},
    )
    assert bad_extension.status_code == 415
    assert "NIfTI" in bad_extension.json()["detail"]

    corrupt_scan = client.post(
        "/api/v1/uploads",
        headers=headers,
        files={"t1": ("T1.nii.gz", b"not a gzip or nifti file", "application/gzip")},
    )
    assert corrupt_scan.status_code == 400
    assert "gzip" in corrupt_scan.json()["detail"]

    assert not storage_root.exists() or list(storage_root.iterdir()) == []


def test_legacy_pixel_measurement_summary_has_no_physical_values() -> None:
    from models import legacy_measurement_summary

    analysis = SimpleNamespace(
        id=uuid.uuid4(),
        created_at=datetime.now(timezone.utc),
        patient_ref="anon-pixels",
        slice_count=3,
        tumor_detected=True,
        confidence=0.75,
        measurement_type="pixels",
        physical_measurements_available=False,
        volume_cm3=0.0,
        volume_breakdown={"Necrotic core": 12, "Edema": 20, "Enhancing": 8},
        dice=None,
        tumor_centroid=None,
        model_version="test-2d",
    )
    summary = legacy_measurement_summary(analysis)

    assert summary["measurement_type"] == "pixels"
    assert summary["physical_measurements_available"] is False
    assert summary["tumor_pixel_count"] == 40
    assert summary["tumor_pixel_breakdown"]["Edema"] == 20
    assert summary["volume_cm3"] is None
    assert summary["volume_breakdown_cm3"] is None


def test_ct_upload_to_scene_and_results(backend, tmp_path, monkeypatch):
    import segmentation_service as service
    import instance_ct_segmentation as ct_model

    client, _, _ = backend
    checkpoint = tmp_path / "test-checkpoint.pt"
    checkpoint.touch()
    monkeypatch.setattr(service, "MODEL_ICH_PATH", checkpoint)
    config = {
        "preprocessing": {"target_spacing_mm": [0.45, 0.45, 5.0],
                          "window": {"center_hu": 40, "width_hu": 80}},
        "label_metadata": {"threshold": 0.5}, "training": {"patch_size": [16, 16, 16]},
    }
    monkeypatch.setattr(service, "_load_ich_model", lambda: (None, config, "cpu"))

    def predict(model, volume, patch, device, threshold):
        mask = np.zeros(volume.shape, dtype=np.uint8)
        mask[2:7, 2:7, 1:4] = 1
        return mask.astype(np.float32), mask

    monkeypatch.setattr(ct_model, "predict_volume", predict)
    affine = np.diag([0.45, 0.45, 5.0, 1.0])
    scan = np.full((12, 12, 6), 40, dtype=np.float32)
    scan[0, 0, 0], scan[0, 0, 1] = -1000, 100
    payload = _make_nifti_bytes(scan, affine, tmp_path=tmp_path)
    headers = {"X-API-Key": "key-a"}
    missing = client.post("/api/v1/uploads", headers=headers, files={"ct": ("ct.nii.gz", payload)})
    assert missing.status_code == 400
    response = client.post("/api/v1/analyze-nifti?wait=true", headers=headers,
                           data={"task": "ich", "ct_hu_confirmed": "true"},
                           files={"ct": ("ct.nii.gz", payload)})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["ich_results"]["volume_cm3"] > 0
    scene = client.get(f"/api/v1/analyses/{result['analysis_id']}/scene", headers=headers)
    assert scene.status_code == 200
    assert scene.json()["structures"][0]["category"] == "hemorrhage"
    mesh = client.get(scene.json()["structures"][0]["mesh_url"], headers=headers)
    assert mesh.status_code == 200 and mesh.content[:4] == b"glTF"
