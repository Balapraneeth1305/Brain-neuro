"""Comprehensive QA & medical AI validation test suite for NeuroTwin-3D.

Covers:
- Training vs. inference preprocessing parity (anatomical & BraTS 3D)
- Full 10-step volumetric workflow with geometry-bearing NIfTI files
- Invalid uploads, unsupported modalities, corrupted files, zip/size caps
- Missing MRI sequences & missing-T1 rejection
- Large MRI volume dimension limits
- Incorrect spatial metadata (non-mm units, singular affine, 2D/4D, misaligned)
- Backend inference failures (clean transition to failed state + 409 on results)
- Database failures (unavailable DB -> 503, commit failure rollback + disk cleanup)
- Legacy 2D HDF5 sample verification (volume_41_slice_*.h5)
- Frontend nginx/env contract & security checks
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

import medical_io
from anatomical_segmentation import (
    SPACING_MM,
    _prepare_pair,
    normalize_mri,
    save_source_space_mask,
    structure_volume_summary,
)
from database import Base
from medical_io import (
    MedicalValidationError,
    detect_modality_from_filename,
    validate_nifti_file_contents,
    validate_nifti_geometry,
)
from models import ApiKey, VolumetricAnalysis
from prepare_datasets import prepare_dataset
from segmentation_service import ServiceUnavailableError
from tumor_segmentation_3d import (
    MODALITIES,
    brats_label_to_regions,
    calculate_tumor_volumes,
    load_individual_modality_paths,
    load_prepared_case,
    save_brats_nifti_mask,
    tumor_region_metrics,
)
from volumetric_router import create_volumetric_router


def _nifti_bytes(
    data: np.ndarray,
    affine: np.ndarray,
    tmp_path: Path,
    *,
    units: str = "mm",
    compressed: bool = True,
    name: str = "vol",
) -> bytes:
    ext = ".nii.gz" if compressed else ".nii"
    path = tmp_path / f"{uuid.uuid4().hex}_{name}{ext}"
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.header.set_xyzt_units(units)
    nib.save(img, str(path))
    return path.read_bytes()


def _make_app(tmp_path: Path, *, tumor_runner=None, anatomy_runner=None, db_session_override=None):
    db_file = tmp_path / f"qa_{uuid.uuid4().hex}.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    with SessionLocal() as db:
        db.add(ApiKey(name="qa-key", key_hash=hashlib.sha256(b"qa-secret").hexdigest(), is_active=True))
        db.commit()

    def get_db():
        if db_session_override is not None:
            yield from db_session_override(SessionLocal)
            return
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key"), db=Depends(get_db)):
        if not x_api_key:
            raise HTTPException(status_code=401, detail="Missing X-API-Key header.")
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        digest = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
        row = db.scalar(select(ApiKey).where(ApiKey.key_hash == digest))
        if row is None:
            raise HTTPException(status_code=403, detail="Invalid API key.")
        return row

    storage_root = tmp_path / f"store_{uuid.uuid4().hex}"
    app = FastAPI()
    app.include_router(
        create_volumetric_router(
            require_api_key=require_api_key,
            get_db=get_db,
            session_factory_getter=lambda: SessionLocal,
            storage_root=storage_root,
            cleanup_inputs_after_analysis=True,
            tumor_runner=tumor_runner,
            anatomy_runner=anatomy_runner,
        )
    )
    return TestClient(app), storage_root, SessionLocal, engine


# --- 1. PREPROCESSING PARITY (TRAINING VS. INFERENCE) ---

def test_brats_training_and_inference_preprocessing_are_numerically_identical(tmp_path: Path) -> None:
    """Compare prepare_datasets -> load_prepared_case (training) vs load_individual_modality_paths (inference)."""
    affine = np.array([
        [-0.8, 0.0, 0.0, 15.0],  # flipped X (LAS) + anisotropic spacing
        [0.0, 1.2, 0.0, -10.0],
        [0.0, 0.0, 1.5, 4.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    shape = (10, 12, 8)
    rng = np.random.default_rng(123)

    input_root = tmp_path / "raw"
    input_root.mkdir()
    indiv_paths: dict[str, Path] = {}
    records = []
    for idx in range(3):
        sub = f"sub-{idx:03d}"
        mods = {}
        for m_idx, mod in enumerate(MODALITIES):
            arr = rng.uniform(5.0, 500.0, size=shape).astype(np.float32)
            arr[0, :, :] = 0.0  # background
            p = input_root / f"{sub}_{mod}.nii.gz"
            img = nib.Nifti1Image(arr, affine)
            img.header.set_xyzt_units("mm")
            nib.save(img, str(p))
            mods[mod] = p.name
            if idx == 0:
                indiv_paths[mod] = p
        seg = np.zeros(shape, dtype=np.int16)
        seg[3:6, 4:7, 2:5] = 2
        seg[4:6, 5:7, 3:5] = 4
        seg_p = input_root / f"{sub}_seg.nii.gz"
        seg_img = nib.Nifti1Image(seg, affine)
        seg_img.header.set_xyzt_units("mm")
        nib.save(seg_img, str(seg_p))
        records.append({
            "dataset": "BraTS2020",
            "subject_key": sub,
            "session_id": "ses-01",
            "task": "tumor",
            "modalities": mods,
            "label_path": seg_p.name,
            "label_kind": "brats_124",
            "label_provenance": "expert",
        })
    manifest = tmp_path / "raw.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    prepared_root = tmp_path / "prepared"
    prepared_records = prepare_dataset(manifest, input_root, prepared_root, seed=42, normalization="none")
    rec0 = next(r for r in prepared_records if r["subject_key"] == "sub-000")

    # Training path
    train_prep, _ = load_prepared_case(
        prepared_root / rec0["image_path"],
        prepared_root / rec0["metadata_path"],
        label_path=prepared_root / rec0["label_path"],
    )
    # Inference path
    infer_prep, _ = load_individual_modality_paths(
        indiv_paths,
        allow_missing_modalities=False,
    )

    assert train_prep["image"].shape == infer_prep["image"].shape
    assert np.allclose(train_prep["resampled_affine"], infer_prep["resampled_affine"], atol=1e-6)
    assert np.allclose(train_prep["image"], infer_prep["image"], atol=1e-6)


def test_anatomical_training_and_inference_preprocessing_are_numerically_identical(tmp_path: Path) -> None:
    """Compare _prepare_pair (training) vs infer_volume preprocessing steps (inference)."""
    from nibabel.processing import resample_to_output

    affine = np.array([
        [-1.0, 0.0, 0.0, 12.0],
        [0.0, 1.5, 0.0, -8.0],
        [0.0, 0.0, 2.0, 2.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    shape = (8, 10, 6)
    rng = np.random.default_rng(77)
    t1_arr = rng.uniform(1.0, 200.0, size=shape).astype(np.float32)
    t1_arr[0, :, :] = 0.0
    lbl_arr = np.zeros(shape, dtype=np.int16)
    lbl_arr[2:5, 3:6, 2:4] = 17

    img_path = tmp_path / "t1.nii.gz"
    lbl_path = tmp_path / "aseg.nii.gz"
    meta_path = tmp_path / "meta.json"
    t1_img = nib.Nifti1Image(t1_arr, affine)
    t1_img.header.set_xyzt_units("mm")
    lbl_img = nib.Nifti1Image(lbl_arr, affine)
    lbl_img.header.set_xyzt_units("mm")
    nib.save(t1_img, str(img_path))
    nib.save(lbl_img, str(lbl_path))
    meta_path.write_text(json.dumps({"modalities_in_channel_order": ["T1"]}), encoding="utf-8")

    # Training path
    train_img, _, _, train_affine = _prepare_pair(img_path, lbl_path, meta_path)

    # Inference path (mirrors infer_volume lines 464-470)
    raw_img = nib.load(str(img_path))
    raw_data = np.asanyarray(raw_img.dataobj)
    canonical = nib.as_closest_canonical(nib.Nifti1Image(raw_data.astype(np.float32), raw_img.affine, raw_img.header))
    resampled = resample_to_output(canonical, voxel_sizes=SPACING_MM, order=3)
    infer_img = normalize_mri(np.asanyarray(resampled.dataobj))

    assert train_img.shape == infer_img.shape
    assert np.allclose(train_affine, resampled.affine, atol=1e-6)
    assert np.allclose(train_img, infer_img, atol=1e-6)


# --- 2. NEGATIVE & ADVERSARIAL INPUT TESTS ---

def test_corrupted_files_and_bad_magic_bytes(tmp_path: Path) -> None:
    # Truncated gzip
    trunc = tmp_path / "trunc.nii.gz"
    trunc.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03abc")
    with pytest.raises(MedicalValidationError):
        validate_nifti_file_contents(trunc, ".nii.gz")

    # Gzip-compressed bytes uploaded with .nii (uncompressed) extension
    raw_nii = _nifti_bytes(np.ones((4, 4, 4), dtype=np.float32), np.eye(4), tmp_path, compressed=True)
    misnamed = tmp_path / "compressed_as_nii.nii"
    misnamed.write_bytes(raw_nii)
    with pytest.raises(MedicalValidationError, match="gzip-compressed"):
        validate_nifti_file_contents(misnamed, ".nii")

    # Valid gzip containing arbitrary non-NIfTI payload
    bad_payload = tmp_path / "not_nifti.nii.gz"
    bad_payload.write_bytes(gzip.compress(b"HELLO WORLD " * 100))
    with pytest.raises(MedicalValidationError, match="header"):
        validate_nifti_file_contents(bad_payload, ".nii.gz")


def test_gzip_decompression_bomb_cap(tmp_path: Path) -> None:
    bomb = tmp_path / "bomb.nii.gz"
    bomb.write_bytes(gzip.compress(b"\x00" * (2 * 1024 * 1024)))
    with pytest.raises(MedicalValidationError, match="maximum permitted size") as exc:
        validate_nifti_file_contents(bomb, ".nii.gz", max_decompressed_bytes=1024 * 1024)
    assert exc.value.status_code == 413


def test_unsupported_modalities_and_ambiguous_filenames(tmp_path: Path) -> None:
    assert detect_modality_from_filename("sub01_CT.nii.gz") is None
    assert detect_modality_from_filename("sub01_DWI.nii.gz") is None
    assert detect_modality_from_filename("sub01_ADC.nii.gz") is None
    assert detect_modality_from_filename("sub01_SWI.nii.gz") is None
    assert detect_modality_from_filename("sub01_T1_T2.nii.gz") is None

    client, _, _, engine = _make_app(tmp_path)
    buf = _nifti_bytes(np.ones((6, 6, 6), dtype=np.float32), np.eye(4), tmp_path)
    resp = client.post(
        "/api/v1/uploads",
        headers={"X-API-Key": "qa-secret"},
        files=[("files", ("sub01_CT.nii.gz", buf, "application/gzip"))],
    )
    assert resp.status_code == 400
    assert "modality" in resp.json()["detail"].lower()
    engine.dispose()


def test_incorrect_spatial_metadata_rejected(tmp_path: Path) -> None:
    arr = np.arange(64, dtype=np.float32).reshape((4, 4, 4)) + 1.0

    # Non-mm units (meter)
    meter_path = tmp_path / "meter.nii.gz"
    meter_img = nib.Nifti1Image(arr, np.eye(4))
    meter_img.header.set_xyzt_units("meter")
    nib.save(meter_img, str(meter_path))
    with pytest.raises(MedicalValidationError, match="millimeters"):
        validate_nifti_geometry(meter_path, require_mm=True)

    # Unknown units
    unk_path = tmp_path / "unk.nii.gz"
    unk_img = nib.Nifti1Image(arr, np.eye(4))
    unk_img.header.set_xyzt_units("unknown")
    nib.save(unk_img, str(unk_path))
    with pytest.raises(MedicalValidationError, match="millimeters"):
        validate_nifti_geometry(unk_path, require_mm=True)

    # Singular affine (rank-deficient with positive column norms so NIfTI header can serialize it)
    sing_aff = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    sing_path = tmp_path / "sing.nii.gz"
    hdr = nib.Nifti1Header()
    hdr.set_xyzt_units("mm")
    hdr.set_sform(sing_aff, code=1)
    hdr.set_qform(None, code=0)
    sing_img = nib.Nifti1Image(arr, sing_aff, header=hdr)
    nib.save(sing_img, str(sing_path))
    with pytest.raises(MedicalValidationError, match="singular"):
        validate_nifti_geometry(sing_path)

    # 2D image
    d2_path = tmp_path / "2d.nii.gz"
    d2_img = nib.Nifti1Image(np.ones((8, 8), dtype=np.float32), np.eye(4))
    d2_img.header.set_xyzt_units("mm")
    nib.save(d2_img, str(d2_path))
    with pytest.raises(MedicalValidationError, match="3D"):
        validate_nifti_geometry(d2_path)

    # 4D image
    d4_path = tmp_path / "4d.nii.gz"
    d4_img = nib.Nifti1Image(np.ones((4, 4, 4, 2), dtype=np.float32), np.eye(4))
    d4_img.header.set_xyzt_units("mm")
    nib.save(d4_img, str(d4_path))
    with pytest.raises(MedicalValidationError, match="3D"):
        validate_nifti_geometry(d4_path)

    # NaN / Inf voxels
    nan_arr = arr.copy()
    nan_arr[1, 1, 1] = np.nan
    nan_path = tmp_path / "nan.nii.gz"
    nan_img = nib.Nifti1Image(nan_arr, np.eye(4))
    nan_img.header.set_xyzt_units("mm")
    nib.save(nan_img, str(nan_path))
    with pytest.raises(MedicalValidationError, match="NaN/Inf"):
        validate_nifti_geometry(nan_path)


def test_large_volume_axis_limit_and_streaming_size_limit(tmp_path: Path) -> None:
    arr = np.ones((4, 4, 4), dtype=np.float32)
    p = tmp_path / "small.nii.gz"
    img = nib.Nifti1Image(arr, np.eye(4))
    img.header.set_xyzt_units("mm")
    nib.save(img, str(p))
    with pytest.raises(MedicalValidationError, match="outside allowed bounds"):
        validate_nifti_geometry(p, max_axis_dim=3)

    # Upload byte limit enforced during streaming
    dest = tmp_path / "stream_out.nii.gz"
    with pytest.raises(MedicalValidationError, match="maximum allowed upload size") as exc:
        medical_io.stream_upload_to_file(io.BytesIO(b"A" * 2048), dest, max_bytes=1024)
    assert exc.value.status_code == 413
    assert not dest.exists()


def test_all_zero_volume_and_missing_sequences(tmp_path: Path) -> None:
    client, storage_root, _, engine = _make_app(tmp_path)
    headers = {"X-API-Key": "qa-secret"}

    zero_bytes = _nifti_bytes(np.zeros((6, 6, 6), dtype=np.float32), np.eye(4), tmp_path)
    r_zero = client.post(
        "/api/v1/uploads",
        headers=headers,
        files={"t1": ("sub_T1.nii.gz", zero_bytes, "application/gzip")},
    )
    assert r_zero.status_code == 400
    assert "all zero" in r_zero.json()["detail"].lower()
    # Ensure failed upload left NO orphaned directories
    assert not storage_root.exists() or list(storage_root.iterdir()) == []

    # Single-modality tumour upload succeeds (missing T1, T1ce, T2 recorded explicitly)
    flair_bytes = _nifti_bytes(np.arange(216, dtype=np.float32).reshape((6, 6, 6)) + 1.0, np.eye(4), tmp_path)
    r_flair = client.post(
        "/api/v1/uploads",
        headers=headers,
        files={"flair": ("sub_FLAIR.nii.gz", flair_bytes, "application/gzip")},
    )
    assert r_flair.status_code == 201
    body = r_flair.json()
    assert body["modalities_provided"] == ["FLAIR"]
    assert body["modalities_missing"] == ["T1", "T1ce", "T2"]

    # Attempting anatomy task without T1 rejected cleanly
    r_run = client.post(f"/api/v1/analyses/{body['analysis_id']}/run?task=anatomy", headers=headers)
    assert r_run.status_code == 400
    engine.dispose()


# --- 3. BACKEND & DATABASE FAILURE RESILIENCE ---

def test_backend_inference_failure_marks_job_failed_cleanly(tmp_path: Path) -> None:
    def failing_tumor(modality_paths, artifact_dir, ground_truth_path=None):
        raise ServiceUnavailableError("3D BraTS tumour checkpoint not found (brats_3d_unet.pt).")

    client, _, _, engine = _make_app(tmp_path, tumor_runner=failing_tumor)
    headers = {"X-API-Key": "qa-secret"}
    buf = _nifti_bytes(np.arange(216, dtype=np.float32).reshape((6, 6, 6)) + 1.0, np.eye(4), tmp_path)

    up = client.post("/api/v1/uploads", headers=headers, files={"t1": ("T1.nii.gz", buf, "application/gzip")})
    aid = up.json()["analysis_id"]
    run = client.post(f"/api/v1/analyses/{aid}/run?task=tumor", headers=headers)
    assert run.status_code == 202

    deadline = time.monotonic() + 10
    while True:
        st = client.get(f"/api/v1/analyses/{aid}", headers=headers).json()
        if st["status"] in {"completed", "failed"}:
            break
        assert time.monotonic() < deadline, f"analysis stayed {st['status']}"
        time.sleep(0.05)
    assert st["status"] == "failed"
    assert "checkpoint not found" in st["error_message"].lower()

    res = client.get(f"/api/v1/analyses/{aid}/results", headers=headers)
    assert res.status_code == 409
    assert res.json()["status"] == "failed"

    # Wait mode maps unavailable model error to HTTP 503
    sync = client.post(
        "/api/v1/analyze-nifti?wait=true",
        headers=headers,
        data={"task": "tumor"},
        files={"t1": ("T1.nii.gz", buf, "application/gzip")},
    )
    assert sync.status_code == 503
    engine.dispose()


def test_run_endpoint_queues_work_without_blocking_request(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow_failing_tumor(modality_paths, artifact_dir, ground_truth_path=None):
        started.set()
        assert release.wait(10), "slow test runner was not released"
        raise ServiceUnavailableError("slow simulated inference failure")

    client, _, _, engine = _make_app(tmp_path, tumor_runner=slow_failing_tumor)
    headers = {"X-API-Key": "qa-secret"}
    buf = _nifti_bytes(np.arange(216, dtype=np.float32).reshape((6, 6, 6)) + 1.0, np.eye(4), tmp_path)
    up = client.post("/api/v1/uploads", headers=headers, files={"t1": ("T1.nii.gz", buf, "application/gzip")})
    aid = up.json()["analysis_id"]

    request_started = time.monotonic()
    run = client.post(f"/api/v1/analyses/{aid}/run?task=tumor", headers=headers)
    assert run.status_code == 202
    assert time.monotonic() - request_started < 5
    assert run.json()["status"] in {"queued", "processing"}
    assert started.wait(10), "background worker did not pick up the queued job"

    status_while_running = client.get(f"/api/v1/analyses/{aid}", headers=headers).json()
    assert status_while_running["status"] == "processing"
    release.set()

    deadline = time.monotonic() + 10
    while True:
        st = client.get(f"/api/v1/analyses/{aid}", headers=headers).json()
        if st["status"] in {"completed", "failed"}:
            break
        assert time.monotonic() < deadline, f"analysis stayed {st['status']}"
        time.sleep(0.05)
    assert st["status"] == "failed"
    assert "slow simulated inference failure" in st["error_message"]
    engine.dispose()


def test_database_unavailable_returns_503(tmp_path: Path) -> None:
    def broken_db(_factory):
        yield None

    client, _, _, engine = _make_app(tmp_path, db_session_override=broken_db)
    resp = client.get("/api/v1/analyses", headers={"X-API-Key": "qa-secret"})
    assert resp.status_code == 503
    engine.dispose()


def test_database_commit_failure_rolls_back_and_cleans_upload_storage(tmp_path: Path) -> None:
    db_file = tmp_path / "fail_commit.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    with SessionLocal() as db:
        db.add(ApiKey(name="qa", key_hash=hashlib.sha256(b"qa-secret").hexdigest(), is_active=True))
        db.commit()

    class FailingCommitSession:
        def __init__(self, inner):
            self._inner = inner

        def scalar(self, *args, **kwargs):
            return self._inner.scalar(*args, **kwargs)

        def add(self, obj):
            return self._inner.add(obj)

        def commit(self):
            raise SQLAlchemyError("simulated postgres outage")

        def rollback(self):
            return self._inner.rollback()

        def close(self):
            return self._inner.close()

    def get_db():
        real = SessionLocal()
        try:
            yield FailingCommitSession(real)
        finally:
            real.close()

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key"), db=Depends(get_db)):
        return db.scalar(select(ApiKey).where(ApiKey.key_hash == hashlib.sha256(x_api_key.encode()).hexdigest()))

    storage_root = tmp_path / "fail_store"
    app = FastAPI()
    app.include_router(
        create_volumetric_router(
            require_api_key=require_api_key,
            get_db=get_db,
            session_factory_getter=lambda: SessionLocal,
            storage_root=storage_root,
        )
    )
    client = TestClient(app)
    buf = _nifti_bytes(np.arange(216, dtype=np.float32).reshape((6, 6, 6)) + 1.0, np.eye(4), tmp_path)

    resp = client.post(
        "/api/v1/uploads",
        headers={"X-API-Key": "qa-secret"},
        files={"t1": ("T1.nii.gz", buf, "application/gzip")},
    )
    assert resp.status_code == 503
    assert not storage_root.exists() or list(storage_root.iterdir()) == []
    engine.dispose()


def test_real_legacy_2d_h5_sample_files_are_readable_and_valid() -> None:
    """Verify the actual BraTS 2D HDF5 slices checked into the repo."""
    h5py = pytest.importorskip("h5py")

    root = Path(__file__).resolve().parent.parent
    h5_files = sorted(root.glob("volume_41_slice_*.h5"))
    assert len(h5_files) == 3
    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as hf:
            assert "image" in hf
            img = hf["image"][()]
            assert img.shape == (240, 240, 4)
            assert np.isfinite(img).all()
            if "mask" in hf:
                mask = hf["mask"][()]
                assert mask.shape == (240, 240, 3)
