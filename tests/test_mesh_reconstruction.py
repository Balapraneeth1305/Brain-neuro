import hashlib
import json
import struct
import uuid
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
from mesh_reconstruction import build_patient_scene_meshes, extract_surface_in_ras_mm, write_glb_mesh
from models import ApiKey
from tumor_segmentation_3d import brats_label_to_regions, calculate_tumor_volumes, save_brats_nifti_mask
from volumetric_router import create_volumetric_router


def _parse_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67  # "glTF"
    assert version == 2
    assert total_len == len(raw)

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A  # "JSON"
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))

    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_offset)
    assert bin_type == 0x004E4942  # "BIN\0"
    bin_data = raw[bin_offset + 8 : bin_offset + 8 + bin_len]
    return gltf, bin_data


def test_glb_extraction_preserves_anisotropic_spacing_and_orientation(tmp_path: Path) -> None:
    affine = np.array([
        [-0.8, 0.0, 0.0, 20.0],   # flipped X (LAS) + 0.8mm spacing
        [0.0, 1.2, 0.0, -10.0],   # 1.2mm spacing
        [0.0, 0.0, 2.0, 5.0],     # 2.0mm spacing
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    mask = np.zeros((10, 10, 10), dtype=np.uint8)
    mask[2:5, 3:7, 1:4] = 1  # 3x4x3 voxels

    verts, normals, faces, _ = extract_surface_in_ras_mm(mask, affine)
    assert len(verts) > 0 and len(faces) > 0
    assert normals.shape == verts.shape

    # Check exact physical bounding box matches affine-transformed voxel corners (no stretching!).
    extents = verts.max(axis=0) - verts.min(axis=0)
    expected_extents = np.array([3 * 0.8, 4 * 1.2, 3 * 2.0], dtype=np.float32)
    assert np.allclose(extents, expected_extents, atol=1e-3)

    glb_path = tmp_path / "test.glb"
    write_glb_mesh(glb_path, verts, normals, faces, name="test_region", color_hex="#e11d48", opacity=0.9)
    gltf, bin_data = _parse_glb(glb_path)
    assert gltf["asset"]["version"] == "2.0"
    assert gltf["accessors"][0]["count"] == len(verts)
    assert gltf["accessors"][2]["count"] == faces.size
    assert len(bin_data) >= gltf["buffers"][0]["byteLength"]


def test_scene_manifest_aligns_anatomy_and_tumor_without_distortion(tmp_path: Path) -> None:
    affine = np.array([
        [0.9, 0.0, 0.0, -40.0],
        [0.0, 1.1, 0.0, -30.0],
        [0.0, 0.0, 1.5, -10.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    shape = (10, 10, 10)
    anat = np.zeros(shape, dtype=np.int16)
    anat[1:4, 2:5, 2:5] = 17  # Left hippocampus
    anat[6:9, 2:5, 2:5] = 53  # Right hippocampus
    tumor = np.zeros(shape, dtype=np.uint8)
    tumor[3:6, 4:7, 3:6] = 2  # Edema
    tumor[4:6, 5:6, 4:6] = 4  # Enhancing

    anat_img = nib.Nifti1Image(anat, affine)
    anat_img.header.set_xyzt_units("mm")
    tum_img = nib.Nifti1Image(tumor, affine)
    tum_img.header.set_xyzt_units("mm")
    anat_path = tmp_path / "anatomy.nii.gz"
    tum_path = tmp_path / "tumor.nii.gz"
    nib.save(anat_img, str(anat_path))
    nib.save(tum_img, str(tum_path))

    out_dir = tmp_path / "meshes"
    manifest = build_patient_scene_meshes(
        output_dir=out_dir,
        anatomy_mask_path=anat_path,
        tumor_mask_path=tum_path,
    )

    assert manifest["coordinate_frame"] == "RAS_mm"
    assert manifest["voxel_spacing_mm"] == pytest.approx([0.9, 1.1, 1.5], abs=1e-3)
    by_id = {s["id"]: s for s in manifest["structures"]}
    assert set(by_id) == {"anatomy_17", "anatomy_53", "tumor_2", "tumor_4"}

    # Verify exact physical volume and centroid of enhancing tumour match voxel-affine math.
    et = by_id["tumor_4"]
    voxel_vol = 0.9 * 1.1 * 1.5
    assert et["voxel_count"] == 4
    assert et["volume_mm3"] == pytest.approx(4 * voxel_vol, abs=1e-2)
    expected_centroid = nib.affines.apply_affine(affine, np.argwhere(tumor == 4).mean(axis=0))
    assert np.allclose(et["centroid_ras_mm"], expected_centroid, atol=1e-2)
    assert et["surface_area_mm2"] > 0

    for s in manifest["structures"]:
        glb_file = out_dir / s["mesh_file"]
        assert glb_file.is_file()
        _parse_glb(glb_file)


def test_scene_manifest_rejects_mismatched_mask_geometry(tmp_path: Path) -> None:
    anat_path = tmp_path / "anat.nii.gz"
    tum_path = tmp_path / "tum.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.int16), np.eye(4)), str(anat_path))
    shifted = np.eye(4)
    shifted[0, 3] = 5.0
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), shifted), str(tum_path))

    with pytest.raises(ValueError, match="same patient voxel grid"):
        build_patient_scene_meshes(output_dir=tmp_path / "out", anatomy_mask_path=anat_path, tumor_mask_path=tum_path)


def test_api_scene_endpoint_serves_glb_meshes_with_auth(tmp_path: Path) -> None:
    db_file = tmp_path / "scene_api.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with SessionLocal() as db:
        db.add(ApiKey(name="test", key_hash=hashlib.sha256(b"secret").hexdigest(), is_active=True))
        db.commit()

    def get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key"), db=Depends(get_db)) -> ApiKey:
        if not x_api_key:
            raise HTTPException(status_code=401)
        row = db.scalar(select(ApiKey).where(ApiKey.key_hash == hashlib.sha256(x_api_key.encode()).hexdigest()))
        if not row:
            raise HTTPException(status_code=403)
        return row

    def fake_tumor(modality_paths, artifact_dir, ground_truth_path=None):
        src = nib.load(str(next(iter(modality_paths.values()))))
        lbl = np.zeros(src.shape[:3], dtype=np.uint8)
        lbl[2:5, 2:5, 2:4] = 2
        lbl[3, 3, 2:4] = 4
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mp = artifact_dir / "tumor_brats_mask.nii.gz"
        save_brats_nifti_mask(lbl, src, mp, dtype=np.uint8)
        vols = calculate_tumor_volumes(brats_label_to_regions(lbl) > 0.5, np.asarray(src.affine))
        return {"model_version": "stub", "warnings": [], "artifacts": {"tumor_mask": mp.name}, "metrics": None, "results": {"tumor_detected": True, "total_volume_cm3": vols["total_volume_cm3"]}}

    def fake_anat(t1_path, artifact_dir):
        src = nib.load(str(t1_path))
        mask = np.zeros(src.shape[:3], dtype=np.int16)
        mask[1:3, 1:3, 1:3] = 17
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mp = artifact_dir / "anatomy_mask.nii.gz"
        save_source_space_mask(mask, src, mp)
        return {"model_version": "stub", "warnings": [], "artifacts": {"anatomy_mask": mp.name}, "results": {"detected_structure_count": 1, "structures": structure_volume_summary(mask, np.asarray(src.affine))}}

    app = FastAPI()
    app.include_router(
        create_volumetric_router(
            require_api_key=require_api_key,
            get_db=get_db,
            session_factory_getter=lambda: SessionLocal,
            storage_root=tmp_path / "store",
            tumor_runner=fake_tumor,
            anatomy_runner=fake_anat,
        )
    )
    client = TestClient(app)

    affine = np.diag([0.8, 0.8, 1.5, 1.0])
    img_path = tmp_path / "t1.nii.gz"
    img = nib.Nifti1Image(np.arange(8 * 8 * 6, dtype=np.float32).reshape((8, 8, 6)) + 1.0, affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(img_path))

    resp = client.post(
        "/api/v1/analyze-nifti?wait=true",
        headers={"X-API-Key": "secret"},
        data={"task": "both"},
        files={"t1": ("sub_T1.nii.gz", img_path.read_bytes(), "application/gzip")},
    )
    assert resp.status_code == 200, resp.text
    analysis_id = resp.json()["analysis_id"]

    scene_resp = client.get(f"/api/v1/analyses/{analysis_id}/scene", headers={"X-API-Key": "secret"})
    assert scene_resp.status_code == 200, scene_resp.text
    scene = scene_resp.json()
    assert len(scene["structures"]) == 3  # anatomy_17, tumor_2, tumor_4
    assert scene["voxel_spacing_mm"] == pytest.approx([0.8, 0.8, 1.5], abs=1e-3)

    first_mesh = scene["structures"][0]
    glb_resp = client.get(first_mesh["mesh_url"], headers={"X-API-Key": "secret"})
    assert glb_resp.status_code == 200
    assert glb_resp.headers["content-type"].startswith("model/gltf-binary")
    assert glb_resp.content[:4] == b"glTF"

    engine.dispose()
