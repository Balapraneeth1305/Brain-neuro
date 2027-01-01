"""Extract anatomically accurate, world-RAS-mm 3D binary GLB meshes from NIfTI masks.

Every mesh vertex is transformed directly through the source NIfTI 4x4 affine into
physical world RAS millimeters — preserving original voxel spacing, orientation,
and exact spatial alignment between anatomical structures and tumour sub-regions.
Zero stretching or warping is applied.

Uses scikit-image marching cubes when installed, with a pure-NumPy voxel boundary
surface fallback for minimal environments. Writes compact indexed binary glTF 2.0
(.glb) files using only Python stdlib (no extra dependencies).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

CLINICAL_DISCLAIMER = (
    "Patient-specific research 3D reconstruction generated directly from uploaded MRI "
    "segmentation outputs. Not cleared or validated for clinical diagnosis or surgical planning."
)

# Distinguishable neuroanatomical colors (FreeSurfer aseg IDs).
ANATOMY_COLORS: dict[int, tuple[str, float, str]] = {
    2:  ("#e6dfd5", 0.22, "left"),     # Left cerebral white matter
    3:  ("#8ab4e8", 0.28, "left"),     # Left cerebral cortex
    4:  ("#38bdf8", 0.72, "left"),     # Left lateral ventricle
    7:  ("#d4c5b0", 0.40, "left"),     # Left cerebellum white matter
    8:  ("#7fb08a", 0.55, "left"),     # Left cerebellum cortex
    10: ("#e09f9f", 0.85, "left"),     # Left thalamus
    11: ("#62b6cb", 0.85, "left"),     # Left caudate
    12: ("#9b87c2", 0.85, "left"),     # Left putamen
    13: ("#c08497", 0.85, "left"),     # Left pallidum
    16: ("#94a3b8", 0.75, "midline"),  # Brain stem
    17: ("#d4a346", 0.90, "left"),     # Left hippocampus
    18: ("#d97757", 0.90, "left"),     # Left amygdala
    26: ("#56a89b", 0.90, "left"),     # Left accumbens area
    41: ("#dfd6c9", 0.22, "right"),    # Right cerebral white matter
    42: ("#6ea1dc", 0.28, "right"),    # Right cerebral cortex
    43: ("#0ea5e9", 0.72, "right"),    # Right lateral ventricle
    46: ("#cbb9a2", 0.40, "right"),    # Right cerebellum white matter
    47: ("#689d76", 0.55, "right"),    # Right cerebellum cortex
    49: ("#d68989", 0.85, "right"),    # Right thalamus
    50: ("#4ea1b8", 0.85, "right"),    # Right caudate
    51: ("#8772b0", 0.85, "right"),    # Right putamen
    52: ("#ab6f82", 0.85, "right"),    # Right pallidum
    53: ("#c49235", 0.90, "right"),    # Right hippocampus
    54: ("#c76445", 0.90, "right"),    # Right amygdala
    58: ("#439487", 0.90, "right"),    # Right accumbens area
}

# High-contrast tumour colors (disjoint BraTS sub-regions: 1=NCR/NET, 2=Edema, 4=ET).
TUMOR_COLORS: dict[int, tuple[str, str, float]] = {
    1: ("Necrotic / non-enhancing core", "#1e90ff", 0.92),
    2: ("Peritumoural edema", "#f5b700", 0.52),
    4: ("Enhancing tumour", "#e11d48", 0.96),
}


def _slugify(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_")


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(vertices, dtype=np.float32)
    if len(faces) == 0:
        return normals
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], face_normals)
    np.add.at(normals, faces[:, 1], face_normals)
    np.add.at(normals, faces[:, 2], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    return (normals / safe).astype(np.float32)


def _compute_surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    v0 = vertices[faces[:, 0]].astype(np.float64)
    v1 = vertices[faces[:, 1]].astype(np.float64)
    v2 = vertices[faces[:, 2]].astype(np.float64)
    return float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())


def _extract_voxel_surface(binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy outer boundary face extractor (fallback when scikit-image is absent)."""
    padded = np.pad(binary.astype(bool), 1, mode="constant", constant_values=False)
    core = padded[1:-1, 1:-1, 1:-1]

    face_specs = (
        # (neighbor_slice, corner_offsets_with_outward_ccw_winding)
        ((slice(None, -2), slice(1, -1), slice(1, -1)), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),  # -X
        ((slice(2, None), slice(1, -1), slice(1, -1)),  ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),  # +X
        ((slice(1, -1), slice(None, -2), slice(1, -1)), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),  # -Y
        ((slice(1, -1), slice(2, None), slice(1, -1)),  ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),  # +Y
        ((slice(1, -1), slice(1, -1), slice(None, -2)), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),  # -Z
        ((slice(1, -1), slice(1, -1), slice(2, None)),  ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),  # +Z
    )

    quad_vertices: list[np.ndarray] = []
    for nbr_slice, corners in face_specs:
        exposed = core & ~padded[nbr_slice]
        coords = np.argwhere(exposed)
        if len(coords) == 0:
            continue
        offsets = np.asarray(corners, dtype=np.float32) - 0.5  # center each voxel at (i, j, k)
        # Shape: (N, 4, 3) -> flatten to (N*4, 3)
        quads = coords[:, None, :].astype(np.float32) + offsets[None, :, :]
        quad_vertices.append(quads.reshape(-1, 3))

    if not quad_vertices:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    all_verts = np.concatenate(quad_vertices, axis=0)
    num_quads = len(all_verts) // 4
    base = np.arange(num_quads, dtype=np.uint32) * 4
    tri1 = np.stack((base, base + 1, base + 2), axis=1)
    tri2 = np.stack((base, base + 2, base + 3), axis=1)
    faces = np.concatenate((tri1, tri2), axis=0)
    return all_verts, faces


def extract_surface_in_ras_mm(
    binary_mask: np.ndarray,
    affine: np.ndarray,
    max_vertices: int = 120_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Extract a closed triangle mesh in true world RAS millimeters.

    Returns:
        (vertices_ras_mm [float32], normals_ras [float32], faces [uint32], extractor_name)
    """
    mask = np.asarray(binary_mask, dtype=np.uint8) > 0
    if not mask.any():
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
            "empty",
        )
    affine_mat = np.asarray(affine, dtype=np.float64)
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)

    extractor = "voxel_surface"
    try:
        from skimage.measure import marching_cubes

        extractor = "marching_cubes"
        step_size = 1
        verts, faces, _, _ = marching_cubes(padded, level=0.5, step_size=step_size)
        # Mildly increase step_size only if a single structure exceeds vertex budget.
        while len(verts) > max_vertices and step_size < 4:
            step_size += 1
            verts, faces, _, _ = marching_cubes(padded, level=0.5, step_size=step_size)
        verts = (verts - 1.0).astype(np.float64)
        faces = faces.astype(np.uint32)
    except ImportError:
        verts_f32, faces = _extract_voxel_surface(mask)
        verts = verts_f32.astype(np.float64)

    world_verts = nib.affines.apply_affine(affine_mat, verts).astype(np.float32)
    if np.linalg.det(affine_mat[:3, :3]) < 0:
        faces = faces[:, ::-1].copy()
    normals = _compute_vertex_normals(world_verts, faces)
    return world_verts, normals, faces, extractor


def write_glb_mesh(
    output_path: Path,
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    name: str,
    color_hex: str = "#8ab4e8",
    opacity: float = 1.0,
) -> Path:
    """Write a compact, indexed binary glTF 2.0 (.glb) file using pure Python stdlib."""
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError(f"Cannot write empty GLB mesh for {name!r}.")

    pos_bytes = np.ascontiguousarray(vertices, dtype="<f4").tobytes()
    nrm_bytes = np.ascontiguousarray(normals, dtype="<f4").tobytes()
    idx_bytes = np.ascontiguousarray(faces.reshape(-1), dtype="<u4").tobytes()

    def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
        rem = len(data) % 4
        return data if rem == 0 else data + fill * (4 - rem)

    pos_padded = _pad4(pos_bytes)
    nrm_padded = _pad4(nrm_bytes)
    idx_padded = _pad4(idx_bytes)
    bin_blob = pos_padded + nrm_padded + idx_padded

    v_min = [float(v) for v in vertices.min(axis=0)]
    v_max = [float(v) for v in vertices.max(axis=0)]

    hex_clean = color_hex.lstrip("#")
    r = int(hex_clean[0:2], 16) / 255.0
    g = int(hex_clean[2:4], 16) / 255.0
    b = int(hex_clean[4:6], 16) / 255.0
    alpha = float(max(0.0, min(1.0, opacity)))

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "NeuroTwin-3D mesh_reconstruction.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "materials": [
            {
                "name": f"{name}_mat",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [r, g, b, alpha],
                    "metallicFactor": 0.04,
                    "roughnessFactor": 0.42,
                },
                "alphaMode": "BLEND" if alpha < 0.999 else "OPAQUE",
                "doubleSided": True,
            }
        ],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "indices": 2,
                        "material": 0,
                        "mode": 4,  # TRIANGLES
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_padded), "byteLength": len(nrm_bytes), "target": 34962},
            {
                "buffer": 0,
                "byteOffset": len(pos_padded) + len(nrm_padded),
                "byteLength": len(idx_bytes),
                "target": 34963,
            },
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,  # FLOAT
                "count": int(len(vertices)),
                "type": "VEC3",
                "min": v_min,
                "max": v_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": int(len(normals)),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5125,  # UNSIGNED_INT
                "count": int(faces.size),
                "type": "SCALAR",
            },
        ],
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), fill=b" ")
    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as out:
        # GLB header
        out.write(struct.pack("<III", 0x46546C67, 2, total_length))
        # JSON chunk
        out.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        out.write(json_bytes)
        # BIN chunk
        out.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        out.write(bin_blob)
    return output_path


def _structure_entry(
    *,
    category: str,
    label_id: int,
    name: str,
    hemisphere: str,
    color: str,
    default_opacity: float,
    binary: np.ndarray,
    affine: np.ndarray,
    voxel_volume_mm3: float,
    output_dir: Path,
    file_stem: str,
) -> dict[str, Any] | None:
    voxel_count = int(binary.sum())
    if voxel_count == 0:
        return None
    verts, normals, faces, extractor = extract_surface_in_ras_mm(binary, affine)
    if len(verts) == 0 or len(faces) == 0:
        return None

    mesh_filename = f"{file_stem}.glb"
    write_glb_mesh(
        output_dir / mesh_filename,
        verts,
        normals,
        faces,
        name=name,
        color_hex=color,
        opacity=default_opacity,
    )
    coords = np.argwhere(binary)
    centroid_ras = nib.affines.apply_affine(affine, coords.mean(axis=0))
    b_min = verts.min(axis=0)
    b_max = verts.max(axis=0)
    vol_mm3 = voxel_count * voxel_volume_mm3
    return {
        "id": f"{category}_{label_id}",
        "category": category,
        "label_id": int(label_id),
        "name": name,
        "hemisphere": hemisphere,
        "color": color,
        "default_opacity": default_opacity,
        "mesh_file": mesh_filename,
        "mesh_format": "glb",
        "extractor": extractor,
        "voxel_count": voxel_count,
        "volume_mm3": round(vol_mm3, 3),
        "volume_cm3": round(vol_mm3 / 1000.0, 4),
        "surface_area_mm2": round(_compute_surface_area(verts, faces), 2),
        "centroid_ras_mm": [round(float(v), 3) for v in centroid_ras],
        "bbox_ras_mm": {
            "min": [round(float(v), 3) for v in b_min],
            "max": [round(float(v), 3) for v in b_max],
        },
        "vertex_count": int(len(verts)),
        "face_count": int(len(faces)),
    }


def build_patient_scene_meshes(
    *,
    output_dir: Path,
    anatomy_mask_path: Path | None = None,
    tumor_mask_path: Path | None = None,
    ich_mask_path: Path | None = None,
    brain_mask_path: Path | None = None,
    anatomy_labels: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Generate unified patient-specific GLB meshes + scene_manifest.json in shared RAS mm space.

    Guarantees identical physical proportions, orientation, and voxel-spacing fidelity
    across all anatomical and tumour structures (never stretched or warped).
    """
    if anatomy_mask_path is None and tumor_mask_path is None and ich_mask_path is None and brain_mask_path is None:
        raise ValueError("Provide an anatomy, tumour or haemorrhage mask.")

    from anatomical_segmentation import STRUCTURE_LABELS as DEFAULT_ANATOMY_LABELS

    label_names = anatomy_labels or DEFAULT_ANATOMY_LABELS
    output_dir.mkdir(parents=True, exist_ok=True)
    structures: list[dict[str, Any]] = []
    ref_img: nib.spatialimages.SpatialImage | None = None
    ref_affine: np.ndarray | None = None

    def _validate_ref(img: nib.spatialimages.SpatialImage, desc: str) -> np.ndarray:
        nonlocal ref_img, ref_affine
        aff = np.asarray(img.affine, dtype=np.float64)
        if aff.shape != (4, 4) or not np.isfinite(aff).all() or abs(float(np.linalg.det(aff[:3, :3]))) < 1e-8:
            raise ValueError(f"{desc} has an invalid or singular affine matrix.")
        if ref_img is None:
            ref_img = img
            ref_affine = aff
        else:
            if img.shape[:3] != ref_img.shape[:3] or not np.allclose(aff, ref_affine, atol=1e-3, rtol=0):
                raise ValueError(
                    f"{desc} geometry does not match the reference mask. "
                    "Both anatomical and tumour masks must be in the same patient voxel grid."
                )
        return aff

    if brain_mask_path is not None and brain_mask_path.is_file():
        brain_img = nib.load(str(brain_mask_path))
        brain_aff = _validate_ref(brain_img, "Brain context mask")
        entry = _structure_entry(
            category="anatomy", label_id=0, name="Estimated brain surface",
            hemisphere="whole brain", color="#b9c9e4", default_opacity=0.20,
            binary=np.asanyarray(brain_img.dataobj) > 0, affine=brain_aff,
            voxel_volume_mm3=abs(float(np.linalg.det(brain_aff[:3, :3]))),
            output_dir=output_dir, file_stem="brain_envelope",
        )
        if entry is not None:
            structures.append(entry)

    if anatomy_mask_path is not None and anatomy_mask_path.is_file():
        anat_img = nib.load(str(anatomy_mask_path))
        anat_aff = _validate_ref(anat_img, "Anatomy mask")
        anat_data = np.rint(np.asanyarray(anat_img.dataobj)).astype(np.int64)
        voxel_vol = abs(float(np.linalg.det(anat_aff[:3, :3])))
        for label_id in sorted(int(v) for v in np.unique(anat_data) if v > 0):
            name = label_names.get(label_id, f"Structure {label_id}")
            color, opacity, hemi = ANATOMY_COLORS.get(label_id, ("#9db4cc", 0.6, "unknown"))
            entry = _structure_entry(
                category="anatomy",
                label_id=label_id,
                name=name,
                hemisphere=hemi,
                color=color,
                default_opacity=opacity,
                binary=(anat_data == label_id),
                affine=anat_aff,
                voxel_volume_mm3=voxel_vol,
                output_dir=output_dir,
                file_stem=f"anatomy_{label_id:03d}_{_slugify(name)}",
            )
            if entry is not None:
                structures.append(entry)

    if tumor_mask_path is not None and tumor_mask_path.is_file():
        tum_img = nib.load(str(tumor_mask_path))
        tum_aff = _validate_ref(tum_img, "Tumour mask")
        tum_data = np.rint(np.asanyarray(tum_img.dataobj)).astype(np.int64)
        voxel_vol = abs(float(np.linalg.det(tum_aff[:3, :3])))
        for label_id in (2, 1, 4):  # edema first (outer), then core, then enhancing (inner)
            if not np.any(tum_data == label_id):
                continue
            name, color, opacity = TUMOR_COLORS[label_id]
            entry = _structure_entry(
                category="tumor",
                label_id=label_id,
                name=name,
                hemisphere="lesion",
                color=color,
                default_opacity=opacity,
                binary=(tum_data == label_id),
                affine=tum_aff,
                voxel_volume_mm3=voxel_vol,
                output_dir=output_dir,
                file_stem=f"tumor_{label_id:03d}_{_slugify(name)}",
            )
            if entry is not None:
                structures.append(entry)

    if ich_mask_path is not None and ich_mask_path.is_file():
        ich_img = nib.load(str(ich_mask_path))
        ich_aff = _validate_ref(ich_img, "Haemorrhage mask")
        ich_data = np.asanyarray(ich_img.dataobj)
        entry = _structure_entry(
            category="hemorrhage", label_id=1, name="Intracranial haemorrhage",
            hemisphere="lesion", color="#dc3545", default_opacity=0.9,
            binary=ich_data > 0, affine=ich_aff,
            voxel_volume_mm3=abs(float(np.linalg.det(ich_aff[:3, :3]))),
            output_dir=output_dir, file_stem="ich_001_haemorrhage",
        )
        if entry is not None:
            structures.append(entry)

    assert ref_img is not None and ref_affine is not None
    spacing_mm = [float(v) for v in np.linalg.norm(ref_affine[:3, :3], axis=0)]
    voxel_vol_mm3 = abs(float(np.linalg.det(ref_affine[:3, :3])))

    if structures:
        all_min = np.min([s["bbox_ras_mm"]["min"] for s in structures], axis=0)
        all_max = np.max([s["bbox_ras_mm"]["max"] for s in structures], axis=0)
    else:
        corners = np.array(
            [[i, j, k] for i in (0, ref_img.shape[0] - 1) for j in (0, ref_img.shape[1] - 1) for k in (0, ref_img.shape[2] - 1)],
            dtype=np.float64,
        )
        world_corners = nib.affines.apply_affine(ref_affine, corners)
        all_min = world_corners.min(axis=0)
        all_max = world_corners.max(axis=0)
    center_ras = ((all_min + all_max) * 0.5).tolist()

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "coordinate_frame": "RAS_mm",
        "source_shape_xyz": [int(v) for v in ref_img.shape[:3]],
        "voxel_spacing_mm": [round(v, 4) for v in spacing_mm],
        "voxel_volume_mm3": round(voxel_vol_mm3, 4),
        "axis_codes": list(nib.aff2axcodes(ref_affine)),
        "source_affine": ref_affine.tolist(),
        "center_ras_mm": [round(float(v), 3) for v in center_ras],
        "bounding_box_ras_mm": {
            "min": [round(float(v), 3) for v in all_min],
            "max": [round(float(v), 3) for v in all_max],
        },
        "total_vertices": sum(s["vertex_count"] for s in structures),
        "total_faces": sum(s["face_count"] for s in structures),
        "structures": structures,
        "clinical_status": CLINICAL_DISCLAIMER,
    }
    (output_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
