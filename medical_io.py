"""Secure NIfTI upload validation, modality detection, and private storage utilities."""

from __future__ import annotations

import gzip
import io
import os
import re
import shutil
import struct
import uuid
from pathlib import Path
from typing import Any, BinaryIO

import nibabel as nib
import numpy as np

SUPPORTED_NIFTI_EXTENSIONS = (".nii.gz", ".nii")
SUPPORTED_TUMOR_MODALITIES = ("T1", "T1ce", "T2", "FLAIR")
SUPPORTED_TASKS = ("tumor", "anatomy", "both", "ich")

GZIP_MAGIC = b"\x1f\x8b"
MAX_NIFTI_FILE_BYTES = int(os.getenv("MAX_NIFTI_FILE_BYTES", str(200 * 1024 * 1024)))
MAX_DECOMPRESSED_NIFTI_BYTES = int(os.getenv("MAX_DECOMPRESSED_NIFTI_BYTES", str(512 * 1024 * 1024)))
MAX_AXIS_DIM = int(os.getenv("MAX_NIFTI_AXIS_DIM", "1024"))
ANALYSIS_STORAGE_DIR = Path(
    os.getenv("ANALYSIS_STORAGE_DIR", str(Path(__file__).parent / ".analysis_storage"))
).resolve()

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MODALITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("T1ce", re.compile(r"(?:^|[_\-\s.])(t1ce|t1gd|t1c|t1_?ce|t1_?gd|t1post|t1_?post)(?:$|[_\-\s.])", re.IGNORECASE)),
    ("FLAIR", re.compile(r"(?:^|[_\-\s.])(flair|t2_?flair)(?:$|[_\-\s.])", re.IGNORECASE)),
    ("T2", re.compile(r"(?:^|[_\-\s.])(t2w?|t2_?weighted)(?:$|[_\-\s.])", re.IGNORECASE)),
    ("T1", re.compile(r"(?:^|[_\-\s.])(t1w?|t1_?weighted|mprage)(?:$|[_\-\s.])", re.IGNORECASE)),
)


class MedicalValidationError(ValueError):
    """Raised when an uploaded medical image fails security or imaging validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path((filename or "").replace("\\", "/")).name.strip()
    if not base or base in {".", ".."}:
        raise MedicalValidationError("Uploaded file is missing a valid filename.")
    cleaned = _SAFE_STEM_RE.sub("_", base).strip("._")
    if not cleaned:
        raise MedicalValidationError(f"Invalid filename: {filename!r}.")
    return cleaned[:180]


def validate_nifti_extension(filename: str | None) -> str:
    """Ensure filename ends with .nii or .nii.gz and return the normalized extension."""
    cleaned = sanitize_filename(filename)
    lower = cleaned.lower()
    for ext in SUPPORTED_NIFTI_EXTENSIONS:
        if lower.endswith(ext):
            return ext
    raise MedicalValidationError(
        f"Unsupported file extension for {cleaned!r}. Only .nii and .nii.gz NIfTI files are accepted.",
        status_code=415,
    )


def detect_modality_from_filename(filename: str | None) -> str | None:
    """Infer MRI modality (T1, T1ce, T2, FLAIR) from a filename stem when unambiguous."""
    if not filename:
        return None
    base = Path(filename.replace("\\", "/")).name
    for ext in SUPPORTED_NIFTI_EXTENSIONS:
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    # Check T1ce before T1 so "sub_t1ce.nii.gz" never matches "T1".
    matches: list[str] = []
    for modality, pattern in _MODALITY_PATTERNS:
        if pattern.search(base):
            if modality == "T1" and "T1ce" in matches:
                continue
            matches.append(modality)
    if len(matches) == 1:
        return matches[0]
    return None


def normalize_modality_name(name: str) -> str:
    """Normalize modality label aliases to canonical (T1, T1ce, T2, FLAIR)."""
    mapping = {
        "t1": "T1",
        "t1w": "T1",
        "t1ce": "T1ce",
        "t1gd": "T1ce",
        "t1c": "T1ce",
        "t2": "T2",
        "t2w": "T2",
        "flair": "FLAIR",
        "t2flair": "FLAIR",
    }
    key = re.sub(r"[\s_\-]+", "", name.strip().lower())
    if key not in mapping:
        raise MedicalValidationError(
            f"Unsupported modality {name!r}. Supported modalities: {', '.join(SUPPORTED_TUMOR_MODALITIES)}."
        )
    return mapping[key]


def _check_nifti_header_magic(header_bytes: bytes) -> bool:
    """Return True if uncompressed leading 348/540 bytes look like a NIfTI-1 or NIfTI-2 header."""
    if len(header_bytes) < 348:
        return False
    # NIfTI-1 magic sits at bytes 344:348 ("n+1\0" or "ni1\0").
    if header_bytes[344:348] in (b"n+1\x00", b"ni1\x00"):
        sizeof_hdr_le = struct.unpack_from("<i", header_bytes, 0)[0]
        sizeof_hdr_be = struct.unpack_from(">i", header_bytes, 0)[0]
        return sizeof_hdr_le == 348 or sizeof_hdr_be == 348
    # NIfTI-2 magic sits at bytes 4:12 ("n+2\0\r\n\x1a\n" or "ni2\0...").
    if len(header_bytes) >= 540 and header_bytes[4:8] in (b"n+2\x00", b"ni2\x00"):
        return True
    return False


def validate_nifti_file_contents(
    path: Path,
    extension: str,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_NIFTI_BYTES,
) -> None:
    """Verify file magic bytes, gzip integrity, decompression cap, and NIfTI header magic."""
    if not path.is_file() or path.stat().st_size == 0:
        raise MedicalValidationError("Uploaded NIfTI file is empty.")
    with path.open("rb") as raw:
        leading = raw.read(548)

    if extension == ".nii.gz":
        if not leading.startswith(GZIP_MAGIC):
            raise MedicalValidationError("File claims .nii.gz extension but does not have valid gzip contents.")
        total_uncompressed = 0
        header_buf = bytearray()
        try:
            with gzip.open(path, "rb") as gz:
                while True:
                    chunk = gz.read(1024 * 1024)
                    if not chunk:
                        break
                    total_uncompressed += len(chunk)
                    if total_uncompressed > max_decompressed_bytes:
                        raise MedicalValidationError(
                            "Decompressed NIfTI exceeds the maximum permitted size.",
                            status_code=413,
                        )
                    if len(header_buf) < 548:
                        need = 548 - len(header_buf)
                        header_buf.extend(chunk[:need])
        except (OSError, EOFError, gzip.BadGzipFile) as error:
            raise MedicalValidationError(f"Corrupt or invalid gzip NIfTI file: {error}") from error
        if not _check_nifti_header_magic(bytes(header_buf)):
            raise MedicalValidationError("Gzip archive does not contain a valid NIfTI-1/NIfTI-2 header.")
    else:
        if leading.startswith(GZIP_MAGIC):
            raise MedicalValidationError("File is gzip-compressed; upload it with a .nii.gz extension.")
        if path.stat().st_size > max_decompressed_bytes:
            raise MedicalValidationError("Uploaded NIfTI exceeds maximum permitted size.", status_code=413)
        if not _check_nifti_header_magic(leading):
            raise MedicalValidationError("File does not contain a valid NIfTI-1/NIfTI-2 header.")


def stream_upload_to_file(
    source: BinaryIO,
    destination: Path,
    max_bytes: int = MAX_NIFTI_FILE_BYTES,
    chunk_size: int = 1024 * 1024,
) -> int:
    """Stream bytes safely to destination with a strict size limit and 0o600 permissions."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    tmp_dest = destination.with_suffix(destination.suffix + f".{uuid.uuid4().hex}.tmp")
    try:
        with tmp_dest.open("wb") as target:
            while True:
                chunk = source.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise MedicalValidationError(
                        f"File exceeds maximum allowed upload size ({max_bytes} bytes).",
                        status_code=413,
                    )
                target.write(chunk)
        if total == 0:
            raise MedicalValidationError("Uploaded file is empty.")
        try:
            os.chmod(tmp_dest, 0o600)
        except OSError:
            pass
        tmp_dest.replace(destination)
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise
    return total


def validate_nifti_geometry(
    path: Path,
    description: str = "MRI volume",
    require_mm: bool = True,
    max_axis_dim: int = MAX_AXIS_DIM,
) -> dict[str, Any]:
    """Load NIfTI, verify 3D dimensions, finite values, non-singular affine, and mm units."""
    try:
        image = nib.load(str(path))
        shape = tuple(int(dim) for dim in image.shape)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        raise MedicalValidationError(f"{description}: unreadable NIfTI file ({error}).") from error

    if len(shape) != 3:
        raise MedicalValidationError(
            f"{description}: expected a 3D NIfTI volume, got {len(shape)}D shape {shape}."
        )
    if any(dim < 2 or dim > max_axis_dim for dim in shape):
        raise MedicalValidationError(
            f"{description}: image dimensions {shape} are outside allowed bounds [2, {max_axis_dim}]."
        )

    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise MedicalValidationError(f"{description}: invalid or non-finite 4x4 affine matrix.")
    det = abs(float(np.linalg.det(affine[:3, :3])))
    if det < 1e-8:
        raise MedicalValidationError(f"{description}: singular affine matrix; voxel spacing is undefined.")
    spacing = [float(value) for value in np.linalg.norm(affine[:3, :3], axis=0)]
    if any((not np.isfinite(s)) or s <= 0 for s in spacing):
        raise MedicalValidationError(f"{description}: invalid voxel spacing {spacing}.")

    units = image.header.get_xyzt_units()[0] if hasattr(image.header, "get_xyzt_units") else "unknown"
    if require_mm and units != "mm":
        raise MedicalValidationError(
            f"{description}: spatial units must be millimeters ('mm'); got {units!r}."
        )

    try:
        data = np.asanyarray(image.dataobj)
    except (OSError, ValueError, EOFError) as error:
        raise MedicalValidationError(f"{description}: failed to decode voxel data ({error}).") from error
    if data.size == 0 or not np.isfinite(data).all():
        raise MedicalValidationError(f"{description}: image data is empty or contains NaN/Inf values.")

    qform, qcode = image.header.get_qform(coded=True) if hasattr(image.header, "get_qform") else (None, 0)
    sform, scode = image.header.get_sform(coded=True) if hasattr(image.header, "get_sform") else (None, 0)
    return {
        "shape_xyz": list(shape),
        "affine": affine.tolist(),
        "voxel_spacing_mm": spacing,
        "voxel_volume_mm3": det,
        "spatial_units": units,
        "axis_codes": list(nib.aff2axcodes(affine)),
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform": qform.tolist() if qform is not None else None,
        "sform": sform.tolist() if sform is not None else None,
        "dtype": str(data.dtype),
        "nonzero_voxels": int(np.count_nonzero(data)),
    }


def validate_coregistered_modalities(geometries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Ensure every uploaded modality shares identical voxel shape and affine matrix."""
    if not geometries:
        raise MedicalValidationError("No validated MRI modalities available.")
    items = list(geometries.items())
    ref_name, ref_geo = items[0]
    ref_shape = ref_geo["shape_xyz"]
    ref_affine = np.asarray(ref_geo["affine"], dtype=np.float64)
    for name, geo in items[1:]:
        if geo["shape_xyz"] != ref_shape:
            raise MedicalValidationError(
                f"Modality {name} shape {geo['shape_xyz']} does not match {ref_name} shape {ref_shape}."
            )
        if not np.allclose(np.asarray(geo["affine"], dtype=np.float64), ref_affine, atol=1e-4, rtol=0):
            raise MedicalValidationError(
                f"Modality {name} affine does not match {ref_name}. Co-register all modalities before upload."
            )
    return ref_geo


def analysis_dir_for(analysis_id: uuid.UUID | str, storage_root: Path = ANALYSIS_STORAGE_DIR) -> Path:
    """Return a validated private storage directory for an analysis ID."""
    root = storage_root.resolve()
    parsed = uuid.UUID(str(analysis_id))
    target = (root / str(parsed)).resolve()
    if not target.is_relative_to(root):
        raise MedicalValidationError("Invalid storage path.", status_code=400)
    return target


def safe_artifact_path(
    analysis_id: uuid.UUID | str,
    artifact_name: str,
    storage_root: Path = ANALYSIS_STORAGE_DIR,
) -> Path:
    """Resolve an artifact download path securely, blocking path traversal."""
    cleaned = sanitize_filename(artifact_name)
    base = analysis_dir_for(analysis_id, storage_root) / "artifacts"
    candidate = (base / cleaned).resolve()
    if not candidate.is_relative_to(base.resolve()):
        raise MedicalValidationError("Invalid artifact path.", status_code=400)
    return candidate


def remove_analysis_storage(analysis_id: uuid.UUID | str, storage_root: Path = ANALYSIS_STORAGE_DIR) -> None:
    """Delete all staged uploads and generated mask artifacts for an analysis ID."""
    target = analysis_dir_for(analysis_id, storage_root)
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
