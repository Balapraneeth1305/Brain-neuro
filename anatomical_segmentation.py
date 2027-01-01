"""3D anatomical MRI segmentation with geometry-preserving NIfTI I/O."""

import json
import math
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output


IGNORE_INDEX = 255
SPACING_MM = (1.0, 1.0, 1.0)
MODEL_CHANNELS = (16, 32, 64, 128)
MODEL_STRIDES = (2, 2, 2)
MODEL_NUM_RES_UNITS = 2
FOREGROUND_PATCH_PROBABILITY = 0.75

# FreeSurfer aseg IDs; output labels retain these IDs rather than inventing a
# new anatomical label vocabulary.
STRUCTURE_LABELS = {
    0: "Background",
    2: "Left cerebral white matter",
    3: "Left cerebral cortex",
    4: "Left lateral ventricle",
    7: "Left cerebellum white matter",
    8: "Left cerebellum cortex",
    10: "Left thalamus",
    11: "Left caudate",
    12: "Left putamen",
    13: "Left pallidum",
    16: "Brain stem",
    17: "Left hippocampus",
    18: "Left amygdala",
    26: "Left accumbens area",
    41: "Right cerebral white matter",
    42: "Right cerebral cortex",
    43: "Right lateral ventricle",
    46: "Right cerebellum white matter",
    47: "Right cerebellum cortex",
    49: "Right thalamus",
    50: "Right caudate",
    51: "Right putamen",
    52: "Right pallidum",
    53: "Right hippocampus",
    54: "Right amygdala",
    58: "Right accumbens area",
}
LABEL_IDS = tuple(STRUCTURE_LABELS)
LABEL_TO_CLASS = {label_id: class_id for class_id, label_id in enumerate(LABEL_IDS)}
LEFT_RIGHT_CLASS_PAIRS = tuple(
    (LABEL_TO_CLASS[left], LABEL_TO_CLASS[right])
    for left, right in (
        (2, 41),
        (3, 42),
        (4, 43),
        (7, 46),
        (8, 47),
        (10, 49),
        (11, 50),
        (12, 51),
        (13, 52),
        (17, 53),
        (18, 54),
        (26, 58),
    )
)
MIND_BOGGLE_DKT31_LABEL_IDS = frozenset(
    {
        1002, 1003, *range(1005, 1032), 1034, 1035,
        2002, 2003, *range(2005, 2032), 2034, 2035,
    }
)
OASIS_TRT20_LABEL_IDS = frozenset(
    {
        0, 4, 5, 6, 7, *range(10, 19), 24, 26, 28, 30,
        43, 44, 45, 46, *range(49, 55), 58, 60, 91, 92,
        630, 631, 632, 1002, 1003, *range(1005, 1032), 1034, 1035,
        2002, 2003, *range(2005, 2032), 2034, 2035,
    }
)
SOURCE_LABEL_SCHEMAS = {
    "mindboggle101_dkt31_aseg": (
        frozenset(LABEL_IDS) | OASIS_TRT20_LABEL_IDS | MIND_BOGGLE_DKT31_LABEL_IDS
    ),
    "oasis_trt20_dkt31_cma": OASIS_TRT20_LABEL_IDS,
}


class AnatomicalDataError(ValueError):
    """Raised when an anatomical scan, label, or manifest violates its contract."""


def map_anatomical_labels(labels: np.ndarray) -> np.ndarray:
    """Map known aseg IDs to contiguous model classes and ignore other structures."""
    values = np.asarray(labels)
    if values.ndim != 3:
        raise AnatomicalDataError(f"Segmentation must be 3D, got shape {values.shape}.")
    if not np.isfinite(values).all() or not np.allclose(values, np.rint(values), atol=1e-5, rtol=0):
        raise AnatomicalDataError("Segmentation labels must contain finite integer values.")
    rounded = np.rint(values).astype(np.int64)
    if np.any(rounded < 0):
        raise AnatomicalDataError("Segmentation labels cannot be negative.")
    mapped = np.full(rounded.shape, IGNORE_INDEX, dtype=np.uint8)
    for label_id, class_id in LABEL_TO_CLASS.items():
        mapped[rounded == label_id] = class_id
    return mapped


def audit_anatomical_label_ids(labels: np.ndarray, schema: str) -> dict[str, Any]:
    """Report supported, known-excluded, and unknown source IDs without remapping the source array."""
    values = np.asarray(labels)
    if values.ndim != 3:
        raise AnatomicalDataError(f"Segmentation must be 3D, got shape {values.shape}.")
    if not np.isfinite(values).all() or not np.allclose(values, np.rint(values), atol=1e-5, rtol=0):
        raise AnatomicalDataError("Segmentation labels must contain finite integer values.")
    rounded = np.rint(values).astype(np.int64)
    if np.any(rounded < 0):
        raise AnatomicalDataError("Segmentation labels cannot be negative.")
    known_ids = SOURCE_LABEL_SCHEMAS.get(schema)
    if known_ids is None:
        raise AnatomicalDataError(f"Unsupported anatomical source label schema: {schema!r}.")

    label_ids, counts = np.unique(rounded, return_counts=True)
    observed = {int(label_id) for label_id in label_ids}
    supported = sorted(observed & set(LABEL_IDS))
    excluded = sorted((observed & known_ids) - set(LABEL_IDS))
    unknown = sorted(observed - known_ids)
    return {
        "schema": schema,
        "source_label_voxel_counts": {
            str(int(label_id)): int(count)
            for label_id, count in zip(label_ids, counts)
        },
        "supported_label_mapping": [
            {
                "source_label_id": label_id,
                "application_class_index": LABEL_TO_CLASS[label_id],
                "name": STRUCTURE_LABELS[label_id],
            }
            for label_id in supported
        ],
        "known_excluded_label_ids": excluded,
        "unknown_label_ids": unknown,
    }


def normalize_mri(volume: np.ndarray) -> np.ndarray:
    """Z-score nonzero voxels and leave background zero."""
    values = np.asarray(volume, dtype=np.float32)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise AnatomicalDataError("MRI input must be a finite 3D volume.")
    foreground = values != 0
    if not foreground.any():
        raise AnatomicalDataError("MRI input is all zero.")
    mean = float(values[foreground].mean(dtype=np.float64))
    standard_deviation = float(values[foreground].std(dtype=np.float64))
    if not math.isfinite(standard_deviation) or standard_deviation <= 1e-8:
        raise AnatomicalDataError("MRI foreground has no usable intensity variation.")
    normalized = np.zeros(values.shape, dtype=np.float32)
    normalized[foreground] = (values[foreground] - mean) / standard_deviation
    return normalized


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as manifest:
            records = [json.loads(line) for line in manifest if line.strip()]
    except (OSError, json.JSONDecodeError) as error:
        raise AnatomicalDataError(f"Could not read JSONL manifest {path}: {error}") from error
    if not records or any(not isinstance(record, dict) for record in records):
        raise AnatomicalDataError("Manifest must contain JSON objects, one scan per line.")
    return records


def load_anatomical_manifest(path: Path, data_root: Path) -> list[dict[str, Any]]:
    records = _read_manifest(path)
    seen: set[tuple[str, str, str]] = set()
    subject_splits: dict[str, str] = {}
    datasets: set[str] = set()
    selected_records: list[dict[str, Any]] = []
    root = data_root.resolve()

    for index, record in enumerate(records, start=1):
        if record.get("task") != "anatomy":
            continue
        required = ("dataset", "subject_key", "session_id", "split", "label_kind", "label_provenance", "image_path", "label_path", "metadata_path")
        missing = [field for field in required if not record.get(field)]
        if missing:
            raise AnatomicalDataError(f"Manifest record {index} is missing: {', '.join(missing)}.")
        if record["split"] not in {"train", "validation", "test"}:
            raise AnatomicalDataError(f"Manifest record {index} has an invalid split.")
        if record["label_kind"] not in {"freesurfer_aseg", "synthseg", "manual_anatomical", "atlas_propagated"}:
            raise AnatomicalDataError(f"Manifest record {index} has an unsupported anatomical label kind.")
        key = (str(record["dataset"]), str(record["subject_key"]), str(record["session_id"]))
        if key in seen:
            raise AnatomicalDataError(f"Manifest record {index} duplicates dataset/subject/session.")
        seen.add(key)
        subject = str(record["subject_key"])
        previous_split = subject_splits.setdefault(subject, str(record["split"]))
        if previous_split != record["split"]:
            raise AnatomicalDataError(f"Subject {subject} appears in multiple data splits.")
        datasets.add(str(record["dataset"]))
        resolved: dict[str, str] = {}
        for field in ("image_path", "label_path", "metadata_path"):
            path_value = Path(str(record[field]))
            path = (root / path_value).resolve()
            if not path.is_relative_to(root):
                raise AnatomicalDataError(f"Manifest record {index} path escapes the data root.")
            if not path.is_file():
                raise AnatomicalDataError(f"Manifest record {index} file does not exist: {path}.")
            resolved[field] = str(path)
        selected_records.append({**record, **resolved})

    if not selected_records:
        raise AnatomicalDataError("Manifest contains no anatomy-task records.")
    if len(datasets) > 1:
        raise AnatomicalDataError(
            "Manifest mixes datasets. Prepare and train each cohort separately unless its access terms explicitly permit pooling."
        )
    splits = {record["split"] for record in selected_records}
    if splits != {"train", "validation", "test"}:
        raise AnatomicalDataError("Anatomical manifest must contain train, validation, and test subjects.")
    return selected_records


def _load_nifti(path: Path, description: str) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    try:
        image = nib.load(str(path))
        data = np.asanyarray(image.dataobj)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        raise AnatomicalDataError(f"Could not load {description} {path}: {error}") from error
    if data.size == 0 or not np.isfinite(data).all():
        raise AnatomicalDataError(f"{description} is empty or contains non-finite values: {path}.")
    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise AnatomicalDataError(f"{description} has an invalid or singular affine: {path}.")
    return image, data


def _require_mm(image: nib.spatialimages.SpatialImage, description: str) -> None:
    if image.header.__class__.__name__ == "MGHHeader":
        return
    units = image.header.get_xyzt_units()[0]
    if units != "mm":
        raise AnatomicalDataError(f"{description} must declare millimeter spatial units; got {units!r}.")


def _select_t1(image_data: np.ndarray, metadata_path: Path) -> np.ndarray:
    if image_data.ndim == 3:
        return image_data
    if image_data.ndim != 4:
        raise AnatomicalDataError(f"Prepared MRI must be 3D or 4D channel-last, got {image_data.shape}.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        channel_order = metadata["modalities_in_channel_order"]
        t1_index = channel_order.index("T1")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise AnatomicalDataError(f"Could not find T1 channel in metadata {metadata_path}.") from error
    if image_data.shape[-1] != len(channel_order):
        raise AnatomicalDataError("MRI channel count does not match the preprocessing sidecar.")
    return image_data[..., t1_index]


def _prepare_pair(
    image_path: Path,
    label_path: Path,
    metadata_path: Path,
) -> tuple[np.ndarray, np.ndarray, nib.spatialimages.SpatialImage, np.ndarray]:
    image, image_data = _load_nifti(image_path, "MRI")
    label, label_data = _load_nifti(label_path, "segmentation")
    _require_mm(image, "MRI")
    _require_mm(label, "Segmentation")
    if image_data.ndim not in {3, 4} or label_data.ndim != 3:
        raise AnatomicalDataError("MRI must be 3D/channel-last 4D and segmentation must be 3D.")
    if image_data.shape[:3] != label_data.shape or not np.allclose(image.affine, label.affine, atol=1e-4, rtol=0):
        raise AnatomicalDataError("MRI and segmentation must have identical spatial shape and affine.")
    t1 = _select_t1(image_data, metadata_path)
    canonical_image = nib.as_closest_canonical(nib.Nifti1Image(t1.astype(np.float32), image.affine, image.header))
    canonical_label = nib.as_closest_canonical(nib.Nifti1Image(label_data, label.affine, label.header))
    resampled_image = resample_to_output(canonical_image, voxel_sizes=SPACING_MM, order=3)
    resampled_label = resample_from_to(
        canonical_label,
        (resampled_image.shape, resampled_image.affine),
        order=0,
    )
    image_array = normalize_mri(np.asanyarray(resampled_image.dataobj))
    label_array = map_anatomical_labels(np.asanyarray(resampled_label.dataobj))
    if not np.any((label_array != IGNORE_INDEX) & (label_array > 0)):
        raise AnatomicalDataError("Segmentation contains no recognized target anatomical structures.")
    return image_array, label_array, image, np.asarray(resampled_image.affine, dtype=np.float64)


def _surface_distance_metrics(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> tuple[float | None, float | None]:
    """Compute symmetric HD95 and ASSD in millimeters using surface voxel distances."""
    if not pred_mask.any() or not ref_mask.any():
        return None, None
    from scipy.ndimage import binary_erosion, generate_binary_structure
    from scipy.spatial import cKDTree

    spacing = np.asarray(spacing_mm, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise AnatomicalDataError("spacing_mm must contain three positive finite values.")
    connectivity = generate_binary_structure(3, 1)
    pred_surface = pred_mask & ~binary_erosion(pred_mask, structure=connectivity, border_value=0)
    ref_surface = ref_mask & ~binary_erosion(ref_mask, structure=connectivity, border_value=0)
    pred_points = np.argwhere(pred_surface).astype(np.float64) * spacing
    ref_points = np.argwhere(ref_surface).astype(np.float64) * spacing
    if not len(pred_points) or not len(ref_points):
        return None, None
    dist_pred_to_ref, _ = cKDTree(ref_points).query(pred_points)
    dist_ref_to_pred, _ = cKDTree(pred_points).query(ref_points)
    all_distances = np.concatenate((dist_pred_to_ref, dist_ref_to_pred))
    hd95_mm = float(np.percentile(all_distances, 95))
    assd_mm = float(0.5 * (dist_pred_to_ref.mean() + dist_ref_to_pred.mean()))
    return hd95_mm, assd_mm


def segmentation_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    voxel_volume_mm3: float | None = None,
    spacing_mm: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    pred = np.asarray(prediction)
    ref = np.asarray(reference)
    if pred.shape != ref.shape or pred.ndim != 3:
        raise AnatomicalDataError("Prediction and reference must be 3D arrays with identical shape.")
    if not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise AnatomicalDataError("Metric inputs must be finite.")
    if voxel_volume_mm3 is not None and (not math.isfinite(voxel_volume_mm3) or voxel_volume_mm3 <= 0):
        raise AnatomicalDataError("Voxel volume must be positive and finite.")
    classes: dict[str, Any] = {}
    dice_scores: list[float] = []
    iou_scores: list[float] = []
    hd95_scores: list[float] = []
    assd_scores: list[float] = []
    for class_id in LABEL_IDS[1:]:
        pred_mask = pred == class_id
        ref_mask = ref == class_id
        pred_count = int(pred_mask.sum())
        ref_count = int(ref_mask.sum())
        if pred_count == 0 and ref_count == 0:
            classes[str(class_id)] = None
            continue
        intersection = int(np.logical_and(pred_mask, ref_mask).sum())
        union = pred_count + ref_count - intersection
        dice = 2.0 * intersection / (pred_count + ref_count)
        iou = intersection / union
        precision = intersection / pred_count if pred_count else 0.0
        recall = intersection / ref_count if ref_count else 0.0
        hd95_mm: float | None = None
        assd_mm: float | None = None
        if spacing_mm is not None:
            hd95_mm, assd_mm = _surface_distance_metrics(pred_mask, ref_mask, spacing_mm)
        item: dict[str, float | int | str | None] = {
            "name": STRUCTURE_LABELS[class_id],
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "hd95_mm": hd95_mm,
            "assd_mm": assd_mm,
            "prediction_voxels": pred_count,
            "reference_voxels": ref_count,
            "absolute_volume_error_mm3": (
                abs(pred_count - ref_count) * voxel_volume_mm3
                if voxel_volume_mm3 is not None
                else None
            ),
        }
        classes[str(class_id)] = item
        dice_scores.append(dice)
        iou_scores.append(iou)
        if hd95_mm is not None:
            hd95_scores.append(hd95_mm)
        if assd_mm is not None:
            assd_scores.append(assd_mm)
    return {
        "classes": classes,
        "macro_dice": float(np.mean(dice_scores)) if dice_scores else None,
        "macro_iou": float(np.mean(iou_scores)) if iou_scores else None,
        "macro_hd95_mm": float(np.mean(hd95_scores)) if hd95_scores else None,
        "macro_assd_mm": float(np.mean(assd_scores)) if assd_scores else None,
        "evaluated_structure_count": len(dice_scores),
    }


def structure_volume_summary(
    mask: np.ndarray,
    affine: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Summarize voxel counts, volumes (mm^3), and RAS centroids per present structure."""
    data = np.asarray(mask)
    if data.ndim != 3:
        raise AnatomicalDataError(f"Segmentation mask must be 3D, got shape {data.shape}.")
    affine_matrix = np.asarray(affine, dtype=np.float64)
    if affine_matrix.shape != (4, 4) or not np.isfinite(affine_matrix).all():
        raise AnatomicalDataError("Affine matrix must be finite and 4x4.")
    det = abs(float(np.linalg.det(affine_matrix[:3, :3])))
    if det < 1e-8:
        raise AnatomicalDataError("Affine matrix is singular.")
    summary: dict[str, dict[str, Any]] = {}
    for class_id in LABEL_IDS[1:]:
        coords = np.argwhere(data == class_id)
        if not len(coords):
            continue
        voxel_count = int(len(coords))
        centroid_voxel = coords.mean(axis=0)
        centroid_world = nib.affines.apply_affine(affine_matrix, centroid_voxel)
        summary[str(class_id)] = {
            "name": STRUCTURE_LABELS[class_id],
            "voxel_count": voxel_count,
            "volume_mm3": voxel_count * det,
            "centroid_mm": [float(value) for value in centroid_world],
            "bbox_voxel_min": [int(value) for value in coords.min(axis=0)],
            "bbox_voxel_max": [int(value) for value in coords.max(axis=0)],
        }
    return summary


def restore_prediction_to_source(
    canonical_prediction: np.ndarray,
    resampled_affine: np.ndarray,
    source_image: nib.spatialimages.SpatialImage,
) -> np.ndarray:
    """Resample a canonical 1-mm mask to source voxels and restore source axes."""
    canonical = nib.Nifti1Image(
        np.asarray(canonical_prediction, dtype=np.int16),
        np.asarray(resampled_affine, dtype=np.float64),
    )
    source_canonical = nib.as_closest_canonical(source_image)
    restored_canonical = resample_from_to(
        canonical,
        (source_canonical.shape[:3], source_canonical.affine),
        order=0,
    )
    source_orientation = nib.orientations.io_orientation(source_image.affine)
    canonical_orientation = nib.orientations.io_orientation(source_canonical.affine)
    inverse_transform = nib.orientations.ornt_transform(canonical_orientation, source_orientation)
    return nib.orientations.apply_orientation(np.asanyarray(restored_canonical.dataobj), inverse_transform)


def save_source_space_mask(
    prediction: np.ndarray,
    source_image: nib.spatialimages.SpatialImage,
    output_path: Path,
) -> None:
    affine = np.asarray(source_image.affine, dtype=np.float64)
    is_mgh = source_image.header.__class__.__name__ == "MGHHeader"
    if is_mgh:
        header = nib.Nifti1Header()
        header.set_data_dtype(np.int16)
        header.set_xyzt_units("mm")
        output = nib.Nifti1Image(np.asarray(prediction, dtype=np.int16), affine, header=header)
        output.set_qform(affine, code=1)
        output.set_sform(affine, code=1)
    else:
        header = source_image.header.copy()
        header.set_data_dtype(np.int16)
        output = nib.Nifti1Image(np.asarray(prediction, dtype=np.int16), affine, header=header)
        if hasattr(header, "get_qform"):
            qform, qcode = header.get_qform(coded=True)
            sform, scode = header.get_sform(coded=True)
            if qform is not None:
                output.set_qform(qform, int(qcode))
            if sform is not None:
                output.set_sform(sform, int(scode))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(output_path))


def export_structure_meshes(
    prediction: np.ndarray,
    affine: np.ndarray,
    output_directory: Path,
) -> list[Path]:
    """Export one PLY surface per present structure with vertices in world millimeters."""
    from skimage.measure import marching_cubes

    affine_matrix = np.asarray(affine, dtype=np.float64)
    if affine_matrix.shape != (4, 4) or not np.isfinite(affine_matrix).all():
        raise AnatomicalDataError("Mesh affine must be finite and 4x4.")
    voxel_volume_mm3 = abs(float(np.linalg.det(affine_matrix[:3, :3])))
    if voxel_volume_mm3 < 1e-8:
        raise AnatomicalDataError("Mesh affine is singular.")
    output_directory.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    manifest_entries: list[dict[str, Any]] = []
    for class_id in LABEL_IDS[1:]:
        binary = np.asarray(prediction == class_id, dtype=np.uint8)
        voxel_count = int(binary.sum())
        if voxel_count == 0:
            continue
        padded = np.pad(binary, 1)
        vertices, faces, _, _ = marching_cubes(padded, level=0.5)
        vertices -= 1
        world_vertices = nib.affines.apply_affine(affine_matrix, vertices)
        if np.linalg.det(affine_matrix[:3, :3]) < 0:
            faces = faces[:, ::-1]
        name = STRUCTURE_LABELS[class_id].lower().replace(" ", "_")
        path = output_directory / f"{class_id:03d}_{name}.ply"
        with path.open("w", encoding="ascii", newline="\n") as mesh:
            mesh.write("ply\nformat ascii 1.0\n")
            mesh.write("comment vertex coordinates are world millimeters (input affine)\n")
            mesh.write(f"element vertex {len(world_vertices)}\n")
            mesh.write("property float x\nproperty float y\nproperty float z\n")
            mesh.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
            for x, y, z in world_vertices:
                mesh.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
            for a, b, c in faces:
                mesh.write(f"3 {int(a)} {int(b)} {int(c)}\n")
        outputs.append(path)
        manifest_entries.append({
            "label_id": class_id,
            "name": STRUCTURE_LABELS[class_id],
            "file": path.name,
            "voxel_count": voxel_count,
            "volume_mm3": voxel_count * voxel_volume_mm3,
            "vertex_count": int(len(world_vertices)),
            "face_count": int(len(faces)),
        })
    (output_directory / "meshes_manifest.json").write_text(
        json.dumps(
            {
                "coordinate_frame": "world_mm_from_affine",
                "axis_codes": list(nib.aff2axcodes(affine_matrix)),
                "voxel_volume_mm3": voxel_volume_mm3,
                "structures": manifest_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return outputs


def build_monai_model():
    """Create the 3D MONAI U-Net used by both training and inference."""
    try:
        from monai.networks.nets import UNet
    except ImportError as error:
        raise RuntimeError("MONAI is required. Install project requirements before running the model.") from error
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=len(LABEL_IDS),
        channels=MODEL_CHANNELS,
        strides=MODEL_STRIDES,
        num_res_units=MODEL_NUM_RES_UNITS,
    )


def torch_masked_dice_ce_loss(logits, targets):
    """MONAI/PyTorch training loss that ignores non-target aseg structures."""
    import torch
    import torch.nn.functional as functional

    valid = targets != IGNORE_INDEX
    if not torch.any(valid):
        raise AnatomicalDataError("Training crop contains no supervised voxels.")
    cross_entropy = functional.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX)
    safe_targets = targets.masked_fill(~valid, 0)
    one_hot = functional.one_hot(safe_targets, num_classes=len(LABEL_IDS)).movedim(-1, 1).float()
    probabilities = logits.softmax(dim=1) * valid.unsqueeze(1)
    one_hot = one_hot * valid.unsqueeze(1)
    spatial_axes = tuple(range(2, logits.ndim))
    intersection = (probabilities * one_hot).sum(dim=spatial_axes)
    denominator = probabilities.sum(dim=spatial_axes) + one_hot.sum(dim=spatial_axes)
    present = denominator > 0
    dice = (2 * intersection + 1e-5) / (denominator + 1e-5)
    dice_loss = 1 - dice[present].mean()
    return 0.5 * cross_entropy + 0.5 * dice_loss


def _pad_and_crop(image: np.ndarray, labels: np.ndarray, patch_size: tuple[int, int, int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    padding = [(0, max(0, patch_size[axis] - image.shape[axis])) for axis in range(3)]
    image = np.pad(image, padding, mode="constant")
    labels = np.pad(labels, padding, mode="constant", constant_values=IGNORE_INDEX)
    foreground_coordinates = np.empty((0, 3), dtype=np.int64)
    if rng.random() < FOREGROUND_PATCH_PROBABILITY:
        foreground_coordinates = np.argwhere((labels > 0) & (labels != IGNORE_INDEX))
    if len(foreground_coordinates):
        center = foreground_coordinates[int(rng.integers(len(foreground_coordinates)))]
        starts = [
            min(max(int(center[axis]) - patch_size[axis] // 2, 0), image.shape[axis] - patch_size[axis])
            for axis in range(3)
        ]
    else:
        starts = []
        for _ in range(32):
            candidate_starts = [
                int(rng.integers(0, image.shape[axis] - patch_size[axis] + 1))
                for axis in range(3)
            ]
            candidate = tuple(
                slice(candidate_starts[axis], candidate_starts[axis] + patch_size[axis])
                for axis in range(3)
            )
            if np.any(labels[candidate] != IGNORE_INDEX):
                starts = candidate_starts
                break
        if not starts:
            supervised_coordinates = np.argwhere(labels != IGNORE_INDEX)
            if not len(supervised_coordinates):
                raise AnatomicalDataError("Segmentation has no supervised background or target voxels.")
            if not len(foreground_coordinates):
                foreground_coordinates = np.argwhere((labels > 0) & (labels != IGNORE_INDEX))
            center_candidates = foreground_coordinates if len(foreground_coordinates) else supervised_coordinates
            center = center_candidates[int(rng.integers(len(center_candidates)))]
            starts = [
                min(max(int(center[axis]) - patch_size[axis] // 2, 0), image.shape[axis] - patch_size[axis])
                for axis in range(3)
            ]
    crop_slices = tuple(slice(starts[axis], starts[axis] + patch_size[axis]) for axis in range(3))
    cropped_image = image[crop_slices].copy()
    cropped_labels = labels[crop_slices].copy()
    for axis in range(3):
        if rng.random() < 0.5:
            cropped_image = np.flip(cropped_image, axis=axis)
            cropped_labels = np.flip(cropped_labels, axis=axis)
            if axis == 0:
                original_labels = cropped_labels.copy()
                for left_class, right_class in LEFT_RIGHT_CLASS_PAIRS:
                    cropped_labels[original_labels == left_class] = right_class
                    cropped_labels[original_labels == right_class] = left_class
    if rng.random() < 0.5:
        foreground = cropped_image != 0
        if foreground.any():
            cropped_image[foreground] = (
                cropped_image[foreground] * float(rng.uniform(0.9, 1.1))
                + float(rng.uniform(-0.1, 0.1))
            )
    return np.ascontiguousarray(cropped_image), np.ascontiguousarray(cropped_labels)


def make_training_dataset(
    records: list[dict[str, Any]],
    patch_size: tuple[int, int, int],
    patches_per_volume: int,
    seed: int,
    cache_volumes: bool = False,
):
    import torch
    from torch.utils.data import Dataset

    prepared_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if cache_volumes:
        for record_index, record in enumerate(records):
            image, labels, _, _ = _prepare_pair(
                Path(record["image_path"]),
                Path(record["label_path"]),
                Path(record["metadata_path"]),
            )
            prepared_cache[record_index] = (image, labels)

    class VolumeDataset(Dataset):
        def __init__(self) -> None:
            self.records = records
            self.patch_size = patch_size
            self.patches_per_volume = patches_per_volume
            self.epoch = 0

        def __len__(self) -> int:
            return len(self.records) * self.patches_per_volume

        def __getitem__(self, index: int):
            record_index = index // self.patches_per_volume
            if record_index in prepared_cache:
                image, labels = prepared_cache[record_index]
            else:
                record = self.records[record_index]
                image, labels, _, _ = _prepare_pair(
                    Path(record["image_path"]),
                    Path(record["label_path"]),
                    Path(record["metadata_path"]),
                )
            worker = torch.utils.data.get_worker_info()
            worker_seed = int(worker.seed) if worker else seed
            rng = np.random.default_rng(
                np.random.SeedSequence((seed, self.epoch, index, worker_seed))
            )
            image, labels = _pad_and_crop(image, labels, self.patch_size, rng)
            return torch.from_numpy(image[None]), torch.from_numpy(labels.astype(np.int64))

    return VolumeDataset()


def infer_volume(
    model,
    image_path: Path,
    metadata_path: Path,
    patch_size: tuple[int, int, int],
    device: str,
) -> tuple[np.ndarray, nib.spatialimages.SpatialImage, np.ndarray]:
    import torch
    from monai.inferers import sliding_window_inference

    image, raw = _load_nifti(image_path, "MRI")
    _require_mm(image, "MRI")
    t1 = _select_t1(raw, metadata_path)
    canonical_image = nib.as_closest_canonical(nib.Nifti1Image(t1.astype(np.float32), image.affine, image.header))
    resampled = resample_to_output(canonical_image, voxel_sizes=SPACING_MM, order=3)
    normalized = normalize_mri(np.asanyarray(resampled.dataobj))
    original_shape = normalized.shape
    padding = [(0, max(0, patch_size[axis] - original_shape[axis])) for axis in range(3)]
    normalized = np.pad(normalized, padding, mode="constant")
    tensor = torch.from_numpy(normalized[None, None]).to(device)
    with torch.inference_mode():
        logits = sliding_window_inference(
            tensor,
            roi_size=patch_size,
            sw_batch_size=1,
            predictor=model,
            overlap=0.25,
        )
    crop = tuple(slice(0, original_shape[axis]) for axis in range(3))
    prediction = logits.argmax(dim=1)[0].cpu().numpy()[crop]
    raw_labels = np.zeros(prediction.shape, dtype=np.int16)
    for class_id, label_id in enumerate(LABEL_IDS):
        raw_labels[prediction == class_id] = label_id
    return raw_labels, image, np.asarray(resampled.affine, dtype=np.float64)


def evaluate_volume(
    model,
    image_path: Path,
    label_path: Path,
    metadata_path: Path,
    patch_size: tuple[int, int, int],
    device: str,
) -> dict[str, Any]:
    import torch

    image, label, source_image, resampled_affine = _prepare_pair(image_path, label_path, metadata_path)
    padding = [(0, max(0, patch_size[axis] - image.shape[axis])) for axis in range(3)]
    image_padded = np.pad(image, padding, mode="constant")
    tensor = torch.from_numpy(image_padded[None, None]).to(device)
    from monai.inferers import sliding_window_inference

    with torch.inference_mode():
        logits = sliding_window_inference(
            tensor,
            roi_size=patch_size,
            sw_batch_size=1,
            predictor=model,
            overlap=0.25,
        )
    crop = tuple(slice(0, image.shape[axis]) for axis in range(3))
    prediction = logits.argmax(dim=1)[0].cpu().numpy()[crop]
    prediction_raw = np.zeros(prediction.shape, dtype=np.int16)
    for class_id, label_id in enumerate(LABEL_IDS):
        prediction_raw[prediction == class_id] = label_id
    reference_raw = np.zeros(label.shape, dtype=np.int16)
    for class_id, label_id in enumerate(LABEL_IDS):
        reference_raw[label == class_id] = label_id
    valid = label != IGNORE_INDEX
    voxel_volume = abs(float(np.linalg.det(resampled_affine[:3, :3])))
    spacing_mm = tuple(float(value) for value in np.linalg.norm(resampled_affine[:3, :3], axis=0))
    metrics = segmentation_metrics(
        np.where(valid, prediction_raw, -1),
        np.where(valid, reference_raw, -1),
        voxel_volume_mm3=voxel_volume,
        spacing_mm=spacing_mm,
    )
    metrics["subject_key"] = None
    metrics["source_shape_xyz"] = list(source_image.shape[:3])
    return metrics
