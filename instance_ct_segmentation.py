"""Research-only 3D INSTANCE CT hemorrhage segmentation utilities."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from prepare_instance_2022 import (
    DATASET_NAME,
)


TASK_NAME = "INSTANCE_2022_ICH"
ARCHITECTURE_NAME = "MONAI 3D UNet"
DEFAULT_CHECKPOINT_PATH = Path("research_checkpoints") / "instance_ct_ich_unet.pt"
DEFAULT_CHANNELS = (16, 32, 64, 128)
DEFAULT_STRIDES = ((2, 2, 1), (2, 2, 1), (2, 2, 2))
DEFAULT_NUM_RES_UNITS = 2
DEFAULT_PATCH_SIZE = (128, 128, 32)
DEFAULT_FOREGROUND_PATCH_PROBABILITY = 0.75
DEFAULT_THRESHOLD = 0.5
LABEL_METADATA = {
    "background": 0,
    "intracranial_hemorrhage": 1,
}
CLINICAL_LIMITATION = (
    "Research-only intracranial hemorrhage segmentation on non-contrast head CT. "
    "Not clinically validated; not a tumour detector or general abnormality detector."
)


class InstanceCTError(ValueError):
    """Raised when an INSTANCE CT manifest, sample, or checkpoint violates its contract."""


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InstanceCTError(f"Could not read {description} {path}: {error}") from error
    if not isinstance(value, dict):
        raise InstanceCTError(f"{description} must contain a JSON object: {path}.")
    return value


def preprocessing_contract(preparation: dict[str, Any]) -> dict[str, Any]:
    window = preparation.get("windowing")
    if not isinstance(window, dict):
        raise InstanceCTError("Preparation report is missing the CT windowing configuration.")
    if (
        window.get("name") != "brain"
        or window.get("normalization") != "clip then linear scale to [0, 1]"
        or not str(preparation.get("intensity_units", "")).startswith("HU")
    ):
        raise InstanceCTError("Preparation report does not declare the supported CT HU/window contract.")
    try:
        spacing = tuple(float(value) for value in preparation["target_spacing_mm"])
        center = float(window["center_hu"])
        width = float(window["width_hu"])
    except (KeyError, TypeError, ValueError) as error:
        raise InstanceCTError("Preparation report has invalid spacing or CT window metadata.") from error
    if len(spacing) != 3 or any(not math.isfinite(value) or value <= 0 for value in spacing):
        raise InstanceCTError("Preparation report target spacing must contain three positive values.")
    if not math.isfinite(center) or not math.isfinite(width) or width <= 0:
        raise InstanceCTError("Preparation report CT window must have a finite center and positive width.")
    if preparation.get("interpolation") != {"CT": "linear", "labels": "nearest"}:
        raise InstanceCTError("Preparation report must declare linear CT and nearest-neighbor label interpolation.")
    return {
        "contract": "instance_ct_preprocessed_v1",
        "input_modality": "CT",
        "orientation": "RAS",
        "target_spacing_mm": list(spacing),
        "window": {
            "name": "brain",
            "center_hu": center,
            "width_hu": width,
            "lower_hu": center - width / 2,
            "upper_hu": center + width / 2,
        },
        "normalization": "clip_HU_window_then_linear_scale_to_0_1",
        "image_interpolation": "linear",
        "label_interpolation": "nearest",
    }


def _safe_file(root: Path, record: dict[str, Any], key: str, index: int) -> Path:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise InstanceCTError(f"Manifest record {index} is missing {key}.")
    path = (root / Path(value)).resolve()
    if not path.is_relative_to(root):
        raise InstanceCTError(f"Manifest record {index} {key} escapes the data root.")
    if not path.is_file():
        raise InstanceCTError(f"Manifest record {index} {key} does not exist: {path}.")
    return path


def load_instance_ct_manifest(
    manifest_path: Path,
    data_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Load supervised records from the prepared training cohort and verify its attestations."""
    root = data_root.resolve()
    if not root.is_dir():
        raise InstanceCTError(f"Prepared data root does not exist: {root}.")
    preparation = _read_json(root / "preparation.json", "preparation report")
    if preparation.get("dataset") != DATASET_NAME:
        raise InstanceCTError("Prepared data is not identified as INSTANCE_2022.")
    if preparation.get("challenge_terms_reviewed") is not True:
        raise InstanceCTError("Challenge terms were not attested in preparation.json.")
    contract = preprocessing_contract(preparation)

    records: list[dict[str, Any]] = []
    try:
        with manifest_path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise InstanceCTError(f"Invalid JSON on manifest line {index}: {error}") from error
                if not isinstance(record, dict):
                    raise InstanceCTError(f"Manifest line {index} must contain a JSON object.")
                if record.get("task") != "ct_ich":
                    continue
                if (
                    record.get("dataset") != DATASET_NAME
                    or record.get("official_split") != "train"
                    or record.get("modality") != "CT"
                    or record.get("label_kind") != "binary_ich"
                    or record.get("label_path") is None
                ):
                    raise InstanceCTError(
                        f"Manifest line {index} is not a labelled official INSTANCE training case."
                    )
                if record.get("split") not in {"train", "validation"}:
                    raise InstanceCTError(
                        f"Manifest line {index} has invalid supervised split {record.get('split')!r}."
                    )
                for field in ("subject_key", "session_id", "label_provenance"):
                    if not isinstance(record.get(field), str) or not record[field]:
                        raise InstanceCTError(f"Manifest line {index} is missing {field}.")
                subject_key = record["subject_key"]
                if (
                    subject_key in {".", ".."}
                    or "/" in subject_key
                    or "\\" in subject_key
                    or Path(subject_key).name != subject_key
                ):
                    raise InstanceCTError(f"Manifest line {index} has an unsafe subject key.")
                image_path = _safe_file(root, record, "image_path", index)
                label_path = _safe_file(root, record, "label_path", index)
                metadata_path = _safe_file(root, record, "metadata_path", index)
                metadata = _read_json(metadata_path, "case metadata")
                case_window = metadata.get("window")
                case_spacing = metadata.get("target_spacing_mm")
                if metadata.get("hu_attestation_confirmed") is not True:
                    raise InstanceCTError(f"Case {record['subject_key']} lacks HU provenance attestation.")
                if metadata.get("challenge_terms_reviewed") is not True:
                    raise InstanceCTError(f"Case {record['subject_key']} lacks challenge-terms attestation.")
                if metadata.get("mask_interpolation") != "nearest":
                    raise InstanceCTError(f"Case {record['subject_key']} was not prepared with nearest labels.")
                if (
                    not isinstance(case_window, dict)
                    or case_window.get("center_hu") != contract["window"]["center_hu"]
                    or case_window.get("width_hu") != contract["window"]["width_hu"]
                    or not isinstance(case_spacing, list)
                    or not np.allclose(case_spacing, contract["target_spacing_mm"], atol=1e-6, rtol=0)
                ):
                    raise InstanceCTError(
                        f"Case {record['subject_key']} preprocessing differs from preparation.json."
                    )
                image = nib.load(str(image_path))
                label = nib.load(str(label_path))
                prepared_geometry = metadata.get("preprocessed_geometry")
                if (
                    image.ndim != 3
                    or label.ndim != 3
                    or image.shape != label.shape
                    or image.header.get_xyzt_units()[0] != "mm"
                    or label.header.get_xyzt_units()[0] != "mm"
                    or not np.allclose(image.affine, label.affine, atol=1e-4, rtol=0)
                ):
                    raise InstanceCTError(
                        f"Case {record['subject_key']} prepared CT and mask geometry is inconsistent."
                    )
                if not isinstance(prepared_geometry, dict):
                    raise InstanceCTError(f"Case {record['subject_key']} lacks prepared geometry metadata.")
                if prepared_geometry.get("shape_xyz") != list(image.shape):
                    raise InstanceCTError(f"Case {record['subject_key']} metadata shape does not match its CT.")
                if not np.allclose(
                    image.affine,
                    prepared_geometry.get("affine"),
                    atol=1e-4,
                    rtol=0,
                ):
                    raise InstanceCTError(f"Case {record['subject_key']} metadata affine does not match its CT.")
                actual_spacing = np.linalg.norm(np.asarray(image.affine)[:3, :3], axis=0)
                if (
                    tuple(nib.aff2axcodes(image.affine)) != ("R", "A", "S")
                    or not np.allclose(actual_spacing, contract["target_spacing_mm"], atol=1e-3, rtol=0)
                ):
                    raise InstanceCTError(f"Case {record['subject_key']} does not match the CT target grid.")
                records.append(
                    {
                        **record,
                        "image_path": image_path,
                        "label_path": label_path,
                        "metadata_path": metadata_path,
                        "_metadata": metadata,
                    }
                )
    except OSError as error:
        raise InstanceCTError(f"Could not read training manifest {manifest_path}: {error}") from error
    if not records:
        raise InstanceCTError(f"Manifest has no labelled INSTANCE CT records: {manifest_path}.")

    keys: set[tuple[str, str, str]] = set()
    subject_splits: dict[str, str] = {}
    for record in records:
        key = (record["dataset"], record["subject_key"], record["session_id"])
        if key in keys:
            raise InstanceCTError(f"Duplicate dataset/subject/session record: {key}.")
        keys.add(key)
        previous = subject_splits.setdefault(record["subject_key"], record["split"])
        if previous != record["split"]:
            raise InstanceCTError(f"Subject split leakage for {record['subject_key']}.")
    if not any(record["split"] == "train" for record in records):
        raise InstanceCTError("Manifest has no training cases.")
    if not any(record["split"] == "validation" for record in records):
        raise InstanceCTError("Manifest has no validation cases.")
    if len({record["subject_key"] for record in records if record["split"] == "train"} & {
        record["subject_key"] for record in records if record["split"] == "validation"
    }):
        raise InstanceCTError("Subject leakage detected between training and validation.")
    return records, preparation, contract


def load_prepared_case(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        image = nib.load(str(record["image_path"]))
        label = nib.load(str(record["label_path"]))
        metadata = record.get("_metadata")
        if metadata is None:
            metadata = json.loads(Path(record["metadata_path"]).read_text(encoding="utf-8"))
        ct = image.get_fdata(dtype=np.float32)
        mask_values = label.get_fdata(dtype=np.float32)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError, json.JSONDecodeError) as error:
        raise InstanceCTError(f"Could not load prepared case {record.get('subject_key')}: {error}") from error
    if ct.ndim != 3 or mask_values.ndim != 3 or ct.shape != mask_values.shape:
        raise InstanceCTError(f"Prepared case {record.get('subject_key')} must be aligned 3D volumes.")
    if not np.isfinite(ct).all() or not np.isfinite(mask_values).all():
        raise InstanceCTError(f"Prepared case {record.get('subject_key')} contains non-finite values.")
    if float(ct.min()) < -1e-5 or float(ct.max()) > 1.00001:
        raise InstanceCTError(f"Prepared case {record.get('subject_key')} CT is not normalized to [0, 1].")
    if not np.allclose(mask_values, np.rint(mask_values), atol=1e-5, rtol=0):
        raise InstanceCTError(f"Prepared case {record.get('subject_key')} mask is not integer-valued.")
    rounded_mask = np.rint(mask_values).astype(np.int64)
    if not set(np.unique(rounded_mask).tolist()).issubset({0, 1}):
        raise InstanceCTError(f"Prepared case {record.get('subject_key')} has unsupported label values.")
    mask = rounded_mask.astype(np.uint8)
    if not np.allclose(image.affine, label.affine, atol=1e-4, rtol=0):
        raise InstanceCTError(f"Prepared case {record.get('subject_key')} image/mask affines differ.")
    return ct, mask, np.asarray(image.affine, dtype=np.float64), metadata


def build_instance_ct_unet(
    channels: tuple[int, ...] = DEFAULT_CHANNELS,
    strides: tuple[tuple[int, int, int], ...] = DEFAULT_STRIDES,
    num_res_units: int = DEFAULT_NUM_RES_UNITS,
):
    try:
        from monai.networks.nets import UNet
    except ImportError as error:
        raise RuntimeError("MONAI is required for 3D INSTANCE CT segmentation.") from error
    return UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=1,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        norm="INSTANCE",
    )


def build_dice_bce_loss():
    import torch.nn.functional as functional
    from monai.losses import DiceLoss

    dice_loss = DiceLoss(
        include_background=True,
        to_onehot_y=False,
        sigmoid=True,
        squared_pred=True,
        smooth_nr=1e-5,
        smooth_dr=1e-5,
        batch=True,
    )

    def loss(logits, targets):
        dice = dice_loss(logits, targets)
        bce = functional.binary_cross_entropy_with_logits(logits, targets)
        return 0.5 * dice + 0.5 * bce

    return loss


def sample_training_patch(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: tuple[int, int, int],
    rng: np.random.Generator,
    foreground_probability: float = DEFAULT_FOREGROUND_PATCH_PROBABILITY,
    augment: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if image.ndim != 3 or mask.shape != image.shape:
        raise InstanceCTError("CT patch sampling requires aligned 3D image and mask arrays.")
    if len(patch_size) != 3 or any(size < 1 for size in patch_size):
        raise InstanceCTError("Patch size must contain three positive dimensions.")
    if not 0 <= foreground_probability <= 1:
        raise InstanceCTError("Foreground sampling probability must be in [0, 1].")
    pad_width = tuple((0, max(0, patch_size[axis] - image.shape[axis])) for axis in range(3))
    if any(after for _, after in pad_width):
        image = np.pad(image, pad_width, mode="constant")
        mask = np.pad(mask, pad_width, mode="constant")

    shape = image.shape
    foreground = np.argwhere(mask > 0)
    if len(foreground) and rng.random() < foreground_probability:
        center = foreground[int(rng.integers(len(foreground)))]
        starts = [
            min(max(int(center[axis]) - patch_size[axis] // 2, 0), shape[axis] - patch_size[axis])
            for axis in range(3)
        ]
    else:
        starts = [
            int(rng.integers(0, shape[axis] - patch_size[axis] + 1))
            for axis in range(3)
        ]
    slices = tuple(slice(starts[axis], starts[axis] + patch_size[axis]) for axis in range(3))
    patch_image = image[slices].copy()
    patch_mask = mask[slices].copy()
    if augment:
        for axis in (0, 1):
            if rng.random() < 0.5:
                patch_image = np.flip(patch_image, axis=axis)
                patch_mask = np.flip(patch_mask, axis=axis)
        contrast = float(rng.uniform(0.9, 1.1))
        offset = float(rng.uniform(-0.05, 0.05))
        patch_image = np.clip(patch_image * contrast + offset, 0.0, 1.0)
    return (
        np.ascontiguousarray(patch_image[None], dtype=np.float32),
        np.ascontiguousarray(patch_mask[None], dtype=np.float32),
    )


def make_training_dataset(
    records: list[dict[str, Any]],
    patch_size: tuple[int, int, int],
    patches_per_volume: int,
    seed: int,
    foreground_probability: float = DEFAULT_FOREGROUND_PATCH_PROBABILITY,
    cache_volumes: bool = False,
):
    import torch
    from torch.utils.data import Dataset

    class InstanceCTPatchDataset(Dataset):
        epoch = 0

        def __init__(self) -> None:
            self.cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            if cache_volumes:
                for index, record in enumerate(records):
                    image, mask, _, _ = load_prepared_case(record)
                    self.cache[index] = (image, mask)

        def __len__(self) -> int:
            return len(records) * patches_per_volume

        def __getitem__(self, index: int):
            record_index = index // patches_per_volume
            record = records[record_index]
            if record_index not in self.cache:
                image, mask, _, _ = load_prepared_case(record)
            else:
                image, mask = self.cache[record_index]
            worker = torch.utils.data.get_worker_info()
            worker_seed = int(worker.seed) if worker else seed
            rng = np.random.default_rng(
                np.random.SeedSequence((seed, self.epoch, index, worker_seed))
            )
            patch_image, patch_mask = sample_training_patch(
                image,
                mask,
                patch_size,
                rng,
                foreground_probability=foreground_probability,
            )
            return torch.from_numpy(patch_image), torch.from_numpy(patch_mask)

    if not records:
        raise InstanceCTError("Cannot construct a training dataset without records.")
    if patches_per_volume < 1:
        raise InstanceCTError("Patches per volume must be positive.")
    return InstanceCTPatchDataset()


def predict_volume(
    model,
    ct_volume: np.ndarray,
    patch_size: tuple[int, int, int],
    device: str,
    threshold: float = DEFAULT_THRESHOLD,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from monai.inferers import sliding_window_inference

    if ct_volume.ndim != 3 or not np.isfinite(ct_volume).all():
        raise InstanceCTError("Inference requires a finite 3D normalized CT volume.")
    if not 0 <= threshold <= 1:
        raise InstanceCTError("Segmentation threshold must be in [0, 1].")
    if not 0 <= overlap < 1:
        raise InstanceCTError("Sliding-window overlap must be in [0, 1).")
    original_shape = ct_volume.shape
    padding = tuple((0, max(0, patch_size[axis] - original_shape[axis])) for axis in range(3))
    padded = np.pad(ct_volume, padding, mode="constant")
    tensor = torch.from_numpy(padded[None, None].astype(np.float32, copy=False)).to(device)
    model.eval()
    with torch.inference_mode():
        logits = sliding_window_inference(
            tensor,
            roi_size=patch_size,
            sw_batch_size=1,
            predictor=model,
            overlap=overlap,
            mode="gaussian",
        )
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
    crop = tuple(slice(0, size) for size in original_shape)
    probability = probability[crop].astype(np.float32, copy=False)
    return probability, (probability >= threshold).astype(np.uint8)


def segmentation_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    affine: np.ndarray,
) -> dict[str, float | None]:
    pred = np.asarray(prediction, dtype=bool)
    truth = np.asarray(reference, dtype=bool)
    if pred.ndim != 3 or pred.shape != truth.shape:
        raise InstanceCTError("Prediction and reference masks must be aligned 3D arrays.")
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise InstanceCTError("Metric affine must be a finite 4x4 matrix.")
    voxel_volume_mm3 = abs(float(np.linalg.det(matrix[:3, :3])))
    if voxel_volume_mm3 <= 1e-8:
        raise InstanceCTError("Metric affine must have nonzero physical voxel volume.")
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    pred_count = tp + fp
    truth_count = tp + fn
    dice_denominator = 2 * tp + fp + fn
    dice = 1.0 if dice_denominator == 0 else 2.0 * tp / dice_denominator
    precision = tp / pred_count if pred_count else (1.0 if truth_count == 0 else 0.0)
    recall = tp / truth_count if truth_count else 1.0
    voxel_volume_ml = abs(float(np.linalg.det(matrix[:3, :3]))) / 1000.0
    predicted_volume_ml = pred_count * voxel_volume_ml
    reference_volume_ml = truth_count * voxel_volume_ml
    signed_volume_error_ml = predicted_volume_ml - reference_volume_ml
    absolute_volume_error_ml = abs(signed_volume_error_ml)
    relative_volume_error_percent = (
        100.0 * absolute_volume_error_ml / reference_volume_ml if reference_volume_ml > 0 else None
    )
    return {
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "predicted_volume_ml": float(predicted_volume_ml),
        "reference_volume_ml": float(reference_volume_ml),
        "signed_volume_error_ml": float(signed_volume_error_ml),
        "absolute_volume_error_ml": float(absolute_volume_error_ml),
        "relative_volume_error_percent": (
            None if relative_volume_error_percent is None else float(relative_volume_error_percent)
        ),
    }


def restore_prediction_to_source(
    prediction: np.ndarray,
    prediction_affine: np.ndarray,
    metadata: dict[str, Any],
) -> nib.Nifti1Image:
    """Resample a binary prepared-grid mask to the source geometry recorded by preparation."""
    source = metadata.get("source_geometry")
    if not isinstance(source, dict):
        raise InstanceCTError("Case metadata is missing source geometry.")
    try:
        shape = tuple(int(value) for value in source["shape_xyz"])
        affine = np.asarray(source["affine"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise InstanceCTError("Case source geometry metadata is invalid.") from error
    if len(shape) != 3 or any(size < 1 for size in shape):
        raise InstanceCTError("Source geometry must contain a positive 3D shape.")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise InstanceCTError("Source geometry affine must be finite and 4x4.")
    if abs(float(np.linalg.det(affine[:3, :3]))) <= 1e-8:
        raise InstanceCTError("Source geometry affine must have nonzero physical voxel volume.")
    if source.get("spatial_units") != "mm":
        raise InstanceCTError("Source geometry must declare millimeter units.")
    values = np.asarray(prediction)
    if values.ndim != 3 or not np.isfinite(values).all():
        raise InstanceCTError("Prediction must be a finite 3D array.")
    if not np.allclose(values, np.rint(values), atol=1e-5, rtol=0):
        raise InstanceCTError("Prediction mask must contain integer label values.")
    rounded = np.rint(values).astype(np.int64)
    if not set(np.unique(rounded).tolist()).issubset({0, 1}):
        raise InstanceCTError("Prediction mask values must be a subset of {0, 1}.")
    labels = rounded.astype(np.uint8)
    prediction_affine = np.asarray(prediction_affine, dtype=np.float64)
    if prediction_affine.shape != (4, 4) or not np.isfinite(prediction_affine).all():
        raise InstanceCTError("Prediction affine must be a finite 4x4 matrix.")
    if abs(float(np.linalg.det(prediction_affine[:3, :3]))) <= 1e-8:
        raise InstanceCTError("Prediction affine must have nonzero physical voxel volume.")

    prepared = nib.Nifti1Image(labels, np.asarray(prediction_affine, dtype=np.float64))
    restored = resample_from_to(prepared, (shape, affine), order=0)
    restored_data = np.rint(np.asanyarray(restored.dataobj)).astype(np.uint8)
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    header.set_xyzt_units("mm")
    output = nib.Nifti1Image(restored_data, affine, header=header)
    qform = source.get("qform")
    sform = source.get("sform")
    qcode = int(source.get("qform_code") or 1)
    scode = int(source.get("sform_code") or 1)
    output.set_qform(affine if qform is None else np.asarray(qform, dtype=np.float64), qcode)
    output.set_sform(affine if sform is None else np.asarray(sform, dtype=np.float64), scode)
    return output


def save_patient_space_prediction(
    prediction: np.ndarray,
    prediction_affine: np.ndarray,
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(
        restore_prediction_to_source(prediction, prediction_affine, metadata),
        str(output_path),
    )


def evaluate_records(
    model,
    records: list[dict[str, Any]],
    patch_size: tuple[int, int, int],
    device: str,
    threshold: float = DEFAULT_THRESHOLD,
    prediction_dir: Path | None = None,
) -> dict[str, Any]:
    if not records:
        raise InstanceCTError("Full-volume evaluation requires labelled cases.")
    case_results: list[dict[str, Any]] = []
    for record in records:
        ct, reference, affine, metadata = load_prepared_case(record)
        probability, prediction = predict_volume(model, ct, patch_size, device, threshold)
        metrics = segmentation_metrics(prediction, reference, affine)
        result: dict[str, Any] = {
            "subject_key": record["subject_key"],
            "split": record["split"],
            "metrics": metrics,
        }
        if prediction_dir is not None:
            prediction_path = prediction_dir / f"{record['subject_key']}_ich.nii.gz"
            save_patient_space_prediction(
                prediction,
                affine,
                metadata,
                prediction_path,
            )
            result["prediction_path"] = str(prediction_path)
        result["mean_probability"] = float(probability.mean())
        case_results.append(result)

    metric_names = (
        "dice",
        "precision",
        "recall",
        "predicted_volume_ml",
        "reference_volume_ml",
        "signed_volume_error_ml",
        "absolute_volume_error_ml",
        "relative_volume_error_percent",
    )
    summary: dict[str, float | None] = {}
    for name in metric_names:
        values = [
            float(case["metrics"][name])
            for case in case_results
            if case["metrics"][name] is not None
        ]
        summary[name] = float(np.mean(values)) if values else None
    return {
        "scope": "full prepared volumes; metrics use physical voxel volume",
        "case_count": len(case_results),
        "mean_metrics": summary,
        "cases": case_results,
    }


def manifest_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_instance_ct_checkpoint(checkpoint_path: Path, device: str):
    import torch

    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, TypeError) as error:
        raise InstanceCTError(f"Could not safely load INSTANCE CT checkpoint {checkpoint_path}: {error}") from error
    if not isinstance(payload, dict):
        raise InstanceCTError("Checkpoint must be a dictionary.")
    if payload.get("task") != TASK_NAME or payload.get("architecture") != ARCHITECTURE_NAME:
        raise InstanceCTError("Checkpoint is not a compatible INSTANCE 2022 ICH model.")
    label_metadata = payload.get("label_metadata")
    if (
        not isinstance(label_metadata, dict)
        or label_metadata.get("label_values") != LABEL_METADATA
        or label_metadata.get("output_channels") != 1
        or not isinstance(label_metadata.get("threshold"), (int, float))
        or not 0 <= float(label_metadata["threshold"]) <= 1
    ):
        raise InstanceCTError("Checkpoint label metadata does not match binary ICH output.")
    preprocessing = payload.get("preprocessing")
    if not isinstance(preprocessing, dict) or preprocessing.get("contract") != "instance_ct_preprocessed_v1":
        raise InstanceCTError("Checkpoint is missing the INSTANCE CT preprocessing contract.")
    model_config = payload.get("model_config")
    if not isinstance(model_config, dict):
        raise InstanceCTError("Checkpoint is missing model architecture metadata.")
    if model_config.get("spatial_dims") != 3 or model_config.get("in_channels") != 1 or model_config.get("out_channels") != 1:
        raise InstanceCTError("Checkpoint model dimensions are incompatible with single-channel binary CT.")
    try:
        channels = tuple(int(value) for value in model_config["channels"])
        strides = tuple(tuple(int(value) for value in stage) for stage in model_config["strides"])
        model = build_instance_ct_unet(
            channels=channels,
            strides=strides,
            num_res_units=int(model_config["num_res_units"]),
        ).to(device)
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise InstanceCTError(f"Checkpoint weights do not match its MONAI 3D U-Net config: {error}") from error
    model.eval()
    return model, payload

