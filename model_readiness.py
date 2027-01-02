"""Inspect local model/data assets and report truthful readiness for each 3D task.

This tool never trains models, never downloads data, and never invents
checkpoints or accuracy. It distinguishes:

* tumour MRI segmentation (requires T1/T1ce/T2/FLAIR + 3D BraTS checkpoint),
* brain anatomy segmentation (requires T1 + 3D anatomy checkpoint; training
  additionally needs patient-space multi-subject labelled anatomy pairs),
* CT intracranial haemorrhage segmentation (requires CT + a separate 3D
  INSTANCE checkpoint; training additionally needs authorised labelled
  INSTANCE 2022 train/data + train/label cases).

CT images are never accepted by MRI tumour/anatomy tasks, and the CT
haemorrhage model does not detect tumours.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).parent
CLINICAL_STATUS = (
    "Research readiness report only. No result here establishes clinical validation "
    "or authorises diagnosis or treatment."
)
TUMOR_MODALITIES = ["T1", "T1ce", "T2", "FLAIR"]
DEFAULT_TUMOR_CHECKPOINT = BASE_DIR / "brats_3d_unet.pt"
DEFAULT_ANATOMY_CHECKPOINT = BASE_DIR / "anatomical_unet.pt"
DEFAULT_ICH_CHECKPOINT = BASE_DIR / "research_checkpoints" / "instance_ct_ich_unet.pt"
TEMPLATE_DIR = BASE_DIR / "OASIS-30_Atropos_template" / "OASIS-30_Atropos_template"
DEFAULT_TEMPLATE = TEMPLATE_DIR / "T_template0_BrainCerebellum.nii.gz"
DEFAULT_TEMPLATE_MASK = TEMPLATE_DIR / "T_template0_BrainCerebellumMask.nii.gz"
DEFAULT_ATLAS_LABEL_MAP = (
    BASE_DIR
    / "OASIS-TRT-20_jointfusion_DKT31_CMA_labels_in_OASIS-30_v2.nii"
    / "OASIS-TRT-20_jointfusion_DKT31_CMA_labels_in_OASIS-30_v2.nii"
)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _file_info(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"path": None, "exists": False, "size_bytes": None}
    resolved = Path(path)
    exists = resolved.is_file()
    return {
        "path": str(resolved),
        "exists": exists,
        "size_bytes": resolved.stat().st_size if exists else None,
    }


def _select_path(
    explicit: Path | None,
    env_name: str,
    default: Path,
) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_value = os.getenv(env_name, "").strip()
    return Path(env_value) if env_value else default


def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _summarize_evaluation(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "split": report.get("split", "test"),
        "subject_count": report.get("subject_count", report.get("test_subject_count")),
        "threshold": report.get("threshold"),
        "postprocessing": report.get("postprocessing"),
        "mean_subject_macro_dice": report.get("mean_subject_macro_dice"),
        "mean_subject_macro_iou": report.get("mean_subject_macro_iou"),
        "mean_subject_macro_hd95_mm": report.get("mean_subject_macro_hd95_mm"),
        "summary_by_region": report.get("summary_by_region"),
        "clinical_status": report.get("clinical_status"),
    }


def _nifti_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz"))
    )


def _instance_summary(dataset_root: Path | None) -> dict[str, Any]:
    if dataset_root is None:
        env_value = os.getenv("INSTANCE_2022_ROOT", "").strip()
        root = Path(env_value) if env_value else BASE_DIR / ".runtime" / "instance-2022"
    else:
        root = Path(dataset_root)
    train_images = _nifti_files(root / "train" / "data")
    train_labels = _nifti_files(root / "train" / "label")
    evaluation_images = _nifti_files(root / "evaluation" / "data")
    if not evaluation_images:
        evaluation_images = _nifti_files(root / "evaluation")

    def _ids(paths: list[Path]) -> set[str]:
        result: set[str] = set()
        for path in paths:
            name = path.name.lower()
            for suffix in (".nii.gz", ".nii"):
                if name.endswith(suffix):
                    result.add(path.name[: -len(suffix)])
                    break
        return result

    image_ids = _ids(train_images)
    label_ids = _ids(train_labels)
    paired = sorted(image_ids & label_ids)
    only_images = sorted(image_ids - label_ids)
    only_labels = sorted(label_ids - image_ids)
    return {
        "dataset_root": str(root),
        "root_exists": root.is_dir(),
        "train_images": len(train_images),
        "train_labels": len(train_labels),
        "paired_training_cases": len(paired),
        "unpaired_images": only_images,
        "unpaired_labels": only_labels,
        "evaluation_cases_present": len(evaluation_images),
        "ready_for_preparation": len(paired) >= 2 and not only_images and not only_labels,
    }


def _anatomy_summary(
    *,
    template: Path,
    template_mask: Path,
    atlas_label_map: Path,
    prepared_manifest: Path | None,
) -> dict[str, Any]:
    return {
        "brain_context_template": _file_info(template),
        "brain_context_mask": _file_info(template_mask),
        "oasis_dkt31_label_map": _file_info(atlas_label_map),
        "prepared_training_manifest": _file_info(prepared_manifest),
        "labelled_multi_subject_cohort_present": bool(
            prepared_manifest is not None and prepared_manifest.is_file()
        ),
    }


def build_readiness_report(
    *,
    project_root: Path | None = None,
    tumor_checkpoint: Path | None = None,
    anatomy_checkpoint: Path | None = None,
    ich_checkpoint: Path | None = None,
    instance_root: Path | None = None,
    template_path: Path | None = None,
    template_mask_path: Path | None = None,
    atlas_label_map_path: Path | None = None,
    anatomy_manifest_path: Path | None = None,
    tumor_evaluation_report: Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic inventory of local checkpoints, data and blockers."""
    base = Path(project_root) if project_root is not None else BASE_DIR
    tumor_path = _select_path(tumor_checkpoint, "MODEL_3D_PATH", base / "brats_3d_unet.pt")
    anatomy_path = _select_path(anatomy_checkpoint, "MODEL_ANATOMY_PATH", base / "anatomical_unet.pt")
    ich_path = _select_path(
        ich_checkpoint,
        "MODEL_ICH_PATH",
        base / "research_checkpoints" / "instance_ct_ich_unet.pt",
    )
    template = _select_path(template_path, "BRAIN_TEMPLATE_IMAGE", base / DEFAULT_TEMPLATE.relative_to(BASE_DIR))
    template_mask = _select_path(template_mask_path, "BRAIN_TEMPLATE_MASK", base / DEFAULT_TEMPLATE_MASK.relative_to(BASE_DIR))
    atlas_map = (
        Path(atlas_label_map_path)
        if atlas_label_map_path is not None
        else base / DEFAULT_ATLAS_LABEL_MAP.relative_to(BASE_DIR)
    )
    manifest_env = os.getenv("ANATOMY_PREPARED_MANIFEST", "").strip()
    anatomy_manifest = (
        Path(anatomy_manifest_path)
        if anatomy_manifest_path is not None
        else (Path(manifest_env) if manifest_env else None)
    )
    eval_env = os.getenv("TUMOR_EVALUATION_REPORT", "").strip()
    default_postprocessed_report = (
        base / ".runtime" / "kaggle-msd-training" / "expanded_heldout_full_volume_metrics_postprocessed.json"
    )
    default_baseline_report = (
        base / ".runtime" / "kaggle-msd-training" / "expanded_heldout_full_volume_metrics.json"
    )
    evaluation_path = (
        Path(tumor_evaluation_report)
        if tumor_evaluation_report is not None
        else (
            Path(eval_env)
            if eval_env
            else (
                default_postprocessed_report
                if default_postprocessed_report.is_file()
                else default_baseline_report
            )
        )
    )
    evaluation_summary = _summarize_evaluation(_read_json(evaluation_path))
    postprocessing_env = os.getenv("TUMOR_POSTPROCESSING_CONFIG", "").strip()
    postprocessing_path = (
        Path(postprocessing_env)
        if postprocessing_env
        else base / "tumor_postprocessing.json"
    )

    tumor_info = _file_info(tumor_path)
    tumor_blockers: list[str] = []
    if not tumor_info["exists"]:
        tumor_blockers.append(
            f"3D BraTS tumour checkpoint missing at {tumor_path}; set MODEL_3D_PATH to a compatible research checkpoint."
        )
    if evaluation_summary is None:
        tumor_blockers.append(
            "No reproducible held-out evaluation report found; run evaluate_brats_3d.py on a patient-separated split."
        )
    tumor = {
        "available": bool(tumor_info["exists"]),
        "ready_for_inference": bool(tumor_info["exists"]),
        "checkpoint": tumor_path.name,
        "version": os.getenv("MODEL_3D_VERSION", tumor_path.name),
        "configured_path": str(tumor_path),
        "required_modalities": TUMOR_MODALITIES,
        "modality_scope": "MRI T1/T1ce/T2/FLAIR only; CT inputs are rejected by the API.",
        "preprocessing": {
            "training_input": "skull-stripped co-registered T1, T1ce, T2, FLAIR",
            "inference_pipeline": "RAS canonicalization -> target spacing resample -> per-modality zero-preserving z-score",
            "raw_skull_stripping": "not applied by default; optional experimental atlas affine mask via TUMOR_APPLY_BRAIN_MASK=1",
            "raw_mri_validation_status": "not validated on labelled raw (skull-containing) MRI; requires such a labelled cohort",
        },
        "postprocessing_config": _file_info(postprocessing_path),
        "heldout_evaluation": evaluation_summary,
        "blockers": tumor_blockers,
    }

    anatomy_assets = _anatomy_summary(
        template=template,
        template_mask=template_mask,
        atlas_label_map=atlas_map,
        prepared_manifest=anatomy_manifest,
    )
    anatomy_info = _file_info(anatomy_path)
    anatomy_blockers: list[str] = []
    if not anatomy_info["exists"]:
        anatomy_blockers.append(
            f"3D anatomical checkpoint missing at {anatomy_path}; set MODEL_ANATOMY_PATH to a trained research checkpoint."
        )
    if not (
        anatomy_assets["brain_context_template"]["exists"]
        and anatomy_assets["brain_context_mask"]["exists"]
    ):
        anatomy_blockers.append("OASIS-30 brain-context template/mask files are missing.")
    training_blockers: list[str] = []
    if not anatomy_assets["oasis_dkt31_label_map"]["exists"]:
        training_blockers.append(
            "OASIS-TRT-20 DKT31 CMA label map is missing; it is an atlas label reference, not a multi-subject cohort."
        )
    if not anatomy_assets["labelled_multi_subject_cohort_present"]:
        training_blockers.append(
            "No prepared multi-subject patient-space T1 + anatomy label manifest is available. "
            "Training needs subject-disjoint train/validation/test pairs with verified provenance "
            "(for example Mindboggle-101 manual DKT31 labels, or per-subject propagated OASIS-TRT labels with saved transforms and terms review)."
        )
    anatomy = {
        "available": bool(anatomy_info["exists"]),
        "ready_for_inference": bool(anatomy_info["exists"]),
        "ready_for_training": not training_blockers,
        "checkpoint": anatomy_path.name,
        "version": os.getenv("MODEL_ANATOMY_VERSION", anatomy_path.name),
        "configured_path": str(anatomy_path),
        "required_modalities": ["T1"],
        "modality_scope": "MRI T1 only for anatomy inference; CT inputs are rejected.",
        "assets": anatomy_assets,
        "preparation_command": (
            "python prepare_anatomical_pairs.py --manifest <raw_pairs.jsonl> "
            "--input-root <source_root> --output-root <prepared_anatomy> --dry-run"
        ),
        "blockers": anatomy_blockers + training_blockers,
        "training_blockers": training_blockers,
    }

    instance_summary = _instance_summary(instance_root)
    ich_info = _file_info(ich_path)
    ich_blockers: list[str] = []
    if not ich_info["exists"]:
        ich_blockers.append(
            f"CT haemorrhage checkpoint missing at {ich_path}; set MODEL_ICH_PATH to a trained INSTANCE research checkpoint."
        )
    if not instance_summary["ready_for_preparation"]:
        ich_blockers.append(
            f"Authorised labelled INSTANCE 2022 training pairs not found at {instance_summary['dataset_root']} "
            "(expected train/data and train/label with at least two matched NIfTI cases)."
        )
    ich = {
        "available": bool(ich_info["exists"]),
        "ready_for_inference": bool(ich_info["exists"]),
        "ready_for_training": bool(instance_summary["ready_for_preparation"]),
        "attestations_required": [
            "Verify the authorised INSTANCE NIfTI scaling produces Hounsfield units (--confirm-hu).",
            "Review current INSTANCE 2022 access terms before preparation (--confirm-challenge-terms).",
        ],
        "checkpoint": ich_path.name,
        "version": os.getenv("MODEL_ICH_VERSION", ich_path.name),
        "configured_path": str(ich_path),
        "required_modalities": ["CT"],
        "task_scope": "Binary CT intracranial haemorrhage segmentation only; does not detect tumours or support MRI/X-ray inputs.",
        "requires_hu_confirmation": True,
        "preprocessing": {
            "window": {"name": "brain", "center_hu": 40.0, "width_hu": 80.0, "normalization": "clip to [0, 1]"},
            "target_spacing_mm": [0.45, 0.45, 5.0],
            "intensity_units": "HU (operator confirmation required at upload and preparation)",
        },
        "dataset": instance_summary,
        "preparation_command": (
            "python prepare_instance_2022.py --dataset-root <authorised_INSTANCE_2022_root> "
            "--output-root <prepared_instance> --confirm-hu --confirm-challenge-terms"
        ),
        "blockers": ich_blockers,
    }

    return {
        "clinical_status": CLINICAL_STATUS,
        "project_root": str(base),
        "models": {
            "tumor_3d": tumor,
            "anatomy_3d": anatomy,
            "ich_ct": ich,
        },
        "task_policy": {
            "tumor": "MRI T1/T1ce/T2/FLAIR -> 3D BraTS tumour regions (research only).",
            "anatomy": "MRI T1 -> 3D anatomical structures (requires trained anatomy checkpoint).",
            "both": "MRI T1/T1ce/T2/FLAIR -> combined tumour and anatomy (requires both checkpoints).",
            "ich": "Non-contrast CT with confirmed HU -> binary CT haemorrhage (separate model; MRI rejected).",
            "ct_tumour": "Unsupported; the CT haemorrhage model does not detect tumours.",
            "xray": "Unsupported; a 2D projection cannot produce a patient-specific 3D volume.",
        },
    }


def format_readiness_text(report: dict[str, Any]) -> str:
    lines = ["NeuroTwin-3D model and data readiness", "=" * 39, report["clinical_status"], ""]
    for name, info in report["models"].items():
        lines.append(f"[{name}] available={info['available']} ready_for_inference={info['ready_for_inference']}")
        if "ready_for_training" in info:
            lines.append(f"  ready_for_training={info['ready_for_training']}")
        for blocker in info.get("blockers", []):
            lines.append(f"  - {blocker}")
        lines.append("")
    lines.append("Task policy:")
    for task, description in report["task_policy"].items():
        lines.append(f"  - {task}: {description}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit the full JSON report.")
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="Exit non-zero unless both tumour and anatomy checkpoints are available for inference.",
    )
    args = parser.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    report = build_readiness_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_readiness_text(report))
    if args.require_ready and not (
        report["models"]["tumor_3d"]["ready_for_inference"]
        and report["models"]["anatomy_3d"]["ready_for_inference"]
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
