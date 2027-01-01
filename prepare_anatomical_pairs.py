"""Prepare subject-space Mindboggle-101 anatomy pairs for the existing 3D model."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from anatomical_segmentation import (
    AnatomicalDataError,
    IGNORE_INDEX,
    _load_nifti,
    _prepare_pair,
    audit_anatomical_label_ids,
)
from prepare_datasets import (
    DatasetValidationError,
    _read_manifest,
    _resolve_input,
    _safe_component,
    _validate_record_metadata,
    assign_subject_splits,
    prepare_dataset,
)


MINDBOGGLE_LICENSE = "CC-BY-4.0"
MINDBOGGLE_LICENSE_REFERENCES = {
    "https://osf.io/nhtur",
    "https://api.osf.io/v2/nodes/nhtur",
}
OASIS_TRT_LICENSE = "Apache-2.0"
OASIS_TRT_LICENSE_REFERENCES = {
    "https://osf.io/d2cmy",
    "https://api.osf.io/v2/files/d2cmy",
}
OASIS_TRT_SOURCE_SHA256 = "e270e68eaa2d627a49b84e99a382ef782177d0935ffc122b7cc5bf561cd9f2c7"


class AnatomicalPreparationError(ValueError):
    """Raised when an anatomy preparation manifest or its source provenance is invalid."""


def _check_license(
    record: dict[str, Any],
    field: str,
    expected_spdx: str,
    expected_references: set[str],
    record_index: int,
) -> None:
    license_record = record.get(field)
    if not isinstance(license_record, dict):
        raise AnatomicalPreparationError(
            f"Record {record_index}: '{field}' must record the verified license and source reference."
        )
    reference = str(license_record.get("reference", "")).rstrip("/")
    allowed_references = {value.rstrip("/") for value in expected_references}
    if (
        license_record.get("spdx_id") != expected_spdx
        or reference not in allowed_references
        or license_record.get("verified") is not True
    ):
        raise AnatomicalPreparationError(
            f"Record {record_index}: '{field}' must confirm {expected_spdx} from an accepted source "
            "and set verified=true after checking the exact files and terms."
        )


def _validate_record_source(
    record: dict[str, Any],
    record_index: int,
    input_root: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    _validate_record_metadata(record, record_index)
    if record["dataset"] != "Mindboggle-101":
        raise AnatomicalPreparationError(
            f"Record {record_index}: T1 images must be from the Mindboggle-101 cohort."
        )
    if set(record["modalities"]) != {"T1"}:
        raise AnatomicalPreparationError(
            f"Record {record_index}: provide exactly one 3D patient-space T1 image."
        )
    for key in ("dataset", "subject_key", "session_id"):
        _safe_component(str(record[key]))
    label_provenance = record.get("label_provenance")
    if not isinstance(label_provenance, str) or not label_provenance.strip():
        raise AnatomicalPreparationError(
            f"Record {record_index}: label_provenance must be a non-empty string."
        )

    _check_license(
        record,
        "image_license",
        MINDBOGGLE_LICENSE,
        MINDBOGGLE_LICENSE_REFERENCES,
        record_index,
    )
    label_source = record.get("label_source")
    if not isinstance(label_source, str) or label_source not in {"Mindboggle-101", "OASIS-TRT-20"}:
        raise AnatomicalPreparationError(
            f"Record {record_index}: label_source must be Mindboggle-101 or OASIS-TRT-20."
        )

    if label_source == "Mindboggle-101":
        if record["label_kind"] != "manual_anatomical":
            raise AnatomicalPreparationError(
                f"Record {record_index}: Mindboggle manual labels require label_kind='manual_anatomical'."
            )
        if str(record["label_provenance"]).strip().lower() not in {
            "manual",
            "expert",
            "manual ground truth",
            "expert ground truth",
        }:
            raise AnatomicalPreparationError(
                f"Record {record_index}: Mindboggle manual label provenance must be explicitly identified."
            )
        schema = "mindboggle101_dkt31_aseg"
        _check_license(
            record,
            "label_license",
            MINDBOGGLE_LICENSE,
            MINDBOGGLE_LICENSE_REFERENCES,
            record_index,
        )
    else:
        if record["label_kind"] != "atlas_propagated":
            raise AnatomicalPreparationError(
                f"Record {record_index}: OASIS-TRT-20 labels require label_kind='atlas_propagated'."
            )
        provenance = label_provenance.strip().lower()
        if "oasis" not in provenance or not ("atlas" in provenance or "fusion" in provenance):
            raise AnatomicalPreparationError(
                f"Record {record_index}: provenance must identify the OASIS-TRT atlas/joint-fusion labels as derived pseudo-labels."
            )
        _check_license(
            record,
            "label_license",
            OASIS_TRT_LICENSE,
            OASIS_TRT_LICENSE_REFERENCES,
            record_index,
        )
        if record.get("source_atlas_sha256") != OASIS_TRT_SOURCE_SHA256:
            raise AnatomicalPreparationError(
                f"Record {record_index}: source_atlas_sha256 must identify the cited OASIS-TRT-20 OSF file."
            )
        if record.get("oasis_cross_dataset_terms_verified") is not True:
            raise AnatomicalPreparationError(
                f"Record {record_index}: verify that OASIS source terms permit this cross-dataset use."
            )
        registration = record.get("registration")
        if not isinstance(registration, dict):
            raise AnatomicalPreparationError(
                f"Record {record_index}: registered OASIS-TRT labels require a registration record."
            )
        method = registration.get("method")
        if not isinstance(method, str) or not method.strip():
            raise AnatomicalPreparationError(
                f"Record {record_index}: registration.method must be a non-empty string for propagated labels."
            )
        if registration.get("label_interpolation") != "nearest":
            raise AnatomicalPreparationError(
                f"Record {record_index}: registration.label_interpolation must be 'nearest'."
            )
        transform_paths = registration.get("transform_paths")
        if not isinstance(transform_paths, list) or not transform_paths:
            raise AnatomicalPreparationError(
                f"Record {record_index}: registration.transform_paths must list saved transform files."
            )
        for transform_value in transform_paths:
            if not isinstance(transform_value, str) or not transform_value.strip():
                raise AnatomicalPreparationError(
                    f"Record {record_index}: every registration transform path must be a non-empty string."
                )
            transform_path = Path(transform_value)
            resolved_transform = (
                transform_path if transform_path.is_absolute() else input_root / transform_path
            ).resolve()
            if not resolved_transform.is_file():
                raise AnatomicalPreparationError(
                    f"Record {record_index}: registration transform is missing: {transform_value}."
                )
        template = registration.get("template")
        if template is not None and template != "OASIS-30_Atropos_template":
            raise AnatomicalPreparationError(
                f"Record {record_index}: OASIS-30 may only be recorded as an optional registration template."
            )
        schema = "oasis_trt20_dkt31_cma"

    if record.get("label_schema") != schema:
        raise AnatomicalPreparationError(
            f"Record {record_index}: label_schema must be {schema!r} for label source {label_source}."
        )

    image_path = _resolve_input(record["modalities"]["T1"], input_root, record_index)
    label_path = _resolve_input(record["label_path"], input_root, record_index)
    return image_path, label_path, {
        "label_source": str(label_source),
        "label_schema": schema,
    }


def _preflight(
    manifest_path: Path,
    input_root: Path,
    output_root: Path,
    seed: int,
    allow_unknown_labels: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = manifest_path.resolve()
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if not input_root.is_dir():
        raise DatasetValidationError(f"Input root does not exist or is not a directory: {input_root}.")
    if output_root.exists():
        raise DatasetValidationError(f"Output directory already exists; choose a new path: {output_root}.")
    if output_root == input_root or output_root.is_relative_to(input_root):
        raise DatasetValidationError("Output directory must be outside the source data root.")

    records = _read_manifest(manifest_path)
    seen_sessions: set[tuple[str, str]] = set()
    label_sources: set[str] = set()
    record_reports: list[dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        image_path, label_path, source = _validate_record_source(record, index, input_root)
        key = (str(record["subject_key"]), str(record["session_id"]))
        if key in seen_sessions:
            raise DatasetValidationError(
                f"Record {index}: duplicate subject/session pair {key[0]}:{key[1]}."
            )
        seen_sessions.add(key)
        if label_sources and source["label_source"] not in label_sources:
            raise AnatomicalPreparationError(
                "Prepare Mindboggle manual labels and OASIS-TRT propagated labels in separate runs."
            )
        label_sources.add(source["label_source"])

        _, label_data = _load_nifti(label_path, "segmentation")
        label_audit = audit_anatomical_label_ids(label_data, source["label_schema"])
        del label_data
        if label_audit["unknown_label_ids"] and not allow_unknown_labels:
            raise AnatomicalPreparationError(
                f"Record {index}: unknown label IDs {label_audit['unknown_label_ids']}. "
                "Check the source label dictionary; use --allow-unknown-labels only to keep them ignored."
            )
        source_input_image, source_image_data = _load_nifti(image_path, "T1 image")
        if source_image_data.ndim != 3:
            raise AnatomicalPreparationError(
                f"Record {index}: T1 input must be a 3D volume, got shape {source_image_data.shape}."
            )
        del source_image_data, source_input_image

        try:
            prepared_image, prepared_labels, source_image, resampled_affine = _prepare_pair(
                image_path,
                label_path,
                Path("__raw_3d_t1_does_not_require_sidecar__.json"),
            )
        except AnatomicalDataError as error:
            raise AnatomicalPreparationError(
                f"Record {index} ({record['subject_key']}): {error}"
            ) from error

        source_affine = np.asarray(source_image.affine, dtype=np.float64)
        source_spacing = np.linalg.norm(source_affine[:3, :3], axis=0)
        resampled_spacing = np.linalg.norm(resampled_affine[:3, :3], axis=0)
        source_units = (
            "mm"
            if source_image.header.__class__.__name__ == "MGHHeader"
            else source_image.header.get_xyzt_units()[0]
        )
        class_ids, class_counts = np.unique(prepared_labels, return_counts=True)
        label_audit["resampled_application_class_voxel_counts"] = {
            str(int(class_id)): int(count)
            for class_id, count in zip(class_ids, class_counts)
        }
        label_audit["resampled_ignored_voxel_count"] = int(
            label_audit["resampled_application_class_voxel_counts"].get(str(IGNORE_INDEX), 0)
        )
        record_reports.append(
            {
                "subject_key": record["subject_key"],
                "session_id": record["session_id"],
                "label_source": source["label_source"],
                "split": None,
                "source_geometry": {
                    "shape_xyz": list(source_image.shape),
                    "axis_codes": list(nib.aff2axcodes(source_affine)),
                    "spatial_units": source_units,
                    "voxel_spacing_mm": [float(value) for value in source_spacing],
                    "affine": source_affine.tolist(),
                },
                "model_preprocessing_geometry": {
                    "shape_xyz": list(prepared_image.shape),
                    "axis_codes": list(nib.aff2axcodes(resampled_affine)),
                    "voxel_spacing_mm": [float(value) for value in resampled_spacing],
                    "label_interpolation": "nearest",
                },
                "label_audit": label_audit,
            }
        )
        del prepared_image, prepared_labels, source_image

    assignments = assign_subject_splits(records, seed=seed)
    split_subjects = {
        split: sorted(subject for subject, assigned in assignments.items() if assigned == split)
        for split in ("train", "validation", "test")
    }
    for report in record_reports:
        report["split"] = assignments[report["subject_key"]]
    split_counts = {split: len(subjects) for split, subjects in split_subjects.items()}
    summary = {
        "dry_run": True,
        "dataset": "Mindboggle-101",
        "label_source": next(iter(label_sources)),
        "seed": seed,
        "subject_count": len(assignments),
        "record_count": len(records),
        "split_subject_counts": split_counts,
        "split_subjects": split_subjects,
        "records": sorted(
            record_reports,
            key=lambda item: (item["subject_key"], item["session_id"]),
        ),
        "unknown_labels_allowed": allow_unknown_labels,
    }
    return records, summary


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def prepare_anatomical_pairs(
    manifest_path: Path,
    input_root: Path,
    output_root: Path,
    seed: int = 42,
    dry_run: bool = False,
    allow_unknown_labels: bool = False,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    records, report = _preflight(
        manifest_path,
        input_root,
        output_root,
        seed,
        allow_unknown_labels,
    )
    if dry_run:
        return report

    output_root.parent.mkdir(parents=True, exist_ok=True)
    raw_by_key = {
        (str(record["subject_key"]), str(record["session_id"])): record
        for record in records
    }
    audit_by_key = {
        (item["subject_key"], item["session_id"]): item
        for item in report["records"]
    }

    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}.build-",
        dir=output_root.parent,
    ) as temporary_directory:
        staging_root = Path(temporary_directory) / "prepared"
        prepared_records = prepare_dataset(
            manifest_path,
            input_root,
            staging_root,
            seed=seed,
            normalization="none",
        )
        enriched_records: list[dict[str, Any]] = []
        for prepared_record in prepared_records:
            key = (prepared_record["subject_key"], prepared_record["session_id"])
            raw_record = raw_by_key[key]
            audit_record = audit_by_key[key]
            enriched = {
                **prepared_record,
                "label_source": raw_record["label_source"],
                "label_schema": raw_record["label_schema"],
                "image_license": raw_record["image_license"],
                "label_license": raw_record["label_license"],
                "anatomical_label_audit": audit_record["label_audit"],
            }
            if "registration" in raw_record:
                enriched["registration"] = raw_record["registration"]
                enriched["source_atlas_sha256"] = raw_record["source_atlas_sha256"]
                enriched["oasis_cross_dataset_terms_verified"] = True

            metadata_path = staging_root / prepared_record["metadata_path"]
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata.update(
                {
                    "label_source": enriched["label_source"],
                    "label_schema": enriched["label_schema"],
                    "image_license": enriched["image_license"],
                    "label_license": enriched["label_license"],
                    "anatomical_label_audit": enriched["anatomical_label_audit"],
                }
            )
            if "registration" in enriched:
                metadata["registration"] = enriched["registration"]
                metadata["source_atlas_sha256"] = enriched["source_atlas_sha256"]
                metadata["oasis_cross_dataset_terms_verified"] = True
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            enriched_records.append(enriched)

        ordered_records = sorted(
            enriched_records,
            key=lambda item: (
                ("train", "validation", "test").index(item["split"]),
                item["subject_key"],
                item["session_id"],
            ),
        )
        _write_jsonl(staging_root / "manifest.jsonl", ordered_records)
        for split in ("train", "validation", "test"):
            _write_jsonl(
                staging_root / f"{split}.jsonl",
                [record for record in ordered_records if record["split"] == split],
            )
        (staging_root / "label_audit.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "mapping": "anatomical_segmentation.map_anatomical_labels",
                    "records": report["records"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (staging_root / "preparation.json").write_text(
            json.dumps(
                {
                    "dataset": "Mindboggle-101",
                    "label_source": report["label_source"],
                    "seed": seed,
                    "normalization": "none; T1 z-score is applied by the shared anatomy loader",
                    "split_subject_counts": report["split_subject_counts"],
                    "split_subjects": report["split_subjects"],
                    "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    "source_input_root": str(input_root),
                    "target_spacing_mm": [1.0, 1.0, 1.0],
                    "label_interpolation": "nearest",
                    "registration_performed_by_this_command": False,
                    "generated_manifests": [
                        "manifest.jsonl",
                        "train.jsonl",
                        "validation.jsonl",
                        "test.jsonl",
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        staging_root.replace(output_root)

    return {
        **report,
        "dry_run": False,
        "output_root": str(output_root),
        "generated_manifests": [
            "manifest.jsonl",
            "train.jsonl",
            "validation.jsonl",
            "test.jsonl",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate patient-space Mindboggle T1/anatomy pairs, audit label mapping, "
            "and write subject-disjoint split manifests."
        )
    )
    parser.add_argument("--manifest", required=True, type=Path, help="Raw paired-image JSONL manifest.")
    parser.add_argument("--input-root", required=True, type=Path, help="Root for relative source paths.")
    parser.add_argument("--output-root", required=True, type=Path, help="New prepared-output directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate licenses, geometry, labels, and splits without writing prepared files.",
    )
    parser.add_argument(
        "--allow-unknown-labels",
        action="store_true",
        help="Explicitly allow unrecognized IDs; they remain ignored by the anatomy model and are audited.",
    )
    args = parser.parse_args()

    try:
        result = prepare_anatomical_pairs(
            args.manifest,
            args.input_root,
            args.output_root,
            seed=args.seed,
            dry_run=args.dry_run,
            allow_unknown_labels=args.allow_unknown_labels,
        )
    except (AnatomicalPreparationError, AnatomicalDataError, DatasetValidationError) as error:
        parser.error(str(error))

    print(json.dumps(result, indent=2, sort_keys=True))
    if args.dry_run:
        print("Dry run complete; no output directory or prepared files were created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
