"""Clean expired NeuroTwin-3D volumetric analysis storage."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from analysis_lifecycle import LifecycleSettings, cleanup_volumetric_storage
from database import SessionLocal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Storage root; defaults to ANALYSIS_STORAGE_DIR.")
    parser.add_argument("--dry-run", action="store_true", help="Report cleanup actions without deleting files or database rows.")
    args = parser.parse_args()

    if SessionLocal is None:
        parser.error("DATABASE_URL is not configured.")

    settings = LifecycleSettings.from_environment()
    if args.dry_run:
        settings = LifecycleSettings(
            abandoned_upload_hours=settings.abandoned_upload_hours,
            failed_job_hours=settings.failed_job_hours,
            completed_result_hours=settings.completed_result_hours,
            temporary_artifact_hours=settings.temporary_artifact_hours,
            min_free_bytes=settings.min_free_bytes,
            max_storage_bytes=settings.max_storage_bytes,
            cleanup_interval_seconds=settings.cleanup_interval_seconds,
            dry_run=True,
        )

    from medical_io import ANALYSIS_STORAGE_DIR

    root = args.root.resolve() if args.root else ANALYSIS_STORAGE_DIR
    report = cleanup_volumetric_storage(
        storage_root=root,
        session_factory=SessionLocal,
        settings=settings,
    )
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
