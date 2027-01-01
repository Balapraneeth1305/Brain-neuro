"""Lifecycle management for private volumetric analysis storage."""

from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from models import VolumetricAnalysis


def _int_env(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} must be greater than or equal to zero.")
    return value


@dataclass(frozen=True)
class LifecycleSettings:
    abandoned_upload_hours: float = 24.0
    failed_job_hours: float = 72.0
    completed_result_hours: float = 720.0
    temporary_artifact_hours: float = 24.0
    min_free_bytes: int = 1024 * 1024 * 1024
    max_storage_bytes: int = 0
    cleanup_interval_seconds: float = 3600.0
    dry_run: bool = False

    def __post_init__(self) -> None:
        for name in (
            "abandoned_upload_hours",
            "failed_job_hours",
            "completed_result_hours",
            "temporary_artifact_hours",
            "cleanup_interval_seconds",
        ):
            value = getattr(self, name)
            if value < 0 or not (float("-inf") < value < float("inf")):
                raise ValueError(f"{name} must be a finite non-negative number.")

    @classmethod
    def from_environment(cls) -> "LifecycleSettings":
        return cls(
            abandoned_upload_hours=float(os.getenv("ABANDONED_UPLOAD_HOURS", "24")),
            failed_job_hours=float(os.getenv("FAILED_JOB_RETENTION_HOURS", "72")),
            completed_result_hours=float(os.getenv("COMPLETED_RESULT_RETENTION_HOURS", "720")),
            temporary_artifact_hours=float(os.getenv("TEMP_ARTIFACT_RETENTION_HOURS", "24")),
            min_free_bytes=_int_env("STORAGE_MIN_FREE_BYTES", 1024 * 1024 * 1024),
            max_storage_bytes=_int_env("STORAGE_MAX_USED_BYTES", 0),
            cleanup_interval_seconds=float(os.getenv("STORAGE_CLEANUP_INTERVAL_SECONDS", "3600")),
            dry_run=os.getenv("STORAGE_CLEANUP_DRY_RUN", "false").lower() in {"1", "true", "yes"},
        )


@dataclass
class CleanupReport:
    deleted_paths: list[str]
    deleted_jobs: list[str]
    preserved_active_jobs: list[str]
    temporary_paths: list[str]
    disk_usage_bytes: int
    disk_free_bytes: int
    dry_run: bool


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def storage_capacity(storage_root: Path) -> dict[str, int]:
    storage_root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(storage_root)
    return {
        "disk_free_bytes": usage.free,
        "disk_total_bytes": usage.total,
        "disk_used_bytes": usage.used,
        "managed_storage_bytes": _directory_size(storage_root),
    }


def ensure_storage_capacity(storage_root: Path, settings: LifecycleSettings) -> dict[str, int]:
    capacity = storage_capacity(storage_root)
    if capacity["disk_free_bytes"] < settings.min_free_bytes:
        raise StorageCapacityError(
            "Insufficient private analysis storage: "
            f"{capacity['disk_free_bytes']} bytes free; "
            f"{settings.min_free_bytes} bytes required."
        )
    if settings.max_storage_bytes > 0:
        if capacity["managed_storage_bytes"] > settings.max_storage_bytes:
            raise StorageCapacityError(
                "Private analysis storage limit exceeded: "
                f"{capacity['managed_storage_bytes']} bytes used; "
                f"{settings.max_storage_bytes} bytes permitted."
            )
    return capacity


class StorageCapacityError(RuntimeError):
    pass


def _utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _is_temporary_name(path: Path) -> bool:
    name = path.name.lower()
    return (
        name.startswith(".tmp")
        or name.startswith("tmp")
        or name.startswith("temp")
        or name.startswith("neurotwin_work_")
        or name.endswith(".tmp")
        or name.endswith(".download")
    )


def cleanup_volumetric_storage(
    *,
    storage_root: Path,
    session_factory: sessionmaker,
    settings: LifecycleSettings,
    now: datetime | None = None,
) -> CleanupReport:
    """Delete expired private storage while preserving queued, processing, and retained completed jobs."""
    now = _utc(now) or datetime.now(timezone.utc)
    storage_root = storage_root.resolve()
    storage_root.mkdir(parents=True, exist_ok=True)

    db = session_factory()
    deleted_paths: list[str] = []
    deleted_jobs: list[str] = []
    preserved_active: list[str] = []
    temporary_paths: list[str] = []

    try:
        jobs = list(db.scalars(select(VolumetricAnalysis)).all())
        jobs_by_id = {str(job.id): job for job in jobs}

        active_statuses = {"uploaded", "queued", "processing"}
        abandoned_cutoff = now - timedelta(hours=settings.abandoned_upload_hours)
        failed_cutoff = now - timedelta(hours=settings.failed_job_hours)
        completed_cutoff = now - timedelta(hours=settings.completed_result_hours)
        temporary_cutoff = now - timedelta(hours=settings.temporary_artifact_hours)

        for job in jobs:
            job_id = str(job.id)
            target = storage_root / job_id
            created_at = _utc(job.created_at)
            completed_at = _utc(job.completed_at)

            if job.status in active_statuses:
                if job.status == "uploaded" and created_at is not None and created_at < abandoned_cutoff:
                    deleted_jobs.append(job_id)
                    if target.exists():
                        deleted_paths.append(str(target))
                        if not settings.dry_run:
                            shutil.rmtree(target, ignore_errors=True)
                    if not settings.dry_run:
                        db.delete(job)
                else:
                    preserved_active.append(job_id)
                continue

            if job.status == "failed":
                age_at = completed_at or created_at
                if age_at is not None and age_at < failed_cutoff:
                    deleted_jobs.append(job_id)
                    if target.exists():
                        deleted_paths.append(str(target))
                        if not settings.dry_run:
                            shutil.rmtree(target, ignore_errors=True)
                    if not settings.dry_run:
                        db.delete(job)
                continue

            if job.status == "completed":
                if completed_at is not None and completed_at < completed_cutoff:
                    deleted_jobs.append(job_id)
                    if target.exists():
                        deleted_paths.append(str(target))
                        if not settings.dry_run:
                            shutil.rmtree(target, ignore_errors=True)
                    if not settings.dry_run:
                        db.delete(job)

        if not settings.dry_run:
            db.commit()

        for child in storage_root.iterdir():
            if not child.is_dir() and not child.is_file():
                continue
            try:
                parsed_id = str(uuid.UUID(child.name))
            except (ValueError, AttributeError):
                parsed_id = None

            if parsed_id is not None:
                if parsed_id not in jobs_by_id:
                    try:
                        mtime = datetime.fromtimestamp(child.stat().st_mtime, timezone.utc)
                    except OSError:
                        continue
                    if mtime < abandoned_cutoff:
                        deleted_paths.append(str(child))
                        if not settings.dry_run:
                            shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
                continue

            if _is_temporary_name(child):
                try:
                    mtime = datetime.fromtimestamp(child.stat().st_mtime, timezone.utc)
                except OSError:
                    continue
                if mtime < temporary_cutoff:
                    temporary_paths.append(str(child))
                    if not settings.dry_run:
                        shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)

        for child in storage_root.iterdir():
            if child.is_dir() and child.name in {"tmp", "temp"}:
                continue

        capacity = storage_capacity(storage_root)
        return CleanupReport(
            deleted_paths=sorted(set(deleted_paths)),
            deleted_jobs=sorted(set(deleted_jobs)),
            preserved_active_jobs=sorted(set(preserved_active)),
            temporary_paths=sorted(set(temporary_paths)),
            disk_usage_bytes=capacity["managed_storage_bytes"],
            disk_free_bytes=capacity["disk_free_bytes"],
            dry_run=settings.dry_run,
        )
    finally:
        db.close()
