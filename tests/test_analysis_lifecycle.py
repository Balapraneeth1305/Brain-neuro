import hashlib
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from analysis_lifecycle import (
    LifecycleSettings,
    StorageCapacityError,
    cleanup_volumetric_storage,
    ensure_storage_capacity,
)
from models import ApiKey, Base, VolumetricAnalysis


def _database(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'lifecycle.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with factory() as db:
        key = ApiKey(name="lifecycle", key_hash=hashlib.sha256(b"lifecycle").hexdigest(), is_active=True)
        db.add(key)
        db.flush()
        key_id = key.id
    return engine, factory, key_id


def _add_job(
    factory,
    key_id,
    *,
    status: str,
    created_at: datetime,
    completed_at: datetime | None = None,
) -> uuid.UUID:
    job_id = uuid.uuid4()
    with factory() as db:
        db.add(
            VolumetricAnalysis(
                id=job_id,
                api_key_id=key_id,
                task="tumor",
                status=status,
                created_at=created_at,
                completed_at=completed_at,
                modalities_info={},
                geometry={},
                staged_files={},
                artifacts={},
                model_versions={},
                warnings=[],
            )
        )
        db.commit()
    return job_id


def test_lifecycle_preserves_active_and_retained_completed_jobs(tmp_path: Path) -> None:
    engine, factory, key_id = _database(tmp_path)
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    try:
        uploaded_id = _add_job(
            factory,
            key_id,
            status="uploaded",
            created_at=now - timedelta(hours=1),
        )
        queued_id = _add_job(
            factory,
            key_id,
            status="queued",
            created_at=now - timedelta(days=5),
        )
        completed_id = _add_job(
            factory,
            key_id,
            status="completed",
            created_at=now - timedelta(days=2),
            completed_at=now - timedelta(hours=24),
        )
        for job_id in (uploaded_id, queued_id, completed_id):
            (tmp_path / str(job_id)).mkdir()
            (tmp_path / str(job_id) / "artifact.nii.gz").write_bytes(b"data")

        report = cleanup_volumetric_storage(
            storage_root=tmp_path,
            session_factory=factory,
            settings=LifecycleSettings(
                abandoned_upload_hours=24,
                failed_job_hours=72,
                completed_result_hours=720,
            ),
            now=now,
        )

        assert set(report.preserved_active_jobs) == {str(uploaded_id), str(queued_id)}
        assert (tmp_path / str(uploaded_id)).exists()
        assert (tmp_path / str(queued_id)).exists()
        assert (tmp_path / str(completed_id)).exists()
        with factory() as db:
            assert db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == completed_id)) is not None
    finally:
        engine.dispose()


def test_lifecycle_removes_abandoned_failed_and_expired_completed(tmp_path: Path) -> None:
    engine, factory, key_id = _database(tmp_path)
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    try:
        abandoned_id = _add_job(
            factory,
            key_id,
            status="uploaded",
            created_at=now - timedelta(days=2),
        )
        failed_id = _add_job(
            factory,
            key_id,
            status="failed",
            created_at=now - timedelta(days=5),
            completed_at=now - timedelta(days=4),
        )
        completed_id = _add_job(
            factory,
            key_id,
            status="completed",
            created_at=now - timedelta(days=40),
            completed_at=now - timedelta(days=31),
        )
        for job_id in (abandoned_id, failed_id, completed_id):
            (tmp_path / str(job_id)).mkdir()

        report = cleanup_volumetric_storage(
            storage_root=tmp_path,
            session_factory=factory,
            settings=LifecycleSettings(
                abandoned_upload_hours=24,
                failed_job_hours=72,
                completed_result_hours=720,
            ),
            now=now,
        )

        assert set(report.deleted_jobs) == {
            str(abandoned_id),
            str(failed_id),
            str(completed_id),
        }
        for job_id in (abandoned_id, failed_id, completed_id):
            assert not (tmp_path / str(job_id)).exists()
        with factory() as db:
            remaining = db.scalars(select(VolumetricAnalysis)).all()
            assert remaining == []
    finally:
        engine.dispose()


def test_dry_run_reports_without_deleting(tmp_path: Path) -> None:
    engine, factory, key_id = _database(tmp_path)
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    try:
        abandoned_id = _add_job(
            factory,
            key_id,
            status="uploaded",
            created_at=now - timedelta(days=2),
        )
        target = tmp_path / str(abandoned_id)
        target.mkdir()

        report = cleanup_volumetric_storage(
            storage_root=tmp_path,
            session_factory=factory,
            settings=LifecycleSettings(
                abandoned_upload_hours=24,
                dry_run=True,
            ),
            now=now,
        )

        assert str(abandoned_id) in report.deleted_jobs
        assert str(target) in report.deleted_paths
        assert report.dry_run is True
        assert target.exists()
        with factory() as db:
            assert db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == abandoned_id)) is not None
    finally:
        engine.dispose()


def test_temporary_and_orphan_directories_are_cleaned(tmp_path: Path) -> None:
    engine, factory, _key_id = _database(tmp_path)
    now = datetime(2027, 1, 1, tzinfo=timezone.utc)
    try:
        temporary = tmp_path / "neurotwin_work_old"
        temporary.mkdir()
        old_time = (now - timedelta(days=2)).timestamp()
        import os
        os.utime(temporary, (old_time, old_time))

        orphan = tmp_path / str(uuid.uuid4())
        orphan.mkdir()
        os.utime(orphan, (old_time, old_time))

        report = cleanup_volumetric_storage(
            storage_root=tmp_path,
            session_factory=factory,
            settings=LifecycleSettings(
                abandoned_upload_hours=24,
                temporary_artifact_hours=24,
            ),
            now=now,
        )

        assert str(temporary) in report.temporary_paths
        assert str(orphan) in report.deleted_paths
        assert not temporary.exists()
        assert not orphan.exists()
    finally:
        engine.dispose()


def test_storage_capacity_limit_rejects_new_upload(tmp_path: Path) -> None:
    data = tmp_path / "payload.bin"
    data.write_bytes(b"x" * 1024)
    settings = LifecycleSettings(
        max_storage_bytes=512,
        min_free_bytes=0,
    )

    try:
        ensure_storage_capacity(tmp_path, settings)
        raise AssertionError("StorageCapacityError was not raised")
    except StorageCapacityError as error:
        assert "limit exceeded" in str(error)
