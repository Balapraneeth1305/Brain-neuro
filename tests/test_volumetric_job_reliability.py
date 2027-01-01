import hashlib
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from models import ApiKey, Base, VolumetricAnalysis
from segmentation_service import ServiceUnavailableError
from volumetric_router import VolumetricJobExecutor, _execute_job_worker


def _job_setup(tmp_path: Path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'jobs.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with factory() as db:
        key = ApiKey(name="job-test", key_hash=hashlib.sha256(b"job-key").hexdigest(), is_active=True)
        db.add(key)
        db.flush()
        job = VolumetricAnalysis(
            id=uuid.uuid4(),
            api_key_id=key.id,
            task="tumor",
            status="queued",
            modalities_info={"provided": ["T1"], "missing": ["T1ce", "T2", "FLAIR"]},
            geometry={"shape_xyz": [8, 8, 8]},
            staged_files={"T1": "inputs/T1.nii.gz"},
            artifacts={},
            model_versions={},
            warnings=[],
        )
        db.add(job)
        db.commit()
        job_id = job.id
    base_dir = tmp_path / str(job_id)
    input_dir = base_dir / "inputs"
    input_dir.mkdir(parents=True)
    (input_dir / "T1.nii.gz").write_bytes(b"NIfTI test placeholder")
    return engine, factory, job_id


def test_concurrent_start_claims_job_only_once(tmp_path: Path) -> None:
    engine, factory, job_id = _job_setup(tmp_path)
    try:
        first = VolumetricJobExecutor(factory, tmp_path, True)
        second = VolumetricJobExecutor(factory, tmp_path, True)

        claims = [first.claim_next_job(), second.claim_next_job()]
        winners = [claim for claim in claims if claim is not None]
        assert len(winners) == 1

        with factory() as db:
            job = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == job_id))
            assert job is not None
            assert job.status == "processing"
            assert job.worker_id is not None
            assert job.lease_expires_at is not None
    finally:
        engine.dispose()


def test_restart_recovery_requeues_stale_processing_job(tmp_path: Path) -> None:
    engine, factory, job_id = _job_setup(tmp_path)
    try:
        with factory() as db:
            job = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == job_id))
            assert job is not None
            job.status = "processing"
            job.worker_id = "crashed-worker"
            job.started_at = datetime.now(timezone.utc)
            job.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
            db.commit()

        restarted = VolumetricJobExecutor(factory, tmp_path, True)
        restarted.recover_stale_jobs()

        with factory() as db:
            job = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == job_id))
            assert job is not None
            assert job.status == "queued"
            assert job.worker_id is None
            assert job.started_at is None

        claimed = restarted.claim_next_job()
        assert claimed is not None
    finally:
        engine.dispose()


def test_worker_failure_marks_claimed_job_failed(tmp_path: Path) -> None:
    engine, factory, job_id = _job_setup(tmp_path)
    try:
        def failing_tumor(
            modality_paths,
            artifact_dir,
            ground_truth_path=None,
        ):
            raise ServiceUnavailableError("3D BraTS tumour checkpoint not found.")

        executor = VolumetricJobExecutor(
            factory,
            tmp_path,
            True,
            tumor_runner=failing_tumor,
        )
        claimed = executor.claim_next_job()
        assert claimed is not None
        job, worker_id = claimed

        _execute_job_worker(
            analysis_id=job.id,
            task="tumor",
            session_factory=factory,
            storage_root=tmp_path,
            cleanup_inputs=True,
            tumor_runner=executor.tumor_runner,
            worker_id=worker_id,
            lease_seconds=executor.lease_seconds,
            lease_renewer=executor._renew_lease,
        )

        with factory() as db:
            stored = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == job_id))
            assert stored is not None
            assert stored.status == "failed"
            assert "checkpoint not found" in (stored.error_message or "").lower()
            assert stored.worker_id is None
            assert stored.lease_expires_at is None
    finally:
        engine.dispose()
