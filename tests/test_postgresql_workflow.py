import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from models import ApiKey, VolumetricAnalysis
from segmentation_service import ServiceUnavailableError
from volumetric_router import (
    VolumetricJobExecutor,
    _execute_job_worker,
    create_volumetric_router,
)


ROOT = Path(__file__).resolve().parent.parent


def _upload_volumes(directory: Path) -> dict[str, tuple[str, bytes, str]]:
    affine = np.diag([1.0, 1.0, 1.5, 1.0])
    volume = np.arange(8 * 8 * 6, dtype=np.float32).reshape((8, 8, 6)) + 1
    uploads = {}
    for index, (field, modality) in enumerate(
        (("t1", "T1"), ("t1ce", "T1ce"), ("t2", "T2"), ("flair", "FLAIR"))
    ):
        image = nib.Nifti1Image(volume + index, affine)
        image.set_qform(affine, code=1)
        image.set_sform(affine, code=1)
        image.header.set_xyzt_units("mm")
        path = directory / f"synthetic_{modality}.nii.gz"
        nib.save(image, str(path))
        uploads[field] = (path.name, path.read_bytes(), "application/gzip")
    return uploads


def _run_migrated_job_lifecycle(
    database_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = os.environ.copy()
    environment["DATABASE_URL"] = database_url
    migration = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert migration.returncode == 0, migration.stderr

    from sqlalchemy import create_engine

    engine_options: dict[str, Any] = {"pool_pre_ping": True}
    if database_url.startswith("sqlite:"):
        engine_options["connect_args"] = {"check_same_thread": False}
    engine = create_engine(database_url, **engine_options)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    key_id: uuid.UUID | None = None
    try:
        api_token = uuid.uuid4().hex
        with factory() as db:
            key = ApiKey(
                name="postgres-acceptance",
                key_hash=hashlib.sha256(api_token.encode("utf-8")).hexdigest(),
                is_active=True,
            )
            db.add(key)
            db.commit()
            key_id = key.id

        def get_db():
            with factory() as db:
                yield db

        def require_api_key(
            x_api_key: str | None = Header(default=None, alias="X-API-Key"),
            db: Session = Depends(get_db),
        ) -> ApiKey:
            if not x_api_key:
                raise HTTPException(status_code=401, detail="Missing X-API-Key header.")
            digest = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
            api_key = db.scalar(select(ApiKey).where(ApiKey.key_hash == digest))
            if api_key is None:
                raise HTTPException(status_code=403, detail="Invalid API key.")
            return api_key

        storage_root = tmp_path / "storage"
        observed_queued: list[str] = []
        observed_processing: list[str] = []

        def tumor_runner(
            modality_paths: dict[str, Path],
            artifact_dir: Path,
            ground_truth_path: Path | None = None,
        ) -> dict[str, Any]:
            analysis_id = uuid.UUID(modality_paths["T1"].parents[1].name)
            with factory() as db:
                job = db.scalar(
                    select(VolumetricAnalysis).where(VolumetricAnalysis.id == analysis_id)
                )
                assert job is not None
                observed_processing.append(job.status)

            artifact_dir.mkdir(parents=True, exist_ok=True)
            (artifact_dir / "synthetic_result.json").write_text(
                json.dumps({"source": "postgresql acceptance"}),
                encoding="utf-8",
            )
            return {
                "model_version": "synthetic-postgresql-runner",
                "warnings": [],
                "artifacts": {"synthetic_result": "synthetic_result.json"},
                "metrics": {"synthetic_score": 0.875},
                "results": {
                    "tumor_detected": True,
                    "total_volume_cm3": 0.012,
                },
            }

        original_claim_specific = VolumetricJobExecutor.claim_specific_job

        def observe_queued_state(
            executor: VolumetricJobExecutor,
            analysis_id: uuid.UUID,
            task: str,
        ):
            with factory() as db:
                job = db.scalar(
                    select(VolumetricAnalysis).where(VolumetricAnalysis.id == analysis_id)
                )
                assert job is not None
                observed_queued.append(job.status)
            return original_claim_specific(executor, analysis_id, task)

        monkeypatch.setattr(VolumetricJobExecutor, "start", lambda _executor: None)
        monkeypatch.setattr(
            VolumetricJobExecutor,
            "claim_specific_job",
            observe_queued_state,
        )
        app = FastAPI()
        limiter = Limiter(key_func=get_remote_address)
        app.state.limiter = limiter
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
        app.include_router(
            create_volumetric_router(
                require_api_key=require_api_key,
                get_db=get_db,
                session_factory_getter=lambda: factory,
                limiter=limiter,
                storage_root=storage_root,
                cleanup_inputs_after_analysis=False,
                tumor_runner=tumor_runner,
            )
        )
        headers = {"X-API-Key": api_token}
        volume_uploads = _upload_volumes(tmp_path)

        def upload(patient_ref: str):
            return client.post(
                "/api/v1/uploads",
                headers=headers,
                data={"patient_ref": patient_ref},
                files=volume_uploads,
            )

        with TestClient(app) as client:
            created = upload(f"pg-{uuid.uuid4().hex}")
            assert created.status_code == 201, created.text
            first_id = created.json()["analysis_id"]
            assert created.json()["status"] == "uploaded"

            with factory() as db:
                persisted = db.get(VolumetricAnalysis, uuid.UUID(first_id))
                assert persisted is not None
                assert persisted.status == "uploaded"
                assert persisted.geometry["shape_xyz"] == [8, 8, 6]

            started = client.post(
                f"/api/v1/analyses/{first_id}/run?task=tumor",
                headers=headers,
            )
            assert started.status_code == 202, started.text
            assert started.json()["status"] == "completed"
            assert observed_queued == ["queued"]
            assert observed_processing == ["processing"]

            first_results = client.get(
                f"/api/v1/analyses/{first_id}/results",
                headers=headers,
            )
            assert first_results.status_code == 200, first_results.text
            result_body = first_results.json()
            assert result_body["tumor_results"]["tumor_detected"] is True
            assert result_body["metrics_vs_ground_truth"] == {"synthetic_score": 0.875}
            artifact = client.get(result_body["artifacts"]["synthetic_result"], headers=headers)
            assert artifact.status_code == 200
            assert artifact.json() == {"source": "postgresql acceptance"}

            second_created = upload(f"pg-{uuid.uuid4().hex}")
            assert second_created.status_code == 201, second_created.text
            second_id = uuid.UUID(second_created.json()["analysis_id"])
            with factory() as db:
                db.execute(
                    update(VolumetricAnalysis)
                    .where(VolumetricAnalysis.id == second_id)
                    .values(
                        status="processing",
                        worker_id="worker-lost-before-restart",
                        started_at=datetime.now(timezone.utc) - timedelta(minutes=2),
                        lease_expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
                    )
                )
                db.commit()

            recovery_worker = VolumetricJobExecutor(
                factory,
                storage_root,
                cleanup_inputs=False,
                tumor_runner=tumor_runner,
                lease_seconds=30,
            )
            recovery_worker.recover_stale_jobs()
            recovered = client.get(
                f"/api/v1/analyses/{second_id}",
                headers=headers,
            )
            assert recovered.status_code == 200
            assert recovered.json()["status"] == "queued"
            assert recovered.json()["error_message"] is None

            claim = recovery_worker.claim_next_job()
            assert claim is not None
            claimed_job, worker_id = claim
            assert claimed_job.id == second_id
            assert claimed_job.status == "processing"
            assert recovery_worker.claim_next_job() is None
            _execute_job_worker(
                analysis_id=second_id,
                task="tumor",
                session_factory=factory,
                storage_root=storage_root,
                cleanup_inputs=False,
                tumor_runner=tumor_runner,
                worker_id=worker_id,
                lease_seconds=recovery_worker.lease_seconds,
                lease_renewer=recovery_worker._renew_lease,
            )

            recovered_results = client.get(
                f"/api/v1/analyses/{second_id}/results",
                headers=headers,
            )
            assert recovered_results.status_code == 200, recovered_results.text
            assert recovered_results.json()["status"] == "completed"
            assert recovered_results.json()["tumor_results"]["total_volume_cm3"] == 0.012

            third_created = upload(f"pg-{uuid.uuid4().hex}")
            assert third_created.status_code == 201, third_created.text
            third_id = uuid.UUID(third_created.json()["analysis_id"])
            with factory() as db:
                db.execute(
                    update(VolumetricAnalysis)
                    .where(VolumetricAnalysis.id == third_id)
                    .values(status="queued")
                )
                db.commit()

            def failing_runner(
                modality_paths: dict[str, Path],
                artifact_dir: Path,
                ground_truth_path: Path | None = None,
            ) -> dict[str, Any]:
                raise ServiceUnavailableError("synthetic PostgreSQL worker failure")

            failing_worker = VolumetricJobExecutor(
                factory,
                storage_root,
                cleanup_inputs=False,
                tumor_runner=failing_runner,
                lease_seconds=30,
            )
            failed_claim = failing_worker.claim_next_job()
            assert failed_claim is not None
            failed_job, failed_worker_id = failed_claim
            assert failed_job.id == third_id
            _execute_job_worker(
                analysis_id=third_id,
                task="tumor",
                session_factory=factory,
                storage_root=storage_root,
                cleanup_inputs=False,
                tumor_runner=failing_runner,
                worker_id=failed_worker_id,
                lease_seconds=failing_worker.lease_seconds,
                lease_renewer=failing_worker._renew_lease,
            )
            failed_status = client.get(
                f"/api/v1/analyses/{third_id}",
                headers=headers,
            )
            assert failed_status.status_code == 200
            assert failed_status.json()["status"] == "failed"
            assert "synthetic PostgreSQL worker failure" in failed_status.json()["error_message"]

            history = client.get("/api/v1/analyses", headers=headers)
            assert history.status_code == 200, history.text
            history_items = {
                item["analysis_id"]: item["status"]
                for item in history.json()["items"]
            }
            assert history_items == {
                first_id: "completed",
                str(second_id): "completed",
                str(third_id): "failed",
            }
    finally:
        if key_id is not None:
            with factory() as db:
                db.execute(delete(ApiKey).where(ApiKey.id == key_id))
                db.commit()
        engine.dispose()


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRESQL_URL"),
    reason="Set TEST_POSTGRESQL_URL to a disposable PostgreSQL database.",
)
def test_migrated_postgresql_job_lifecycle_and_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _run_migrated_job_lifecycle(
        os.environ["TEST_POSTGRESQL_URL"],
        tmp_path,
        monkeypatch,
    )


def test_migrated_sqlite_job_lifecycle_and_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "migrated_workflow.db"
    _run_migrated_job_lifecycle(
        f"sqlite:///{database_path.as_posix()}",
        tmp_path,
        monkeypatch,
    )
