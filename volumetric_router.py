"""FastAPI router for 3D NIfTI upload, anatomical/tumour segmentation, results, and history."""

import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import anyio
from analysis_lifecycle import (
    CleanupReport,
    LifecycleSettings,
    StorageCapacityError,
    cleanup_volumetric_storage,
    ensure_storage_capacity,
)
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import desc, func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from medical_io import (
    ANALYSIS_STORAGE_DIR,
    MAX_NIFTI_FILE_BYTES,
    SUPPORTED_TASKS,
    SUPPORTED_TUMOR_MODALITIES,
    MedicalValidationError,
    analysis_dir_for,
    detect_modality_from_filename,
    normalize_modality_name,
    remove_analysis_storage,
    safe_artifact_path,
    stream_upload_to_file,
    validate_coregistered_modalities,
    validate_nifti_extension,
    validate_nifti_file_contents,
    validate_nifti_geometry,
)
from models import ApiKey, VolumetricAnalysis
from segmentation_service import (
    CLINICAL_DISCLAIMER,
    ServiceUnavailableError,
    execute_volumetric_pipeline,
    get_model_availability,
    validate_tumor_inference_modalities,
)

logger = logging.getLogger("neurotwin.volumetric")


def _validate_task_inputs(task: str, staged: dict[str, str]) -> None:
    if task == "ich" and "CT" not in staged:
        raise HTTPException(status_code=400, detail="CT haemorrhage segmentation requires a CT NIfTI upload.")
    if task != "ich" and "CT" in staged:
        raise HTTPException(status_code=400, detail="Select CT haemorrhage for a CT upload.")
    if task in {"anatomy", "both"} and "T1" not in staged:
        raise HTTPException(status_code=400, detail="Anatomical segmentation requires a T1 NIfTI upload.")
    if task == "ich" and not get_model_availability()["ich_ct"]["available"]:
        raise HTTPException(status_code=503, detail="CT haemorrhage checkpoint missing. Set MODEL_ICH_PATH.")
CLEANUP_INPUTS_AFTER_ANALYSIS = os.getenv("CLEANUP_INPUTS_AFTER_ANALYSIS", "true").lower() in {
    "1", "true", "yes"
}
JOB_LEASE_SECONDS = int(os.getenv("JOB_LEASE_SECONDS", "3600"))
JOB_POLL_SECONDS = float(os.getenv("JOB_POLL_SECONDS", "1"))


def _job_summary(job: VolumetricAnalysis) -> dict[str, Any]:
    return {
        "analysis_id": str(job.id),
        "task": job.task,
        "status": job.status,
        "patient_ref": job.patient_ref,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "error_message": job.error_message,
        "modalities_provided": job.modalities_info.get("provided", []),
        "modalities_missing": job.modalities_info.get("missing", []),
        "geometry": {
            "shape_xyz": job.geometry.get("shape_xyz"),
            "voxel_spacing_mm": job.geometry.get("voxel_spacing_mm"),
            "voxel_volume_mm3": job.geometry.get("voxel_volume_mm3"),
            "axis_codes": job.geometry.get("axis_codes"),
        },
        "tumor_detected": (job.tumor_results or {}).get("tumor_detected"),
        "tumor_volume_cm3": (job.tumor_results or {}).get("total_volume_cm3"),
        "detected_structure_count": (job.anatomy_results or {}).get("detected_structure_count"),
        "hemorrhage_volume_cm3": (job.ich_results or {}).get("volume_cm3"),
        "model_versions": job.model_versions,
        "warnings": job.warnings,
    }


def _job_full_results(job: VolumetricAnalysis) -> dict[str, Any]:
    artifact_urls = {
        key: f"/api/v1/analyses/{job.id}/artifacts/{filename}"
        for key, filename in (job.artifacts or {}).items()
    }
    return {
        **_job_summary(job),
        "geometry_full": job.geometry,
        "tumor_results": job.tumor_results,
        "anatomy_results": job.anatomy_results,
        "ich_results": job.ich_results,
        "metrics_vs_ground_truth": job.metrics,
        "artifacts": artifact_urls,
        "clinical_status": CLINICAL_DISCLAIMER,
    }


def _validate_and_stage_uploads(
    *,
    analysis_id: uuid.UUID,
    raw_modality_uploads: dict[str, UploadFile],
    generic_files: list[UploadFile],
    ground_truth: UploadFile | None,
    storage_root: Path,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    """Validate extensions, contents, dimensions, modality labels, and co-registration."""
    named_uploads: dict[str, UploadFile] = {}
    for mod_name, upload in raw_modality_uploads.items():
        canonical = "CT" if mod_name == "CT" else normalize_modality_name(mod_name)
        if canonical in named_uploads:
            raise MedicalValidationError(f"Duplicate upload for modality {canonical}.")
        named_uploads[canonical] = upload

    for upload in generic_files:
        inferred = detect_modality_from_filename(upload.filename)
        if inferred is None:
            raise MedicalValidationError(
                f"Could not unambiguously detect modality from filename {upload.filename!r}. "
                "Include T1, T1ce, T2, or FLAIR in the filename, or upload via explicit modality fields."
            )
        if inferred in named_uploads:
            raise MedicalValidationError(f"Duplicate upload detected for modality {inferred}.")
        named_uploads[inferred] = upload

    if not named_uploads:
        raise MedicalValidationError(
            "Upload at least one NIfTI MRI volume (.nii or .nii.gz) for T1, T1ce, T2, or FLAIR."
        )
    if "CT" in named_uploads and len(named_uploads) != 1:
        raise MedicalValidationError("Upload CT separately from MRI sequences.")
    if "CT" in named_uploads and ground_truth is not None:
        raise MedicalValidationError("CT ground-truth evaluation is available through the INSTANCE evaluation workflow.")

    base_dir = analysis_dir_for(analysis_id, storage_root)
    input_dir = base_dir / "inputs"
    geometries: dict[str, dict[str, Any]] = {}
    staged_files: dict[str, str] = {}

    try:
        input_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(base_dir, 0o700)
            os.chmod(input_dir, 0o700)
        except OSError:
            pass

        for modality in (*SUPPORTED_TUMOR_MODALITIES, "CT"):
            upload = named_uploads.get(modality)
            if upload is None:
                continue
            ext = validate_nifti_extension(upload.filename)
            dest = input_dir / f"{modality}{ext}"
            upload.file.seek(0)
            stream_upload_to_file(upload.file, dest, max_bytes=MAX_NIFTI_FILE_BYTES)
            validate_nifti_file_contents(dest, ext)
            geo = validate_nifti_geometry(dest, description=f"{modality} volume", require_mm=True)
            if geo["nonzero_voxels"] == 0:
                raise MedicalValidationError(f"{modality} MRI volume is all zero.")
            geometries[modality] = geo
            staged_files[modality] = dest.relative_to(base_dir).as_posix()

        ref_geometry = validate_coregistered_modalities(geometries)

        if ground_truth is not None:
            gt_ext = validate_nifti_extension(ground_truth.filename)
            gt_dest = input_dir / f"ground_truth{gt_ext}"
            ground_truth.file.seek(0)
            stream_upload_to_file(ground_truth.file, gt_dest, max_bytes=MAX_NIFTI_FILE_BYTES)
            validate_nifti_file_contents(gt_dest, gt_ext)
            gt_geo = validate_nifti_geometry(gt_dest, description="Ground-truth mask", require_mm=True)
            validate_coregistered_modalities({"reference": ref_geometry, "ground_truth": gt_geo})
            staged_files["ground_truth"] = gt_dest.relative_to(base_dir).as_posix()
    except Exception:
        remove_analysis_storage(analysis_id, storage_root)
        raise

    provided = [m for m in (*SUPPORTED_TUMOR_MODALITIES, "CT") if m in geometries]
    missing = [] if "CT" in geometries else [m for m in SUPPORTED_TUMOR_MODALITIES if m not in geometries]
    modalities_info = {
        "provided": provided,
        "missing": missing,
        "has_ground_truth": "ground_truth" in staged_files,
    }
    return staged_files, ref_geometry, modalities_info


class VolumetricJobExecutor:
    """Database-backed queue executor with leases to prevent duplicate processing."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        storage_root: Path,
        cleanup_inputs: bool,
        tumor_runner: Callable[..., dict[str, Any]] | None = None,
        anatomy_runner: Callable[..., dict[str, Any]] | None = None,
        poll_seconds: float = JOB_POLL_SECONDS,
        lease_seconds: int = JOB_LEASE_SECONDS,
        lifecycle_settings: LifecycleSettings | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.storage_root = storage_root
        self.cleanup_inputs = cleanup_inputs
        self.tumor_runner = tumor_runner
        self.anatomy_runner = anatomy_runner
        self.poll_seconds = poll_seconds
        self.lease_seconds = lease_seconds
        self.lifecycle_settings = lifecycle_settings or LifecycleSettings.from_environment()
        self.worker_id = f"worker-{uuid.uuid4().hex}"
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.recover_stale_jobs()
        self.run_storage_cleanup()
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="neurotwin-volumetric-jobs",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wake(self) -> None:
        self._wake.set()

    def run_storage_cleanup(self) -> CleanupReport:
        return cleanup_volumetric_storage(
            storage_root=self.storage_root,
            session_factory=self.session_factory,
            settings=self.lifecycle_settings,
        )

    def recover_stale_jobs(self) -> None:
        """Move stale processing leases back to queued after a worker restart."""
        cutoff = datetime.now(timezone.utc)
        db = self.session_factory()
        try:
            result = db.execute(
                update(VolumetricAnalysis)
                .where(
                    VolumetricAnalysis.status == "processing",
                    (
                        (VolumetricAnalysis.lease_expires_at.is_(None))
                        | (VolumetricAnalysis.lease_expires_at <= cutoff)
                    ),
                )
                .values(
                    status="queued",
                    worker_id=None,
                    lease_expires_at=None,
                    started_at=None,
                    completed_at=None,
                    error_message=None,
                )
            )
            db.commit()
            if result.rowcount:
                logger.warning("Recovered %s stale volumetric jobs.", result.rowcount)
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Could not recover stale volumetric jobs.")
        finally:
            db.close()

    def claim_next_job(self) -> tuple[VolumetricAnalysis, str] | None:
        """Atomically claim one queued job for this worker."""
        db = self.session_factory()
        worker_id = f"{self.worker_id}-{uuid.uuid4().hex}"
        lease_expires_at = datetime.now(timezone.utc).replace(microsecond=0)
        lease_expires_at = lease_expires_at.fromtimestamp(
            lease_expires_at.timestamp() + self.lease_seconds,
            tz=timezone.utc,
        )
        try:
            job = db.scalar(
                select(VolumetricAnalysis)
                .where(VolumetricAnalysis.status == "queued")
                .order_by(VolumetricAnalysis.created_at, VolumetricAnalysis.id)
                .limit(1)
            )
            if job is None:
                return None
            result = db.execute(
                update(VolumetricAnalysis)
                .where(
                    VolumetricAnalysis.id == job.id,
                    VolumetricAnalysis.status == "queued",
                )
                .values(
                    status="processing",
                    worker_id=worker_id,
                    lease_expires_at=lease_expires_at,
                    started_at=datetime.now(timezone.utc),
                    completed_at=None,
                    error_message=None,
                )
            )
            db.commit()
            if result.rowcount != 1:
                return None
            db.refresh(job)
            return job, worker_id
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Could not claim a queued volumetric job.")
            return None
        finally:
            db.close()

    def claim_specific_job(
        self,
        analysis_id: uuid.UUID,
        task: str,
    ) -> tuple[VolumetricAnalysis, str] | None:
        """Atomically claim a specific uploaded/failed/completed job for wait=true execution."""
        db = self.session_factory()
        worker_id = f"{self.worker_id}-sync-{uuid.uuid4().hex}"
        lease_expires_at = datetime.fromtimestamp(
            datetime.now(timezone.utc).timestamp() + self.lease_seconds,
            tz=timezone.utc,
        )
        try:
            result = db.execute(
                update(VolumetricAnalysis)
                .where(
                    VolumetricAnalysis.id == analysis_id,
                    VolumetricAnalysis.status.in_(["uploaded", "queued", "failed", "completed"]),
                    VolumetricAnalysis.status != "processing",
                )
                .values(
                    status="processing",
                    task=task,
                    worker_id=worker_id,
                    lease_expires_at=lease_expires_at,
                    started_at=datetime.now(timezone.utc),
                    completed_at=None,
                    error_message=None,
                )
            )
            db.commit()
            if result.rowcount != 1:
                return None
            job = db.scalar(
                select(VolumetricAnalysis).where(VolumetricAnalysis.id == analysis_id)
            )
            return (job, worker_id) if job is not None else None
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Could not claim specific volumetric job %s.", analysis_id)
            return None
        finally:
            db.close()

    def _renew_lease(self, analysis_id: uuid.UUID, worker_id: str) -> None:
        db = self.session_factory()
        try:
            lease_expires_at = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() + self.lease_seconds,
                tz=timezone.utc,
            )
            db.execute(
                update(VolumetricAnalysis)
                .where(
                    VolumetricAnalysis.id == analysis_id,
                    VolumetricAnalysis.status == "processing",
                    VolumetricAnalysis.worker_id == worker_id,
                )
                .values(lease_expires_at=lease_expires_at)
            )
            db.commit()
        except SQLAlchemyError:
            db.rollback()
        finally:
            db.close()

    def _poll_loop(self) -> None:
        next_cleanup = time.monotonic() + self.lifecycle_settings.cleanup_interval_seconds
        while not self._stop.is_set():
            self.recover_stale_jobs()
            if time.monotonic() >= next_cleanup:
                self.run_storage_cleanup()
                next_cleanup = time.monotonic() + self.lifecycle_settings.cleanup_interval_seconds
            claimed = self.claim_next_job()
            if claimed is None:
                self._wake.clear()
                self._wake.wait(self.poll_seconds)
                continue
            job, worker_id = claimed
            _execute_job_worker(
                analysis_id=job.id,
                task=job.task,
                session_factory=self.session_factory,
                storage_root=self.storage_root,
                cleanup_inputs=self.cleanup_inputs,
                tumor_runner=self.tumor_runner,
                anatomy_runner=self.anatomy_runner,
                worker_id=worker_id,
                lease_seconds=self.lease_seconds,
                lease_renewer=self._renew_lease,
            )


def _execute_job_worker(
    *,
    analysis_id: uuid.UUID,
    task: str,
    session_factory: sessionmaker[Session],
    storage_root: Path,
    cleanup_inputs: bool,
    tumor_runner: Callable[..., dict[str, Any]] | None = None,
    anatomy_runner: Callable[..., dict[str, Any]] | None = None,
    worker_id: str | None = None,
    lease_seconds: int = JOB_LEASE_SECONDS,
    lease_renewer: Callable[[uuid.UUID, str], None] | None = None,
) -> None:
    """Execute an already claimed database job and record a terminal state."""
    db = session_factory()
    # Keep the claimed state unchanged until the conditional terminal update.
    # This also works with session factories that enable autoflush by default.
    db.autoflush = False
    base_dir = analysis_dir_for(analysis_id, storage_root)
    input_dir = base_dir / "inputs"
    artifact_dir = base_dir / "artifacts"
    heartbeat_stop = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    try:
        job = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == analysis_id))
        if job is None:
            return
        if worker_id is not None and (
            job.status != "processing" or job.worker_id != worker_id
        ):
            return

        if worker_id is not None and lease_renewer is not None:
            def _heartbeat() -> None:
                while not heartbeat_stop.wait(max(1.0, lease_seconds / 3.0)):
                    lease_renewer(analysis_id, worker_id)

            heartbeat_thread = threading.Thread(
                target=_heartbeat,
                name=f"neurotwin-job-lease-{analysis_id}",
                daemon=True,
            )
            heartbeat_thread.start()

        modality_paths: dict[str, Path] = {}
        gt_path: Path | None = None
        for key, rel_path in (job.staged_files or {}).items():
            full_path = (base_dir / rel_path).resolve()
            if not full_path.is_relative_to(base_dir.resolve()) or not full_path.is_file():
                raise MedicalValidationError(f"Staged file for {key!r} is missing.")
            if key == "ground_truth":
                gt_path = full_path
            elif key in (*SUPPORTED_TUMOR_MODALITIES, "CT"):
                modality_paths[key] = full_path

        with tempfile.TemporaryDirectory(prefix="neurotwin_work_") as work_tmp:
            work_artifacts = Path(work_tmp) / "artifacts"
            outcome = execute_volumetric_pipeline(
                task=task,
                modality_paths=modality_paths,
                artifact_dir=work_artifacts,
                ground_truth_path=gt_path,
                tumor_runner=tumor_runner,
                anatomy_runner=anatomy_runner,
            )
            artifact_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(artifact_dir, 0o700)
            except OSError:
                pass
            if work_artifacts.is_dir():
                for generated in work_artifacts.iterdir():
                    if generated.is_file():
                        dest = artifact_dir / generated.name
                        shutil.move(str(generated), str(dest))

        job.tumor_results = outcome["tumor_results"]
        job.anatomy_results = outcome["anatomy_results"]
        job.ich_results = outcome.get("ich_results")
        job.metrics = outcome["metrics"]
        job.artifacts = outcome["artifacts"]
        job.model_versions = outcome["model_versions"]
        job.warnings = outcome["warnings"]
        job.status = "completed"
        job.completed_at = datetime.now(timezone.utc)
        job.worker_id = None
        job.lease_expires_at = None
        if cleanup_inputs:
            if input_dir.exists():
                shutil.rmtree(input_dir, ignore_errors=True)
            job.staged_files = {}
        if worker_id is not None:
            result = db.execute(
                update(VolumetricAnalysis)
                .where(
                    VolumetricAnalysis.id == analysis_id,
                    VolumetricAnalysis.status == "processing",
                    VolumetricAnalysis.worker_id == worker_id,
                )
                .values(
                    status="completed",
                    completed_at=datetime.now(timezone.utc),
                    worker_id=None,
                    lease_expires_at=None,
                    tumor_results=job.tumor_results,
                    anatomy_results=job.anatomy_results,
                    ich_results=job.ich_results,
                    metrics=job.metrics,
                    artifacts=job.artifacts,
                    model_versions=job.model_versions,
                    warnings=job.warnings,
                    staged_files=job.staged_files,
                )
            )
            if result.rowcount != 1:
                db.rollback()
                return
        db.commit()
        logger.info("Completed volumetric analysis %s (task=%s).", analysis_id, task)
    except Exception as error:
        db.rollback()
        logger.exception("Volumetric analysis %s failed.", analysis_id)
        try:
            if cleanup_inputs and input_dir.exists():
                shutil.rmtree(input_dir, ignore_errors=True)
            if worker_id is not None:
                failure_values = {
                    "status": "failed",
                    "completed_at": datetime.now(timezone.utc),
                    "worker_id": None,
                    "lease_expires_at": None,
                    "error_message": str(error)[:1000],
                }
                if cleanup_inputs:
                    failure_values["staged_files"] = {}
                db.execute(
                    update(VolumetricAnalysis)
                    .where(
                        VolumetricAnalysis.id == analysis_id,
                        VolumetricAnalysis.status == "processing",
                        VolumetricAnalysis.worker_id == worker_id,
                    )
                    .values(**failure_values)
                )
            else:
                job = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == analysis_id))
                if job is not None:
                    job.status = "failed"
                    job.completed_at = datetime.now(timezone.utc)
                    job.worker_id = None
                    job.lease_expires_at = None
                    job.error_message = str(error)[:1000]
                    if cleanup_inputs:
                        job.staged_files = {}
            db.commit()
        except SQLAlchemyError:
            db.rollback()
    finally:
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=1)
        db.close()


def create_volumetric_router(
    *,
    require_api_key: Callable[..., Any],
    get_db: Callable[..., Any],
    session_factory_getter: Callable[[], sessionmaker[Session] | None],
    limiter: Any | None = None,
    storage_root: Path = ANALYSIS_STORAGE_DIR,
    cleanup_inputs_after_analysis: bool = CLEANUP_INPUTS_AFTER_ANALYSIS,
    tumor_runner: Callable[..., dict[str, Any]] | None = None,
    anatomy_runner: Callable[..., dict[str, Any]] | None = None,
) -> APIRouter:
    """Create the /api/v1 volumetric NIfTI upload, analysis, results, and history router."""
    router = APIRouter(prefix="/api/v1", tags=["volumetric-3d"])
    executor: VolumetricJobExecutor | None = None
    factory = session_factory_getter()
    if factory is not None:
        executor = VolumetricJobExecutor(
            session_factory=factory,
            storage_root=storage_root,
            cleanup_inputs=cleanup_inputs_after_analysis,
            tumor_runner=tumor_runner,
            anatomy_runner=anatomy_runner,
        )
        executor.start()
        router.add_event_handler("shutdown", executor.stop)

    def _apply_limit(func_obj):
        return limiter.limit("30/minute")(func_obj) if limiter is not None else func_obj

    @router.get("/models/status")
    def models_status() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "models": get_model_availability(),
            "clinical_status": CLINICAL_DISCLAIMER,
        }
        try:
            from model_readiness import build_readiness_report

            payload["readiness"] = build_readiness_report()
        except Exception:
            # Availability details above are always returned even if readiness inspection fails.
            payload["readiness"] = None
        return payload

    @router.post("/uploads", status_code=201)
    @_apply_limit
    async def upload_nifti_scans(
        request: Request,
        t1: UploadFile | None = File(default=None),
        t1ce: UploadFile | None = File(default=None),
        t2: UploadFile | None = File(default=None),
        flair: UploadFile | None = File(default=None),
        ct: UploadFile | None = File(default=None),
        ct_hu_confirmed: bool = Form(default=False),
        ground_truth: UploadFile | None = File(default=None),
        files: list[UploadFile] = File(default=[]),
        patient_ref: str | None = Form(default=None, max_length=128),
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        try:
            ensure_storage_capacity(storage_root, LifecycleSettings.from_environment())
        except StorageCapacityError as error:
            raise HTTPException(status_code=507, detail=str(error)) from error
        if ct is not None and not ct_hu_confirmed:
            raise HTTPException(status_code=400, detail="Confirm CT intensities are in Hounsfield units.")
        explicit = {
            k: v for k, v in {"T1": t1, "T1ce": t1ce, "T2": t2, "FLAIR": flair, "CT": ct}.items() if v is not None
        }
        analysis_id = uuid.uuid4()
        try:
            staged_files, ref_geometry, modalities_info = await anyio.to_thread.run_sync(
                lambda: _validate_and_stage_uploads(
                    analysis_id=analysis_id,
                    raw_modality_uploads=explicit,
                    generic_files=files,
                    ground_truth=ground_truth,
                    storage_root=storage_root,
                )
            )
        except MedicalValidationError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error

        job = VolumetricAnalysis(
            id=analysis_id,
            api_key_id=api_key.id,
            patient_ref=patient_ref.strip() if patient_ref and patient_ref.strip() else None,
            task="tumor",
            status="uploaded",
            modalities_info=modalities_info,
            geometry=ref_geometry,
            staged_files=staged_files,
            artifacts={},
            model_versions={},
            warnings=[],
        )
        try:
            db.add(job)
            db.commit()
            db.refresh(job)
        except SQLAlchemyError as error:
            db.rollback()
            remove_analysis_storage(analysis_id, storage_root)
            raise HTTPException(status_code=503, detail="Could not persist upload metadata.") from error

        return {
            **_job_summary(job),
            "next_step": f"POST /api/v1/analyses/{job.id}/run with task=tumor|anatomy|both|ich",
        }

    @router.post("/analyses/{analysis_id}/run", status_code=202)
    @_apply_limit
    def trigger_analysis(
        request: Request,
        analysis_id: uuid.UUID,
        task: str = Query(default="tumor"),
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if task not in SUPPORTED_TASKS:
            raise HTTPException(status_code=400, detail=f"Invalid task {task!r}. Choose from {SUPPORTED_TASKS}.")
        factory = session_factory_getter()
        if db is None or factory is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        job = db.scalar(
            select(VolumetricAnalysis).where(
                VolumetricAnalysis.id == analysis_id,
                VolumetricAnalysis.api_key_id == api_key.id,
            )
        )
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        if job.status in {"queued", "processing"}:
            raise HTTPException(status_code=409, detail=f"Analysis is already {job.status}.")
        if not job.staged_files:
            raise HTTPException(
                status_code=409,
                detail="Staged NIfTI inputs are no longer available; upload the scan again to re-run.",
            )
        _validate_task_inputs(task, job.staged_files)
        if task in {"tumor", "both"} and tumor_runner is None:
            try:
                validate_tumor_inference_modalities(job.staged_files.keys())
            except ServiceUnavailableError as error:
                detail = str(error)
                status_code = 400 if "Incomplete BraTS modalities" in detail else 503
                raise HTTPException(status_code=status_code, detail=detail) from error

        result = db.execute(
            update(VolumetricAnalysis)
            .where(
                VolumetricAnalysis.id == analysis_id,
                VolumetricAnalysis.api_key_id == api_key.id,
                VolumetricAnalysis.status.in_(["uploaded", "failed", "completed"]),
            )
            .values(
                task=task,
                status="queued",
                worker_id=None,
                lease_expires_at=None,
                started_at=None,
                completed_at=None,
                error_message=None,
            )
        )
        if result.rowcount != 1:
            db.rollback()
            raise HTTPException(status_code=409, detail="Analysis is already queued or processing.")
        db.commit()
        db.refresh(job)
        if executor is not None:
            executor.wake()
            if not executor.is_running():
                # Fallback for deployments/tests that did not start the background worker.
                claimed = executor.claim_specific_job(job.id, task)
                if claimed is not None:
                    claimed_job, worker_id = claimed
                    _execute_job_worker(
                        analysis_id=claimed_job.id,
                        task=task,
                        session_factory=factory,
                        storage_root=storage_root,
                        cleanup_inputs=cleanup_inputs_after_analysis,
                        tumor_runner=tumor_runner,
                        anatomy_runner=anatomy_runner,
                        worker_id=worker_id,
                        lease_seconds=executor.lease_seconds,
                        lease_renewer=executor._renew_lease,
                    )
        db.expire_all()
        db.refresh(job)
        return _job_summary(job)

    @router.post("/analyze-nifti")
    @_apply_limit
    async def upload_and_analyze_nifti(
        request: Request,
        task: str = Form(default="tumor"),
        wait: bool = Query(default=False),
        t1: UploadFile | None = File(default=None),
        t1ce: UploadFile | None = File(default=None),
        t2: UploadFile | None = File(default=None),
        flair: UploadFile | None = File(default=None),
        ct: UploadFile | None = File(default=None),
        ct_hu_confirmed: bool = Form(default=False),
        ground_truth: UploadFile | None = File(default=None),
        files: list[UploadFile] = File(default=[]),
        patient_ref: str | None = Form(default=None, max_length=128),
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> JSONResponse:
        if task not in SUPPORTED_TASKS:
            raise HTTPException(status_code=400, detail=f"Invalid task {task!r}. Choose from {SUPPORTED_TASKS}.")
        factory = session_factory_getter()
        if db is None or factory is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        try:
            ensure_storage_capacity(storage_root, LifecycleSettings.from_environment())
        except StorageCapacityError as error:
            raise HTTPException(status_code=507, detail=str(error)) from error

        if ct is not None and not ct_hu_confirmed:
            raise HTTPException(status_code=400, detail="Confirm CT intensities are in Hounsfield units.")
        explicit = {
            k: v for k, v in {"T1": t1, "T1ce": t1ce, "T2": t2, "FLAIR": flair, "CT": ct}.items() if v is not None
        }
        analysis_id = uuid.uuid4()
        try:
            staged_files, ref_geometry, modalities_info = await anyio.to_thread.run_sync(
                lambda: _validate_and_stage_uploads(
                    analysis_id=analysis_id,
                    raw_modality_uploads=explicit,
                    generic_files=files,
                    ground_truth=ground_truth,
                    storage_root=storage_root,
                )
            )
        except MedicalValidationError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error

        try:
            _validate_task_inputs(task, staged_files)
        except HTTPException:
            remove_analysis_storage(analysis_id, storage_root)
            raise
        if task in {"tumor", "both"} and tumor_runner is None:
            try:
                validate_tumor_inference_modalities(staged_files.keys())
            except ServiceUnavailableError as error:
                remove_analysis_storage(analysis_id, storage_root)
                detail = str(error)
                status_code = 400 if "Incomplete BraTS modalities" in detail else 503
                raise HTTPException(status_code=status_code, detail=detail) from error

        job = VolumetricAnalysis(
            id=analysis_id,
            api_key_id=api_key.id,
            patient_ref=patient_ref.strip() if patient_ref and patient_ref.strip() else None,
            task=task,
            status="queued",
            modalities_info=modalities_info,
            geometry=ref_geometry,
            staged_files=staged_files,
            artifacts={},
            model_versions={},
            warnings=[],
        )
        try:
            db.add(job)
            db.commit()
            db.refresh(job)
        except SQLAlchemyError as error:
            db.rollback()
            remove_analysis_storage(analysis_id, storage_root)
            raise HTTPException(status_code=503, detail="Could not persist analysis metadata.") from error

        if wait:
            if executor is None:
                raise HTTPException(status_code=503, detail="Job executor is unavailable.")
            claimed = await anyio.to_thread.run_sync(
                lambda: executor.claim_specific_job(job.id, task)
            )
            if claimed is None:
                async def _wait_for_existing_job() -> None:
                    deadline = time.monotonic() + executor.lease_seconds
                    while time.monotonic() < deadline:
                        with factory() as wait_db:
                            existing = wait_db.scalar(
                                select(VolumetricAnalysis).where(VolumetricAnalysis.id == job.id)
                            )
                            if existing is not None and existing.status in {"completed", "failed"}:
                                return
                        await anyio.sleep(0.1)
                    raise HTTPException(
                        status_code=504,
                        detail="Timed out waiting for the volumetric analysis.",
                    )

                await _wait_for_existing_job()
            else:
                claimed_job, worker_id = claimed
                await anyio.to_thread.run_sync(
                    lambda: _execute_job_worker(
                        analysis_id=claimed_job.id,
                        task=task,
                        session_factory=factory,
                        storage_root=storage_root,
                        cleanup_inputs=cleanup_inputs_after_analysis,
                        tumor_runner=tumor_runner,
                        anatomy_runner=anatomy_runner,
                        worker_id=worker_id,
                        lease_seconds=executor.lease_seconds,
                        lease_renewer=executor._renew_lease,
                    )
                )
            db.expire_all()
            refreshed = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == job.id))
            if refreshed is None:
                raise HTTPException(status_code=500, detail="Analysis record vanished after execution.")
            if refreshed.status == "failed":
                err = refreshed.error_message or "Analysis failed."
                status_code = 503 if "not found" in err.lower() or "unavailable" in err.lower() else 500
                raise HTTPException(status_code=status_code, detail=err)
            return JSONResponse(status_code=200, content=_job_full_results(refreshed))

        if executor is not None:
            executor.wake()
        return JSONResponse(status_code=202, content=_job_summary(job))

    @router.get("/analyses")
    @_apply_limit
    def list_volumetric_analyses(
        request: Request,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
        task: str | None = Query(default=None),
        status: str | None = Query(default=None),
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        valid_statuses = {"uploaded", "queued", "processing", "completed", "failed"}
        if task and task not in SUPPORTED_TASKS:
            raise HTTPException(status_code=400, detail=f"Invalid task filter {task!r}. Choose from {SUPPORTED_TASKS}.")
        if status and status not in valid_statuses:
            raise HTTPException(status_code=400, detail=f"Invalid status filter {status!r}.")
        query = select(VolumetricAnalysis).where(VolumetricAnalysis.api_key_id == api_key.id)
        if task:
            query = query.where(VolumetricAnalysis.task == task)
        if status:
            query = query.where(VolumetricAnalysis.status == status)
        total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
        rows = db.scalars(
            query.order_by(desc(VolumetricAnalysis.created_at), desc(VolumetricAnalysis.id))
            .offset((page - 1) * page_size)
            .limit(page_size)
        ).all()
        return {
            "items": [_job_summary(row) for row in rows],
            "page": page,
            "page_size": page_size,
            "total": total,
        }

    @router.get("/analyses/{analysis_id}")
    @_apply_limit
    def get_volumetric_analysis_status(
        request: Request,
        analysis_id: uuid.UUID,
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        job = db.scalar(
            select(VolumetricAnalysis).where(
                VolumetricAnalysis.id == analysis_id,
                VolumetricAnalysis.api_key_id == api_key.id,
            )
        )
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        return _job_summary(job)

    @router.get("/analyses/{analysis_id}/results")
    @_apply_limit
    def get_volumetric_analysis_results(
        request: Request,
        analysis_id: uuid.UUID,
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> JSONResponse:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        job = db.scalar(
            select(VolumetricAnalysis).where(
                VolumetricAnalysis.id == analysis_id,
                VolumetricAnalysis.api_key_id == api_key.id,
            )
        )
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        if job.status in {"queued", "processing"}:
            return JSONResponse(status_code=202, content=_job_summary(job))
        if job.status != "completed":
            return JSONResponse(status_code=409, content=_job_summary(job))
        return JSONResponse(status_code=200, content=_job_full_results(job))

    @router.get("/analyses/{analysis_id}/artifacts/{artifact_name}")
    @_apply_limit
    def download_artifact(
        request: Request,
        analysis_id: uuid.UUID,
        artifact_name: str,
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> FileResponse:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        job = db.scalar(
            select(VolumetricAnalysis).where(
                VolumetricAnalysis.id == analysis_id,
                VolumetricAnalysis.api_key_id == api_key.id,
            )
        )
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        if artifact_name not in (job.artifacts or {}).values():
            raise HTTPException(status_code=404, detail="Artifact not found for this analysis.")
        try:
            path = safe_artifact_path(job.id, artifact_name, storage_root)
        except MedicalValidationError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Artifact file is missing from storage.")
        media_type = "application/octet-stream"
        lower_name = path.name.lower()
        if lower_name.endswith(".nii.gz"):
            media_type = "application/gzip"
        elif lower_name.endswith(".glb"):
            media_type = "model/gltf-binary"
        elif lower_name.endswith(".json"):
            media_type = "application/json"
        return FileResponse(
            path=str(path),
            media_type=media_type,
            filename=path.name,
            headers={"X-Content-Type-Options": "nosniff"},
        )

    @router.get("/analyses/{analysis_id}/scene")
    @_apply_limit
    def get_volumetric_scene_manifest(
        request: Request,
        analysis_id: uuid.UUID,
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> JSONResponse:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        job = db.scalar(
            select(VolumetricAnalysis).where(
                VolumetricAnalysis.id == analysis_id,
                VolumetricAnalysis.api_key_id == api_key.id,
            )
        )
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        if job.status in {"queued", "processing"}:
            return JSONResponse(status_code=202, content=_job_summary(job))
        if job.status != "completed":
            return JSONResponse(status_code=409, content=_job_summary(job))
        manifest_name = (job.artifacts or {}).get("scene_manifest")
        if not manifest_name:
            raise HTTPException(status_code=404, detail="No 3D scene manifest was generated for this analysis.")
        try:
            manifest_path = safe_artifact_path(job.id, manifest_name, storage_root)
        except MedicalValidationError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error
        if not manifest_path.is_file():
            raise HTTPException(status_code=404, detail="Scene manifest file is missing from storage.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for structure in manifest.get("structures", []):
            structure["mesh_url"] = f"/api/v1/analyses/{job.id}/artifacts/{structure['mesh_file']}"
        manifest["analysis_id"] = str(job.id)
        return JSONResponse(status_code=200, content=manifest)

    @router.delete("/analyses/{analysis_id}", status_code=204, response_model=None)
    @_apply_limit
    def delete_volumetric_analysis(
        request: Request,
        analysis_id: uuid.UUID,
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> None:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        job = db.scalar(
            select(VolumetricAnalysis).where(
                VolumetricAnalysis.id == analysis_id,
                VolumetricAnalysis.api_key_id == api_key.id,
            )
        )
        if job is None:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        try:
            db.delete(job)
            db.commit()
        except SQLAlchemyError as error:
            db.rollback()
            raise HTTPException(status_code=503, detail="Could not delete analysis record.") from error
        remove_analysis_storage(analysis_id, storage_root)

    return router
