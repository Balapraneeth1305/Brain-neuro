"""FastAPI router for 3D NIfTI upload, anatomical/tumour segmentation, results, and history."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import anyio
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import desc, func, select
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
)

logger = logging.getLogger("neurotwin.volumetric")
CLEANUP_INPUTS_AFTER_ANALYSIS = os.getenv("CLEANUP_INPUTS_AFTER_ANALYSIS", "true").lower() in {
    "1", "true", "yes"
}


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
        canonical = normalize_modality_name(mod_name)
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

        for modality in SUPPORTED_TUMOR_MODALITIES:
            upload = named_uploads.get(modality)
            if upload is None:
                continue
            ext = validate_nifti_extension(upload.filename)
            dest = input_dir / f"{modality}{ext}"
            upload.file.seek(0)
            stream_upload_to_file(upload.file, dest, max_bytes=MAX_NIFTI_FILE_BYTES)
            validate_nifti_file_contents(dest, ext)
            geo = validate_nifti_geometry(dest, description=f"{modality} MRI", require_mm=True)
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

    provided = [m for m in SUPPORTED_TUMOR_MODALITIES if m in geometries]
    missing = [m for m in SUPPORTED_TUMOR_MODALITIES if m not in geometries]
    modalities_info = {
        "provided": provided,
        "missing": missing,
        "has_ground_truth": "ground_truth" in staged_files,
    }
    return staged_files, ref_geometry, modalities_info


def _execute_job_worker(
    *,
    analysis_id: uuid.UUID,
    task: str,
    session_factory: sessionmaker[Session],
    storage_root: Path,
    cleanup_inputs: bool,
    tumor_runner: Callable[..., dict[str, Any]] | None = None,
    anatomy_runner: Callable[..., dict[str, Any]] | None = None,
) -> None:
    """Synchronous worker executed in a background thread pool (never blocks event loop)."""
    db = session_factory()
    base_dir = analysis_dir_for(analysis_id, storage_root)
    input_dir = base_dir / "inputs"
    artifact_dir = base_dir / "artifacts"
    try:
        job = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == analysis_id))
        if job is None:
            return
        job.status = "processing"
        job.task = task
        job.started_at = datetime.now(timezone.utc)
        job.error_message = None
        db.commit()

        modality_paths: dict[str, Path] = {}
        gt_path: Path | None = None
        for key, rel_path in (job.staged_files or {}).items():
            full_path = (base_dir / rel_path).resolve()
            if not full_path.is_relative_to(base_dir.resolve()) or not full_path.is_file():
                raise MedicalValidationError(f"Staged file for {key!r} is missing.")
            if key == "ground_truth":
                gt_path = full_path
            elif key in SUPPORTED_TUMOR_MODALITIES:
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
        job.metrics = outcome["metrics"]
        job.artifacts = outcome["artifacts"]
        job.model_versions = outcome["model_versions"]
        job.warnings = outcome["warnings"]
        job.status = "completed"
        job.completed_at = datetime.now(timezone.utc)
        if cleanup_inputs:
            if input_dir.exists():
                shutil.rmtree(input_dir, ignore_errors=True)
            job.staged_files = {}
        db.commit()
        logger.info("Completed volumetric analysis %s (task=%s).", analysis_id, task)
    except Exception as error:
        db.rollback()
        logger.exception("Volumetric analysis %s failed.", analysis_id)
        try:
            job = db.scalar(select(VolumetricAnalysis).where(VolumetricAnalysis.id == analysis_id))
            if job is not None:
                job.status = "failed"
                job.completed_at = datetime.now(timezone.utc)
                job.error_message = str(error)[:1000]
                db.commit()
        except SQLAlchemyError:
            db.rollback()
    finally:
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

    def _apply_limit(func_obj):
        return limiter.limit("30/minute")(func_obj) if limiter is not None else func_obj

    @router.get("/models/status")
    def models_status() -> dict[str, Any]:
        return {"models": get_model_availability(), "clinical_status": CLINICAL_DISCLAIMER}

    @router.post("/uploads", status_code=201)
    @_apply_limit
    async def upload_nifti_scans(
        request: Request,
        t1: UploadFile | None = File(default=None),
        t1ce: UploadFile | None = File(default=None),
        t2: UploadFile | None = File(default=None),
        flair: UploadFile | None = File(default=None),
        ground_truth: UploadFile | None = File(default=None),
        files: list[UploadFile] = File(default=[]),
        patient_ref: str | None = Form(default=None, max_length=128),
        api_key: ApiKey = Depends(require_api_key),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if db is None:
            raise HTTPException(status_code=503, detail="Database is not configured.")
        explicit = {
            k: v for k, v in {"T1": t1, "T1ce": t1ce, "T2": t2, "FLAIR": flair}.items() if v is not None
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
            "next_step": f"POST /api/v1/analyses/{job.id}/run with task=tumor|anatomy|both",
        }

    @router.post("/analyses/{analysis_id}/run", status_code=202)
    @_apply_limit
    def trigger_analysis(
        request: Request,
        analysis_id: uuid.UUID,
        background_tasks: BackgroundTasks,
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
        if task in {"anatomy", "both"} and "T1" not in job.staged_files:
            raise HTTPException(status_code=400, detail="Anatomical segmentation requires a T1 NIfTI upload.")

        job.task = task
        job.status = "queued"
        job.error_message = None
        db.commit()
        db.refresh(job)

        background_tasks.add_task(
            _execute_job_worker,
            analysis_id=job.id,
            task=task,
            session_factory=factory,
            storage_root=storage_root,
            cleanup_inputs=cleanup_inputs_after_analysis,
            tumor_runner=tumor_runner,
            anatomy_runner=anatomy_runner,
        )
        return _job_summary(job)

    @router.post("/analyze-nifti")
    @_apply_limit
    async def upload_and_analyze_nifti(
        request: Request,
        background_tasks: BackgroundTasks,
        task: str = Form(default="tumor"),
        wait: bool = Query(default=False),
        t1: UploadFile | None = File(default=None),
        t1ce: UploadFile | None = File(default=None),
        t2: UploadFile | None = File(default=None),
        flair: UploadFile | None = File(default=None),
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

        explicit = {
            k: v for k, v in {"T1": t1, "T1ce": t1ce, "T2": t2, "FLAIR": flair}.items() if v is not None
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

        if task in {"anatomy", "both"} and "T1" not in staged_files:
            remove_analysis_storage(analysis_id, storage_root)
            raise HTTPException(status_code=400, detail="Anatomical segmentation requires a T1 NIfTI upload.")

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
            await anyio.to_thread.run_sync(
                lambda: _execute_job_worker(
                    analysis_id=job.id,
                    task=task,
                    session_factory=factory,
                    storage_root=storage_root,
                    cleanup_inputs=cleanup_inputs_after_analysis,
                    tumor_runner=tumor_runner,
                    anatomy_runner=anatomy_runner,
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

        background_tasks.add_task(
            _execute_job_worker,
            analysis_id=job.id,
            task=task,
            session_factory=factory,
            storage_root=storage_root,
            cleanup_inputs=cleanup_inputs_after_analysis,
            tumor_runner=tumor_runner,
            anatomy_runner=anatomy_runner,
        )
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

    @router.delete("/analyses/{analysis_id}", status_code=204)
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
