"""NeuroTwin-3D segmentation and analysis-history API."""

import base64
import hashlib
import hmac
import io
import json
import logging
import os
import re
import shutil
import tempfile
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anyio
import h5py
import numpy as np
import torch
import torch.nn as nn
from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from sqlalchemy import Select, desc, func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from database import SessionLocal, engine, get_db
from models import Analysis, AnalysisSlice, ApiKey, legacy_measurement_summary
from segmentation_service import get_model_availability
from volumetric_router import create_volumetric_router

class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


_log_handler = logging.StreamHandler()
_log_handler.setFormatter(JsonLogFormatter())
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), handlers=[_log_handler])
logger = logging.getLogger("neurotwin")


def _scrub_monitoring_event(event: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    for key in ("request", "user", "extra", "contexts", "breadcrumbs", "message"):
        event.pop(key, None)
    exception = event.get("exception", {})
    if isinstance(exception, dict):
        for value in exception.get("values", []):
            if isinstance(value, dict):
                value.pop("value", None)
    return event


if os.getenv("SENTRY_DSN"):
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration

    sentry_sdk.init(
        dsn=os.environ["SENTRY_DSN"],
        environment=os.getenv("SENTRY_ENVIRONMENT", "production"),
        integrations=[FastApiIntegration()],
        send_default_pii=False,
        include_local_variables=False,
        max_request_body_size="never",
        before_send=_scrub_monitoring_event,
    )
    logger.info("Error monitoring initialized with request data and exception messages redacted.")

MODALITIES = ["T1", "T1ce", "T2", "FLAIR"]
REGIONS = ["Necrotic core", "Edema", "Enhancing"]
REGION_COLORS = [(30, 144, 255), (255, 200, 0), (200, 30, 58)]
THRESH = 0.5
MAX_POINTS = 4000
MAX_FILES = 200
MAX_REQUEST_SIZE_BYTES = int(os.getenv("MAX_REQUEST_SIZE_BYTES", str(512 * 1024 * 1024)))
if MAX_REQUEST_SIZE_BYTES <= 0:
    raise ValueError("MAX_REQUEST_SIZE_BYTES must be greater than zero.")
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(Path(__file__).parent / "best_unet_brats.pt")))
MODEL_VERSION = os.getenv("MODEL_VERSION", MODEL_PATH.name)
MODEL_3D_PATH = Path(os.getenv("MODEL_3D_PATH", str(Path(__file__).parent / "brats_3d_unet.pt")))
MODEL_3D_VERSION = os.getenv("MODEL_3D_VERSION", MODEL_3D_PATH.name)
_model_3d_state: dict[str, Any] = {"model": None, "config": None}


def _get_model_3d():
    """Lazy-load optional 3D MONAI BraTS U-Net so the legacy 2D API works without MONAI."""
    if _model_3d_state["model"] is not None:
        return _model_3d_state["model"], _model_3d_state["config"]
    if not MODEL_3D_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"3D BraTS model checkpoint not found at {MODEL_3D_PATH.name}. Set MODEL_3D_PATH.",
        )
    try:
        from tumor_segmentation_3d import load_brats_checkpoint

        loaded_model, loaded_config = load_brats_checkpoint(MODEL_3D_PATH, device)
    except (ImportError, RuntimeError, ValueError) as error:
        logger.exception("Could not load 3D BraTS model.")
        raise HTTPException(
            status_code=503,
            detail=f"3D BraTS model is unavailable: {error}",
        ) from error
    _model_3d_state["model"] = loaded_model
    _model_3d_state["config"] = loaded_config
    return loaded_model, loaded_config


class Block(nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 4, out_ch: int = 3, f: int = 32):
        super().__init__()
        self.enc1, self.enc2 = Block(in_ch, f), Block(f, f * 2)
        self.enc3, self.enc4 = Block(f * 2, f * 4), Block(f * 4, f * 8)
        self.bottleneck = Block(f * 8, f * 16)
        self.pool = nn.MaxPool2d(2)
        self.up4, self.dec4 = nn.ConvTranspose2d(f * 16, f * 8, 2, 2), Block(f * 16, f * 8)
        self.up3, self.dec3 = nn.ConvTranspose2d(f * 8, f * 4, 2, 2), Block(f * 8, f * 4)
        self.up2, self.dec2 = nn.ConvTranspose2d(f * 4, f * 2, 2, 2), Block(f * 4, f * 2)
        self.up1, self.dec1 = nn.ConvTranspose2d(f * 2, f, 2, 2), Block(f * 2, f)
        self.out = nn.Conv2d(f, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


def ensure_model_file() -> None:
    model_url = os.getenv("MODEL_URL")
    if MODEL_PATH.is_file():
        return
    if not model_url:
        raise FileNotFoundError(
            f"Model checkpoint not found at {MODEL_PATH}. Set MODEL_URL or provide the checkpoint."
        )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".download")
    logger.info("Downloading model checkpoint from MODEL_URL.")
    with urllib.request.urlopen(model_url, timeout=120) as response, temporary_path.open("wb") as target:
        shutil.copyfileobj(response, target)
    temporary_path.replace(MODEL_PATH)


device = "cuda" if torch.cuda.is_available() else "cpu"
ensure_model_file()
model = UNet().to(device)
checkpoint = torch.load(MODEL_PATH, map_location=device)
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]
model.load_state_dict(checkpoint)
model.eval()


def _rate_limit_key(request: Request) -> str:
    api_key = request.headers.get("X-API-Key")
    if api_key:
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    return get_remote_address(request)


limiter = Limiter(key_func=_rate_limit_key)
app = FastAPI(title="NeuroTwin-3D API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


@app.on_event("startup")
async def log_3d_model_availability() -> None:
    """Report missing 3D checkpoints clearly without blocking startup."""
    for model_name, details in get_model_availability().items():
        if details["available"]:
            logger.info(
                "3D model ready: %s at %s.",
                model_name,
                details["configured_path"],
            )
        else:
            logger.warning(
                "3D model unavailable: %s",
                details["unavailable_reason"],
            )

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if origin.strip()
]
class RequestSizeLimitMiddleware:
    def __init__(self, application: Any, max_bytes: int):
        self.application = application
        self.max_bytes = max_bytes

    async def _drain_request(self, receive: Any) -> None:
        """Finish reading the request body so clients receive early error responses cleanly.

        Browsers abort large multipart uploads with a generic network error when the
        server sends a response and closes the connection before the request body has
        been consumed. Draining the body first keeps the connection usable long enough
        to deliver the structured 401/413 JSON error.
        """
        while True:
            message = await receive()
            if message["type"] != "http.request" or not message.get("more_body", False):
                return

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.application(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        path = scope.get("path", "")
        method = scope.get("method", "").upper()
        is_public_v1 = path == "/api/v1/models/status" and method == "GET"
        protected_path = (
            path in {"/predict", "/predict-3d", "/analyses"}
            or path.startswith("/analyses/")
            or (path.startswith("/api/v1/") and not is_public_v1)
        )
        protected_method = (
            (path in {"/predict", "/predict-3d"} and method == "POST")
            or (
                (path == "/analyses" or path.startswith("/analyses/"))
                and method in {"GET", "DELETE"}
            )
            or (
                path.startswith("/api/v1/")
                and not is_public_v1
                and method in {"GET", "POST", "DELETE"}
            )
        )
        if protected_path and protected_method and not headers.get(b"x-api-key"):
            await self._drain_request(receive)
            await self._send_unauthorized(send)
            return

        content_length = headers.get(b"content-length")
        if content_length:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = 0
            if declared_size > self.max_bytes:
                await self._drain_request(receive)
                await self._send_too_large(send)
                return

        received_size = 0
        oversized = False
        response_started = False
        response_body_sent = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received_size, oversized
            message = await receive()
            if message["type"] == "http.request":
                received_size += len(message.get("body", b""))
                if received_size > self.max_bytes:
                    oversized = True
                    while message.get("more_body", False):
                        message = await receive()
                        if message["type"] != "http.request":
                            break
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def limited_send(message: dict[str, Any]) -> None:
            nonlocal response_started, response_body_sent
            if not oversized:
                if message["type"] == "http.response.start":
                    response_started = True
                await send(message)
                return

            if message["type"] == "http.response.start":
                response_started = True
                await send({
                    "type": "http.response.start",
                    "status": 413,
                    "headers": [(b"content-type", b"application/json")],
                })
            elif message["type"] == "http.response.body" and not response_body_sent:
                response_body_sent = True
                await send({
                    "type": "http.response.body",
                    "body": json.dumps({"detail": "Request exceeds the configured size limit."}).encode(),
                    "more_body": False,
                })

        await self.application(scope, limited_receive, limited_send)
        if oversized and not response_started:
            await self._send_too_large(send)

    async def _send_too_large(self, send: Any) -> None:
        body = json.dumps({"detail": "Request exceeds the configured size limit."}).encode()
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        })
        await send({"type": "http.response.body", "body": body})

    async def _send_unauthorized(self, send: Any) -> None:
        body = json.dumps({"detail": "Missing X-API-Key header."}).encode()
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"www-authenticate", b"ApiKey"),
            ],
        })
        await send({"type": "http.response.body", "body": body})


app.add_middleware(RequestSizeLimitMiddleware, max_bytes=MAX_REQUEST_SIZE_BYTES)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def _png_data_url(image: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _gray_channel(channel: np.ndarray) -> np.ndarray:
    low, high = np.percentile(channel, 1), np.percentile(channel, 99.5)
    return (np.clip((channel - low) / (high - low + 1e-8), 0, 1) * 255).astype(np.uint8)


def _dice(prediction: np.ndarray, ground_truth: np.ndarray) -> float | None:
    total = prediction.sum() + ground_truth.sum()
    return float(2 * (prediction & ground_truth).sum() / total) if total > 0 else None


def _slice_number(name: str) -> int:
    matches = re.findall(r"\d+", name)
    return int(matches[-1]) if matches else 0


def _infer_2d_slice(tensor: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        return torch.sigmoid(model(tensor))[0].cpu().numpy()


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    db: Session | None = Depends(get_db),
) -> ApiKey:
    if not x_api_key or not x_api_key.strip():
        raise HTTPException(
            status_code=401,
            detail="Missing X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if db is None:
        raise HTTPException(status_code=503, detail="Database is not configured.")

    key_hash = hashlib.sha256(x_api_key.strip().encode("utf-8")).hexdigest()
    try:
        api_key = db.scalar(select(ApiKey).where(ApiKey.key_hash == key_hash))
    except SQLAlchemyError as error:
        logger.exception("Could not verify API key.")
        raise HTTPException(status_code=503, detail="API key storage is unavailable.") from error

    if api_key is None or not hmac.compare_digest(api_key.key_hash, key_hash):
        raise HTTPException(status_code=403, detail="Invalid API key.")
    if not api_key.is_active:
        raise HTTPException(status_code=403, detail="API key is inactive.")

    api_key.last_used_at = datetime.now(timezone.utc)
    try:
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not update API key usage.")
        raise HTTPException(status_code=503, detail="API key storage is unavailable.") from error
    return api_key


def _analysis_summary(analysis: Analysis) -> dict[str, Any]:
    return {
        "id": str(analysis.id),
        "created_at": analysis.created_at.isoformat(),
        "patient_ref": analysis.patient_ref,
        "slice_count": analysis.slice_count,
        "tumor_detected": analysis.tumor_detected,
        "confidence": analysis.confidence,
        **legacy_measurement_summary(analysis),
        "dice_vs_ground_truth": analysis.dice,
        "tumor_centroid": analysis.tumor_centroid,
        "model_version": analysis.model_version,
    }


@app.get("/health")
def health() -> JSONResponse:
    database_status = "unavailable"
    if engine is None:
        database_status = "not_configured"
    else:
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            database_status = "ok"
        except SQLAlchemyError:
            logger.exception("Database health check failed.")

    status = "ok" if database_status == "ok" else "degraded"
    payload = {
        "status": status,
        "database": database_status,
        "device": device,
        "model_version": MODEL_VERSION,
        "model_3d_available": MODEL_3D_PATH.is_file(),
        "model_3d_version": MODEL_3D_VERSION if MODEL_3D_PATH.is_file() else None,
        "models_3d": get_model_availability(),
        "modalities": MODALITIES,
        "regions": REGIONS,
    }
    return JSONResponse(status_code=200 if status == "ok" else 503, content=payload)


@app.post("/predict")
@limiter.limit("30/minute")
async def predict(
    request: Request,
    files: list[UploadFile] = File(...),
    patient_ref: str | None = Form(default=None, max_length=128),
    api_key: ApiKey = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one .h5 slice.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"A maximum of {MAX_FILES} files is allowed per request.")
    invalid_names = [file.filename or "unnamed file" for file in files if not (file.filename or "").lower().endswith(".h5")]
    if invalid_names:
        raise HTTPException(status_code=400, detail=f"Only .h5 files are accepted: {', '.join(invalid_names)}")

    ordered_files = sorted(files, key=lambda file: _slice_number(file.filename or ""))
    slices: list[dict[str, Any]] = []
    point_batches: list[np.ndarray] = []
    centroid_sum = np.zeros(3, dtype=np.float64)
    tumor_pixel_count = 0
    counts = np.zeros(3, dtype=np.float64)
    probabilities_in_tumor: list[np.ndarray] = []
    dice_accumulator: list[list[float]] = [[] for _ in REGIONS]
    random_generator = np.random.default_rng(0)

    for file in ordered_files:
        filename = file.filename or "unnamed file"
        try:
            file_bytes = await file.read()
            with h5py.File(io.BytesIO(file_bytes), "r") as h5_file:
                if "image" not in h5_file:
                    raise KeyError("missing 'image' dataset")
                image = h5_file["image"][()].astype(np.float32)
                ground_truth = h5_file["mask"][()].astype(bool) if "mask" in h5_file else None
        except (OSError, KeyError, ValueError) as error:
            logger.info("Rejected an invalid HDF5 MRI slice: %s", error)
            raise HTTPException(status_code=400, detail=f"{filename}: cannot read a valid HDF5 MRI slice.") from error

        if image.shape != (240, 240, 4):
            raise HTTPException(
                status_code=400,
                detail=f"{filename}: expected image shape (240, 240, 4), got {image.shape}.",
            )
        if not np.isfinite(image).all():
            raise HTTPException(status_code=400, detail=f"{filename}: image contains non-finite values.")
        if ground_truth is not None and ground_truth.shape != (240, 240, 3):
            raise HTTPException(
                status_code=400,
                detail=f"{filename}: expected mask shape (240, 240, 3), got {ground_truth.shape}.",
            )

        tensor = torch.from_numpy(image.transpose(2, 0, 1))[None].to(device)
        probability = await anyio.to_thread.run_sync(_infer_2d_slice, tensor)
        prediction = probability > THRESH
        whole_tumor = prediction.any(0)
        counts += prediction.reshape(3, -1).sum(1)
        if whole_tumor.any():
            probabilities_in_tumor.append(probability.max(0)[whole_tumor])
        if ground_truth is not None:
            for channel in range(3):
                score = _dice(prediction[channel], ground_truth[..., channel])
                if score is not None:
                    dice_accumulator[channel].append(score)

        overlay = np.zeros((*whole_tumor.shape, 4), np.uint8)
        for channel in range(3):
            overlay[prediction[channel]] = (*REGION_COLORS[channel], 170)
        heatmap = np.zeros((*whole_tumor.shape, 4), np.uint8)
        maximum_probability = probability.max(0)
        heatmap[..., 0], heatmap[..., 1], heatmap[..., 2] = 255, 40, 60
        heatmap[..., 3] = (maximum_probability * 200).astype(np.uint8)

        slice_index = _slice_number(filename)
        ys, xs = np.nonzero(whole_tumor)
        if len(xs):
            centroid_sum += (xs.sum(), ys.sum(), slice_index * len(xs))
            tumor_pixel_count += len(xs)
            coordinates = np.column_stack((xs, ys, np.full(len(xs), slice_index))).astype(np.int32)
            if len(coordinates) > MAX_POINTS:
                coordinates = coordinates[random_generator.choice(len(coordinates), MAX_POINTS, replace=False)]
            point_batches.append(coordinates)

        slices.append({
            "name": filename,
            "slice_index": slice_index,
            "images": {modality: _png_data_url(_gray_channel(image[..., index])) for index, modality in enumerate(MODALITIES)},
            "mask_overlay": _png_data_url(overlay),
            "heatmap": _png_data_url(heatmap),
            "tumor_pixels": int(whole_tumor.sum()),
        })

    points = np.concatenate(point_batches) if point_batches else np.zeros((0, 3), dtype=np.int32)
    if len(points) > MAX_POINTS:
        points = points[random_generator.choice(len(points), MAX_POINTS, replace=False)]
    centroid = (centroid_sum / tumor_pixel_count).tolist() if tumor_pixel_count else None

    pixel_breakdown = {
        region: int(counts[index])
        for index, region in enumerate(REGIONS)
    }
    total_pixel_count = int(counts.sum())
    physical_measurements_available = False
    physical_measurements_reason = (
        "HDF5 2D slices do not contain validated voxel spacing or world-space affine geometry."
    )
    breakdown = None
    total_volume = None
    confidence = (
        float(np.concatenate(probabilities_in_tumor).mean())
        if probabilities_in_tumor
        else None
    )
    dice_result = {
        region: round(float(np.mean(dice_accumulator[index])), 4)
        for index, region in enumerate(REGIONS)
        if dice_accumulator[index]
    } or None
    analysis = Analysis(
        api_key_id=api_key.id,
        patient_ref=patient_ref.strip() if patient_ref and patient_ref.strip() else None,
        slice_count=len(slices),
        tumor_detected=bool(counts.sum() > 0),
        confidence=confidence,
        volume_cm3=0.0,
        volume_breakdown=pixel_breakdown,
        dice=dice_result,
        tumor_centroid=None,
        model_version=MODEL_VERSION,
        measurement_type="pixels",
        physical_measurements_available=False,
    )
    try:
        db.add(analysis)
        db.flush()
        db.add_all([
            AnalysisSlice(
                analysis_id=analysis.id,
                slice_index=slice_result["slice_index"],
                tumor_pixels=slice_result["tumor_pixels"],
            )
            for slice_result in slices
        ])
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not persist analysis results.")
        raise HTTPException(status_code=503, detail="Analysis completed, but results could not be saved.") from error

    logger.info("Saved analysis %s with %s slices.", analysis.id, len(slices))
    return {
        "analysis_id": str(analysis.id),
        "slice_count": len(slices),
        "tumor_detected": analysis.tumor_detected,
        "confidence": confidence,
        "measurement_type": "pixels",
        "physical_measurements_available": physical_measurements_available,
        "physical_measurements_reason": physical_measurements_reason,
        "tumor_pixel_count": total_pixel_count,
        "tumor_pixel_breakdown": pixel_breakdown,
        "volume_cm3": total_volume,
        "volume_breakdown_cm3": breakdown,
        "dice_vs_ground_truth": dice_result,
        "tumor_centroid": None,
        "tumor_centroid_world": None,
        "tumor_points": points.tolist(),
        "image_size": [240, 240],
        "modalities": MODALITIES,
        "regions": REGIONS,
        "slices": slices,
    }


@app.post("/predict-3d")
@limiter.limit("30/minute")
async def predict_3d(
    request: Request,
    t1: UploadFile | None = File(default=None),
    t1ce: UploadFile | None = File(default=None),
    t2: UploadFile | None = File(default=None),
    flair: UploadFile | None = File(default=None),
    ground_truth: UploadFile | None = File(default=None),
    patient_ref: str | None = Form(default=None, max_length=128),
    api_key: ApiKey = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run 3D MONAI BraTS U-Net inference on co-registered NIfTI volumes.

    Uses the exact preprocessing and normalization defined in tumor_segmentation_3d.py.
    Research output only; not cleared for clinical diagnosis.
    """
    uploads = {"T1": t1, "T1ce": t1ce, "T2": t2, "FLAIR": flair}
    provided_uploads = {name: upload for name, upload in uploads.items() if upload is not None}
    if not provided_uploads:
        raise HTTPException(status_code=400, detail="Upload at least one NIfTI modality (t1, t1ce, t2, or flair).")

    model_3d, config_3d = _get_model_3d()
    import anyio
    from medical_io import (
        MAX_NIFTI_FILE_BYTES,
        MedicalValidationError,
        stream_upload_to_file,
        validate_nifti_extension,
        validate_nifti_file_contents,
    )
    from tumor_segmentation_3d import (
        BratsDataError,
        DEFAULT_THRESHOLD,
        build_fastapi_prediction_payload,
        load_individual_modality_paths,
        load_postprocessing_config,
        predict_brats_volume,
        restore_regions_to_source,
        tumor_region_metrics,
        validate_checkpoint_missing_modality_support,
    )
    import nibabel as nib

    def _run_predict_3d_sync() -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="neurotwin_3d_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            try:
                os.chmod(tmp_root, 0o700)
            except OSError:
                pass
            modality_paths: dict[str, Path] = {}
            for name, upload in provided_uploads.items():
                ext = validate_nifti_extension(upload.filename)
                dest = tmp_root / f"{name}{ext}"
                upload.file.seek(0)
                stream_upload_to_file(upload.file, dest, max_bytes=MAX_NIFTI_FILE_BYTES)
                validate_nifti_file_contents(dest, ext)
                modality_paths[name] = dest

            gt_path: Path | None = None
            if ground_truth is not None:
                gt_ext = validate_nifti_extension(ground_truth.filename)
                gt_path = tmp_root / f"ground_truth{gt_ext}"
                ground_truth.file.seek(0)
                stream_upload_to_file(ground_truth.file, gt_path, max_bytes=MAX_NIFTI_FILE_BYTES)
                validate_nifti_file_contents(gt_path, gt_ext)

            validate_checkpoint_missing_modality_support(
                config_3d,
                modality_paths.keys(),
            )

            target_spacing = tuple(float(v) for v in config_3d["target_spacing_mm"])
            interp_order = int(config_3d["interpolation_order"])
            patch_size = tuple(int(v) for v in config_3d["patch_size"])
            threshold = float(config_3d.get("threshold", DEFAULT_THRESHOLD))
            postprocessing = load_postprocessing_config(base_threshold=threshold)

            prepared, source_image = load_individual_modality_paths(
                modality_paths,
                label_path=gt_path,
                target_spacing_mm=target_spacing,
                interpolation_order=interp_order,
                allow_missing_modalities=True,
            )
            source_modalities = {
                name: np.asanyarray(nib.load(str(path)).dataobj, dtype=np.float32)
                for name, path in modality_paths.items()
            }
            probs_canon, regions_canon = predict_brats_volume(
                model_3d,
                prepared["image"],
                patch_size,
                device,
                threshold=threshold,
                overlap=0.5,
                postprocessing=postprocessing,
            )
            probs_src = restore_regions_to_source(probs_canon, prepared["resampled_affine"], source_image)
            regions_src = restore_regions_to_source(regions_canon, prepared["resampled_affine"], source_image)
            metrics = None
            if gt_path is not None and "regions" in prepared:
                spacing_mm = tuple(float(v) for v in np.linalg.norm(prepared["resampled_affine"][:3, :3], axis=0))
                metrics = tumor_region_metrics(
                    regions_canon,
                    prepared["regions"].astype(bool),
                    spacing_mm=spacing_mm,
                )
            built = build_fastapi_prediction_payload(
                analysis_id="",
                modality_arrays_source=source_modalities,
                region_masks_source=regions_src,
                probabilities_source=probs_src,
                source_affine=np.asarray(source_image.affine, dtype=np.float64),
                modalities_provided=prepared["modalities_provided"],
                modalities_missing=prepared["modalities_missing"],
                model_version=MODEL_3D_VERSION,
                metrics=metrics,
            )
            built["warnings"] = [
                "The tumour model expects co-registered, skull-stripped T1/T1ce/T2/FLAIR MRI. "
                "Standard preprocessing does not perform skull-stripping; raw skull-containing scans are not validated."
            ]
            if prepared["modalities_missing"] and not config_3d.get("missing_modality_training_enabled", False):
                built["warnings"].append(
                    f"Missing modalities ({', '.join(prepared['modalities_missing'])}) were zero-filled; "
                    "this checkpoint was trained without modality dropout."
                )
            built["postprocessing"] = postprocessing
            built["preprocessing"] = {
                "target_spacing_mm": [float(v) for v in target_spacing],
                "interpolation_order": interp_order,
                "normalization": "per-modality z-score on nonzero foreground voxels",
                "skull_stripping": "none",
                "brain_mask_applied": False,
            }
            return built

    try:
        payload = await anyio.to_thread.run_sync(_run_predict_3d_sync)
    except MedicalValidationError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except (BratsDataError, nib.filebasedimages.ImageFileError, ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    analysis = Analysis(
        api_key_id=api_key.id,
        patient_ref=patient_ref.strip() if patient_ref and patient_ref.strip() else None,
        slice_count=payload["slice_count"],
        tumor_detected=payload["tumor_detected"],
        confidence=payload["confidence"],
        volume_cm3=payload["volume_cm3"],
        volume_breakdown=payload["volume_breakdown_cm3"],
        dice=payload["dice_vs_ground_truth"],
        tumor_centroid=payload["tumor_centroid"],
        model_version=MODEL_3D_VERSION,
        measurement_type="physical",
        physical_measurements_available=True,
    )
    try:
        db.add(analysis)
        db.flush()
        db.add_all([
            AnalysisSlice(
                analysis_id=analysis.id,
                slice_index=slice_result["slice_index"],
                tumor_pixels=slice_result["tumor_pixels"],
            )
            for slice_result in payload["slices"]
        ])
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not persist 3D BraTS analysis results.")
        raise HTTPException(status_code=503, detail="Analysis completed, but results could not be saved.") from error

    payload["analysis_id"] = str(analysis.id)
    payload["measurement_type"] = "physical"
    payload["physical_measurements_available"] = True
    payload["physical_measurements_reason"] = None
    payload["tumor_pixel_count"] = sum(
        slice_result["tumor_pixels"] for slice_result in payload["slices"]
    )
    payload["tumor_pixel_breakdown"] = None
    logger.info("Saved 3D BraTS analysis %s (%s slices).", analysis.id, payload["slice_count"])
    return payload


@app.get("/analyses")
@limiter.limit("30/minute")
def list_analyses(
    request: Request,
    api_key: ApiKey = Depends(require_api_key),
    db: Session = Depends(get_db),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    try:
        base_query: Select[tuple[Analysis]] = select(Analysis).where(Analysis.api_key_id == api_key.id)
        total = db.scalar(select(func.count()).select_from(base_query.subquery())) or 0
        rows = db.scalars(
            base_query.order_by(desc(Analysis.created_at), desc(Analysis.id))
            .offset((page - 1) * page_size)
            .limit(page_size)
        ).all()
    except SQLAlchemyError as error:
        logger.exception("Could not list analysis history.")
        raise HTTPException(status_code=503, detail="Analysis history is unavailable.") from error
    return {
        "items": [_analysis_summary(row) for row in rows],
        "page": page,
        "page_size": page_size,
        "total": total,
    }


@app.get("/analyses/{analysis_id}")
@limiter.limit("30/minute")
def get_analysis(
    request: Request,
    analysis_id: uuid.UUID,
    api_key: ApiKey = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        analysis = db.scalar(
            select(Analysis).where(
                Analysis.id == analysis_id,
                Analysis.api_key_id == api_key.id,
            )
        )
    except SQLAlchemyError as error:
        logger.exception("Could not read analysis history detail.")
        raise HTTPException(status_code=503, detail="Analysis history is unavailable.") from error
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return {
        **_analysis_summary(analysis),
        "slices": [
            {"slice_index": item.slice_index, "tumor_pixels": item.tumor_pixels}
            for item in sorted(analysis.slices, key=lambda item: item.slice_index)
        ],
    }


@app.delete("/analyses/{analysis_id}", status_code=204, response_model=None)
@limiter.limit("30/minute")
def delete_analysis(
    request: Request,
    analysis_id: uuid.UUID,
    api_key: ApiKey = Depends(require_api_key),
    db: Session = Depends(get_db),
) -> None:
    try:
        analysis = db.scalar(
            select(Analysis).where(
                Analysis.id == analysis_id,
                Analysis.api_key_id == api_key.id,
            )
        )
    except SQLAlchemyError as error:
        logger.exception("Could not find analysis for deletion.")
        raise HTTPException(status_code=503, detail="Analysis history is unavailable.") from error
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    try:
        db.delete(analysis)
        db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not delete analysis.")
        raise HTTPException(status_code=503, detail="Analysis could not be deleted.") from error


app.include_router(
    create_volumetric_router(
        require_api_key=require_api_key,
        get_db=get_db,
        session_factory_getter=lambda: SessionLocal,
        limiter=limiter,
    )
)
