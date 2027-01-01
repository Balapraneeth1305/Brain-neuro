import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, Uuid, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base

JSON_DOCUMENT = JSON().with_variant(JSONB(), "postgresql")


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("true"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    api_key_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("api_keys.id", ondelete="CASCADE"), index=True, nullable=False
    )
    patient_ref: Mapped[str | None] = mapped_column(String(128), nullable=True)
    slice_count: Mapped[int] = mapped_column(Integer, nullable=False)
    tumor_detected: Mapped[bool] = mapped_column(Boolean, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    volume_cm3: Mapped[float] = mapped_column(Float, nullable=False)
    volume_breakdown: Mapped[dict[str, Any]] = mapped_column(JSON_DOCUMENT, nullable=False)
    dice: Mapped[dict[str, Any] | None] = mapped_column(JSON_DOCUMENT, nullable=True)
    tumor_centroid: Mapped[list[float] | None] = mapped_column(JSON_DOCUMENT, nullable=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    measurement_type: Mapped[str] = mapped_column(String(16), nullable=False, default="pixels", server_default=text("'pixels'"))
    physical_measurements_available: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )

    slices: Mapped[list["AnalysisSlice"]] = relationship(
        back_populates="analysis", cascade="all, delete-orphan", passive_deletes=True
    )


class AnalysisSlice(Base):
    __tablename__ = "analysis_slices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("analyses.id", ondelete="CASCADE"), index=True, nullable=False
    )
    slice_index: Mapped[int] = mapped_column(Integer, nullable=False)
    tumor_pixels: Mapped[int] = mapped_column(Integer, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="slices")


def legacy_measurement_summary(analysis: "Analysis") -> dict[str, Any]:
    """Return pixel or physical fields without inventing HDF5 geometry."""
    pixel_breakdown = (
        analysis.volume_breakdown
        if getattr(analysis, "measurement_type", "pixels") == "pixels"
        else None
    )
    tumor_pixel_count = (
        sum(int(value) for value in pixel_breakdown.values())
        if pixel_breakdown is not None
        else None
    )
    physical_available = bool(getattr(analysis, "physical_measurements_available", False))
    return {
        "measurement_type": getattr(analysis, "measurement_type", "pixels"),
        "physical_measurements_available": physical_available,
        "tumor_pixel_count": tumor_pixel_count,
        "tumor_pixel_breakdown": pixel_breakdown,
        "volume_cm3": analysis.volume_cm3 if physical_available else None,
        "volume_breakdown_cm3": (
            analysis.volume_breakdown if physical_available else None
        ),
    }


class VolumetricAnalysis(Base):
    """Metadata and results for 3D NIfTI anatomical and/or tumour segmentation jobs.

    Stores de-identified geometry, volumes, metrics, and job status only — never raw
    MRI pixel arrays or patient identifiers.
    """

    __tablename__ = "volumetric_analyses"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    api_key_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("api_keys.id", ondelete="CASCADE"), index=True, nullable=False
    )
    patient_ref: Mapped[str | None] = mapped_column(String(128), nullable=True)
    task: Mapped[str] = mapped_column(String(32), nullable=False, default="tumor")
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False, default="uploaded")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    modalities_info: Mapped[dict[str, Any]] = mapped_column(
        JSON_DOCUMENT, nullable=False, default=dict
    )
    geometry: Mapped[dict[str, Any]] = mapped_column(
        JSON_DOCUMENT, nullable=False, default=dict
    )
    staged_files: Mapped[dict[str, str]] = mapped_column(
        JSON_DOCUMENT, nullable=False, default=dict
    )
    tumor_results: Mapped[dict[str, Any] | None] = mapped_column(
        JSON_DOCUMENT, nullable=True
    )
    anatomy_results: Mapped[dict[str, Any] | None] = mapped_column(
        JSON_DOCUMENT, nullable=True
    )
    ich_results: Mapped[dict[str, Any] | None] = mapped_column(JSON_DOCUMENT, nullable=True)
    metrics: Mapped[dict[str, Any] | None] = mapped_column(
        JSON_DOCUMENT, nullable=True
    )
    artifacts: Mapped[dict[str, str]] = mapped_column(
        JSON_DOCUMENT, nullable=False, default=dict
    )
    model_versions: Mapped[dict[str, str]] = mapped_column(
        JSON_DOCUMENT, nullable=False, default=dict
    )
    warnings: Mapped[list[str]] = mapped_column(
        JSON_DOCUMENT, nullable=False, default=list
    )
