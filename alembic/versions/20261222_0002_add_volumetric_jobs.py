"""Create volumetric_analyses table for 3D NIfTI anatomical & tumour segmentation jobs.

Revision ID: 20261222_0002
Revises: 20261220_0001
Create Date: 2026-12-22
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20261222_0002"
down_revision: Union[str, None] = "20261220_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "volumetric_analyses",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("api_key_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("patient_ref", sa.String(length=128), nullable=True),
        sa.Column("task", sa.String(length=32), nullable=False, server_default="tumor"),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="uploaded"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("modalities_info", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("geometry", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("staged_files", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("tumor_results", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("anatomy_results", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("artifacts", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("model_versions", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("warnings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(["api_key_id"], ["api_keys.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_volumetric_analyses_api_key_id", "volumetric_analyses", ["api_key_id"], unique=False)
    op.create_index("ix_volumetric_analyses_status", "volumetric_analyses", ["status"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_volumetric_analyses_status", table_name="volumetric_analyses")
    op.drop_index("ix_volumetric_analyses_api_key_id", table_name="volumetric_analyses")
    op.drop_table("volumetric_analyses")
