"""Create API key and analysis tables.

Revision ID: 20261220_0001
Revises:
Create Date: 2026-12-20
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "20261220_0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "api_keys",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("key_hash", sa.String(length=64), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("key_hash", name="uq_api_keys_key_hash"),
    )

    op.create_table(
        "analyses",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("api_key_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("patient_ref", sa.String(length=128), nullable=True),
        sa.Column("slice_count", sa.Integer(), nullable=False),
        sa.Column("tumor_detected", sa.Boolean(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("volume_cm3", sa.Float(), nullable=False),
        sa.Column("volume_breakdown", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("dice", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("tumor_centroid", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.ForeignKeyConstraint(["api_key_id"], ["api_keys.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_analyses_api_key_id", "analyses", ["api_key_id"], unique=False)

    op.create_table(
        "analysis_slices",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("slice_index", sa.Integer(), nullable=False),
        sa.Column("tumor_pixels", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_analysis_slices_analysis_id", "analysis_slices", ["analysis_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_analysis_slices_analysis_id", table_name="analysis_slices")
    op.drop_table("analysis_slices")
    op.drop_index("ix_analyses_api_key_id", table_name="analyses")
    op.drop_table("analyses")
    op.drop_table("api_keys")
