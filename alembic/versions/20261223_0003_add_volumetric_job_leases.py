"""Add worker lease fields for durable volumetric job execution.

Revision ID: 20261223_0003
Revises: 20261222_0002
Create Date: 2026-12-23
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261223_0003"
down_revision: Union[str, None] = "20261222_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("volumetric_analyses", sa.Column("worker_id", sa.String(length=128), nullable=True))
    op.add_column(
        "volumetric_analyses",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_volumetric_analyses_worker_id",
        "volumetric_analyses",
        ["worker_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_volumetric_analyses_worker_id", table_name="volumetric_analyses")
    op.drop_column("volumetric_analyses", "lease_expires_at")
    op.drop_column("volumetric_analyses", "worker_id")
