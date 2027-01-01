"""Add explicit pixel versus physical measurement metadata to legacy analyses.

Revision ID: 20261224_0004
Revises: 20261223_0003
Create Date: 2026-12-24
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261224_0004"
down_revision: Union[str, None] = "20261223_0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "analyses",
        sa.Column("measurement_type", sa.String(length=16), nullable=False, server_default="pixels"),
    )
    op.add_column(
        "analyses",
        sa.Column(
            "physical_measurements_available",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )


def downgrade() -> None:
    op.drop_column("analyses", "physical_measurements_available")
    op.drop_column("analyses", "measurement_type")
