"""Store CT haemorrhage segmentation results."""
from alembic import op
import sqlalchemy as sa

revision = "20261225_0005"
down_revision = "20261224_0004"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("volumetric_analyses", sa.Column("ich_results", sa.JSON(), nullable=True))


def downgrade():
    op.drop_column("volumetric_analyses", "ich_results")
