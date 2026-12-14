"""artist enrichment

Revision ID: f615be6e03f8
Revises: 2dd1ef0d64be
Create Date: 2026-12-14 15:38:13.974323

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f615be6e03f8"
down_revision: str | Sequence[str] | None = "2dd1ef0d64be"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("artists", sa.Column("name_uk", sa.String(length=200), nullable=True))
    op.add_column("artists", sa.Column("birth_year", sa.Integer(), nullable=True))
    op.add_column("artists", sa.Column("death_year", sa.Integer(), nullable=True))
    op.add_column("artists", sa.Column("birth_place", sa.String(length=200), nullable=True))
    op.add_column("artists", sa.Column("portrait_file", sa.String(length=300), nullable=True))
    op.add_column("artists", sa.Column("movements", sa.String(length=500), nullable=True))
    op.add_column("artists", sa.Column("wikipedia_url", sa.String(length=500), nullable=True))
    op.add_column(
        "artists",
        sa.Column("is_person", sa.Boolean(), server_default=sa.text("true"), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("artists", "is_person")
    op.drop_column("artists", "wikipedia_url")
    op.drop_column("artists", "movements")
    op.drop_column("artists", "portrait_file")
    op.drop_column("artists", "birth_place")
    op.drop_column("artists", "death_year")
    op.drop_column("artists", "birth_year")
    op.drop_column("artists", "name_uk")
