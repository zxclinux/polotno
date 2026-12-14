"""profile taste answers

Revision ID: deac425957ef
Revises: 65c14ac5ef68
Create Date: 2026-12-14 17:13:28.794008

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "deac425957ef"
down_revision: str | Sequence[str] | None = "65c14ac5ef68"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("profiles", sa.Column("taste_answers", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("profiles", "taste_answers")
