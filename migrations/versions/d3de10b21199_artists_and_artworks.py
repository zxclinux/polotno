"""artists and artworks

Revision ID: d3de10b21199
Revises:
Create Date: 2026-12-14 12:05:51.156121

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d3de10b21199"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "artists",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("wikidata_qid", sa.String(length=16), nullable=True),
        sa.Column("wikiart_slug", sa.String(length=200), nullable=False),
        sa.Column("nationality", sa.String(length=32), nullable=False),
        sa.Column("bio", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
        sa.UniqueConstraint("wikiart_slug"),
        sa.UniqueConstraint("wikidata_qid"),
    )
    op.create_table(
        "artworks",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("artist_id", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("year", sa.Integer(), nullable=True),
        sa.Column("style", sa.String(length=100), nullable=True),
        sa.Column("genre", sa.String(length=100), nullable=True),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("source_image_url", sa.String(length=1000), nullable=True),
        sa.Column("image_n", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["artist_id"],
            ["artists.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("image_n"),
    )
    op.create_index(op.f("ix_artworks_artist_id"), "artworks", ["artist_id"], unique=False)
    op.create_index(op.f("ix_artworks_genre"), "artworks", ["genre"], unique=False)
    op.create_index(op.f("ix_artworks_style"), "artworks", ["style"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_artworks_style"), table_name="artworks")
    op.drop_index(op.f("ix_artworks_genre"), table_name="artworks")
    op.drop_index(op.f("ix_artworks_artist_id"), table_name="artworks")
    op.drop_table("artworks")
    op.drop_table("artists")
