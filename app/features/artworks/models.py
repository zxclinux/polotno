from datetime import datetime
from typing import Literal

from sqlalchemy import DateTime, ForeignKey, String, Text, func, true
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base

ReactionValue = Literal["like", "dislike"]
InteractionKind = Literal["view", "like", "dislike", "clear"]


class Artist(Base):
    __tablename__ = "artists"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    wikidata_qid: Mapped[str | None] = mapped_column(String(16), unique=True)
    wikiart_slug: Mapped[str] = mapped_column(String(200), unique=True)
    nationality: Mapped[str] = mapped_column(String(32))
    bio: Mapped[str | None] = mapped_column(Text)
    name_uk: Mapped[str | None] = mapped_column(String(200))
    birth_year: Mapped[int | None]
    death_year: Mapped[int | None]
    birth_place: Mapped[str | None] = mapped_column(String(200))
    portrait_file: Mapped[str | None] = mapped_column(String(300))
    movements: Mapped[str | None] = mapped_column(String(500))
    wikipedia_url: Mapped[str | None] = mapped_column(String(500))
    is_person: Mapped[bool] = mapped_column(server_default=true())

    @property
    def display_name(self) -> str:
        return self.name_uk or self.name


class Artwork(Base):
    __tablename__ = "artworks"

    id: Mapped[int] = mapped_column(primary_key=True)
    artist_id: Mapped[int] = mapped_column(ForeignKey("artists.id"), index=True)
    title: Mapped[str] = mapped_column(String(300))
    year: Mapped[int | None]
    style: Mapped[str | None] = mapped_column(String(100), index=True)
    genre: Mapped[str | None] = mapped_column(String(100), index=True)
    source: Mapped[str] = mapped_column(String(16))
    source_image_url: Mapped[str | None] = mapped_column(String(1000))
    # Number N of the image: `full/N.webp` / `thumb/N.webp` in the bucket. None = no image.
    image_n: Mapped[int | None] = mapped_column(unique=True)

    artist: Mapped[Artist] = relationship(lazy="raise")


class Interaction(Base):
    """Append-only log of what users did with artworks: view, like, dislike, clear."""

    __tablename__ = "interactions"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    artwork_id: Mapped[int] = mapped_column(
        ForeignKey("artworks.id", ondelete="RESTRICT"), index=True
    )
    kind: Mapped[InteractionKind] = mapped_column(String(8))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Reaction(Base):
    """Current like/dislike per user and artwork; no row means no reaction."""

    __tablename__ = "reactions"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    artwork_id: Mapped[int] = mapped_column(
        ForeignKey("artworks.id", ondelete="RESTRICT"), primary_key=True
    )
    value: Mapped[ReactionValue] = mapped_column(String(8))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
