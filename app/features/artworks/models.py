from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


class Artist(Base):
    __tablename__ = "artists"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    wikidata_qid: Mapped[str | None] = mapped_column(String(16), unique=True)
    wikiart_slug: Mapped[str] = mapped_column(String(200), unique=True)
    nationality: Mapped[str] = mapped_column(String(32))
    bio: Mapped[str | None] = mapped_column(Text)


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
