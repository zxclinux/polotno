"""Upload artwork images to the Neon `artworks` bucket as WebP.

For every artwork with an image, writes two objects keyed by the image number N:
  thumb/N.webp — max side 400px, for catalog cards
  full/N.webp  — original size, for the detailed view
Objects already in the bucket are skipped, so the script can be rerun after a failure.

    uv run python -m scripts.upload_images
"""

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from PIL import Image
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from tqdm import tqdm

from app.core.config import ENV_FILE

RAW = Path("data/raw")
BUCKET = "artworks"
THUMB_SIDE = 400
QUALITY = 80
CACHE_CONTROL = "public, max-age=31536000, immutable"


class StorageSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")

    aws_endpoint_url_s3: str
    aws_region: str
    aws_access_key_id: str
    aws_secret_access_key: SecretStr


storage = StorageSettings()
s3 = boto3.client(
    "s3",
    endpoint_url=storage.aws_endpoint_url_s3,
    region_name=storage.aws_region,
    aws_access_key_id=storage.aws_access_key_id,
    aws_secret_access_key=storage.aws_secret_access_key.get_secret_value(),
    config=Config(s3={"addressing_style": "path"}),
)


def image_numbers() -> list[int]:
    paths = pd.read_csv(RAW / "polotno_data/artworks_clean.csv")["image_path"].dropna()
    return [int(Path(p.replace("\\", "/")).stem) for p in paths]


def existing_keys() -> set[str]:
    keys: set[str] = set()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET):
        keys.update(obj["Key"] for obj in page.get("Contents", []))
    return keys


def to_webp(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "WEBP", quality=QUALITY)
    return buffer.getvalue()


def upload(n: int, skip: set[str]) -> None:
    image = Image.open(RAW / f"polotno_data/images/{n}.jpg").convert("RGB")
    thumb = image.copy()
    thumb.thumbnail((THUMB_SIDE, THUMB_SIDE))
    for key, variant in ((f"full/{n}.webp", image), (f"thumb/{n}.webp", thumb)):
        if key in skip:
            continue
        s3.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=to_webp(variant),
            ContentType="image/webp",
            CacheControl=CACHE_CONTROL,
        )


def main() -> None:
    numbers = image_numbers()
    skip = existing_keys()
    todo = [n for n in numbers if f"full/{n}.webp" not in skip or f"thumb/{n}.webp" not in skip]
    print(f"{len(numbers)} images, {len(numbers) - len(todo)} already uploaded")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(tqdm(pool.map(lambda n: upload(n, skip), todo), total=len(todo)))


if __name__ == "__main__":
    main()
