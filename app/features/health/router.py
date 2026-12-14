from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class Health(BaseModel):
    status: Literal["ok"]


# Deliberately doesn't touch the DB: the keepalive ping must not keep Neon compute awake.
@router.get("/healthz")
async def healthz() -> Health:
    return Health(status="ok")
