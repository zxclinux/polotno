from uuid import uuid4

from httpx import AsyncClient, Response

PASSWORD = "довгий-пароль"


def new_email() -> str:
    return f"{uuid4().hex}@example.com"


async def sign_up(client: AsyncClient, email: str | None = None, name: str = "Анна") -> Response:
    data = {"name": name, "email": email or new_email(), "password": PASSWORD}
    return await client.post("/register", data=data)


async def join(client: AsyncClient) -> AsyncClient:
    await sign_up(client)
    await client.post("/onboarding/skip")
    return client
