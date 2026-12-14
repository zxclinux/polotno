from httpx import AsyncClient


async def test_healthz(client: AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_index_renders_with_design_tokens(client: AsyncClient) -> None:
    response = await client.get("/")

    assert response.status_code == 200
    assert "/static/css/tokens.css" in response.text
    assert 'class="brand"' in response.text


async def test_tokens_are_served(client: AsyncClient) -> None:
    response = await client.get("/static/css/tokens.css")

    assert response.status_code == 200
    assert "--red-600" in response.text
