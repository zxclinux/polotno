from httpx import AsyncClient


async def test_healthz(client: AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_public_page_renders_with_design_tokens(client: AsyncClient) -> None:
    response = await client.get("/login")

    assert response.status_code == 200
    assert "/static/css/tokens.css" in response.text


async def test_tokens_are_served(client: AsyncClient) -> None:
    response = await client.get("/static/css/tokens.css")

    assert response.status_code == 200
    assert "--red-600" in response.text


async def test_tokens_have_sixteen_cluster_colours(client: AsyncClient) -> None:
    response = await client.get("/static/css/tokens.css")

    assert all(f"--c{n}:" in response.text for n in range(1, 17))


async def test_responses_are_gzipped(client: AsyncClient) -> None:
    response = await client.get("/static/css/app.css", headers={"Accept-Encoding": "gzip"})

    assert response.headers["content-encoding"] == "gzip"


async def test_static_files_are_revalidated(client: AsyncClient) -> None:
    response = await client.get("/static/css/app.css")

    assert response.headers["cache-control"] == "no-cache"
