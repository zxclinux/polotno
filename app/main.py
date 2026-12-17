from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import get_settings
from app.core.db import engine
from app.core.static import RevalidatedStaticFiles
from app.core.templates import ROOT, templates
from app.features.artworks.router import router as artworks_router
from app.features.auth.cookies import clear_session_cookies
from app.features.auth.exceptions import NotAuthenticatedError, OnboardingRequiredError
from app.features.auth.middleware import SessionMiddleware
from app.features.auth.router import router as auth_router
from app.features.chat.agent import default_chat_model
from app.features.chat.router import router as chat_router
from app.features.clusters.router import router as clusters_router
from app.features.health.router import router as health_router
from app.features.onboarding.router import router as onboarding_router
from app.features.pages.router import router as pages_router
from app.features.quizzes.agent import default_model
from app.features.quizzes.router import router as quizzes_router
from app.features.quizzes.tools import agent_engine
from app.ml.clusters import load_clusters
from app.ml.embeddings import load_embeddings
from app.ml.popularity import load_popularity
from app.ml.taste import load_taste_vectors
from app.ml.two_tower import load_two_tower


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.embeddings = load_embeddings()
    app.state.taste_vectors = load_taste_vectors()
    app.state.popularity = load_popularity(app.state.embeddings.ids)
    app.state.clusters = load_clusters(app.state.embeddings.ids)
    app.state.two_tower = load_two_tower(app.state.embeddings.ids)
    app.state.cluster_map = None
    agent_url = get_settings().agent_database_url
    app.state.agent_engine = agent_engine(agent_url.get_secret_value()) if agent_url else None
    app.state.quiz_model = default_model
    app.state.chat_model = default_chat_model
    app.state.fame = None
    yield
    if app.state.agent_engine is not None:
        await app.state.agent_engine.dispose()
    await engine.dispose()


async def to_login(request: Request, error: Exception) -> Response:
    # Clear cookies too: a still-valid access token for a deleted user would otherwise bounce
    # between /login (sees a token) and protected pages (find no user) until it expires.
    response: Response
    if request.url.path.startswith("/api/"):
        response = JSONResponse({"detail": "Потрібно увійти"}, status.HTTP_401_UNAUTHORIZED)
    else:
        response = RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)
    clear_session_cookies(response)
    return response


async def to_onboarding(request: Request, error: Exception) -> RedirectResponse:
    return RedirectResponse("/onboarding", status_code=status.HTTP_303_SEE_OTHER)


async def not_found_page(request: Request, error: Exception) -> Response:
    assert isinstance(error, StarletteHTTPException)
    if error.status_code != status.HTTP_404_NOT_FOUND or request.url.path.startswith("/api/"):
        return await http_exception_handler(request, error)
    return templates.TemplateResponse(
        request, "errors/404.html", status_code=status.HTTP_404_NOT_FOUND
    )


def create_app() -> FastAPI:
    app = FastAPI(title="Polotno", lifespan=lifespan)
    app.add_middleware(SessionMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_exception_handler(NotAuthenticatedError, to_login)
    app.add_exception_handler(OnboardingRequiredError, to_onboarding)
    app.add_exception_handler(StarletteHTTPException, not_found_page)
    app.mount("/static", RevalidatedStaticFiles(directory=ROOT / "static"), name="static")
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(onboarding_router)
    app.include_router(pages_router)
    app.include_router(artworks_router)
    app.include_router(clusters_router)
    app.include_router(quizzes_router)
    app.include_router(chat_router)
    return app


app = create_app()
