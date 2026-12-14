from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.templates import templates
from app.features.auth.cookies import REFRESH_COOKIE, clear_session_cookies, set_session_cookies
from app.features.auth.exceptions import (
    AccountNotFoundError,
    EmailTakenError,
    InvalidCredentialsError,
    InvalidRefreshTokenError,
)
from app.features.auth.schemas import LoginForm, RegisterForm
from app.features.auth.service import (
    authenticate,
    end_session,
    register,
    rotate_session,
    start_session,
)

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]
Field = Annotated[str, Form()]

FIELD_ERRORS = {
    "name": "Вкажи імʼя — до 50 символів",
    "email": "Перевір адресу пошти",
    "password": "Пароль — щонайменше 8 символів",
}
PASSWORD_TOO_LONG = "Пароль задовгий"
EMAIL_TAKEN = "Ця пошта вже зареєстрована"
NO_ACCOUNT = "Акаунта з такою поштою немає"
WRONG_PASSWORD = "Невірний пароль"
SESSION_ENDED = "Сесія завершилась"


def form_errors(error: ValidationError) -> dict[str, str]:
    errors: dict[str, str] = {}
    for item in error.errors():
        field = str(item["loc"][0])
        too_long = field == "password" and item["type"] == "value_error"
        errors.setdefault(field, PASSWORD_TOO_LONG if too_long else FIELD_ERRORS[field])
    return errors


def render(request: Request, page: str, status_code: int = 200, **context: Any) -> HTMLResponse:
    context.setdefault("errors", {})
    context.setdefault("values", {})
    return templates.TemplateResponse(request, page, context, status_code=status_code)


@router.get("/login", response_model=None)
async def login_page(request: Request) -> HTMLResponse | RedirectResponse:
    if request.state.user_id is not None:
        return RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
    return render(request, "auth/login.html")


@router.post("/login", response_model=None)
async def login(
    request: Request, session: Session, email: Field = "", password: Field = ""
) -> HTMLResponse | RedirectResponse:
    values = {"email": email}
    try:
        user = await authenticate(session, LoginForm(email=email, password=password))
    except ValidationError as error:
        invalid_email = any(item["loc"][0] == "email" for item in error.errors())
        errors = {"email": FIELD_ERRORS["email"]} if invalid_email else {"password": WRONG_PASSWORD}
        return render(request, "auth/login.html", 401, errors=errors, values=values)
    except AccountNotFoundError:
        errors = {"email": NO_ACCOUNT}
        return render(request, "auth/login.html", 401, errors=errors, values=values)
    except InvalidCredentialsError:
        errors = {"password": WRONG_PASSWORD}
        return render(request, "auth/login.html", 401, errors=errors, values=values)
    response = RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookies(response, await start_session(session, user.id))
    return response


@router.get("/register", response_model=None)
async def register_page(request: Request) -> HTMLResponse | RedirectResponse:
    if request.state.user_id is not None:
        return RedirectResponse("/", status_code=status.HTTP_303_SEE_OTHER)
    return render(request, "auth/register.html")


@router.post("/register", response_model=None)
async def register_user(
    request: Request,
    session: Session,
    name: Field = "",
    email: Field = "",
    password: Field = "",
) -> HTMLResponse | RedirectResponse:
    values = {"name": name, "email": email}
    try:
        user = await register(session, RegisterForm(name=name, email=email, password=password))
    except ValidationError as error:
        errors = form_errors(error)
        return render(request, "auth/register.html", 422, errors=errors, values=values)
    except EmailTakenError:
        errors = {"email": EMAIL_TAKEN}
        return render(request, "auth/register.html", 409, errors=errors, values=values)
    response = RedirectResponse("/onboarding", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookies(response, await start_session(session, user.id))
    return response


@router.post("/logout")
async def logout(request: Request, session: Session) -> RedirectResponse:
    refresh = request.cookies.get(REFRESH_COOKIE)
    if refresh is not None:
        await end_session(session, refresh)
    response = RedirectResponse("/login", status_code=status.HTTP_303_SEE_OTHER)
    clear_session_cookies(response)
    return response


class Refreshed(BaseModel):
    status: Literal["ok"]


@router.post("/auth/refresh")
async def refresh_session(request: Request, response: Response, session: Session) -> Refreshed:
    token = request.cookies.get(REFRESH_COOKIE)
    if token is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, SESSION_ENDED)
    try:
        _, tokens = await rotate_session(session, token)
    except InvalidRefreshTokenError as error:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, SESSION_ENDED) from error
    set_session_cookies(response, tokens)
    return Refreshed(status="ok")
