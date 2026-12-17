from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.templates import templates
from app.features.artworks.labels import style_label, terms
from app.features.artworks.models import Artwork
from app.features.artworks.service import artworks_by_ids
from app.features.auth.dependencies import OnboardedUser
from app.features.auth.models import User
from app.features.chat.exceptions import (
    ChatLimitError,
    ChatUnavailableError,
    ConversationNotFoundError,
)
from app.features.chat.models import Conversation
from app.features.chat.schemas import (
    ArtworkCard,
    ChatOut,
    ConversationOut,
    MessageIn,
    ReplyOut,
)
from app.features.chat.service import conversation, conversations, hide, messages, send

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]
Problem = Literal["empty", "too_long", "limit", "unavailable"]
MAX_MESSAGE = 1000
CHIPS = (
    "Порадь щось під мій смак",
    "Поясни, що таке авангард",
    "Підбери щось схоже на Куїнджі",
)
DETAILS = {
    "limit": "На сьогодні досить: до 50 повідомлень на добу. Повертайся завтра.",
    "unavailable": "Куратор зараз не відповів, спробуй ще раз.",
}


def _available(request: Request) -> bool:
    state = request.app.state
    if state.agent_engine is None:
        return False
    try:
        state.chat_model()
    except ChatUnavailableError:
        return False
    return True


async def _chat(session: AsyncSession, user: User, conversation_id: int) -> Conversation:
    try:
        return await conversation(session, user.id, conversation_id)
    except ConversationNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND) from error


async def _page(
    request: Request,
    session: AsyncSession,
    user: User,
    chat: Conversation | None,
    problem: Problem | None = None,
    text: str = "",
) -> HTMLResponse:
    thread = await messages(session, chat.id) if chat is not None else []
    ids = sorted({i for message in thread for i in message.artwork_ids})
    cards = {work.id: work for work in await artworks_by_ids(session, ids)}
    context = {
        "user": user,
        "active": "chat",
        "chat": chat,
        "history": await conversations(session, user.id),
        "thread": [
            (message, [cards[i] for i in message.artwork_ids if i in cards]) for message in thread
        ],
        "chips": CHIPS if chat is None else (),
        "available": _available(request),
        "problem": problem,
        "text": text,
    }
    return templates.TemplateResponse(request, "chat/index.html", context)


def _card(work: Artwork) -> ArtworkCard:
    return ArtworkCard(
        id=work.id,
        title=work.title,
        artist=work.artist.display_name,
        year=work.year,
        style=style_label(terms(work.style)[0]) if work.style else None,
        image_n=work.image_n,
    )


@router.get("/chat", response_class=HTMLResponse)
async def new_chat(request: Request, user: OnboardedUser, session: Session) -> HTMLResponse:
    return await _page(request, session, user, None)


@router.get("/chat/{conversation_id:int}", response_class=HTMLResponse)
async def chat_page(
    request: Request, conversation_id: int, user: OnboardedUser, session: Session
) -> HTMLResponse:
    return await _page(request, session, user, await _chat(session, user, conversation_id))


@router.post("/api/chat", response_model=None)
async def post_message(
    request: Request, body: MessageIn, user: OnboardedUser, session: Session
) -> ChatOut | JSONResponse:
    try:
        sent = await send(session, request.app.state, user, body.conversation_id, body.message)
    except ConversationNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND) from error
    except ChatLimitError:
        return JSONResponse({"detail": DETAILS["limit"]}, status.HTTP_429_TOO_MANY_REQUESTS)
    except ChatUnavailableError as error:
        return JSONResponse(
            {"detail": DETAILS["unavailable"], "conversation_id": error.conversation_id},
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return ChatOut(
        conversation=ConversationOut(id=sent.conversation.id, title=sent.conversation.title),
        reply=ReplyOut(
            text=sent.reply.content,
            suggest_tests=sent.reply.suggest_tests,
            artworks=[_card(work) for work in sent.artworks],
        ),
    )


async def _submit(
    request: Request,
    session: AsyncSession,
    user: User,
    conversation_id: int | None,
    text: str,
) -> Response:
    chat = await _chat(session, user, conversation_id) if conversation_id is not None else None
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return await _page(request, session, user, chat, "empty")
    if len(text) > MAX_MESSAGE:
        return await _page(request, session, user, chat, "too_long", text[:MAX_MESSAGE])
    try:
        sent = await send(session, request.app.state, user, conversation_id, text)
    except ChatLimitError:
        return await _page(request, session, user, chat, "limit", text)
    except ChatUnavailableError as error:
        if error.conversation_id is None:
            return await _page(request, session, user, chat, "unavailable", text)
        saved = await _chat(session, user, error.conversation_id)
        return await _page(request, session, user, saved, "unavailable")
    return RedirectResponse(f"/chat/{sent.conversation.id}", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/chat", response_model=None)
async def submit_new(
    request: Request,
    user: OnboardedUser,
    session: Session,
    message: Annotated[str, Form()] = "",
) -> Response:
    return await _submit(request, session, user, None, message)


@router.post("/chat/{conversation_id:int}", response_model=None)
async def submit_reply(
    request: Request,
    conversation_id: int,
    user: OnboardedUser,
    session: Session,
    message: Annotated[str, Form()] = "",
) -> Response:
    return await _submit(request, session, user, conversation_id, message)


@router.post("/chat/{conversation_id:int}/delete")
async def delete_chat(
    conversation_id: int, user: OnboardedUser, session: Session
) -> RedirectResponse:
    try:
        await hide(session, user.id, conversation_id)
    except ConversationNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND) from error
    return RedirectResponse("/chat", status_code=status.HTTP_303_SEE_OTHER)
