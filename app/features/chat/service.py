from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import State

from app.features.artworks.models import Artwork
from app.features.artworks.service import all_reactions, artworks_by_ids
from app.features.auth.models import User
from app.features.chat.agent import HistoryMessage, run_turn
from app.features.chat.exceptions import (
    ChatLimitError,
    ChatUnavailableError,
    ConversationNotFoundError,
)
from app.features.chat.models import ChatMessage, Conversation
from app.features.chat.tools import ChatContext, taste_summary
from app.features.quizzes.service import AGENT_FAILURES
from app.features.quizzes.tools import artist_fame
from app.features.recommend.service import (
    popularity_now,
    ranking_scores,
    taste_from,
    two_tower_scores,
)

DAILY_LIMIT = 50
CONTEXT_MESSAGES = 12
HISTORY_SIZE = 50
TITLE_LENGTH = 60


@dataclass(frozen=True)
class Sent:
    conversation: Conversation
    reply: ChatMessage
    artworks: list[Artwork]


def title_from(message: str) -> str:
    text = " ".join(message.split())
    if len(text) <= TITLE_LENGTH:
        return text
    cut = text[: TITLE_LENGTH - 1]
    if " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip(" ,.;:—-") + "…"


async def conversations(session: AsyncSession, user_id: int) -> list[Conversation]:
    rows = await session.scalars(
        select(Conversation)
        .where(Conversation.user_id == user_id, Conversation.hidden.is_(False))
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .limit(HISTORY_SIZE)
    )
    return list(rows)


async def conversation(session: AsyncSession, user_id: int, conversation_id: int) -> Conversation:
    found = await session.get(Conversation, conversation_id)
    if found is None or found.user_id != user_id or found.hidden:
        raise ConversationNotFoundError
    return found


async def messages(session: AsyncSession, conversation_id: int) -> list[ChatMessage]:
    rows = await session.scalars(
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(ChatMessage.id)
    )
    return list(rows)


async def hide(session: AsyncSession, user_id: int, conversation_id: int) -> None:
    (await conversation(session, user_id, conversation_id)).hidden = True
    await session.commit()


async def check_limit(session: AsyncSession, user_id: int) -> None:
    since = datetime.now(UTC) - timedelta(days=1)
    used = await session.scalar(
        select(func.count())
        .select_from(ChatMessage)
        .where(
            ChatMessage.user_id == user_id,
            ChatMessage.role == "user",
            ChatMessage.created_at >= since,
        )
    )
    if used is not None and used >= DAILY_LIMIT:
        raise ChatLimitError


def history_for(stored: Sequence[ChatMessage], titles: Mapping[int, str]) -> list[HistoryMessage]:
    """The last messages as the model sees them; replies note which works they showed."""
    history = []
    for message in stored[-CONTEXT_MESSAGES:]:
        content = message.content
        shown = [f"{i} — {titles[i]}" for i in message.artwork_ids if i in titles]
        if shown:
            content += f"\n[показані твори: {'; '.join(shown)}]"
        history.append({"role": message.role, "content": content})
    return history


async def send(
    session: AsyncSession,
    state: State,
    user: User,
    conversation_id: int | None,
    message: str,
) -> Sent:
    """Save the user's message, let the curator answer, save the answer.

    The message is committed before the model runs, so a failed turn still counts toward the
    daily limit and stays in the conversation.
    """
    await check_limit(session, user.id)
    if conversation_id is None:
        chat = Conversation(user_id=user.id, title=title_from(message))
        session.add(chat)
        await session.flush()
    else:
        chat = await conversation(session, user.id, conversation_id)
    earlier = await messages(session, chat.id)
    session.add(ChatMessage(conversation_id=chat.id, user_id=user.id, role="user", content=message))
    chat.updated_at = datetime.now(UTC)
    await session.commit()
    chat_id = chat.id

    if state.agent_engine is None:
        raise ChatUnavailableError(chat.id)
    try:
        model = state.chat_model()
    except ChatUnavailableError as error:
        raise ChatUnavailableError(chat.id) from error

    known = {i for m in earlier for i in m.artwork_ids}
    try:
        titles = {
            work.id: f"{work.title}, {work.artist.display_name}"
            for work in await artworks_by_ids(session, sorted(known))
        }
        reactions = await all_reactions(session, user.id)
        embeddings = state.embeddings
        taste = taste_from(user, reactions, embeddings, state.taste_vectors)
        popularity = await popularity_now(session, state.popularity)
        tower = two_tower_scores(state.two_tower, reactions)
        scores = ranking_scores(embeddings, taste, popularity, tower)
        summary = await taste_summary(session, user, reactions)
        async with state.agent_engine.connect() as conn:
            if state.fame is None:
                state.fame = await artist_fame(conn, state.popularity)
            ctx = ChatContext(
                conn=conn,
                embeddings=embeddings,
                fame=state.fame,
                scores=scores,
                reacted=frozenset(reactions),
                taste=summary,
            )
            turn = await run_turn(model, ctx, history_for(earlier, titles), message, known)
    except AGENT_FAILURES as error:
        await session.rollback()
        raise ChatUnavailableError(chat_id) from error

    reply = ChatMessage(
        conversation_id=chat.id,
        user_id=user.id,
        role="assistant",
        content=turn.reply.text,
        artwork_ids=turn.shown,
        suggest_tests=turn.reply.suggest_tests,
    )
    session.add(reply)
    chat.updated_at = datetime.now(UTC)
    await session.commit()
    return Sent(conversation=chat, reply=reply, artworks=await artworks_by_ids(session, turn.shown))
