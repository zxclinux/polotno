from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from langchain_core.language_models import BaseChatModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import State

from app.features.auth.models import Profile, User
from app.features.auth.service import get_user
from app.features.chat.exceptions import (
    ChatLimitError,
    ChatUnavailableError,
    ConversationNotFoundError,
)
from app.features.chat.models import ChatMessage, Conversation
from app.features.chat.service import (
    DAILY_LIMIT,
    conversation,
    conversations,
    hide,
    history_for,
    messages,
    send,
    title_from,
)
from tests.conftest import Catalog
from tests.fakes import BrokenModel, scripted
from tests.helpers import new_email


@pytest.fixture
async def state(started_app: FastAPI) -> AsyncIterator[State]:
    state = started_app.state
    saved = state.chat_model if hasattr(state, "chat_model") else None
    yield state
    state.chat_model = saved


def use(state: State, model: BaseChatModel) -> None:
    state.chat_model = lambda: model


async def member(session: AsyncSession) -> User:
    user = User(email=new_email(), name="Анна", password_hash="x" * 60, profile=Profile())
    session.add(user)
    await session.commit()
    stored = await get_user(session, user.id)
    assert stored is not None
    return stored


def answer(catalog: Catalog, ids: list[int]) -> BaseChatModel:
    artist = catalog.artists[0]
    return scripted(
        ("search_works", {"entities": [f"artist:{artist.id}"]}),
        ("CuratorReply", {"text": "Ось.", "artwork_ids": ids}),
    )


def test_title_from() -> None:
    long = "Розкажи мені будь ласка про українських художників дев'ятнадцятого століття"

    assert title_from("  Привіт  ") == "Привіт"
    assert len(title_from(long)) <= 60 and title_from(long).endswith("…")
    assert title_from(long).removesuffix("…") == long[: len(title_from(long)) - 1]
    assert not title_from(long).removesuffix("…").endswith(" ")
    assert len(title_from("а" * 100)) == 60


async def test_first_message_creates_conversation_and_reply(
    session: AsyncSession, state: State, catalog: Catalog
) -> None:
    user = await member(session)
    work = catalog.works[0]
    use(state, answer(catalog, [work.id]))

    sent = await send(session, state, user, None, "Покажи твори")

    assert sent.conversation.title == "Покажи твори"
    assert [w.id for w in sent.artworks] == [work.id]
    stored = await messages(session, sent.conversation.id)
    assert [(m.role, m.content) for m in stored] == [
        ("user", "Покажи твори"),
        ("assistant", "Ось."),
    ]
    assert stored[1].artwork_ids == [work.id]


async def test_limit_counts_hidden_conversations(session: AsyncSession, state: State) -> None:
    user = await member(session)
    hidden = Conversation(user_id=user.id, title="Старе", hidden=True)
    session.add(hidden)
    await session.flush()
    session.add_all(
        ChatMessage(conversation_id=hidden.id, user_id=user.id, role="user", content="x")
        for _ in range(DAILY_LIMIT)
    )
    await session.commit()
    use(state, scripted())

    with pytest.raises(ChatLimitError):
        await send(session, state, user, None, "Ще одне")


async def test_old_messages_do_not_count_toward_limit(session: AsyncSession, state: State) -> None:
    user = await member(session)
    old = Conversation(user_id=user.id, title="Вчора")
    session.add(old)
    await session.flush()
    yesterday = datetime.now(UTC) - timedelta(days=2)
    session.add_all(
        ChatMessage(
            conversation_id=old.id, user_id=user.id, role="user", content="x", created_at=yesterday
        )
        for _ in range(DAILY_LIMIT)
    )
    await session.commit()
    use(state, scripted(("CuratorReply", {"text": "Так."})))

    sent = await send(session, state, user, None, "Сьогодні")

    assert sent.reply.content == "Так."


async def test_foreign_or_hidden_conversation_not_found(
    session: AsyncSession, state: State
) -> None:
    owner, stranger = await member(session), await member(session)
    mine = Conversation(user_id=owner.id, title="Моє")
    gone = Conversation(user_id=owner.id, title="Сховане", hidden=True)
    session.add_all([mine, gone])
    await session.commit()
    use(state, scripted())

    with pytest.raises(ConversationNotFoundError):
        await conversation(session, stranger.id, mine.id)
    with pytest.raises(ConversationNotFoundError):
        await conversation(session, owner.id, gone.id)
    with pytest.raises(ConversationNotFoundError):
        await send(session, state, stranger, mine.id, "Привіт")
    with pytest.raises(ConversationNotFoundError):
        await hide(session, stranger.id, mine.id)
    sent = await session.scalar(select(func.count()).where(ChatMessage.user_id == stranger.id))
    assert sent == 0


async def test_hide_removes_from_history(session: AsyncSession) -> None:
    user = await member(session)
    chat = Conversation(user_id=user.id, title="Моє")
    session.add(chat)
    await session.commit()

    await hide(session, user.id, chat.id)

    assert await conversations(session, user.id) == []


async def test_history_is_last_twelve_of_this_conversation(
    session: AsyncSession, catalog: Catalog
) -> None:
    user = await member(session)
    first, second = (
        Conversation(user_id=user.id, title="A"),
        Conversation(user_id=user.id, title="B"),
    )
    session.add_all([first, second])
    await session.flush()
    work = catalog.works[0]
    for n in range(20):
        role = "user" if n % 2 == 0 else "assistant"
        ids = [work.id] if n == 19 else []
        session.add(
            ChatMessage(
                conversation_id=first.id,
                user_id=user.id,
                role=role,
                content=f"A{n}",
                artwork_ids=ids,
            )
        )
    session.add_all(
        ChatMessage(conversation_id=second.id, user_id=user.id, role="user", content=f"B{n}")
        for n in range(3)
    )
    await session.commit()

    history = history_for(await messages(session, first.id), {work.id: "Твір, Автор"})

    assert len(history) == 12
    assert history[0]["content"] == "A8"
    assert history[-1]["content"].startswith("A19\n[показані твори: ")
    assert f"{work.id} — Твір, Автор" in history[-1]["content"]
    assert all(not m["content"].startswith("B") for m in history)


async def test_model_failure_keeps_user_message(session: AsyncSession, state: State) -> None:
    user = await member(session)
    use(state, BrokenModel(messages=iter([])))

    with pytest.raises(ChatUnavailableError) as raised:
        await send(session, state, user, None, "Привіт")

    assert raised.value.conversation_id is not None
    stored = await messages(session, raised.value.conversation_id)
    assert [(m.role, m.content) for m in stored] == [("user", "Привіт")]


async def test_missing_agent_engine_is_unavailable(session: AsyncSession, state: State) -> None:
    user = await member(session)
    engine, state.agent_engine = state.agent_engine, None
    try:
        with pytest.raises(ChatUnavailableError):
            await send(session, state, user, None, "Привіт")
    finally:
        state.agent_engine = engine


async def test_conversations_sorted_by_last_activity(session: AsyncSession, state: State) -> None:
    user = await member(session)
    use(state, scripted(("CuratorReply", {"text": "1"})))
    older = await send(session, state, user, None, "Перше")
    use(state, scripted(("CuratorReply", {"text": "2"})))
    newer = await send(session, state, user, None, "Друге")
    use(state, scripted(("CuratorReply", {"text": "3"})))
    await send(session, state, user, older.conversation.id, "Ще")

    listed = await conversations(session, user.id)

    assert [c.id for c in listed] == [older.conversation.id, newer.conversation.id]


async def test_missing_artwork_is_skipped(session: AsyncSession, state: State) -> None:
    user = await member(session)
    chat = Conversation(user_id=user.id, title="Старе")
    session.add(chat)
    await session.flush()
    session.add(
        ChatMessage(
            conversation_id=chat.id,
            user_id=user.id,
            role="assistant",
            content="Ось.",
            artwork_ids=[1_999_999_999],
        )
    )
    await session.commit()
    use(state, scripted(("CuratorReply", {"text": "Ось він.", "artwork_ids": [1_999_999_999]})))

    sent = await send(session, state, user, chat.id, "А той?")

    assert sent.reply.artwork_ids == [1_999_999_999]
    assert sent.artworks == []


async def test_failed_reads_after_saving_keep_the_conversation(
    session: AsyncSession, state: State
) -> None:
    from sqlalchemy.exc import OperationalError

    user = await member(session)
    use(state, scripted(("CuratorReply", {"text": "Так."})))
    popularity = state.popularity

    class Broken:
        @property
        def ids(self) -> object:
            raise OperationalError("SELECT", {}, Exception("connection lost"))

    state.popularity = Broken()
    try:
        with pytest.raises(ChatUnavailableError) as raised:
            await send(session, state, user, None, "Привіт")
    finally:
        state.popularity = popularity

    assert raised.value.conversation_id is not None
    stored = await messages(session, raised.value.conversation_id)
    assert [m.role for m in stored] == ["user"]
