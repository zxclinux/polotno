from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.auth.models import Profile, User
from app.features.chat.models import ChatMessage, Conversation
from tests.helpers import new_email


async def _user(session: AsyncSession) -> User:
    user = User(email=new_email(), name="Анна", password_hash="x" * 60, profile=Profile())
    session.add(user)
    await session.flush()
    return user


async def test_deleting_user_cascades(session: AsyncSession) -> None:
    user = await _user(session)
    conversation = Conversation(user_id=user.id, title="Привіт")
    session.add(conversation)
    await session.flush()
    session.add(
        ChatMessage(conversation_id=conversation.id, user_id=user.id, role="user", content="a")
    )
    await session.flush()

    await session.execute(delete(User).where(User.id == user.id))
    session.expunge_all()

    left = await session.scalar(select(Conversation).where(Conversation.user_id == user.id))
    messages = await session.scalar(select(ChatMessage).where(ChatMessage.user_id == user.id))
    assert left is None and messages is None
