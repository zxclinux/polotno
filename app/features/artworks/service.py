from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.exceptions import ArtworkNotFoundError
from app.features.artworks.models import Artwork, Interaction, Reaction, ReactionValue


async def set_reaction(
    session: AsyncSession, user_id: int, artwork_id: int, value: ReactionValue | None
) -> ReactionValue | None:
    if await session.get(Artwork, artwork_id) is None:
        raise ArtworkNotFoundError
    current = await session.get(Reaction, (user_id, artwork_id))
    if (current.value if current else None) == value:
        return value
    if value is None:
        await session.delete(current)
    elif current is None:
        session.add(Reaction(user_id=user_id, artwork_id=artwork_id, value=value))
    else:
        current.value = value
    session.add(Interaction(user_id=user_id, artwork_id=artwork_id, kind=value or "clear"))
    await session.commit()
    return value


async def record_view(session: AsyncSession, user_id: int, artwork_id: int) -> None:
    session.add(Interaction(user_id=user_id, artwork_id=artwork_id, kind="view"))
    await session.commit()


async def reactions_for(
    session: AsyncSession, user_id: int, artwork_ids: Sequence[int]
) -> dict[int, ReactionValue]:
    rows = await session.execute(
        select(Reaction.artwork_id, Reaction.value).where(
            Reaction.user_id == user_id, Reaction.artwork_id.in_(artwork_ids)
        )
    )
    return dict(rows.all())
