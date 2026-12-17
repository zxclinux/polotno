from httpx import AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.artworks.service import set_reaction
from app.features.auth.models import User
from tests.conftest import Catalog
from tests.helpers import new_email, sign_up


async def test_liked_page_lists_only_my_likes(
    client: AsyncClient, session: AsyncSession, catalog: Catalog
) -> None:
    email = new_email()
    await sign_up(client, email)
    await client.post("/onboarding/skip")
    me = await session.scalar(select(User.id).where(User.email == email))
    other = User(email=new_email(), name="Інша", password_hash="x" * 60)
    session.add(other)
    await session.commit()
    liked, disliked, theirs = catalog.works[0], catalog.works[1], catalog.works[2]
    assert me is not None
    await set_reaction(session, me, liked.id, "like")
    await set_reaction(session, me, disliked.id, "dislike")
    await set_reaction(session, other.id, theirs.id, "like")

    try:
        page = (await client.get("/liked")).text
    finally:
        await session.execute(delete(User).where(User.id.in_([me, other.id])))
        await session.commit()

    assert f'href="/artworks/{liked.id}"' in page
    assert f'href="/artworks/{disliked.id}"' not in page
    assert f'href="/artworks/{theirs.id}"' not in page
