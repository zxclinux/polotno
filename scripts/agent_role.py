"""Create (or re-password) the read-only role the quiz agent connects with.

The role can only SELECT from artists and artworks. The password is generated here and the
resulting connection URL is written into .env.local under the given key; nothing is printed.

    uv run python -m scripts.agent_role TEST_DATABASE_URL TEST_AGENT_DATABASE_URL
    uv run python -m scripts.agent_role DATABASE_URL_UNPOOLED AGENT_DATABASE_URL
"""

import asyncio
import secrets
import sys

import asyncpg
from dotenv import dotenv_values, set_key
from sqlalchemy import make_url

from app.core.config import ENV_FILE

ROLE = "polotno_agent"
TABLES = ("artists", "artworks")


async def grant(owner_url: str, password: str) -> None:
    connection = await asyncpg.connect(owner_url)
    try:
        exists = await connection.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", ROLE)
        verb = "ALTER" if exists else "CREATE"
        await connection.execute(f"{verb} ROLE {ROLE} LOGIN PASSWORD '{password}'")
        await connection.execute(f"GRANT USAGE ON SCHEMA public TO {ROLE}")
        await connection.execute(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {ROLE}")
        await connection.execute(f"GRANT SELECT ON {', '.join(TABLES)} TO {ROLE}")
    finally:
        await connection.close()


def main(source_key: str, target_key: str) -> None:
    owner_url = dotenv_values(ENV_FILE)[source_key]
    if owner_url is None:
        raise SystemExit(f"{source_key} is not set in {ENV_FILE}")
    password = secrets.token_urlsafe(24)
    asyncio.run(grant(owner_url, password))
    agent_url = make_url(owner_url).set(username=ROLE, password=password)
    set_key(
        ENV_FILE, target_key, agent_url.render_as_string(hide_password=False), quote_mode="never"
    )
    print(f"{ROLE} is ready; {target_key} written to {ENV_FILE}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
