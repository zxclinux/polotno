import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import Connection

from app.core.db import Base, engine
from app.features.artworks import models as artworks_models
from app.features.auth import models as auth_models
from app.features.chat import models as chat_models
from app.features.quizzes import models as quizzes_models

# Importing a model module registers its tables on Base.metadata; add each feature's here.
MODEL_MODULES = (artworks_models, auth_models, chat_models, quizzes_models)

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name, disable_existing_loggers=False)


def run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


async def main() -> None:
    async with engine.connect() as connection:
        await connection.run_sync(run_migrations)
    # Drop pooled connections bound to this event loop (tests migrate, then run on another loop).
    await engine.dispose()


asyncio.run(main())
