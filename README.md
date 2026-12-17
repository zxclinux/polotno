# Polotno

Веб-застосунок для персоналізованого перегляду українського образотворчого мистецтва:
каталог з рекомендаціями, карта стильових кластерів, тести від агента й чат з агентом-куратором.

- Що робить система — `docs/PROJECT.md`; таски — `docs/TASKS.md`; дані — `docs/DATA.md`.
- Конвенції коду й структура — `CLAUDE.md`; дизайн — `design/`.

## Локально
Потрібні [uv](https://docs.astral.sh/uv/) і [Neon CLI](https://neon.com/docs/cli/install) (`neon login`).

```bash
uv sync                                   # Python 3.12 + усі групи залежностей
neon link --project-id fancy-breeze-86555796 && neon env pull   # → .env.local
# у .env.local вручну додати TEST_DATABASE_URL=$(neon connection-string test)
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```
Змінні — у `.env.example`. Секрети тримаємо лише в `.env.local` (у git не потрапляє).

## Перевірки (перед кожним комітом)
```bash
uv run ruff check --fix . && uv run ruff format . && uv run mypy app && uv run pytest
```
Тести ходять у гілку Neon `test`, production не чіпають.

## Дані
Сирі дані лежать у `data/raw/` (не в git, див. `docs/DATA.md`). Перебудувати артефакти:
```bash
uv run python -m scripts.enrich_artists    # Wikidata + укрвікі → artists_enriched.csv (~3 хв)
uv run python -m scripts.seed_artworks     # artists + artworks у БД (upsert, реакції не чіпає)
uv run python -m scripts.build_embeddings  # app/data/embeddings.npz (центровані)
uv run python -m scripts.fetch_popularity  # перегляди Вікіпедії → app/data/popularity.npz (~5 хв)
uv run python -m scripts.build_clusters    # t-SNE-карта + 46 кластеризацій → app/data/clusters.npz (~10 хв)

# Тести (T6): роль агента лише з SELECT на artists/artworks; URL пишеться в .env.local
uv run python -m scripts.agent_role TEST_DATABASE_URL TEST_AGENT_DATABASE_URL   # тестова гілка
uv run python -m scripts.agent_role DATABASE_URL_UNPOOLED AGENT_DATABASE_URL     # продакшн
uv run python -m scripts.seed_quizzes   # три готові тести (потрібні OPENAI_API_KEY, AGENT_DATABASE_URL)
uv run python -m scripts.eval_quizzes   # Г2: агент проти шаблонного генератора
uv run python -m scripts.eval_chat      # T7: куратор — заземлення, інструменти, відповідність смаку
uv run python -m scripts.upload_images     # WebP у bucket `artworks`
uv run python -m scripts.anonymize_survey  # опитування → data/survey/responses.csv (без імен/email)

# Вектори варіантів опитувальника (CLIP лише тут; torch на сервер не ставиться)
uv sync --extra ml
uv run python -m scripts.build_taste_vectors  # → app/data/taste_vectors.npz
uv run python -m scripts.eval_cold_start      # оцінка холодного старту (таблиця в docs/DATA.md)

# T8 (Г3): LAPIS → CLIP (GPU, якщо є) → Two-Tower → оцінка; дані в data/raw/lapis/ (~0,8 ГБ)
uv run python -m scripts.import_lapis      # завантаження з Hugging Face + перетин з каталогом
uv run python -m scripts.embed_lapis       # CLIP-вектори картин LAPIS
uv run python -m scripts.train_two_tower   # → data/raw/lapis/two_tower.pt
uv run python -m scripts.eval_recs         # таблиці в docs/DATA.md; --no-agent без OpenAI
```

## Прод
- Залежності без dev/scripts: `uv sync --frozen --no-default-groups`.
- Міграції на деплої: `uv run --no-default-groups alembic upgrade head`.
- Старт: `uv run --no-default-groups uvicorn app.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips '*'`.
- Env: `DATABASE_URL_UNPOOLED` (без лапок), `AWS_ENDPOINT_URL_S3` (публічна адреса сховища зображень), `JWT_SECRET` (`secrets.token_urlsafe(48)`; зміна секрету розлогінює всіх). Keepalive пінгує `/healthz`, який не чіпає БД.
