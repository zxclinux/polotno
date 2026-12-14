# CLAUDE.md — Polotno

Keep this file short. Read `docs/PROJECT.md` for what the system does and `docs/TASKS.md`
for the task you are on. Pick up visual details from `design/` (do not invent UI).

## Project
- **Polotno** — a Ukrainian-art personalization web app: catalog with personal recommendations,
  style-cluster map, agent-generated educational tests, and a curator chat agent.
- **Backend:** Python 3.12, FastAPI, SQLAlchemy 2 (async) + asyncpg, Alembic. Deps via `uv`.
- **Frontend:** server-rendered Jinja2 templates + vanilla JS (ES modules) + plain CSS.
  No React, no build step, no TypeScript, no CSS framework. Interactivity calls JSON endpoints.
- **DB:** Neon PostgreSQL (prod and dev). Auth: own JWT (access + refresh) + bcrypt.
- **ML:** CLIP embeddings are precomputed offline and shipped as a file; the app never loads
  CLIP/torch at request time. Recommendations are vector math over that matrix (numpy).
- **Agent:** LLM via an external API (Gemini or Groq), with read-only DB access.
- Layout and repo structure: see `## Repository structure` below.

## Commands (run before saying a task is done)
- `uv run ruff check --fix . && uv run ruff format . && uv run mypy app && uv run pytest`
- Migrations: `uv run alembic revision --autogenerate -m "..."` then `uv run alembic upgrade head`.
- A task is done only when lint, types and tests pass. Do not silence a check with
  `# type: ignore`, `# noqa`, or by weakening a rule — fix the cause or ask.

## How to work
- Plan first. For a non-trivial task, read the code, state a short plan, get it approved,
  then write code. One task from `docs/TASKS.md` per session; don't pull in later tasks.
- Every line you add must follow from the task. If the task doesn't need it, don't write it.
- No speculative abstraction. Write the concrete version for the one caller you have; add an
  interface only when a second real caller exists. No config options nobody asked for.
- No error handling for states the types already rule out. Raise specific exceptions
  (defined in the module's `exceptions.py`), not bare `Exception`; turn them into HTTP codes
  in the router, not in the service.
- Keep boundaries: routers do HTTP, services do logic, models do persistence. A router never
  writes a query; a service never touches `Request`/`Response`.
- Prefer small commits with clear messages; reviewers read the history.

## Python conventions
- Type every function signature. Pydantic models for all request/response bodies and settings.
- `async` all the way for DB and HTTP; never block the event loop with sync IO.
- SQLAlchemy 2 style (`select()`, `Mapped[...]`). One session per request via a dependency.
- `Decimal` for ratings math that must be exact; never float money/scores silently.
- Tests: pytest, plain functions + fixtures, test behaviour not implementation; no mocking of
  the code under test. Hit a real Postgres (Neon branch or local) for DB tests.

## Frontend conventions
- Semantic HTML first (`button`, `nav`, `form`, `label`). ARIA only where semantics fall short.
- One `tokens.css` holds every colour/spacing/type token; components use tokens, never raw hex.
  The tokens come from `design/tokens.css` — copy it in, don't re-derive values.
- Vanilla JS in small ES modules, one per page; no global state framework. Fetch JSON from the
  API, render with templates/DOM. No inline event handlers in production code.
- Match `design/polotno-screens.html` and `design/polotno-design-system.html` exactly for
  layout, colours, spacing and components. Square corners; avatars are the only circles.
- Keyboard focus is always visible; respect `prefers-reduced-motion`.

## Anti-slop (remove on sight)
- Comments that restate the code; one-line wrapper functions with a single caller.
- `any`-style escapes, casts, broad `except`, try/except around code that cannot raise.
- Fallback branches for impossible inputs; dead defaults the types forbid.
- "Flexible" parameters, hooks or layers added "for later" with no current use.
- Emoji as icons; inline styles duplicating a token.

## Before finishing, self-review the diff
1. Can any line be deleted without changing behaviour? Delete it.
2. Any cast/ignore, unreachable fallback, catch-all, needless wrapper, restating comment? Remove.
3. Did I touch anything the task didn't require? Revert it.
4. Did lint, types and tests pass? Does the UI match `design/`?

## Repository structure
```
polotno/
├── CLAUDE.md
├── README.md
├── pyproject.toml              # uv project + deps
├── .env.example                # DATABASE_URL (Neon), JWT_SECRET, LLM_API_KEY, ...
├── alembic.ini
├── migrations/versions/        # Alembic migrations
├── app/
│   ├── main.py                 # app factory, router mounts, static + templates
│   ├── config.py               # pydantic-settings, env
│   ├── db.py                   # async engine + session dependency
│   ├── security.py             # JWT, password hashing, current_user dependency
│   ├── models/                 # user.py, profile.py, artwork.py, interaction.py, test.py, chat.py
│   ├── schemas/                # pydantic request/response models, per feature
│   ├── routers/                # pages.py, auth.py, catalog.py, artworks.py,
│   │                           #   clusters.py, tests.py, chat.py
│   ├── services/               # recommend.py, clustering.py, profile.py, agent.py, tests.py
│   ├── ml/                     # embeddings.py (load .npz), two_tower.py, similarity.py
│   ├── data/                   # embeddings.npz, coords_2d.npz, artworks.parquet,
│   │                           #   cluster_meta.json, onboarding_vectors.npz  (shipped, in git)
│   └── exceptions.py
├── templates/                  # base.html, login.html, register.html, onboarding.html,
│   │                           #   catalog.html, detail.html, clusters.html, tests.html, chat.html
├── static/
│   ├── css/tokens.css          # from design/tokens.css
│   ├── css/app.css
│   ├── js/                     # catalog.js, clusters.js, tests.js, chat.js, onboarding.js
│   └── img/
├── scripts/                    # build_embeddings.py, seed_artworks.py,
│   │                           #   train_two_tower.py, eval_recs.py
│   └── collect/                # dataset collection pipeline (WikiArt/Wikidata/Wikipedia)
├── data/raw/                   # raw dataset, survey, images, notebook (gitignored) — see docs/DATA.md
├── design/                     # design-system.html, screens.html, tokens.css, DESIGN.md (ref)
├── docs/                       # PROJECT.md, TASKS.md, DATA.md
└── tests/                      # test_auth.py, test_catalog.py, test_recommend.py, ...
```
