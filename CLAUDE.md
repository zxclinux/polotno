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
- **Agent:** LLM via the OpenAI API, with read-only DB access.
- Layout and repo structure: see `## Repository structure
Feature-based: each feature is a package under `app/features/<feature>/` holding its own
`router.py`, `service.py`, `models.py`, `schemas.py`, `exceptions.py` (only the files it needs).
Shared plumbing lives in `app/core/`. A new feature's models module must be added to
`MODEL_MODULES` in `migrations/env.py`.
```
polotno/
├── CLAUDE.md
├── README.md
├── pyproject.toml              # uv project; groups: dev (lint/test), scripts (offline data)
├── .env.example                # copy to .env.local; `neon env pull` fills the Neon vars
├── alembic.ini
├── migrations/                 # env.py + versions/
├── app/
│   ├── main.py                 # app factory, lifespan (loads embeddings), router mounts
│   ├── core/                   # config.py, db.py, templates.py, security.py (T1)
│   ├── features/
│   │   ├── health/             # GET /healthz
│   │   ├── pages/              # server-rendered pages without a feature of their own
│   │   ├── artworks/           # Artist, Artwork models (T0); catalog + detail (T2)
│   │   ├── auth/               # T1: users, profiles, JWT cookies
│   │   ├── recommend/          # T3: retrieval, profile vector updates
│   │   ├── onboarding/         # T4: cold-start quiz
│   │   ├── clusters/           # T5
│   │   ├── quizzes/            # T6: agent-generated tests (not `tests`: that's pytest)
│   │   └── chat/               # T7: curator agent
│   ├── ml/                     # embeddings.py (loads data/embeddings.npz), similarity, two-tower
│   └── data/                   # embeddings.npz (+ coords_2d.npz, onboarding_vectors.npz later)
├── templates/                  # base.html + <feature>/<page>.html
├── static/
│   ├── css/tokens.css          # copy of design/tokens.css
│   ├── css/app.css
│   └── js/                     # one ES module per page
├── scripts/                    # offline, run as `uv run python -m scripts.<name>`
│   ├── dataset.py              # raw CSVs → frames with ids (the artwork-id contract)
│   ├── seed_artworks.py, build_embeddings.py, upload_images.py
│   └── collect/                # dataset collection pipeline (WikiArt/Wikidata/Wikipedia)
├── data/raw/                   # raw dataset, survey, images, notebook (gitignored) — see docs/DATA.md
├── design/                     # design-system.html, screens.html, tokens.css, DESIGN.md (ref)
├── docs/                       # PROJECT.md, TASKS.md, DATA.md
└── tests/                      # pytest against the Neon `test` branch (TEST_DATABASE_URL)
```
