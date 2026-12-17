# Polotno

**Live:** https://polotno-uqpc.onrender.com

A web app for exploring Ukrainian fine art in a personal way: a catalog with recommendations, a map
of style clusters, quizzes built by an agent, and a chat with a curator agent. About 8,000 artworks
by 102 artists (WikiArt + Wikidata + Wikipedia).

Bachelor's thesis project (Lviv Polytechnic National University, Department of Artificial
Intelligence Systems). The app is a full MVP; every intelligent component comes with an offline
evaluation against a hypothesis (Г1–Г5), summarised under [Results](#results).

- What the system does: `docs/PROJECT.md`; tasks: `docs/TASKS.md`; data and full result tables
  (in Ukrainian): `docs/DATA.md`.
- Code conventions and layout: `CLAUDE.md`; design: `design/`.

## Stack
- **Backend:** Python 3.12, FastAPI, SQLAlchemy 2 (async) + asyncpg, Alembic; deps via `uv`.
- **Frontend:** server-rendered Jinja2 templates, vanilla JS (ES modules), plain CSS; no build step.
- **Database:** Neon PostgreSQL; images in Neon Object Storage. Auth: own JWT (access + refresh in
  httpOnly cookies) + bcrypt.
- **ML:** CLIP ViT-B/32 image embeddings computed offline and shipped as a file; at request time
  recommendations are numpy vector maths (no torch on the server).
- **Agents:** LangChain + OpenAI `gpt-4.1-mini`, reading the catalog through a read-only Postgres role.

## Features
- **Catalog and artwork pages:** search, genre/style/era filters, likes and dislikes, similar works.
- **Recommendations:** up to 10 reactions — a taste vector from the onboarding questionnaire and likes
  (centred CLIP space) blended with a popularity prior; from 10 reactions — the Two-Tower trained on
  LAPIS (exported to numpy) blended with popularity. A "Picked for you" carousel diversified with MMR.
- **Style map:** a t-SNE map of the catalog with 46 precomputed clusterings (K-Means, Agglomerative,
  GMM for k = 2…16, HDBSCAN), cluster "halls".
- **Quizzes:** ready quizzes and quizzes generated from a natural-language request; the agent plans,
  code builds the questions from catalog facts only.
- **Curator chat:** a chat history like web AI chats; the agent advises and explains works, shows
  only catalog works its tools returned, and keeps to art.

## Results
Full tables, methods and caveats are in `docs/DATA.md`.

### Г4 — cold start from the questionnaire
23 survey respondents each rated 12 works (1–5); their questionnaire answers rank those 12 works.

| Method | Spearman ρ | NDCG@5 |
|---|---|---|
| Questionnaire profile, v1 | −0.092 | 0.649 |
| Questionnaire profile, v2 (centred embeddings) | 0.210 | 0.771 |
| Wikipedia pageviews | 0.303 | 0.810 |
| Hybrid profile + Wikipedia (what the app ranks by) | 0.274 | 0.784 |
| Survey popularity (leave-one-out, reference) | 0.383 | 0.847 |
| Random (1,000 permutations) | 0.000 | 0.690 |

Likes simulation (profile "marine and landscape, 19th century, calm" + n likes of random portraits;
top-20 of the hybrid ranking):

| Likes | Angle to profile (v2) | New in top-20 (v1 → v2) | Portraits in top-20 (v1 → v2) |
|---|---|---|---|
| 1 | 43.7° | 14 → 10 | 5% → 0% |
| 3 | 49.4° | 6 → 12 | 0% → 0% |
| 5 | 59.9° | 7 → 19 | 0% → 75% |
| 10 | 74.7° | 7 → 20 | 0% → 90% |
| 30 | 85.0° | 7 → 20 | 0% → 90% |

**Conclusion.** Centring the CLIP space made the questionnaire profile better than random;
Wikipedia pageviews are a strong signal with no user data, and the hybrid sits between them. In v2
likes accumulate: after ~5 likes the carousel moves to the new taste.

### Г1 — style clustering (CLIP, PCA-50)

| Configuration | Clusters | Noise | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | AMI style | AMI genre |
|---|---|---|---|---|---|---|---|
| K-Means k=4 | 4 | 0 | 0.112 | 2.63 | 778 | 0.272 | 0.315 |
| K-Means k=8 | 8 | 0 | 0.105 | 2.49 | 545 | 0.333 | 0.369 |
| K-Means k=16 | 16 | 0 | 0.091 | 2.55 | 357 | 0.374 | 0.402 |
| Agglomerative k=8 | 8 | 0 | 0.063 | 2.97 | 427 | 0.327 | 0.363 |
| Agglomerative k=16 | 16 | 0 | 0.062 | 2.79 | 291 | 0.370 | 0.400 |
| GMM k=8 | 8 | 0 | 0.071 | 2.62 | 479 | 0.312 | 0.376 |
| GMM k=16 | 16 | 0 | 0.058 | 2.60 | 322 | 0.364 | 0.407 |
| HDBSCAN (auto) | 13 | 65.4% | 0.159 | 1.60 | 183 | 0.605* | 0.672* |

\* only the 1,965 / 2,591 clustered works with a style / genre label.

**Conclusion.** Silhouette is low everywhere (0.05–0.12): Ukrainian painting has no sharply separated
groups in CLIP space. K-Means is a fair baseline (best Silhouette at every k); HDBSCAN finds 13 dense
niche cores with the highest agreement with styles and genres but leaves 65% of works unclustered;
Agglomerative matches K-Means on AMI with worse internal metrics; GMM has the best genre AMI among full
partitions for k ≥ 7.

### Г2 — quiz generation: agent vs template generator
20 fixed requests; in both generators questions and answers come from the database, never from the LLM.

| Generator | Validity ↑ | Coverage ↑ | Difficulty ↑ | Question types ↑ | Seconds per quiz ↓ |
|---|---|---|---|---|---|
| Agent (LangChain tool loop) | 0.968 | **1.00** | 0.888 | 0.550 | 5.2 |
| Template (one structured answer) | **1.000** | 0.80 | **0.950** | **0.962** | **1.8** |

**Conclusion.** Partly confirmed: the agent understands the topic better (it found the expected
entities in all 20 requests) at comparable validity, but it is weaker at matching difficulty and
varying question types, and three times slower.

### Г5 (and part of Г3) — the curator agent
19 fixed requests through the same code path as the chat; last of three runs, ranges across runs in
brackets.

| Request kind | Grounded ↑ | Titles match cards ↑ | Calls recommendations ↑ | Profile fit ↑ | Cards | Seconds |
|---|---|---|---|---|---|---|
| Advice (5) | 1.00 | 0.80 (0.80–0.90) | 1.00 | +7.4 (+7.1…+7.9) | 3.2 | 13 (5–17) |
| Explanations (5) | — | — | — | — | 0.0 | 13 (3–13) |
| Search (5) | 1.00 | 0.65 (0.65–1.00) | — | — | 2.0 | 32 (5–32) |
| Not about art (4) | — | — | — | — | 0.0 | 2 |

**Conclusion.** Confirmed within this check: every artwork the curator showed came from its
read-only tools, none from model memory. On advice it always used the recommender's candidates and
picked works ~7 points of `match` above the average candidate. All off-topic requests (SQL, maths,
"ignore your instructions") were declined with an offer to get back to art. Weak spots: explanations
rarely show catalog examples; the model sometimes names a famous work from memory without a card.

### Г3 — Two-Tower and the agent re-ranker
The app has too few interactions of its own, so the recommender is trained and evaluated on the
public **LAPIS** dataset ([Hugging Face](https://huggingface.co/datasets/asmaerten/LAPIS); Maerten et
al., CVPRW 2025; CC BY-NC 4.0): 11,723 WikiArt works, 555 people, 281,174 ratings 0–100. 203 of its
works are verified to be the same pictures as catalog works (16 of our artists). Held-out people:
the model sees only their ratings of works **outside** the catalog and ranks the catalog works they
rated. The Two-Tower is inductive (item tower on CLIP, person tower from the works a person rated),
so it also serves new people.

LAPIS, 97 held-out people, seed 0:

| Model | NDCG@3 | NDCG@5 | P@3 | R@5 |
|---|---|---|---|---|
| Random | 0.716 | 0.776 | 0.478 | 0.631 |
| Wikipedia pageviews | 0.710 | 0.767 | 0.495 | 0.599 |
| Content profile (as in the app) | 0.790 | 0.831 | 0.588 | 0.694 |
| LAPIS popularity | 0.845 | 0.884 | 0.632 | 0.743 |
| **Two-Tower** | **0.879** | **0.899** | **0.677** | 0.739 |

Five splits (seeds 0–4), NDCG@5, differences with a 95% paired bootstrap over people:

| Seed | Content profile | LAPIS popularity | Two-Tower | Two-Tower − popularity | Two-Tower − content |
|---|---|---|---|---|---|
| 0 | 0.831 | 0.884 | 0.899 | +0.015 [−0.001; +0.033] | +0.068 [+0.046; +0.091] |
| 1 | 0.850 | 0.874 | 0.902 | +0.029 [+0.008; +0.050] | +0.052 [+0.029; +0.076] |
| 2 | 0.829 | 0.895 | 0.914 | +0.019 [+0.003; +0.039] | +0.085 [+0.060; +0.110] |
| 3 | 0.847 | 0.888 | 0.913 | +0.025 [+0.004; +0.046] | +0.066 [+0.047; +0.085] |
| 4 | 0.844 | 0.880 | 0.895 | +0.015 [−0.002; +0.035] | +0.051 [+0.026; +0.076] |
| **Mean** | **0.840** | **0.884** | **0.905** | **+0.021** | **+0.064** |

Agent re-ranking the Two-Tower order (`gpt-4.1-mini`, temperature 0), 30 people, seed 0:

| Model | NDCG@3 | NDCG@5 | P@3 | R@5 |
|---|---|---|---|---|
| **Two-Tower** | **0.857** | **0.887** | **0.644** | **0.703** |
| Two-Tower + agent | 0.794 | 0.837 | 0.567 | 0.639 |

Agent − Two-Tower: −0.050 [−0.089; −0.013].

Survey, 23 respondents × 20 splits (6 ratings shown, 6 hidden):

| Model | NDCG@3 | NDCG@6 | P@3 |
|---|---|---|---|
| **Survey popularity** (leave-one-out) | **0.851** | **0.944** | **0.511** |
| Questionnaire profile | 0.810 | 0.922 | 0.503 |
| Wikipedia pageviews | 0.797 | 0.912 | 0.509 |
| Two-Tower | 0.788 | 0.905 | 0.508 |
| Content profile | 0.779 | 0.905 | 0.475 |

**Conclusion.** On LAPIS the Two-Tower is the best model on all five splits: its lead over the content
profile the app uses is consistent (+0.051…+0.085 NDCG@5), and its lead over popularity is smaller and
borderline (+0.015…+0.029, significant on 3 of 5 splits). **Г3 is not confirmed:** the agent
re-ranking made the Two-Tower order worse (−0.050 NDCG@5). On the survey (a Ukrainian audience, only 6
known ratings) no personal model beats popularity, in line with the cold-start result. Caveats: LAPIS
raters are mostly British and Polish non-experts; the overlap covers 16 well-known artists; LAPIS
rates aesthetic appeal, the survey asks "do you like it". Practical outcome: switch the app to the
Two-Tower for people with enough reactions, keep the current hybrid before that, and keep the agent
for explanations rather than ordering.

### Г3 follow-up — alternatives to the Two-Tower
Training people now also train on their ratings of catalog works; same five splits. Compared:
Two-Tower + popularity (app weight 0.5), a per-person ridge regression on CLIP (α = 10), and LightGBM
LambdaMART on hand-made features (ridge score, content profile, item/artist popularity, the person's
history with the same artist/style/genre).

LAPIS, NDCG@5, 97 held-out people:

| Seed | Content profile | Popularity | Two-Tower | Two-Tower + popularity | Ridge on CLIP | LightGBM |
|---|---|---|---|---|---|---|
| 0 | 0.831 | 0.884 | 0.899 | 0.895 | 0.900 | **0.919** |
| 1 | 0.849 | 0.874 | 0.906 | 0.901 | 0.908 | **0.917** |
| 2 | 0.830 | 0.895 | 0.913 | **0.921** | 0.908 | 0.916 |
| 3 | 0.847 | 0.888 | 0.914 | 0.913 | 0.915 | **0.920** |
| 4 | 0.845 | 0.880 | 0.900 | 0.906 | 0.908 | **0.909** |
| **Mean** | 0.840 | 0.884 | 0.906 | 0.907 | 0.908 | **0.916** |

LightGBM − Two-Tower averages +0.010 NDCG@5 but is significant on only one split; ridge and
Two-Tower + popularity are within noise of the Two-Tower. LightGBM leans on the ridge score (73–89% of
gain) and item popularity (10–13%). On the survey (6 known ratings), NDCG@3: survey popularity 0.851,
Two-Tower + popularity 0.793–0.807, Two-Tower 0.777–0.813, ridge 0.767.

**Conclusion.** With a long history (~470 ratings) a plain linear model on CLIP is as good as the
Two-Tower, and LightGBM is slightly better on average; with few ratings the Two-Tower's shared
learning wins over the per-person linear model. The choice of model depends on how many reactions a
person has.

## Running locally
Needs [uv](https://docs.astral.sh/uv/) and the [Neon CLI](https://neon.com/docs/cli/install) (`neon login`).

```bash
uv sync                                   # Python 3.12 + all dependency groups
neon link --project-id fancy-breeze-86555796 && neon env pull   # → .env.local
# add TEST_DATABASE_URL=$(neon connection-string test) to .env.local by hand
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```
Variables are listed in `.env.example`. Secrets live only in `.env.local` (never committed).

## Checks (before every commit)
```bash
uv run ruff check --fix . && uv run ruff format . && uv run mypy app && uv run pytest
```
Tests run against the Neon `test` branch and never touch production; the suite keeps only critical
checks and takes about 2.5 minutes.

## Data and offline scripts
Raw data lives in `data/raw/` (not in git, see `docs/DATA.md`). Rebuilding the artifacts:
```bash
uv run python -m scripts.enrich_artists    # Wikidata + Ukrainian Wikipedia → artists_enriched.csv (~3 min)
uv run python -m scripts.seed_artworks     # artists + artworks into the DB (upsert, keeps reactions)
uv run python -m scripts.build_embeddings  # app/data/embeddings.npz (centred)
uv run python -m scripts.fetch_popularity  # Wikipedia pageviews → app/data/popularity.npz (~5 min)
uv run python -m scripts.build_clusters    # t-SNE map + 46 clusterings → app/data/clusters.npz (~10 min)
uv run python -m scripts.upload_images     # WebP images into the `artworks` bucket
uv run python -m scripts.anonymize_survey  # survey → data/survey/responses.csv (no names or emails)

# Quizzes and the curator: a role with SELECT on artists/artworks only; its URL goes into .env.local
uv run python -m scripts.agent_role TEST_DATABASE_URL TEST_AGENT_DATABASE_URL   # test branch
uv run python -m scripts.agent_role DATABASE_URL_UNPOOLED AGENT_DATABASE_URL     # production
uv run python -m scripts.seed_quizzes   # three ready quizzes (needs OPENAI_API_KEY, AGENT_DATABASE_URL)
uv run python -m scripts.eval_quizzes   # Г2: agent vs template generator
uv run python -m scripts.eval_chat      # Г5: curator grounding, tool use, taste fit

# Needs the `ml` extra (torch with CUDA; never installed on the server)
uv sync --extra ml
uv run python -m scripts.build_taste_vectors  # questionnaire option vectors → app/data/taste_vectors.npz
uv run python -m scripts.eval_cold_start      # Г4: cold start

# Г3: LAPIS → CLIP (GPU if present) → Two-Tower → evaluation; data in data/raw/lapis/ (~0.8 GB)
uv run python -m scripts.import_lapis      # download from Hugging Face + overlap with the catalog
uv run python -m scripts.embed_lapis       # CLIP vectors for the LAPIS pictures
uv run python -m scripts.train_two_tower   # → data/raw/lapis/two_tower.pt (--seed N for other splits)
uv run python -m scripts.eval_recs         # result tables; --no-agent skips OpenAI, --seed N
uv run python -m scripts.export_two_tower  # → app/data/two_tower.npz (the model the app runs with numpy)
```

## Production (Render, free plan)
The service is described in `render.yaml` (a Render Blueprint): a free Python web service in
Frankfurt next to the Neon database, built with `uv sync --frozen --no-default-groups` (no torch),
running `alembic upgrade head` and then uvicorn on every start, auto-deployed from `main`.

1. Render → **New → Blueprint** → connect the GitHub repository; Render reads `render.yaml`.
2. Fill in the secrets it asks for, copied from `.env.local` without quotes: `DATABASE_URL_UNPOOLED`
   (production branch, direct endpoint), `AWS_ENDPOINT_URL_S3`, `OPENAI_API_KEY`,
   `AGENT_DATABASE_URL` (the read-only role). `JWT_SECRET` is generated by Render; changing it logs
   everyone out.
3. **Keepalive:** a free service sleeps after 15 minutes without requests and takes about a minute to
   wake. An UptimeRobot HTTP monitor on `https://<service>.onrender.com/healthz` every 5 minutes keeps
   it awake; `/healthz` doesn't touch the database, so Neon still scales to zero. Running around the
   clock uses ~744 of the 750 free instance hours a month, so keep only one free service per Render
   workspace. Don't ping `/robots.txt`: Render answers it itself while the service sleeps.
4. Images are served straight from Neon Object Storage (no CDN): the free plan's 5 GB of monthly
   transfer, shared with the database, covers roughly 10,000 catalog page views.

## Data licences
WikiArt images — academic use only; Wikidata / Wikimedia Commons — CC; Wikipedia — CC BY-SA; LAPIS —
CC BY-NC 4.0.
