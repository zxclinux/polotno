"""Hypothesis Г3: Two-Tower vs popularity and the content profile, plus an agent re-ranker.

Three tables: held-out LAPIS people ranking the catalog works they rated; 30 of them with and
without the agent re-ranking the Two-Tower order; survey respondents (6 ratings shown, 6 hidden,
20 random splits each). Needs the `ml` extra; the agent needs OPENAI_API_KEY (`--no-agent` skips).

    uv run python -m scripts.eval_recs
"""

import sys
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from langchain_openai import ChatOpenAI
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.ml.embeddings import load_embeddings
from app.ml.popularity import load_popularity
from app.ml.taste import base_vector, load_taste_vectors
from scripts.dataset import load_artists, load_artworks
from scripts.lapis import (
    OVERLAP,
    load_lapis_embeddings,
    load_ratings,
    split_users,
    with_signal,
)
from scripts.rankers import Popularity, features, fit_ranker, hybrid, importance, ridge
from scripts.rec_metrics import (
    merge_rerank,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
    summarize,
)
from scripts.train_two_tower import model_path, seed_from_argv
from scripts.two_tower import TwoTower, load

AGENT_PEOPLE = 30
AGENT_CANDIDATES = 20
FAVOURITES = 10
SURVEY_SPLITS = 20
SURVEY_SHOWN = 6
MODEL = "gpt-4.1-mini"
PROMPT = """You are an art curator. A person liked these artworks:
{liked}

Order the candidate artworks from the one this person will like most to the least.
Candidates (id: title — artist, style):
{candidates}

Return every candidate id exactly once."""


class Reranked(BaseModel):
    order: list[int] = Field(description="Candidate ids, best first")


def readable(slug: str) -> str:
    return slug.removesuffix(".jpg").replace("-", " ")


def metrics(
    scores: NDArray[np.float64],
    gains: NDArray[np.float64],
    liked: NDArray[np.bool_],
    ks: tuple[int, int],
) -> dict[str, float | None]:
    order = np.argsort(-scores, kind="stable")
    small, large = ks
    return {
        f"NDCG@{small}": ndcg_at_k(gains[order], small),
        f"NDCG@{large}": ndcg_at_k(gains[order], large),
        f"P@{small}": precision_at_k(list(liked[order]), small),
        f"R@{large}": recall_at_k(list(liked[order]), large),
    }


def user_vector(model: TwoTower, clip: NDArray[np.float32], z: NDArray[np.float32]) -> torch.Tensor:
    with torch.no_grad():
        return model.user(
            torch.from_numpy(np.array(clip)).unsqueeze(0),
            torch.from_numpy(np.array(z)).unsqueeze(0),
            torch.ones(1, len(z)),
        )


def tower_scores(
    model: TwoTower, user: torch.Tensor, items: NDArray[np.float32]
) -> NDArray[np.float64]:
    with torch.no_grad():
        return (
            model.score(user, model.item(torch.from_numpy(items)).unsqueeze(0))[0]
            .numpy()
            .astype(np.float64)
        )


def content_scores(
    seen: NDArray[np.float32], liked: NDArray[np.bool_], items: NDArray[np.float32]
) -> NDArray[np.float64]:
    if not liked.any():
        return np.zeros(len(items))
    taste = seen[liked].mean(axis=0)
    return (items @ (taste / np.linalg.norm(taste))).astype(np.float64)


def rerank(
    agent: ChatOpenAI, favourites: Sequence[str], candidates: Sequence[tuple[int, str]]
) -> list[int]:
    prompt = PROMPT.format(
        liked="\n".join(f"- {line}" for line in favourites),
        candidates="\n".join(f"{i}: {line}" for i, line in candidates),
    )
    answer = agent.with_structured_output(Reranked).invoke(prompt)
    assert isinstance(answer, Reranked)
    return merge_rerank([i for i, _ in candidates], answer.order)


def main(use_agent: bool, seed: int) -> None:
    model = load(model_path(seed))
    image_ids, lapis_clip = load_lapis_embeddings()
    lapis_row = {int(i): r for r, i in enumerate(image_ids)}
    overlap = pd.read_csv(OVERLAP)
    artwork_of = dict(zip(overlap.lapis_image_id, overlap.artwork_id, strict=True))
    ratings = with_signal(load_ratings())
    ratings = ratings[ratings.image_id.isin(lapis_row)]
    split = split_users(ratings, set(artwork_of), seed)
    test_people = set(split.test_targets.participant_id)
    others = ratings[ratings.image_id.isin(artwork_of) & ~ratings.participant_id.isin(test_people)]
    lapis_popularity = others.groupby("image_id")["z"].mean()
    catalog = load_embeddings()
    catalog_row = {int(i): r for r, i in enumerate(catalog.ids)}
    prior = load_popularity(catalog.ids).prior
    works = load_artworks(load_artists()).set_index("id")
    rng = np.random.default_rng(0)
    ranker = fit_ranker(split.train, split.valid, lapis_clip, lapis_row, seed)
    allowed = Popularity.of(pd.concat([split.train, split.valid]))
    print("LightGBM feature importance:", [(n, round(v, 3)) for n, v in importance(ranker)])

    lapis_rows: dict[str, list[dict[str, float | None]]] = {}
    per_person: dict[int, dict[str, NDArray]] = {}
    for person, targets in split.test_targets.groupby("participant_id"):
        # The history's z and likes come from the history alone, not the hidden ratings.
        own = split.test_history[split.test_history.participant_id == person]
        seen = with_signal(own.drop(columns=["z", "liked"]))
        seen_clip = lapis_clip[seen.image_id.map(lapis_row)]
        items = lapis_clip[targets.image_id.map(lapis_row)]
        gains, liked = targets.rating.to_numpy(float), targets.liked.to_numpy(bool)
        tower = tower_scores(
            model, user_vector(model, seen_clip, seen.z.to_numpy(np.float32)), items
        )
        scores = {
            "Популярність (LAPIS)": targets.image_id.map(lapis_popularity)
            .fillna(0)
            .to_numpy(float),
            "Перегляди Вікіпедії": np.array(
                [
                    prior[catalog_row[artwork_of[i]]] if artwork_of[i] in catalog_row else 0
                    for i in targets.image_id
                ]
            ),
            "Контентний профіль": content_scores(seen_clip, seen.liked.to_numpy(bool), items),
            "Two-Tower": tower,
            "Two-Tower + популярність": hybrid(
                tower, targets.image_id.map(lapis_popularity).fillna(0).to_numpy(float)
            ),
            "Лінійна модель на CLIP": ridge(seen_clip, seen.z.to_numpy(np.float32), items),
            "LightGBM": ranker.predict(
                features(seen, targets, lapis_clip, lapis_row, allowed, own_targets=False)
            ),
            "Випадково": rng.permutation(len(targets)).astype(float),
        }
        for name, values in scores.items():
            lapis_rows.setdefault(name, []).append(metrics(values, gains, liked, (3, 5)))
        per_person[int(person)] = {"targets": targets, "tower": tower, "seen": seen}
    print("LAPIS, held-out people:", len(per_person))
    print(pd.DataFrame({k: summarize(v) for k, v in lapis_rows.items()}).T.round(3).to_string())
    tower_ndcg = [row["NDCG@5"] or 0.0 for row in lapis_rows["Two-Tower"]]
    for name in (
        "Популярність (LAPIS)",
        "Контентний профіль",
        "Two-Tower + популярність",
        "Лінійна модель на CLIP",
        "LightGBM",
    ):
        other = [row["NDCG@5"] or 0.0 for row in lapis_rows[name]]
        mean, low, high = paired_bootstrap(tower_ndcg, other)
        print(f"Two-Tower - {name}, NDCG@5: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")

    if use_agent and get_settings().openai_api_key is not None:
        agent = ChatOpenAI(
            model=MODEL,
            api_key=get_settings().openai_api_key,
            temperature=0,
            timeout=60,
            max_retries=1,
        )
        chosen = np.random.default_rng(0).choice(
            sorted(per_person), size=AGENT_PEOPLE, replace=False
        )
        rows: dict[str, list[dict[str, float | None]]] = {"Two-Tower": [], "Two-Tower + агент": []}
        failures = 0
        for person in chosen:
            data = per_person[int(person)]
            targets, tower, seen = data["targets"], data["tower"], data["seen"]
            order = np.argsort(-tower, kind="stable")[:AGENT_CANDIDATES]
            ids = targets.image_id.to_numpy()[order]
            candidates = []
            for i in ids:
                work = works.loc[artwork_of[int(i)]]
                candidates.append((int(i), f"{work.title} — {work.artist_name}, {work.style}"))
            top = seen.sort_values("rating", ascending=False).head(FAVOURITES)
            favourites = [
                f"{readable(t)} — {readable(a)}" for t, a in zip(top.title, top.artist, strict=True)
            ]
            try:
                agent_order = rerank(agent, favourites, candidates)
            except Exception as error:  # the person keeps the Two-Tower order
                failures += 1
                print("agent failed:", repr(error))
                agent_order = [int(i) for i in ids]
            position = {i: n for n, i in enumerate(agent_order)}
            agent_scores = np.array(
                [-position.get(int(i), len(position)) for i in targets.image_id], float
            )
            gains, liked = targets.rating.to_numpy(float), targets.liked.to_numpy(bool)
            rows["Two-Tower"].append(metrics(tower, gains, liked, (3, 5)))
            rows["Two-Tower + агент"].append(metrics(agent_scores, gains, liked, (3, 5)))
        print(f"\nAgent re-ranking, {AGENT_PEOPLE} people ({failures} failures):")
        print(pd.DataFrame({k: summarize(v) for k, v in rows.items()}).T.round(3).to_string())
        mean, low, high = paired_bootstrap(
            [row["NDCG@5"] or 0.0 for row in rows["Two-Tower + агент"]],
            [row["NDCG@5"] or 0.0 for row in rows["Two-Tower"]],
        )
        print(f"agent - Two-Tower, NDCG@5: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
    else:
        print("\nAgent re-ranking skipped")

    responses = pd.read_csv("data/survey/responses.csv")
    columns = [c for c in responses.columns if c.startswith("rating_")]
    survey_ids = [int(c.removeprefix("rating_")) for c in columns]
    items = catalog.clip[[catalog_row[i] for i in survey_ids]]
    vectors = load_taste_vectors()
    survey_prior = prior[[catalog_row[i] for i in survey_ids]].astype(float)
    all_ratings = responses[columns].to_numpy(float)
    split_rng = np.random.default_rng(0)
    splits = [split_rng.permutation(len(columns)) for _ in range(SURVEY_SPLITS)]
    survey_rows: dict[str, list[dict[str, float | None]]] = {}
    for n, answers in enumerate(responses["answers"].fillna("")):
        own = all_ratings[n]
        base = base_vector(answers.split(";"), vectors)
        crowd = np.delete(all_ratings, n, axis=0).mean(axis=0)
        for order in splits:
            shown, hidden = order[:SURVEY_SHOWN], order[SURVEY_SHOWN:]
            shown_ratings = own[shown]
            spread = shown_ratings.std()
            z = (
                (shown_ratings - shown_ratings.mean()) / spread if spread else np.zeros(len(shown))
            ).astype(np.float32)
            shown_liked = shown_ratings >= np.quantile(shown_ratings, 2 / 3)
            gains = own[hidden]
            liked = gains >= np.quantile(own, 2 / 3)
            user = user_vector(model, items[shown], z)
            scores = {
                "Популярність (опитування, leave-one-out)": crowd[hidden],
                "Перегляди Вікіпедії": survey_prior[hidden],
                "Профіль онбордингу": items[hidden] @ base
                if base is not None
                else np.zeros(len(hidden)),
                "Контентний профіль": content_scores(items[shown], shown_liked, items[hidden]),
                "Two-Tower": tower_scores(model, user, items[hidden]),
                "Two-Tower + популярність": hybrid(
                    tower_scores(model, user, items[hidden]), survey_prior[hidden]
                ),
                "Лінійна модель на CLIP": ridge(items[shown], z, items[hidden]),
            }
            for name, values in scores.items():
                survey_rows.setdefault(name, []).append(metrics(values, gains, liked, (3, 6)))
    print(f"\nSurvey, {len(responses)} respondents x {SURVEY_SPLITS} splits:")
    print(pd.DataFrame({k: summarize(v) for k, v in survey_rows.items()}).T.round(3).to_string())


if __name__ == "__main__":
    main(use_agent="--no-agent" not in sys.argv, seed=seed_from_argv())
