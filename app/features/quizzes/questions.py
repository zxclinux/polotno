import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

QuestionType = Literal["author", "style", "era", "work_by_artist"]
Level = Literal["beginner", "intermediate", "advanced"]
Question = dict[str, Any]

PROMPTS_PATH = Path(__file__).resolve().parents[2] / "data" / "quiz_prompts.json"
PROMPTS: dict[QuestionType, str] = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
OPTIONS = 4


@dataclass(frozen=True)
class Fact:
    artwork_id: int
    image_n: int | None
    title: str
    artist_id: int
    artist: str
    style: str | None
    era: str | None
    styles: tuple[str, ...] = ()


def answer(kind: QuestionType, fact: Fact) -> str | None:
    if kind == "author":
        return fact.artist
    if kind == "style":
        return fact.style
    if kind == "era":
        return fact.era
    return fact.title


def _option(kind: QuestionType, fact: Fact) -> dict[str, Any]:
    if kind == "work_by_artist":
        return {"label": fact.title, "artwork_id": fact.artwork_id, "image_n": fact.image_n}
    return {"label": answer(kind, fact)}


def build_question(kind: QuestionType, target: Fact, distractors: list[Fact]) -> Question | None:
    facts = [target, *distractors[: OPTIONS - 1]]
    random.Random(target.artwork_id).shuffle(facts)
    question: Question = {
        "type": kind,
        "prompt": PROMPTS[kind].format(artist=target.artist),
        "options": [_option(kind, fact) for fact in facts],
        "correct": facts.index(target),
    }
    if kind != "work_by_artist":
        question |= {"artwork_id": target.artwork_id, "image_n": target.image_n}
    if kind == "work_by_artist" and any(f.artist_id == target.artist_id for f in distractors):
        return None
    return question if validate(question, target) else None


def validate(question: Question, target: Fact) -> bool:
    kind: QuestionType = question["type"]
    options = question["options"]
    labels = [option["label"] for option in options]
    correct = options[question["correct"]]
    shows_works = kind == "work_by_artist"
    return (
        len(options) == OPTIONS
        and all(labels)
        and len(set(labels)) == OPTIONS
        and correct["label"] == answer(kind, target)
        and (
            all(option["image_n"] is not None for option in options)
            if shows_works
            else question["image_n"] is not None
        )
        and (correct["artwork_id"] == target.artwork_id if shows_works else True)
    )
