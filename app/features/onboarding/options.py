import json
from dataclasses import dataclass
from pathlib import Path

OPTIONS_PATH = Path(__file__).resolve().parents[2] / "data" / "onboarding_options.json"


@dataclass(frozen=True)
class Option:
    key: str
    label: str


@dataclass(frozen=True)
class Step:
    key: str
    question: str
    hint: str
    options: tuple[Option, ...]


with OPTIONS_PATH.open(encoding="utf-8") as file:
    STEPS = tuple(
        Step(
            key=step["key"],
            question=step["question"],
            hint=step["hint"],
            options=tuple(Option(**option) for option in step["options"]),
        )
        for step in json.load(file)
    )

OPTION_KEYS = frozenset(option.key for step in STEPS for option in step.options)
LABEL_TO_KEY = {(step.key, option.label): option.key for step in STEPS for option in step.options}
