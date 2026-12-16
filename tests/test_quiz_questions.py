from app.features.quizzes.questions import PROMPTS, Fact, build_question, validate


def fact(
    n: int,
    artist: str,
    style: str | None = "Реалізм",
    era: str | None = "XIX ст.",
    image: bool = True,
) -> Fact:
    return Fact(
        artwork_id=n,
        image_n=n if image else None,
        title=f"Твір {n}",
        artist_id=n * 10,
        artist=artist,
        style=style,
        era=era,
    )


TARGET = fact(1, "Архип Куїнджі", style="Романтизм")
OTHERS = [
    fact(2, "Іван Айвазовський"),
    fact(3, "Микола Пимоненко", style="Імпресіонізм"),
    fact(4, "Сергій Васильківський", style="Модерн"),
]


def test_author_question_has_four_distinct_options_one_correct() -> None:
    question = build_question("author", TARGET, OTHERS)

    assert question is not None
    labels = [option["label"] for option in question["options"]]
    assert len(set(labels)) == 4
    assert labels[question["correct"]] == "Архип Куїнджі"
    assert question["prompt"] == PROMPTS["author"]
    assert question["artwork_id"] == 1 and question["image_n"] == 1
    assert validate(question, TARGET)


def test_question_rejected_when_distractor_repeats_answer() -> None:
    twin = fact(5, "Архип Куїнджі")

    assert build_question("author", TARGET, [twin, *OTHERS[:2]]) is None


def test_question_rejected_without_image() -> None:
    assert build_question("author", fact(6, "Х", image=False), OTHERS) is None


def test_era_question_needs_a_year() -> None:
    assert build_question("era", fact(7, "Х", era=None), OTHERS) is None


def test_style_question_needs_distinct_styles() -> None:
    same = [
        fact(8, "А", style="Романтизм"),
        fact(9, "Б", style="Реалізм"),
        fact(10, "В", style="Модерн"),
    ]

    assert build_question("style", TARGET, same) is None


def test_work_by_artist_options_are_works() -> None:
    question = build_question("work_by_artist", TARGET, OTHERS)

    assert question is not None
    assert question["prompt"] == PROMPTS["work_by_artist"].format(artist="Архип Куїнджі")
    assert all(option["artwork_id"] and option["image_n"] for option in question["options"])
    assert question["options"][question["correct"]]["artwork_id"] == 1
    assert "artwork_id" not in question


def test_shuffle_is_deterministic() -> None:
    assert build_question("author", TARGET, OTHERS) == build_question("author", TARGET, OTHERS)
