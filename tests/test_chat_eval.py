from scripts.eval_chat import profile_fit, quoted_titles_shown


def test_quoted_titles_shown() -> None:
    assert quoted_titles_shown("Подивись «А» і «Б».", ["А"]) == 0.5
    assert quoted_titles_shown("Без лапок.", ["А"]) is None
    assert quoted_titles_shown("«Хліб»", ["Хліб"]) == 1.0
    assert quoted_titles_shown('"Still life" і «Осінь»', ["Still life"]) == 0.5


def test_profile_fit() -> None:
    assert profile_fit([90, 70], [80, 60, 40]) == 20.0
    assert profile_fit([], [80]) is None
