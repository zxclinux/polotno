import pandas as pd

from app.features.onboarding.options import OPTION_KEYS

SURVEY = "data/survey/responses.csv"


def test_survey_answers_use_known_keys() -> None:
    survey = pd.read_csv(SURVEY)

    answers = survey["answers"].dropna().str.split(";").explode()
    assert len(survey) == 23
    assert set(answers) <= OPTION_KEYS


def test_survey_has_no_personal_fields() -> None:
    columns = set(pd.read_csv(SURVEY).columns)

    assert columns == {"respondent_id", "level", "answers"} | {
        c for c in columns if c.startswith("rating_")
    }
