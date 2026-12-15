import pandas as pd

from app.features.onboarding.options import OPTION_KEYS, STEPS

SURVEY = "data/survey/responses.csv"


def test_option_keys_are_unique_and_prefixed() -> None:
    keys = [option.key for step in STEPS for option in step.options]

    assert [step.key for step in STEPS] == ["directions", "genres", "eras", "moods"]
    assert len(keys) == len(set(keys)) == len(OPTION_KEYS) == 28
    assert all(option.key.startswith(f"{step.key}:") for step in STEPS for option in step.options)


def test_survey_answers_use_known_keys() -> None:
    survey = pd.read_csv(SURVEY)

    answers = survey["answers"].dropna().str.split(";").explode()
    assert len(survey) == 23
    assert set(answers) <= OPTION_KEYS


def test_survey_has_twelve_ratings_per_respondent() -> None:
    survey = pd.read_csv(SURVEY)

    ratings = survey.filter(like="rating_")
    assert ratings.shape == (23, 12)
    assert ratings.notna().sum().sum() == 276
    assert ratings.isin(range(1, 6)).all().all()


def test_survey_has_no_personal_fields() -> None:
    columns = set(pd.read_csv(SURVEY).columns)

    assert columns == {"respondent_id", "level", "answers"} | {
        c for c in columns if c.startswith("rating_")
    }


def test_respondents_are_not_in_submission_order() -> None:
    from scripts.anonymize_survey import RAW, anonymize

    raw_levels = pd.read_csv(RAW).iloc[:, 2].tolist()

    assert anonymize()["level"].tolist() != raw_levels


def test_rated_works_have_one_definition() -> None:
    import scripts.anonymize_survey as survey
    import scripts.build_taste_vectors as vectors
    import scripts.dataset as dataset

    assert survey.RATED_IMAGE_NUMBERS is dataset.RATED_IMAGE_NUMBERS
    assert vectors.RATED_IMAGE_NUMBERS is dataset.RATED_IMAGE_NUMBERS
