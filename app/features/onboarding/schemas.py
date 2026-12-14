from pydantic import BaseModel, field_validator

from app.features.onboarding.options import STEPS

ORDER = [option.key for step in STEPS for option in step.options]


class OnboardingForm(BaseModel):
    answers: list[str]

    @field_validator("answers")
    @classmethod
    def known_keys_in_order(cls, answers: list[str]) -> list[str]:
        chosen = set(answers)
        return [key for key in ORDER if key in chosen]
