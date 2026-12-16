from pydantic import BaseModel, Field

from app.features.quizzes.questions import Level, QuestionType

MIN_QUESTIONS, MAX_QUESTIONS = 5, 15


class PlanItem(BaseModel):
    kind: QuestionType
    artwork_id: int


class QuizPlan(BaseModel):
    """The agent's final answer: what to ask about. Questions themselves are built by code."""

    title: str = Field(max_length=60, description="Short quiz title naming the topic, no facts")
    level: Level
    count: int = Field(ge=MIN_QUESTIONS, le=MAX_QUESTIONS)
    items: list[PlanItem] = Field(description="More items than count is fine; empty if not found")


class ResultIn(BaseModel):
    answers: list[int]


class ResultOut(BaseModel):
    score: int
    total: int
