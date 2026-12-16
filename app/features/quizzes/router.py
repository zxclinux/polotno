from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.templates import templates
from app.features.auth.dependencies import OnboardedUser
from app.features.quizzes.exceptions import (
    GenerationLimitError,
    GeneratorUnavailableError,
    InvalidAnswersError,
    NotEnoughQuestionsError,
    QuizNotFoundError,
    TopicNotFoundError,
)
from app.features.quizzes.models import Quiz
from app.features.quizzes.schemas import ResultIn, ResultOut
from app.features.quizzes.service import (
    check_limit,
    generate,
    my_quizzes,
    playable,
    ready_quizzes,
    score,
    visible_quiz,
)
from app.features.quizzes.tools import ToolContext, artist_fame

router = APIRouter()

Session = Annotated[AsyncSession, Depends(get_session)]
Problem = Literal["empty", "too_long", "limit", "unavailable", "not_found", "not_enough", "answers"]
MAX_REQUEST = 300
PROBLEMS: dict[type[Exception], Problem] = {
    GenerationLimitError: "limit",
    GeneratorUnavailableError: "unavailable",
    TopicNotFoundError: "not_found",
    NotEnoughQuestionsError: "not_enough",
}


async def _tests_page(
    request: Request,
    session: Session,
    user: OnboardedUser,
    problem: Problem | None = None,
    text: str = "",
) -> HTMLResponse:
    context = {
        "user": user,
        "active": "tests",
        "ready": await ready_quizzes(session),
        "mine": await my_quizzes(session, user.id),
        "problem": problem,
        "text": text,
    }
    return templates.TemplateResponse(request, "quizzes/index.html", context)


@router.get("/tests", response_class=HTMLResponse)
async def tests_page(request: Request, user: OnboardedUser, session: Session) -> HTMLResponse:
    return await _tests_page(request, session, user)


async def _generate(request: Request, session: Session, user_id: int, text: str) -> Quiz:
    state = request.app.state
    if state.agent_engine is None:
        raise GeneratorUnavailableError
    model = state.quiz_model()
    async with state.agent_engine.connect() as conn:
        if state.fame is None:
            state.fame = await artist_fame(conn, state.popularity)
        ctx = ToolContext(conn=conn, fame=state.fame, embeddings=state.embeddings)
        return await generate(session, ctx, model, user_id, text)


@router.post("/tests", response_model=None)
async def create_quiz(
    request: Request,
    user: OnboardedUser,
    session: Session,
    text: Annotated[str, Form(alias="request")] = "",
) -> Response:
    text = text.strip()
    if not text:
        return await _tests_page(request, session, user, "empty", text)
    if len(text) > MAX_REQUEST:
        return await _tests_page(request, session, user, "too_long", text[:MAX_REQUEST])
    try:
        await check_limit(session, user.id)
        quiz = await _generate(request, session, user.id, text)
    except (
        GenerationLimitError,
        GeneratorUnavailableError,
        TopicNotFoundError,
        NotEnoughQuestionsError,
    ) as error:
        return await _tests_page(request, session, user, PROBLEMS[type(error)], text)
    return RedirectResponse(f"/tests/{quiz.id}", status_code=status.HTTP_303_SEE_OTHER)


async def _quiz(session: AsyncSession, quiz_id: int, user_id: int) -> Quiz:
    try:
        return await visible_quiz(session, quiz_id, user_id)
    except QuizNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND) from error


@router.get("/tests/{quiz_id:int}", response_class=HTMLResponse)
async def play_page(
    request: Request, quiz_id: int, user: OnboardedUser, session: Session
) -> HTMLResponse:
    quiz = await _quiz(session, quiz_id, user.id)
    context = {
        "user": user,
        "active": "tests",
        "quiz": quiz,
        "questions": await playable(session, quiz),
        "result": None,
        "problem": None,
    }
    return templates.TemplateResponse(request, "quizzes/play.html", context)


@router.post("/tests/{quiz_id:int}", response_class=HTMLResponse)
async def submit_form(
    request: Request, quiz_id: int, user: OnboardedUser, session: Session
) -> HTMLResponse:
    quiz = await _quiz(session, quiz_id, user.id)
    questions = await playable(session, quiz)
    form = await request.form()
    answers = [str(form.get(f"answer-{n}", "")) for n in range(len(questions))]
    context = {
        "user": user,
        "active": "tests",
        "quiz": quiz,
        "questions": questions,
        "result": None,
        "problem": None,
    }
    try:
        context["result"] = await score(
            session, quiz, user.id, [int(a) if a.isdigit() else -1 for a in answers]
        )
    except InvalidAnswersError:
        context["problem"] = "answers"
    return templates.TemplateResponse(request, "quizzes/play.html", context)


@router.post("/api/quizzes/{quiz_id:int}/result")
async def save_result(
    quiz_id: int, body: ResultIn, user: OnboardedUser, session: Session
) -> ResultOut:
    quiz = await _quiz(session, quiz_id, user.id)
    try:
        result = await score(session, quiz, user.id, body.answers)
    except InvalidAnswersError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Невірні відповіді") from error
    return ResultOut(score=result.score, total=len(body.answers))
