class GeneratorUnavailableError(Exception):
    """No OpenAI key or read-only agent connection, or the model call failed."""


class TopicNotFoundError(Exception):
    """The request names nothing the catalog has."""


class NotEnoughQuestionsError(Exception):
    """Fewer than half of the requested questions passed validation."""


class GenerationLimitError(Exception):
    """The user has used up today's generations."""


class InvalidAnswersError(Exception):
    """Answers do not match the quiz: wrong count or an option index out of range."""


class QuizNotFoundError(Exception):
    """No such quiz, or it belongs to another user."""
