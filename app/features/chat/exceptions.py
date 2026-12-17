class ChatUnavailableError(Exception):
    """No OpenAI key or read-only agent connection, or the model call failed."""

    def __init__(self, conversation_id: int | None = None) -> None:
        super().__init__(conversation_id)
        self.conversation_id = conversation_id


class ChatLimitError(Exception):
    """The user has sent today's allowance of messages."""


class ConversationNotFoundError(Exception):
    """No such conversation, it is hidden, or it belongs to another user."""
