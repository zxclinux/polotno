from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class CuratorReply(BaseModel):
    """The curator's answer. Cards are built by code from `artwork_ids`, not from the text."""

    text: str = Field(
        max_length=1500,
        description="The answer in Ukrainian, plain text with paragraphs, no markdown",
    )
    artwork_ids: list[int] = Field(
        default_factory=list,
        max_length=6,
        description="Up to 6 artwork ids from tool results to show as cards, in order of mention",
    )
    suggest_tests: bool = Field(
        default=False, description="True when the user asks for a quiz or test"
    )
    off_topic: bool = Field(
        default=False,
        description="Must be true whenever you declined any part of the request as not about art",
    )


class MessageIn(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    conversation_id: int | None = None


class ConversationOut(BaseModel):
    id: int
    title: str


class ArtworkCard(BaseModel):
    id: int
    title: str
    artist: str
    year: int | None
    style: str | None
    image_n: int | None


class ReplyOut(BaseModel):
    text: str
    suggest_tests: bool
    artworks: list[ArtworkCard]


class ChatOut(BaseModel):
    conversation: ConversationOut
    reply: ReplyOut
