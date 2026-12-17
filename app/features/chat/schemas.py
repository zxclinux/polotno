from pydantic import BaseModel, Field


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
