"""
Route identifier model.
"""

from typing import Literal

from pydantic import BaseModel, Field


class RouteIdentifier(BaseModel):
    """Model for routing queries to appropriate nodes."""

    route: Literal["general", "index", "search"]
    document_question: bool = Field(
        default=False, description="The question asks what the user's uploaded document says."
    )
    document_only: bool = Field(
        default=False, description="The user restricts the answer to the uploaded document."
    )
