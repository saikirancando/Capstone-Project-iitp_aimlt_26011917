"""Pydantic models: the API request/response contract, and the structured
output schema the (optional, MOCK_LLM=0) LLM's JSON output is validated
against.
"""
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
