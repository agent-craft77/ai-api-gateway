"""Step 1: Request and response contracts (structured outputs).

Why this matters:
- LLMs naturally return free-form text, which breaks downstream code.
- Pydantic models act as a strict contract:
  1. FastAPI validates incoming requests before your code runs.
  2. We pass AnalyzeOutput directly to Gemini's response_schema so the
     model is forced to return valid JSON matching these exact fields.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000, description="Text to analyze")


class AnalyzeOutput(BaseModel):
    sentiment: Literal["positive", "neutral", "negative"]
    summary: str = Field(max_length=240, description="One-sentence summary")
    key_topics: list[str] = Field(default_factory=list, max_length=5)


class UsageInfo(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class AnalyzeResponse(BaseModel):
    request_id: str
    model: str
    attempts: int = 1
    cache_hit: bool = False
    latency_ms: float = 0.0
    usage: UsageInfo = Field(default_factory=UsageInfo)
    result: AnalyzeOutput


class ChatStreamRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000, description="User prompt to stream")
    system_instruction: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional system prompt guiding behavior",
    )
