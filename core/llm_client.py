"""
LLM client wrapper — structured calls via instructor, streaming via raw OpenAI SDK.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import AsyncIterator, List, Type, TypeVar

import instructor
from openai import AsyncOpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)

_openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
_instructor_client = instructor.from_openai(_openai_client)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.getenv("LLM_MODEL", "gpt-4o")


async def call_llm_structured(
    messages: List[dict],
    response_model: Type[T],
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
) -> tuple[T, dict]:
    """
    Call the LLM and parse the response into response_model via instructor.
    Returns (parsed_model, metadata_dict).
    Retries up to max_retries times with exponential back-off.
    """
    start = time.time()
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            response = await _instructor_client.chat.completions.create(
                model=model,
                messages=messages,
                response_model=response_model,
            )
            latency_ms = (time.time() - start) * 1000
            logger.debug(
                "LLM structured call OK model=%s latency=%.0fms attempt=%d",
                model,
                latency_ms,
                attempt + 1,
            )
            return response, {"latency_ms": latency_ms, "attempt": attempt + 1}
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "LLM structured call failed attempt=%d/%d: %s",
                attempt + 1,
                max_retries + 1,
                exc,
            )
            if attempt < max_retries:
                await asyncio.sleep(2**attempt)

    raise RuntimeError(f"LLM call failed after {max_retries + 1} attempts") from last_exc


async def call_llm_stream(
    messages: List[dict],
    model: str = DEFAULT_MODEL,
) -> AsyncIterator[str]:
    """
    Stream LLM tokens one by one.
    """
    stream = await _openai_client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta is not None:
            yield delta


async def call_llm_simple(
    messages: List[dict],
    model: str = DEFAULT_MODEL,
) -> str:
    """
    Non-streaming, non-structured call — returns raw text content.
    """
    response = await _openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )
    return response.choices[0].message.content or ""
