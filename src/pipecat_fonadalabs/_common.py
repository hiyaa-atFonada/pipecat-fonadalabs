"""Shared HTTP plumbing for the FonadaLabs services."""

import asyncio
import json
import os

import aiohttp
from pipecat.transcriptions.language import Language

API_BASE_URL = "https://api.fonada.ai"
API_KEY_ENV = "FONADALABS_API_KEY"

# Statuses worth retrying before giving up. 429 covers both rate limits and used-up credits;
# the latter is never retried (see ``is_credits_exhausted``).
RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
MAX_RETRY_DELAY_S = 10.0


def resolve_api_key(api_key: str | None) -> str:
    """Return the given API key, falling back to ``FONADALABS_API_KEY``.

    Raises:
        ValueError: If neither is set.
    """
    key = api_key or os.getenv(API_KEY_ENV, "")
    if not key:
        raise ValueError(f"A FonadaLabs API key is required (api_key= or {API_KEY_ENV})")
    return key


def language_code(language: Language | str | None, default: str = "en") -> str:
    """Convert a Pipecat language (``Language.HI_IN``, ``"hi-IN"``, ``"hi"``) to ``"hi"``."""
    if language is None:
        return default
    value = getattr(language, "value", str(language))
    return value.split("-", 1)[0].lower() or default


def error_reason(body: str) -> str:
    """Return FonadaLabs' machine-readable error reason (``detail.error``), if any."""
    try:
        detail = json.loads(body).get("detail")
    except (ValueError, AttributeError):
        return ""
    if isinstance(detail, dict):
        return str(detail.get("error", ""))
    return ""


def is_credits_exhausted(status: int, body: str) -> bool:
    """Whether a response means the account is out of credits (never worth retrying)."""
    return status == 429 and (
        error_reason(body) == "credits_exhausted" or "credits_exhausted" in body
    )


def retry_after_hint(status: int, body: str, header: str | None) -> str | None:
    """Use the API's JSON retry delay for 429s when no header was supplied."""
    if header is not None or status != 429:
        return header
    try:
        detail = json.loads(body).get("detail", {})
        if isinstance(detail, dict):
            seconds = detail.get("details", {}).get("retry_after_seconds")
            return str(seconds) if seconds is not None else None
    except (ValueError, AttributeError, TypeError):
        pass
    return None


def retry_delay(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before retry ``attempt`` (0-based), honouring ``Retry-After``."""
    try:
        delay = float(retry_after) if retry_after else float(2**attempt)
    except ValueError:
        delay = float(2**attempt)
    # A server-provided retry time must be honoured even when it exceeds the
    # short cap used for client-side exponential backoff.
    return max(delay, 0.0) if retry_after else min(max(delay, 0.0), MAX_RETRY_DELAY_S)


class SessionOwner:
    """Lazily creates an ``aiohttp`` session, or uses one supplied by the application."""

    def __init__(self, session: aiohttp.ClientSession | None, timeout_s: float):
        """Initialize the session holder.

        Args:
            session: Session supplied by the application. It is never closed here.
            timeout_s: Total timeout for each request on an internally created session.
        """
        self._session = session
        self._owns_session = session is None
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)

    async def get(self) -> aiohttp.ClientSession:
        """Return the session, creating it on first use."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
            self._owns_session = True
        return self._session

    async def close(self):
        """Close the session if it was created here."""
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None


async def sleep_before_retry(attempt: int, retry_after: str | None = None):
    """Wait before the next attempt."""
    await asyncio.sleep(retry_delay(attempt, retry_after))
