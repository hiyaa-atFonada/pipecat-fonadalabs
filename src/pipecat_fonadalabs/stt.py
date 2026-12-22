"""FonadaLabs Kapture 3.1 speech-to-text service."""

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import aiohttp
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

from ._common import (
    API_BASE_URL,
    RETRYABLE_STATUSES,
    SessionOwner,
    is_credits_exhausted,
    language_code,
    resolve_api_key,
    retry_after_hint,
    sleep_before_retry,
)

STT_MODEL = "kapture_v3_1"


@dataclass
class FonadaLabsSTTSettings(STTSettings):
    """Runtime settings for :class:`FonadaLabsSTTService`.

    Parameters:
        model: Always ``"kapture_v3_1"``.
        language: Spoken language; only the base code is sent (``"hi-IN"`` → ``"hi"``).
        mode: ``"native"`` or ``"codemix"``. Code-mix supports auto, hi, ta and te.
        hotwords: Optional names and terms to favor in the transcript.
        hotword_boost: Optional boost from 0 to 20, only with hotwords.
        fallback_language: Language used for uncertain auto-detection.
    """

    mode: str = "native"
    hotwords: list[str] | str | None = None
    hotword_boost: float | None = None
    fallback_language: Language | str | None = None


class FonadaLabsSTTService(SegmentedSTTService):
    """Transcribe speech with FonadaLabs Kapture 3.1.

    Each VAD-delimited utterance is uploaded as a WAV file to
    ``POST /v1/speech-to-text`` and its transcript is pushed as a
    :class:`~pipecat.frames.frames.TranscriptionFrame`. Empty successful
    transcripts produce no frame. Rate limits and
    transient upstream errors are retried; other failures push a non-fatal
    :class:`~pipecat.frames.frames.ErrorFrame`.

    Supported languages are listed by :func:`pipecat_fonadalabs.fetch_catalog`.

    Example::

        stt = FonadaLabsSTTService(api_key="...", language=Language.HI)
    """

    Settings = FonadaLabsSTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        language: Language | str = Language.EN,
        mode: str = "native",
        hotwords: list[str] | str | None = None,
        hotword_boost: float | None = None,
        fallback_language: Language | str | None = None,
        base_url: str = API_BASE_URL,
        aiohttp_session: aiohttp.ClientSession | None = None,
        request_timeout: float = 30.0,
        max_retries: int = 2,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: FonadaLabs API key. Defaults to ``FONADALABS_API_KEY``.
            language: Default spoken language; given ``settings`` fields override it.
            mode: Transcription mode, ``"native"`` or ``"codemix"``.
            hotwords: Terms to favor in the transcript.
            hotword_boost: Boost strength (0–20), only with hotwords.
            fallback_language: Language for uncertain auto-detection.
            base_url: API base URL.
            aiohttp_session: Session to reuse; one is created (and closed) otherwise.
            request_timeout: Total seconds allowed for each request.
            max_retries: Retries for rate limits and transient upstream errors.
            settings: Optional settings delta, merged over constructor defaults.
            **kwargs: Passed to :class:`~pipecat.services.stt_service.SegmentedSTTService`.
        """
        defaults = self.Settings(
            model=STT_MODEL,
            language=language,
            mode=mode,
            hotwords=hotwords,
            hotword_boost=hotword_boost,
            fallback_language=fallback_language,
        )
        if settings is not None:
            defaults.apply_update(settings)
        super().__init__(settings=defaults, **kwargs)
        self._api_key = resolve_api_key(api_key)
        self._url = f"{base_url.rstrip('/')}/v1/speech-to-text"
        self._max_retries = max(0, max_retries)
        self._http = SessionOwner(aiohttp_session, request_timeout)

    def can_generate_metrics(self) -> bool:
        """This service reports processing-time metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str:
        """Convert a Pipecat language to FonadaLabs' base language code."""
        return language_code(language)

    async def cleanup(self):
        """Close the HTTP session if this service created it."""
        await super().cleanup()
        await self._http.close()

    async def _post(self, audio: bytes, language: str) -> tuple[int, str, str | None]:
        # aiohttp FormData can be sent only once, so it is built per attempt.
        form = aiohttp.FormData()
        form.add_field("file", audio, filename="utterance.wav", content_type="audio/wav")
        form.add_field("model", STT_MODEL)
        form.add_field("language", language)
        form.add_field("mode", self._settings.mode)
        if self._settings.hotwords:
            hotwords = self._settings.hotwords
            value = json.dumps(hotwords) if isinstance(hotwords, list) else hotwords
            form.add_field("hotwords", value)
            if self._settings.hotword_boost is not None:
                form.add_field("hotword_boost", str(self._settings.hotword_boost))
        if self._settings.fallback_language is not None:
            form.add_field("fallback_language", language_code(self._settings.fallback_language))
        session = await self._http.get()
        async with session.post(
            self._url, data=form, headers={"Authorization": f"Bearer {self._api_key}"}
        ) as response:
            return response.status, await response.text(), response.headers.get("Retry-After")

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | str | None = None
    ):
        """Record the transcription for tracing."""

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Transcribe one WAV segment.

        Args:
            audio: A complete WAV file for one utterance.

        Yields:
            A ``TranscriptionFrame`` with the text, or an ``ErrorFrame`` on failure.
        """
        language = self.language_to_service_language(self._settings.language or Language.EN)
        await self.start_processing_metrics()
        try:
            for attempt in range(self._max_retries + 1):
                last_attempt = attempt == self._max_retries
                try:
                    status, body, retry_after = await self._post(audio, language)
                except (TimeoutError, aiohttp.ClientError) as exc:
                    if last_attempt:
                        yield ErrorFrame(error=f"FonadaLabs STT request failed: {exc}")
                        return
                    await sleep_before_retry(attempt)
                    continue

                if status == 200:
                    frame = self._transcription(body)
                    if isinstance(frame, TranscriptionFrame):
                        await self._handle_transcription(frame.text, True, frame.language)
                    if frame is not None:
                        yield frame
                    return
                if status in RETRYABLE_STATUSES and not last_attempt:
                    if not is_credits_exhausted(status, body):
                        await sleep_before_retry(
                            attempt, retry_after_hint(status, body, retry_after)
                        )
                        continue
                yield ErrorFrame(error=f"FonadaLabs STT error ({status}): {body[:500]}")
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield ErrorFrame(error=f"FonadaLabs STT request failed: {exc}")
        finally:
            await self.stop_processing_metrics()

    def _transcription(self, body: str) -> Frame | None:
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return ErrorFrame(error="FonadaLabs STT returned invalid JSON")
        text = str(payload.get("text", "")).strip() if isinstance(payload, dict) else ""
        if not text:
            return None
        return TranscriptionFrame(
            text,
            self._user_id,
            time_now_iso8601(),
            payload.get("language") or self._settings.language,
            result=payload,
        )
