"""FonadaLabs Kapture v3 speech-to-text service."""

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import aiohttp
from loguru import logger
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
    error_reason,
    is_credits_exhausted,
    language_code,
    resolve_api_key,
    retry_after_hint,
    sleep_before_retry,
)

STT_MODEL = "kapture-v3"


@dataclass
class FonadaLabsSTTSettings(STTSettings):
    """Runtime settings for :class:`FonadaLabsSTTService`.

    Parameters:
        model: Always ``"kapture-v3"``.
        language: Spoken language; only the base code is sent (``"hi-IN"`` → ``"hi"``).
    """


class FonadaLabsSTTService(SegmentedSTTService):
    """Transcribe speech with FonadaLabs Kapture v3.

    Each VAD-delimited utterance is uploaded as a WAV file to
    ``POST /v3/asr/transcribe`` and its transcript is pushed as a
    :class:`~pipecat.frames.frames.TranscriptionFrame`. Segments the API reports
    as silent (``502 empty_transcript``) produce no frame. Rate limits and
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
            base_url: API base URL.
            aiohttp_session: Session to reuse; one is created (and closed) otherwise.
            request_timeout: Total seconds allowed for each request.
            max_retries: Retries for rate limits and transient upstream errors.
            settings: Optional settings delta, merged over constructor defaults.
            **kwargs: Passed to :class:`~pipecat.services.stt_service.SegmentedSTTService`.
        """
        defaults = self.Settings(model=STT_MODEL, language=language)
        if settings is not None:
            defaults.apply_update(settings)
        super().__init__(settings=defaults, **kwargs)
        self._api_key = resolve_api_key(api_key)
        self._url = f"{base_url.rstrip('/')}/v3/asr/transcribe"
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
        form.add_field("language_id", language)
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
                if status == 502 and error_reason(body) == "empty_transcript":
                    logger.debug(f"{self}: segment contained no speech")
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
            self._settings.language,
            result=payload,
        )
