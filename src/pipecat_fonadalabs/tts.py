"""FonadaLabs Klone v3 Flash streaming text-to-speech service."""

import asyncio
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import aiohttp
from pipecat.frames.frames import ErrorFrame, Frame, TTSStoppedFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts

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

TTS_MODEL = "klone_v3_flash"
TTS_SAMPLE_RATE = 24000
VOICE_ID_ENV = "FONADALABS_VOICE_ID"


@dataclass
class FonadaLabsTTSSettings(TTSSettings):
    """Runtime settings for :class:`FonadaLabsTTSService`.

    Parameters:
        model: Always ``"klone_v3_flash"``.
        voice: Voice ID (the catalog ``share_id``) to speak with.
        language: Language of the text; only the base code is sent.
        speed: Speaking-rate multiplier (0.25–4.0). ``None`` uses the API default.
        instruct: Optional style instruction, e.g. ``"speak calmly"``.
    """

    speed: float | None = None
    instruct: str | None = None


class FonadaLabsTTSService(TTSService):
    """Stream speech from FonadaLabs Klone v3 Flash.

    Each text turn is sent to ``POST /v1/text-to-speech/stream``; the 24 kHz mono
    16-bit PCM response is pushed as audio frames while it arrives, so playback
    starts before synthesis finishes. Retries happen only before any audio has
    been played. Failures push a non-fatal
    :class:`~pipecat.frames.frames.ErrorFrame`.

    Voices and languages are listed by :func:`pipecat_fonadalabs.fetch_catalog`.

    Example::

        tts = FonadaLabsTTSService(api_key="...", voice_id="JN1v9xWt", language=Language.EN)
    """

    Settings = FonadaLabsTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str | None = None,
        voice_id: str | None = None,
        language: Language | str = Language.EN,
        base_url: str = API_BASE_URL,
        aiohttp_session: aiohttp.ClientSession | None = None,
        request_timeout: float = 60.0,
        max_retries: int = 2,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            api_key: FonadaLabs API key. Defaults to ``FONADALABS_API_KEY``.
            voice_id: Voice ID to speak with. Defaults to ``FONADALABS_VOICE_ID``.
                Given ``settings`` fields override this default.
            language: Default language of the text.
            base_url: API base URL.
            aiohttp_session: Session to reuse; one is created (and closed) otherwise.
            request_timeout: Total seconds allowed for each request.
            max_retries: Retries for rate limits and transient upstream errors.
            settings: Optional settings delta, merged over constructor defaults.
            **kwargs: Passed to :class:`~pipecat.services.tts_service.TTSService`.
        """
        defaults = self.Settings(
            model=TTS_MODEL,
            voice=voice_id or os.getenv(VOICE_ID_ENV) or None,
            language=language,
        )
        if settings is not None:
            defaults.apply_update(settings)
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=defaults,
            **kwargs,
        )
        self._api_key = resolve_api_key(api_key)
        self._url = f"{base_url.rstrip('/')}/v1/text-to-speech/stream"
        self._max_retries = max(0, max_retries)
        self._http = SessionOwner(aiohttp_session, request_timeout)

    def can_generate_metrics(self) -> bool:
        """This service reports time-to-first-byte and usage metrics."""
        return True

    def language_to_service_language(self, language: Language) -> str:
        """Convert a Pipecat language to FonadaLabs' base language code."""
        return language_code(language)

    async def cleanup(self):
        """Close the HTTP session if this service created it."""
        await super().cleanup()
        await self._http.close()

    def _request_fields(self, text: str) -> dict[str, str]:
        fields = {
            "text": text,
            "language": self.language_to_service_language(self._settings.language or Language.EN),
            "output_audio_codec": "pcm",
            "model": TTS_MODEL,
            "share_id": str(self._settings.voice).strip(),
        }
        if self._settings.speed is not None:
            fields["speed"] = str(self._settings.speed)
        if self._settings.instruct:
            fields["instruct"] = self._settings.instruct
        return fields

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Stream audio for one text turn.

        Args:
            text: Text to speak.
            context_id: TTS context the audio belongs to.

        Yields:
            Audio frames, or an ``ErrorFrame`` followed by a ``TTSStoppedFrame`` on failure.
        """
        if not self._settings.voice:
            yield ErrorFrame(error=f"FonadaLabs TTS needs a voice_id (or {VOICE_ID_ENV})")
            yield TTSStoppedFrame(context_id=context_id)
            return

        fields = self._request_fields(text)
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            for attempt in range(self._max_retries + 1):
                last_attempt = attempt == self._max_retries
                session = await self._http.get()
                try:
                    form = aiohttp.FormData()
                    for name, value in fields.items():
                        if name == "text":
                            form.add_field(name, value, content_type="text/plain; charset=utf-8")
                        else:
                            form.add_field(name, value)
                    response = await session.post(self._url, data=form, headers=headers)
                except (TimeoutError, aiohttp.ClientError) as exc:
                    if last_attempt:
                        yield ErrorFrame(error=f"FonadaLabs TTS request failed: {exc}")
                        yield TTSStoppedFrame(context_id=context_id)
                        return
                    await sleep_before_retry(attempt)
                    continue

                async with response:
                    if response.status != 200:
                        body = await response.text()
                        if (
                            response.status in RETRYABLE_STATUSES
                            and not last_attempt
                            and not is_credits_exhausted(response.status, body)
                        ):
                            await sleep_before_retry(
                                attempt,
                                retry_after_hint(
                                    response.status, body, response.headers.get("Retry-After")
                                ),
                            )
                            continue
                        yield ErrorFrame(
                            error=f"FonadaLabs TTS error ({response.status}): {body[:500]}"
                        )
                        yield TTSStoppedFrame(context_id=context_id)
                        return

                    await self.start_tts_usage_metrics(text)
                    first_audio = True
                    # Raw PCM may arrive split mid-sample; the helper keeps frames
                    # sample-aligned and tags them with the source rate.
                    async for frame in self._stream_audio_frames_from_iterator(
                        response.content.iter_chunked(self.chunk_size or 4800),
                        in_sample_rate=TTS_SAMPLE_RATE,
                        context_id=context_id,
                    ):
                        if first_audio:
                            await self.stop_ttfb_metrics()
                            first_audio = False
                        yield frame
                    return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield ErrorFrame(error=f"FonadaLabs TTS request failed: {exc}")
            yield TTSStoppedFrame(context_id=context_id)
        finally:
            await self.stop_ttfb_metrics()
