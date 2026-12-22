"""Languages and voices available from FonadaLabs."""

from dataclasses import dataclass, field

import aiohttp

from ._common import API_BASE_URL, language_code

CATALOG_PATH = "/supported-voices"
ASR_PROVIDER_KEY = "fonadalabs"
TTS_PROVIDER_KEYS = ("fonadalabs_klone_v3_flash", "fonadalabs_klone_v2_flash")


@dataclass(frozen=True)
class FonadaLabsVoice:
    """A catalog voice.

    Parameters:
        id: Voice ID to pass as ``voice_id`` (the catalog ``share_id``).
        name: Display name.
    """

    id: str
    name: str


@dataclass
class FonadaLabsCatalog:
    """What FonadaLabs can transcribe and speak.

    Parameters:
        stt_languages: Language code → display name for Kapture 3.1 STT.
        tts_voices: Language code → voices for Klone v3 Flash TTS.
    """

    stt_languages: dict[str, str] = field(default_factory=dict)
    tts_voices: dict[str, list[FonadaLabsVoice]] = field(default_factory=dict)

    def voice_agent_languages(self) -> dict[str, str]:
        """Languages that both STT and TTS support and have at least one voice."""
        return {
            code: name for code, name in self.stt_languages.items() if self.tts_voices.get(code)
        }

    def voices(self, language: str) -> list[FonadaLabsVoice]:
        """Voices for a language (``"hi"``, ``"hi-IN"`` or a Pipecat ``Language``)."""
        return list(self.tts_voices.get(language_code(language), []))

    def find_voice(self, voice_id: str) -> FonadaLabsVoice | None:
        """Look a voice up by ID across all languages."""
        for voices in self.tts_voices.values():
            for voice in voices:
                if voice.id == voice_id:
                    return voice
        return None

    @classmethod
    def from_response(cls, payload: dict) -> "FonadaLabsCatalog":
        """Build a catalog from the ``/supported-voices`` response body."""
        stt = (payload.get("asr_languages") or {}).get(ASR_PROVIDER_KEY) or {}
        tts_languages = payload.get("tts_languages") or {}
        tts = next(
            (
                tts_languages[provider]
                for provider in TTS_PROVIDER_KEYS
                if tts_languages.get(provider)
            ),
            {},
        )
        voices: dict[str, list[FonadaLabsVoice]] = {}
        for code, entry in tts.items():
            raw = entry.get("voices") if isinstance(entry, dict) else None
            if isinstance(raw, dict):
                voices[code] = sorted(
                    (FonadaLabsVoice(id=str(i), name=str(n)) for i, n in raw.items()),
                    key=lambda v: v.name.lower(),
                )
        return cls(stt_languages={str(k): str(v) for k, v in stt.items()}, tts_voices=voices)


async def fetch_catalog(
    *,
    base_url: str = API_BASE_URL,
    aiohttp_session: aiohttp.ClientSession | None = None,
    timeout: float = 10.0,
) -> FonadaLabsCatalog:
    """Fetch the current FonadaLabs language and voice catalog.

    The catalog is public; no API key or credits are needed.

    Args:
        base_url: API base URL.
        aiohttp_session: Session to reuse; a temporary one is used otherwise.
        timeout: Seconds allowed for the request.

    Returns:
        The catalog.

    Raises:
        aiohttp.ClientError: If the request fails.
    """
    url = f"{base_url.rstrip('/')}{CATALOG_PATH}"
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    if aiohttp_session is not None:
        async with aiohttp_session.get(url, timeout=client_timeout) as response:
            response.raise_for_status()
            return FonadaLabsCatalog.from_response(await response.json())
    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        async with session.get(url) as response:
            response.raise_for_status()
            return FonadaLabsCatalog.from_response(await response.json())
