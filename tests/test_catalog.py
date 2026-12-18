from conftest import json_response
from pipecat.transcriptions.language import Language

from pipecat_fonadalabs import FonadaLabsVoice, fetch_catalog
from pipecat_fonadalabs._common import language_code, retry_delay

PAYLOAD = {
    "asr_languages": {
        "fonadalabs": {"en": "English", "hi": "Hindi", "kn": "Kannada"},
        "deepgram": {"fr": "French"},
    },
    "tts_languages": {
        "fonadalabs_klone_v3_flash": {
            "en": {"voices": {"b2": "bella", "a1": "Aarav"}},
            "hi": {"voices": {"h1": "Hema"}},
            "kn": {"voices": {}},
            "sat": {"voices": {"s1": "Santali voice"}},
        },
        "murf": {"en": {"voices": {"m1": "Murf voice"}}},
    },
}


async def test_fetch_catalog(fake_api):
    fake_api.queue("/supported-voices", json_response(200, PAYLOAD))
    catalog = await fetch_catalog(base_url=fake_api.base_url)

    # Only languages with both STT and at least one TTS voice work for a voice agent.
    assert catalog.voice_agent_languages() == {"en": "English", "hi": "Hindi"}
    # Voices are sorted by name, and other providers are ignored.
    assert catalog.voices("en") == [FonadaLabsVoice("a1", "Aarav"), FonadaLabsVoice("b2", "bella")]
    assert catalog.voices(Language.HI_IN) == [FonadaLabsVoice("h1", "Hema")]
    assert catalog.voices("fr") == []
    assert catalog.find_voice("s1") == FonadaLabsVoice("s1", "Santali voice")
    assert catalog.find_voice("m1") is None


def test_language_code():
    assert language_code(Language.EN_US) == "en"
    assert language_code("hi-IN") == "hi"
    assert language_code(None) == "en"


def test_retry_delay_honours_server_hint_and_caps_client_backoff():
    assert retry_delay(0, None) == 1.0
    assert retry_delay(2, None) == 4.0
    assert retry_delay(0, "3") == 3.0
    assert retry_delay(0, "600") == 600.0
    assert retry_delay(1, "soon") == 2.0
