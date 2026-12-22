import json

import pytest
from conftest import json_response
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame
from pipecat.transcriptions.language import Language

import pipecat_fonadalabs.stt as stt_module
from pipecat_fonadalabs import FonadaLabsSTTService

PATH = "/v1/speech-to-text"
WAV = b"RIFF" + b"\0" * 100


async def transcribe(api, **kwargs):
    stt = FonadaLabsSTTService(api_key="test-key", base_url=api.base_url, **kwargs)
    try:
        return [f async for f in stt.run_stt(WAV)]
    finally:
        await stt.cleanup()


async def test_transcript_is_pushed(fake_api):
    fake_api.queue(PATH, json_response(200, {"text": "  namaste duniya "}))
    frames = await transcribe(fake_api, language=Language.HI_IN)

    assert len(frames) == 1 and isinstance(frames[0], TranscriptionFrame)
    assert frames[0].text == "namaste duniya"
    _, form, headers = fake_api.requests[0]
    assert form["language"] == "hi"
    assert form["model"] == "kapture_v3_1"
    assert form["mode"] == "native"
    assert headers["Authorization"] == "Bearer test-key"


async def test_silence_produces_no_frame(fake_api):
    fake_api.queue(PATH, json_response(200, {"text": ""}))
    assert await transcribe(fake_api) == []
    assert len(fake_api.requests) == 1


async def test_transient_errors_are_retried_with_a_fresh_upload(fake_api):
    fake_api.queue(
        PATH,
        json_response(503, {"detail": "busy"}),
        json_response(429, {"detail": {"error": "rate_limit_exceeded"}}),
        json_response(200, {"text": "hello"}),
    )
    frames = await transcribe(fake_api)

    assert [f.text for f in frames] == ["hello"]
    assert len(fake_api.requests) == 3
    assert all("file" in form for _, form, _ in fake_api.requests)


async def test_rate_limit_uses_json_retry_delay(fake_api, monkeypatch):
    delays = []

    async def record_retry(attempt, retry_after=None):
        delays.append((attempt, retry_after))

    monkeypatch.setattr(stt_module, "sleep_before_retry", record_retry)
    fake_api.queue(
        PATH,
        json_response(
            429,
            {"detail": {"error": "rate_limit_exceeded", "details": {"retry_after_seconds": 8}}},
        ),
        json_response(200, {"text": "hello"}),
    )

    frames = await transcribe(fake_api)

    assert [f.text for f in frames] == ["hello"]
    assert delays == [(0, "8")]


async def test_exhausted_credits_are_not_retried(fake_api):
    fake_api.queue(PATH, json_response(429, {"detail": {"error": "credits_exhausted"}}))
    frames = await transcribe(fake_api)

    assert len(fake_api.requests) == 1
    assert isinstance(frames[0], ErrorFrame) and "429" in frames[0].error


async def test_partial_settings_preserve_constructor_language(fake_api):
    fake_api.queue(PATH, json_response(200, {"text": "hello"}))
    frames = await transcribe(fake_api, language="hi", settings=FonadaLabsSTTService.Settings())

    assert [frame.text for frame in frames] == ["hello"]
    assert fake_api.requests[0][1]["language"] == "hi"


async def test_auto_detect_uses_response_language(fake_api):
    fake_api.queue(PATH, json_response(200, {"text": "नमस्ते", "language": "hi"}))
    frames = await transcribe(fake_api, language="auto", fallback_language="hi")

    assert frames[0].language == "hi"
    assert fake_api.requests[0][1]["language"] == "auto"
    assert fake_api.requests[0][1]["fallback_language"] == "hi"


async def test_codemix_and_hotwords_are_sent(fake_api):
    fake_api.queue(PATH, json_response(200, {"text": "Hello नमस्ते", "language": "hi"}))
    frames = await transcribe(
        fake_api,
        language="hi",
        mode="codemix",
        hotwords=["Hello", "नमस्ते"],
        hotword_boost=3,
    )

    assert frames[0].text == "Hello नमस्ते"
    form = fake_api.requests[0][1]
    assert form["mode"] == "codemix"
    assert json.loads(form["hotwords"]) == ["Hello", "नमस्ते"]
    assert form["hotword_boost"] == "3"


@pytest.mark.parametrize("status", [400, 401])
async def test_client_errors_push_an_error_frame(fake_api, status):
    fake_api.queue(PATH, json_response(status, {"detail": "nope"}))
    frames = await transcribe(fake_api)

    assert len(fake_api.requests) == 1
    assert isinstance(frames[0], ErrorFrame) and not frames[0].fatal


async def test_retries_give_up_after_max_retries(fake_api):
    fake_api.queue(PATH, json_response(502, {"detail": {"error": "upstream_unavailable"}}))
    frames = await transcribe(fake_api, max_retries=1)

    assert len(fake_api.requests) == 2
    assert isinstance(frames[0], ErrorFrame)


def test_api_key_is_required(monkeypatch):
    monkeypatch.delenv("FONADALABS_API_KEY", raising=False)
    with pytest.raises(ValueError):
        FonadaLabsSTTService()
