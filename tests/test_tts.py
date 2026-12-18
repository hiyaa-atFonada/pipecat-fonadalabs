from aiohttp import web
from conftest import json_response
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame, TTSStoppedFrame

from pipecat_fonadalabs import FonadaLabsTTSService

PATH = "/v1/text-to-speech/stream"


def pcm_stream(*chunks: bytes):
    async def handler(request):
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        for chunk in chunks:
            await response.write(chunk)
        await response.write_eof()
        return response

    return handler


async def speak(api, text="Hello", **kwargs):
    kwargs.setdefault("voice_id", "VOICE123")
    tts = FonadaLabsTTSService(api_key="test-key", base_url=api.base_url, **kwargs)
    try:
        return [f async for f in tts.run_tts(text, "ctx-1")]
    finally:
        await tts.cleanup()


async def test_pcm_is_streamed_sample_aligned(fake_api):
    # 7 bytes total, split mid-sample: frames must stay 16-bit aligned.
    fake_api.queue(PATH, pcm_stream(b"\x01\x02\x03", b"\x04\x05\x06\x07"))
    frames = await speak(fake_api, language="hi-IN", text="Namaste")

    audio = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert audio and all(len(f.audio) % 2 == 0 for f in audio)
    assert b"".join(f.audio for f in audio).startswith(b"\x01\x02\x03\x04\x05\x06\x07")
    assert {f.sample_rate for f in audio} == {24000}

    _, form, _ = fake_api.requests[0]
    assert form == {
        "text": "Namaste",
        "language": "hi",
        "output_audio_codec": "pcm",
        "model": "klone_v3_flash",
        "share_id": "VOICE123",
    }
    assert fake_api.requests[0][2]["Content-Type"].startswith("multipart/form-data;")


async def test_speed_and_instruct_are_sent(fake_api):
    fake_api.queue(PATH, pcm_stream(b"\0\0"))
    settings = FonadaLabsTTSService.Settings(
        model="klone_v3_flash", voice="V1", language="en", speed=1.2, instruct="calm"
    )
    await speak(fake_api, settings=settings)

    _, form, _ = fake_api.requests[0]
    assert form["speed"] == "1.2" and form["instruct"] == "calm" and form["share_id"] == "V1"


async def test_transient_error_is_retried_before_audio(fake_api):
    fake_api.queue(PATH, json_response(502, {"detail": "busy"}), pcm_stream(b"\0\0\0\0"))
    frames = await speak(fake_api)

    assert len(fake_api.requests) == 2
    assert any(isinstance(f, TTSAudioRawFrame) for f in frames)


async def test_error_ends_the_context(fake_api):
    fake_api.queue(PATH, json_response(401, {"detail": "Invalid API key"}))
    frames = await speak(fake_api)

    assert isinstance(frames[0], ErrorFrame) and "401" in frames[0].error
    assert isinstance(frames[-1], TTSStoppedFrame) and frames[-1].context_id == "ctx-1"


async def test_missing_voice_is_reported_without_a_request(fake_api, monkeypatch):
    monkeypatch.delenv("FONADALABS_VOICE_ID", raising=False)
    frames = await speak(fake_api, voice_id=None)

    assert fake_api.requests == []
    assert isinstance(frames[0], ErrorFrame) and "voice_id" in frames[0].error


async def test_voice_defaults_to_env(fake_api, monkeypatch):
    monkeypatch.setenv("FONADALABS_VOICE_ID", "ENVVOICE")
    fake_api.queue(PATH, pcm_stream(b"\0\0"))
    await speak(fake_api, voice_id=None)

    assert fake_api.requests[0][1]["share_id"] == "ENVVOICE"


async def test_partial_settings_preserve_constructor_voice_and_language(fake_api):
    fake_api.queue(PATH, pcm_stream(b"\0\0"))
    await speak(
        fake_api,
        voice_id="VOICE123",
        language="hi",
        settings=FonadaLabsTTSService.Settings(speed=0.8),
    )

    _, form, _ = fake_api.requests[0]
    assert form["share_id"] == "VOICE123"
    assert form["language"] == "hi"
    assert form["speed"] == "0.8"
