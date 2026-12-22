# Pipecat × FonadaLabs use cases

The primary example in this repository is the **full voice agent**. It combines a
Pipecat transport, VAD, FonadaLabs Kapture 3.1 STT, an LLM, and FonadaLabs Klone v3
Flash TTS. Start there when evaluating the integration from a user's point of view:

```bash
python examples/voice-agent/server.py
```

Open `http://localhost:7860`, choose a language and voice, allow the microphone, and
choose a use case before clicking **Connect**. The scenarios are general assistant,
customer support, and language practice; switch scenarios by disconnecting and
starting a new session.

## 1. Multilingual voice assistant

Use the full voice-agent example for a customer-facing assistant that understands
Indian languages and speaks with a selected catalog voice.

**Pipeline:** microphone/WebRTC → VAD → FonadaLabs STT → LLM → FonadaLabs TTS →
speaker.

Good for support, onboarding, FAQs, and internal help desks. Set
`FONADALABS_LANGUAGE` and `FONADALABS_VOICE_ID` to choose the defaults, or select
them in the browser.

## 2. Voice search and dictation

Use `FonadaLabsSTTService` with a VAD-equipped user aggregator when the application
needs text rather than a spoken reply: search, note taking, form entry, or meeting
notes.

The service sends one completed VAD segment to FonadaLabs and emits the resulting
transcription frame. This is buffered/segmented transcription, not token-by-token
partial ASR. The application should show a recording/listening state and commit the
text when the user stops speaking.

## 3. Interruptible conversational agent

The full agent demonstrates barge-in. VAD detects new user speech, Pipecat stops the
current TTS playback, and the next completed utterance starts a new turn.

This is the recommended design for phone-like conversations. Keep the VAD threshold
and silence timeout short enough for the target environment, while leaving enough
silence to avoid cutting words off. The FonadaLabs endpoint itself does not cancel an
already completed HTTP STT request; interruption is handled in the Pipecat pipeline
and transport.

## 4. Contact-center or WhatsApp voice reply

For a recorded message, pass the audio through a transport or storage adapter, run
`FonadaLabsSTTService`, call the business workflow, and use
`FonadaLabsTTSService` to create a streamed reply. This works well when the channel
already provides an audio file or bounded segment.

For long recordings, split at a sensible boundary before STT, preserve ordering, and
join the resulting text. Do not send arbitrary oversized files to the API.

## 5. TTS-only announcements

Use `FonadaLabsTTSService` without STT for alerts, reminders, IVR prompts, and
localized product announcements. The service uses the FonadaLabs streaming TTS
endpoint and yields audio frames as they arrive, so playback can begin before the
whole response is generated.

## 6. Production checklist

- Keep `FONADALABS_API_KEY` server-side; never put it in browser JavaScript.
- Add a VAD analyzer to the input path before `FonadaLabsSTTService`.
- Configure retries for transient failures and handle `ErrorFrame` without crashing
  the session.
- Cache the public voice catalog instead of fetching it for every turn.
- Log request timing and request IDs, but redact credentials and user audio/text as
  required by the product's privacy policy.
- Apply backpressure and a concurrency limit to protect API rate limits.
- Test language, voice, interruption, silence, noise, reconnect, and invalid-key
  behavior before deployment.

## What this integration currently supports

| Capability | Status |
| --- | --- |
| Pipecat voice-agent pipeline | Supported |
| FonadaLabs Kapture 3.1 STT | Supported, VAD-segmented HTTP transcription |
| FonadaLabs Klone v3 Flash TTS | Supported, streamed audio |
| Interim/token-by-token ASR | Not provided by the current FonadaLabs STT endpoint |
| Browser microphone demo | Supported by `examples/voice-agent` |
| Barge-in/playback cancellation | Supported by the Pipecat voice-agent pipeline |

The integration is community-maintained by the Fonada team. See the main
[README](README.md) for configuration and installation details.
