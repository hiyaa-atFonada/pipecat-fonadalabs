# pipecat-fonadalabs

[FonadaLabs](https://fonada.ai) speech services for [Pipecat](https://github.com/pipecat-ai/pipecat):

- **`FonadaLabsSTTService`**: Kapture 3.1 speech-to-text for English and Indian languages, with automatic language detection and code-mix mode.
- **`FonadaLabsTTSService`**: Klone v3 Flash text-to-speech, streamed as it is generated, with catalog voices.
- **`fetch_catalog()`**: the languages and voices you can use (public, no key needed).

This community integration is maintained by the Fonada team at FonadaLabs.

**Compatibility:** tested with Pipecat v1.17.0 and v1.19.0 on Python 3.12.

## Installation

Install the published package:

```bash
pip install pipecat-fonadalabs
```

To run the full voice-agent example, clone this repository and install its example dependencies:

```bash
git clone https://github.com/hiyaa-atFonada/pipecat-fonadalabs.git
cd pipecat-fonadalabs
uv sync --extra examples
```

## Prerequisites

- A FonadaLabs API key, set as `FONADALABS_API_KEY`. Copy `env.example` to `.env` for the
  examples; the service also accepts `api_key=` explicitly. Keep the key on the server.
- A voice ID for TTS, set as `FONADALABS_VOICE_ID` or passed as `voice_id`. To find one, call
  `fetch_catalog()` or use the voice agent example's voice picker.

## Usage

```python
import os

from pipecat.pipeline.pipeline import Pipeline
from pipecat.transcriptions.language import Language
from pipecat_fonadalabs import FonadaLabsSTTService, FonadaLabsTTSService

api_key = os.environ["FONADALABS_API_KEY"]
stt = FonadaLabsSTTService(api_key=api_key, language=Language.HI)
tts = FonadaLabsTTSService(api_key=api_key, voice_id="YOUR_VOICE_SHARE_ID", language=Language.HI)

# Connect these services to your Pipecat transport, VAD-equipped user aggregator, and LLM.
pipeline = Pipeline(
    [
        transport.input(),
        stt,
        user_aggregator,
        llm,
        tts,
        transport.output(),
        assistant_aggregator,
    ]
)
```

`FonadaLabsSTTService` is a `SegmentedSTTService`: it transcribes each utterance once the VAD
reports that the user stopped speaking. Give the user aggregator a VAD analyzer, as in the
examples.

Kapture 3.1 uses `POST /v1/speech-to-text` with a completed WAV segment,
`model=kapture_v3_1`, `language`, and `mode`. Set `language="auto"` to detect the
language, optionally with `fallback_language="hi"`. Set `mode="codemix"` to keep
English words in Latin script when using Hindi, Tamil, Telugu, or auto-detection.
You can also pass `hotwords=["Your Brand"]` and `hotword_boost=3` to favor terms
spoken in the audio. The full response, including detection confidence and
per-chunk metadata, is available as `TranscriptionFrame.result`. Transcription
is final-only; the HTTP endpoint does not stream partial words.

### Choosing a language and voice

```python
from pipecat_fonadalabs import fetch_catalog

catalog = await fetch_catalog()
catalog.voice_agent_languages()  # {"en": "English", "hi": "Hindi", ...}: STT and TTS both work
catalog.voices("hi")  # [FonadaLabsVoice(id="...", name="..."), ...]
```

### Settings

| `FonadaLabsTTSService.Settings` | Meaning |
| --- | --- |
| `voice` | Voice ID (catalog `share_id`) |
| `language` | Language of the text; only the base code is sent (`hi-IN` → `hi`) |
| `speed` | Speaking-rate multiplier, 0.25–4.0 |
| `instruct` | Style instruction, e.g. `"speak warmly"` |

You can change settings at runtime with Pipecat's `TTSUpdateSettingsFrame` / `STTUpdateSettingsFrame`. Partial constructor settings are merged over `voice_id` and `language` defaults.

### Constructor parameters (both services)

| Parameter | Default | Meaning |
| --- | --- | --- |
| `api_key` | `FONADALABS_API_KEY` | API key |
| `language` | `Language.EN` | Language |
| `voice_id` (TTS only) | `FONADALABS_VOICE_ID` | Voice to speak with |
| `max_retries` | `2` | Retries for rate limits (429) and transient upstream errors (502/503/504/network) |
| `request_timeout` | 30 s (STT), 60 s (TTS) | Total time per request |
| `aiohttp_session` | created internally | Share an existing `aiohttp.ClientSession` |
| `base_url` | `https://api.fonada.ai` | API base URL |

### Error handling

- Failures push a non-fatal `ErrorFrame`, so your app can react (for example by speaking an apology).
- Rate limits and transient upstream errors are retried with backoff, honouring `Retry-After`.
  A 429 for used-up credits (`credits_exhausted`) is reported at once.
- STT pushes no frame when a successful response has an empty transcript.
- TTS retries only before any audio has been played, so a reply is never heard twice.
- The streaming TTS request uses multipart fields, including `model=klone_v3_flash`.

## Examples

Copy `env.example` to `.env` and fill it in.

**Primary example — full voice agent:** start here for an end-to-end user experience. It lets you
choose a language and voice, speak through the browser microphone, interrupt the agent, and hear
streamed FonadaLabs TTS audio. Select **General assistant**, **Customer support**, or **Language
practice** before connecting to try different conversation patterns:

```bash
python examples/voice-agent/server.py
# open http://localhost:7860
```

See [USE_CASES.md](USE_CASES.md) for voice search, dictation, contact-center, TTS-only, and
production deployment patterns.

**Foundational example:** an ASR-only microphone pipeline on Pipecat's development runner. Set
`FONADALABS_API_KEY`, connect at the URL below, and speak. Final transcripts and service errors
appear in the terminal. Microphone audio flows continuously into Pipecat, but FonadaLabs Kapture 3.1
transcribes each completed VAD segment by HTTP upload. It does not provide interim transcripts;
the example shows where `InterimTranscriptionFrame` would be handled if a streaming STT service
were substituted.

```bash
python examples/foundational.py
# open http://localhost:7860
```

**Voice agent details:** the complete agent has its own web page. It lets you pick a language and voice, and
shows a live transcript and per-service latency. It also adds noise suppression (RNNoise),
voice-activity barge-in that cancels the current answer, and spoken apologies on errors.
It logs every session to `examples/voice-agent/logs/`. FonadaLabs STT transcribes completed
VAD-delimited audio segments, so the new answer starts after the user pauses and transcription
returns; it cannot show word-by-word interim ASR from this endpoint.

```bash
python examples/voice-agent/server.py                  # http://localhost:7860
python examples/voice-agent/server.py --host 0.0.0.0 --https   # from another computer
```

Browsers only allow the microphone on `localhost` or HTTPS. With `--https` the page uses a
self-signed certificate; accept the browser warning once.

Voice agent settings (`.env`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `FONADALABS_AGENT_LLM` | `google` | `google` (needs `GOOGLE_API_KEY`) or `openai` (needs `OPENAI_API_KEY`) |
| `FONADALABS_AGENT_LLM_MODEL` | service default | LLM model, e.g. `gemini-3.5-flash-lite` |
| `FONADALABS_LANGUAGE` / `FONADALABS_VOICE_ID` | `en` / first voice | Preselected language and voice |
| `FONADALABS_AGENT_NOISE_FILTER` | `1` | RNNoise on the microphone |
| `FONADALABS_AGENT_PROMPT` / `FONADALABS_AGENT_GREETING` | built in | System prompt and opening instruction |

## Development

```bash
uv venv && uv pip install -e ".[examples]" --group dev
uv run pytest        # tests use a local fake API: no key, no credits
uv run ruff check && uv run ruff format --check
```

## License

BSD 2-Clause, see [LICENSE](LICENSE).
