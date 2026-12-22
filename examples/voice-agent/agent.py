"""The voice agent pipeline: FonadaLabs STT → LLM → FonadaLabs TTS over SmallWebRTC."""

import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from scenarios import SCENARIOS

from pipecat_fonadalabs import FonadaLabsSTTService, FonadaLabsTTSService

Emit = Callable[..., None]

LLM_KEY_VARS = {"google": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}
LLM_NAMES = {"google": "Google Gemini", "openai": "OpenAI"}
DEFAULT_PROMPT = (
    "You are a friendly, concise voice assistant powered by FonadaLabs speech. "
    "Reply in plain spoken sentences, usually one or two. No markdown, lists or emojis."
)
DEFAULT_GREETING = "Greet the user briefly and ask how you can help."
APOLOGY_COOLDOWN_S = 15.0


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


@dataclass
class AgentConfig:
    """Agent settings read from the environment."""

    api_key: str
    default_language: str
    default_voice_id: str | None
    llm_provider: str
    llm_key: str
    llm_model: str
    prompt: str
    greeting: str
    noise_filter: bool

    @property
    def llm_label(self) -> str:
        """Human-readable LLM name for the page."""
        name = LLM_NAMES[self.llm_provider]
        return f"{name} ({self.llm_model})" if self.llm_model else name

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Read the configuration, exiting with a clear message if something is missing."""
        provider = os.getenv("FONADALABS_AGENT_LLM", "google").strip().lower()
        if provider not in LLM_KEY_VARS:
            raise SystemExit(f"FONADALABS_AGENT_LLM must be one of {sorted(LLM_KEY_VARS)}")
        missing = [k for k in ("FONADALABS_API_KEY", LLM_KEY_VARS[provider]) if not os.getenv(k)]
        if missing:
            raise SystemExit(f"Missing in .env: {', '.join(missing)}")
        return cls(
            api_key=os.environ["FONADALABS_API_KEY"],
            default_language=os.getenv("FONADALABS_LANGUAGE", "en"),
            default_voice_id=os.getenv("FONADALABS_VOICE_ID") or None,
            llm_provider=provider,
            llm_key=os.environ[LLM_KEY_VARS[provider]],
            llm_model=os.getenv("FONADALABS_AGENT_LLM_MODEL", ""),
            prompt=os.getenv("FONADALABS_AGENT_PROMPT", DEFAULT_PROMPT),
            greeting=os.getenv("FONADALABS_AGENT_GREETING", DEFAULT_GREETING),
            noise_filter=_flag("FONADALABS_AGENT_NOISE_FILTER", "1"),
        )


def make_llm(cfg: AgentConfig, system_instruction: str):
    """Create the configured LLM service."""
    if cfg.llm_provider == "openai":
        from pipecat.services.openai.llm import OpenAILLMService

        settings = OpenAILLMService.Settings(system_instruction=system_instruction)
        if cfg.llm_model:
            settings.model = cfg.llm_model
        return OpenAILLMService(api_key=cfg.llm_key, settings=settings)

    from pipecat.services.google.llm import GoogleLLMService

    # Voice replies are short; model "thinking" only delays the first word.
    thinking = {"thinking_budget": 0} if "2.5" in cfg.llm_model else {"thinking_level": "minimal"}
    settings = GoogleLLMService.Settings(
        system_instruction=system_instruction,
        thinking=GoogleLLMService.ThinkingConfig(**thinking),
    )
    if cfg.llm_model:
        settings.model = cfg.llm_model
    return GoogleLLMService(api_key=cfg.llm_key, settings=settings)


def make_noise_filter(enabled: bool):
    """RNNoise denoiser for the microphone, applied before VAD and STT."""
    if not enabled:
        return None
    try:
        from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter

        return RNNoiseFilter()
    except Exception as exc:  # pyrnnoise not installed
        logger.warning(f"Noise filter disabled: {exc}")
        return None


def make_turn_strategies() -> UserTurnStrategies:
    """Interrupt on speech onset and answer once the new utterance is transcribed."""
    return UserTurnStrategies(
        start=[VADUserTurnStartStrategy(enable_interruptions=True)],
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.2)],
    )


def apology_for(message: str) -> str:
    """A short spoken apology matching an error message."""
    low = message.lower()
    if "credits" in low:
        return "Sorry, the speech service is out of credits right now."
    if "quota" in low or "resource_exhausted" in low:
        return "Sorry, my language model has run out of quota for now."
    if "429" in low or "rate" in low:
        return "Sorry, I'm being rate limited. Please give me a few seconds and try again."
    return "Sorry, I had trouble with that. Could you say it again?"


class AgentObserver(BaseObserver):
    """Reports speaking state, latency, service timings and errors to the page and the log."""

    WATCHED = (
        ErrorFrame,
        MetricsFrame,
        UserStartedSpeakingFrame,
        UserStoppedSpeakingFrame,
        BotStartedSpeakingFrame,
        BotStoppedSpeakingFrame,
        InterimTranscriptionFrame,
        TranscriptionFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
    )

    def __init__(self, emit: Emit, on_error: Callable[[str, str], Awaitable[None]]):
        super().__init__()
        self._emit = emit
        self._on_error = on_error
        self._seen: set[int] = set()
        self._user_stopped_at: float | None = None
        self._mic_peak = 0.0
        self._mic_logged_at = time.monotonic()

    def _track_mic_level(self, frame: InputAudioRawFrame):
        """Log the microphone's peak level (after noise filtering) every 2 s.

        Lets a "the agent doesn't hear me" report be told apart from a too-quiet mic.
        """
        samples = np.frombuffer(frame.audio, dtype=np.int16)
        if samples.size:
            self._mic_peak = max(self._mic_peak, float(np.abs(samples).max()) / 32768)
        now = time.monotonic()
        if now - self._mic_logged_at >= 2.0:
            dbfs = 20 * np.log10(self._mic_peak) if self._mic_peak > 0 else -120.0
            logger.debug(f"[mic] peak {dbfs:.0f} dBFS over the last 2 s")
            self._emit("mic", dbfs=round(dbfs))
            self._mic_peak = 0.0
            self._mic_logged_at = now

    def _first_sighting(self, frame: Frame) -> bool:
        if frame.id in self._seen:
            return False
        if len(self._seen) > 5000:
            self._seen.clear()
        self._seen.add(frame.id)
        return True

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if isinstance(frame, InputAudioRawFrame):
            self._track_mic_level(frame)
            return
        if not isinstance(frame, self.WATCHED) or not self._first_sighting(frame):
            return
        if isinstance(frame, UserStartedSpeakingFrame):
            self._emit("state", who="user", speaking=True)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_stopped_at = time.monotonic()
            self._emit("state", who="user", speaking=False)
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._emit("state", who="bot", speaking=True)
            if self._user_stopped_at is not None:
                latency = time.monotonic() - self._user_stopped_at
                self._user_stopped_at = None
                logger.info(f"[latency] user stopped -> bot audio: {latency:.2f}s")
                self._emit("latency", seconds=round(latency, 2))
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._emit("state", who="bot", speaking=False)
        elif isinstance(frame, InterimTranscriptionFrame):
            self._emit("user_interim", text=frame.text)
        elif isinstance(frame, TranscriptionFrame):
            self._emit("transcript", role="user", text=frame.text)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._emit("bot_start")
        elif isinstance(frame, LLMTextFrame):
            self._emit("bot_delta", text=frame.text)
        elif isinstance(frame, MetricsFrame):
            for m in frame.data:
                if isinstance(m, (TTFBMetricsData, ProcessingMetricsData)) and m.value:
                    metric = "ttfb" if isinstance(m, TTFBMetricsData) else "processing"
                    self._emit(
                        "metric", processor=m.processor, metric=metric, seconds=round(m.value, 3)
                    )
        elif isinstance(frame, ErrorFrame):
            source = getattr(frame.processor, "name", None) or str(data.source)
            logger.error(f"[error] {source}: {frame.error}")
            self._emit("error", source=source, message=frame.error, fatal=frame.fatal)
            await self._on_error(source, frame.error)


async def run_session(
    connection: SmallWebRTCConnection,
    cfg: AgentConfig,
    *,
    language: str,
    language_name: str,
    voice_id: str,
    emit: Emit,
    scenario_id: str = "assistant",
) -> None:
    """Run one conversation over an established WebRTC connection."""
    scenario = SCENARIOS[scenario_id]
    logger.info(f"[session] language={language} voice={voice_id} scenario={scenario_id}")
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_filter=make_noise_filter(cfg.noise_filter),
        ),
    )
    stt = FonadaLabsSTTService(api_key=cfg.api_key, language=language)
    tts = FonadaLabsTTSService(api_key=cfg.api_key, voice_id=voice_id, language=language)
    llm = make_llm(cfg, f"{cfg.prompt} {scenario.prompt} Always reply in {language_name}.")

    context = LLMContext()
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(start_secs=0.1, stop_secs=0.35)),
            user_turn_strategies=make_turn_strategies(),
        ),
    )

    worker: PipelineWorker | None = None
    last_apology = 0.0

    async def on_error(source: str, message: str):
        # STT and LLM failures get a short spoken apology so the user isn't left in
        # silence; TTS failures can't be spoken and only show on the page.
        nonlocal last_apology
        if "TTS" in source or worker is None:
            return
        now = time.monotonic()
        if now - last_apology < APOLOGY_COOLDOWN_S:
            return
        last_apology = now
        await worker.queue_frames([TTSSpeakFrame(apology_for(message), append_to_context=False)])

    worker = PipelineWorker(
        Pipeline([transport.input(), stt, user_agg, llm, tts, transport.output(), assistant_agg]),
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=[AgentObserver(emit, on_error)],
        idle_timeout_secs=300,
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    @user_agg.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        if message.content:
            logger.info(f"[user] {message.content}")

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator, message):
        if message.content:
            logger.info(f"[bot] {message.content}")
            emit("bot_final", text=message.content)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("[session] client connected")
        emit("status", status="connected")
        greeting = cfg.greeting if cfg.greeting != DEFAULT_GREETING else scenario.greeting
        context.add_message({"role": "developer", "content": greeting})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("[session] client disconnected")
        await runner.cancel()

    try:
        await runner.run()
    except Exception as exc:
        logger.exception(f"[session] crashed: {exc}")
        emit("error", source="agent", message=str(exc), fatal=True)
    finally:
        logger.info("[session] ended")
        emit("status", status="ended")
