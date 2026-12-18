"""FonadaLabs ASR in a Pipecat microphone pipeline.

Set FONADALABS_API_KEY in your environment or .env, then run:

    python examples/foundational.py

Open http://localhost:7860, connect the microphone, and speak. Pipecat streams
microphone audio into the pipeline; Silero VAD delimits utterances. FonadaLabs
uploads each completed utterance and returns a final transcript. The current
ASR endpoint does not send partial text, so interim frames are handled here
for compatibility but are not emitted by FonadaLabsSTTService today.
"""

import os

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import ErrorFrame, Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_fonadalabs import FonadaLabsSTTService

load_dotenv()

transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True),
}


class TranscriptPrinter(FrameProcessor):
    """Display ASR frames and service errors without stopping the microphone."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterimTranscriptionFrame):
            logger.info(f"[interim] {frame.text}")
        elif isinstance(frame, TranscriptionFrame):
            logger.info(f"[final] {frame.text}")
        elif isinstance(frame, ErrorFrame):
            logger.error(f"[ASR error] {frame.error}")
        await self.push_frame(frame, direction)


async def bot(runner_args: RunnerArguments):
    api_key = os.getenv("FONADALABS_API_KEY")
    if not api_key:
        raise RuntimeError("Set FONADALABS_API_KEY in the environment or .env")

    transport: BaseTransport = await create_transport(runner_args, transport_params)
    stt = FonadaLabsSTTService(
        api_key=api_key,
        language=os.getenv("FONADALABS_LANGUAGE", "en"),
    )
    user_aggregator, _ = LLMContextAggregatorPair(
        LLMContext(), user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )
    pipeline = Pipeline([transport.input(), stt, TranscriptPrinter(), user_aggregator])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Microphone disconnected")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
