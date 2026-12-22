"""FonadaLabs voice agent: a web page where you pick a language and voice and talk.

    python examples/voice-agent/server.py [--host 0.0.0.0] [--port 7860] [--https]

Browsers only allow the microphone on localhost or HTTPS. From another computer,
use an SSH tunnel or ``--https`` (self-signed certificate).

Every run writes a full log to examples/voice-agent/logs/.
"""

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

HERE = Path(__file__).resolve().parent
load_dotenv()

LOG_FILE = HERE / "logs" / f"agent-{datetime.now():%Y%m%d-%H%M%S}.log"
LOG_FILE.parent.mkdir(exist_ok=True)
logger.remove()
logger.add(sys.stderr, level=os.getenv("FONADALABS_AGENT_LOG_LEVEL", "INFO"))
logger.add(LOG_FILE, level="DEBUG", enqueue=True)

import uvicorn  # noqa: E402
from agent import AgentConfig, run_session  # noqa: E402
from fastapi import BackgroundTasks, FastAPI, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection  # noqa: E402
from pipecat.transports.smallwebrtc.request_handler import (  # noqa: E402
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from scenarios import SCENARIOS  # noqa: E402

from pipecat_fonadalabs import FonadaLabsCatalog, fetch_catalog  # noqa: E402

CATALOG_TTL_S = 600


class CatalogCache:
    """The FonadaLabs voice catalog, refreshed every ``CATALOG_TTL_S`` seconds."""

    def __init__(self):
        self._catalog: FonadaLabsCatalog | None = None
        self._fetched_at = 0.0
        self._lock = asyncio.Lock()

    async def get(self) -> FonadaLabsCatalog:
        async with self._lock:
            if self._catalog is None or time.time() - self._fetched_at > CATALOG_TTL_S:
                try:
                    self._catalog = await fetch_catalog()
                    self._fetched_at = time.time()
                except Exception as exc:
                    if self._catalog is None:
                        raise
                    logger.warning(f"Catalog refresh failed, using the cached one: {exc}")
            return self._catalog


class EventHub:
    """Per-session event queues streamed to the page with Server-Sent Events."""

    def __init__(self):
        self._queues: dict[str, asyncio.Queue] = {}

    def emitter(self, session: str):
        def emit(kind: str, **data):
            queue = self._queues.get(session)
            if queue is not None:
                queue.put_nowait({"type": kind, "t": time.time(), **data})

        return emit

    async def stream(self, session: str, request: Request):
        queue: asyncio.Queue = asyncio.Queue()
        self._queues[session] = queue
        try:
            yield "retry: 2000\n\n"
            while not await request.is_disconnected():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                    yield f"data: {json.dumps(event)}\n\n"
                except TimeoutError:
                    yield ": ping\n\n"
        finally:
            if self._queues.get(session) is queue:
                del self._queues[session]


def choose_voice(
    catalog: FonadaLabsCatalog, cfg: AgentConfig, language: str | None, voice_id: str | None
) -> tuple[str, str, str]:
    """Validate the page's choice and fill in defaults.

    Returns:
        ``(language_code, language_name, voice_id)``.

    Raises:
        ValueError: If the language or voice can't be used.
    """
    languages = catalog.voice_agent_languages()
    language = language or cfg.default_language
    if language not in languages:
        raise ValueError(f"Language {language!r} isn't supported for the voice agent")
    voices = {v.id for v in catalog.voices(language)}
    if voice_id and voice_id not in voices:
        raise ValueError(f"Voice {voice_id!r} isn't available for {languages[language]}")
    if not voice_id:
        voice_id = cfg.default_voice_id if cfg.default_voice_id in voices else None
    voice_id = voice_id or catalog.voices(language)[0].id
    return language, languages[language], voice_id


def build_app(cfg: AgentConfig, host: str) -> FastAPI:
    """Create the web app."""
    webrtc = SmallWebRTCRequestHandler(host=host)
    catalog = CatalogCache()
    hub = EventHub()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        await webrtc.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/static/fonadalabs.png")
    async def logo():
        return FileResponse(HERE / "static" / "fonadalabs.png", media_type="image/png")

    @app.get("/api/info")
    async def info():
        return {
            "stt": "FonadaLabs Kapture 3.1",
            "llm": cfg.llm_label,
            "tts": "FonadaLabs Klone v3 Flash",
            "default_language": cfg.default_language,
            "default_voice_id": cfg.default_voice_id,
            "log_file": str(LOG_FILE),
            "scenarios": [
                {"id": key, "name": item.name, "description": item.description}
                for key, item in SCENARIOS.items()
            ],
        }

    @app.get("/api/catalog")
    async def get_catalog():
        try:
            cat = await catalog.get()
        except Exception as exc:
            return JSONResponse({"error": f"Couldn't load the voice catalog: {exc}"}, 502)
        return {
            "languages": [
                {
                    "code": code,
                    "name": name,
                    "voices": [{"id": v.id, "name": v.name} for v in cat.voices(code)],
                }
                for code, name in sorted(cat.voice_agent_languages().items(), key=lambda x: x[1])
            ]
        }

    @app.get("/api/events")
    async def events(session: str, request: Request):
        return StreamingResponse(hub.stream(session, request), media_type="text/event-stream")

    @app.post("/api/offer")
    async def offer(body: dict, background_tasks: BackgroundTasks):
        data = body.get("request_data") or {}
        session = str(data.get("session") or uuid.uuid4())
        try:
            scenario_id = data.get("scenario", "assistant")
            if scenario_id not in SCENARIOS:
                raise ValueError("Unknown demo scenario")
            requested_language = data.get("language") or cfg.default_language
            requested_voice = data.get("voice_id") or cfg.default_voice_id
            # Use configured defaults immediately. Catalog validation remains available
            # for picker selections, while a cold catalog request cannot delay startup.
            if requested_voice and requested_language == cfg.default_language:
                language, language_name, voice_id = (
                    requested_language,
                    requested_language,
                    requested_voice,
                )
            else:
                language, language_name, voice_id = choose_voice(
                    await asyncio.wait_for(catalog.get(), timeout=5),
                    cfg,
                    requested_language,
                    requested_voice,
                )
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, 400)

        async def on_connection(connection: SmallWebRTCConnection):
            background_tasks.add_task(
                run_session,
                connection,
                cfg,
                language=language,
                language_name=language_name,
                voice_id=voice_id,
                scenario_id=scenario_id,
                emit=hub.emitter(session),
            )

        try:
            return await webrtc.handle_web_request(
                request=SmallWebRTCRequest.from_dict(body), webrtc_connection_callback=on_connection
            )
        except Exception as exc:
            logger.exception(f"offer failed: {exc}")
            return JSONResponse({"error": str(exc)}, 500)

    @app.patch("/api/offer")
    async def ice(body: dict):
        await webrtc.handle_patch_request(SmallWebRTCPatchRequest(**body))
        return {"status": "ok"}

    return app


def self_signed_cert() -> dict:
    """Create (once) a self-signed certificate in certs/ and return uvicorn's SSL options."""
    cert_dir = HERE / "certs"
    cert_dir.mkdir(exist_ok=True)
    key, cert = cert_dir / "key.pem", cert_dir / "cert.pem"
    if not (key.exists() and cert.exists()):
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365",
             "-keyout", str(key), "-out", str(cert), "-subj", "/CN=fonadalabs-voice-agent"],
            check=True,
            capture_output=True,
        )  # fmt: skip
    return {"ssl_keyfile": str(key), "ssl_certfile": str(cert)}


def public_address(host: str) -> str:
    """The address to print for opening the page."""
    if host not in ("0.0.0.0", "::"):
        return host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
    except OSError:
        return "<this machine's IP>"


def main():
    parser = argparse.ArgumentParser(description="FonadaLabs voice agent")
    parser.add_argument("--host", default=os.getenv("FONADALABS_AGENT_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("FONADALABS_AGENT_PORT", "7860")))
    parser.add_argument(
        "--https", action="store_true", help="serve over HTTPS with a self-signed certificate"
    )
    args = parser.parse_args()
    cfg = AgentConfig.from_env()
    scheme = "https" if args.https else "http"
    logger.info(f"FonadaLabs voice agent: open {scheme}://{public_address(args.host)}:{args.port}/")
    logger.info(f"LLM: {cfg.llm_label} | log: {LOG_FILE}")
    ssl = self_signed_cert() if args.https else {}
    uvicorn.run(build_app(cfg, args.host), host=args.host, port=args.port, log_config=None, **ssl)


if __name__ == "__main__":
    main()
