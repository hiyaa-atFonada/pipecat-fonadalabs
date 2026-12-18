"""A fake FonadaLabs API served locally, so tests need no key and cost no credits."""

from collections.abc import Callable

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

import pipecat_fonadalabs._common as common


class FakeAPI:
    """Replays queued responses per path and records the requests it receives."""

    def __init__(self):
        self.responses: dict[str, list[Callable[[web.Request], web.StreamResponse]]] = {}
        self.requests: list[tuple[str, dict, dict]] = []

    def queue(self, path: str, *handlers):
        self.responses.setdefault(path, []).extend(handlers)

    async def handle(self, request: web.Request) -> web.StreamResponse:
        form = dict(await request.post()) if request.method == "POST" else {}
        self.requests.append((request.path, form, dict(request.headers)))
        handlers = self.responses.get(request.path) or []
        if not handlers:
            return web.json_response({"detail": "unexpected request"}, status=500)
        handler = handlers.pop(0) if len(handlers) > 1 else handlers[0]
        result = handler(request)
        if hasattr(result, "__await__"):
            result = await result
        return result


@pytest.fixture
async def fake_api():
    api = FakeAPI()
    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", api.handle)
    server = TestServer(app)
    await server.start_server()
    api.base_url = str(server.make_url("")).rstrip("/")
    yield api
    await server.close()


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(common, "retry_delay", lambda attempt, retry_after: 0.0)


def json_response(status: int, body: dict) -> Callable:
    return lambda request: web.json_response(body, status=status)
