"""The album as a dashboard: served over real HTTP, and fast while a job runs.

`.claude/rules/dashboards.md` asks two things of every dashboard devkit's gateway serves:
an end-to-end test of the page's data over real HTTP, including a page opened before the
data is ready, and a performance test timing every request a page load makes **while the
worker's computation is still running**. The album's worker is its `JobBoard`; here a scan
is held open by a stand-in that blocks until the test releases it.

Both run in the default suite: the server is uvicorn on the test's own event loop, over
this checkout's test schema, with no network and no plan spent.
"""

import asyncio
import importlib.util
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import uvicorn
from sqlalchemy import select

from photolab.annotate import PhotoAnnotation, store_annotation
from photolab.api import actions
from photolab.api.app import build_app
from photolab.api.deps import AppContext
from photolab.library import scan_library
from photolab.models import Photo
from tests.conftest import ANNOTATION, write_photo

ROOT = Path(__file__).resolve().parent.parent

# Vendored and stdlib-only, so it is loaded by path, as `tests/test_e2e.py` loads its script.
_spec = importlib.util.spec_from_file_location(
    "dashboard_tests", ROOT / "scripts" / "hooks" / "dashboard_tests.py"
)
assert _spec is not None
assert _spec.loader is not None
dashboard_tests = importlib.util.module_from_spec(_spec)
sys.modules["dashboard_tests"] = dashboard_tests
_spec.loader.exec_module(dashboard_tests)

STARTUP_SECONDS = 10


async def seed(context: AppContext, count: int) -> list[int]:
    """`count` annotated photos already in the album."""
    for index in range(count):
        write_photo(context.settings, f"{index}.jpg", (index * 40, 60, 100))
    async with context.sessions() as session:
        await scan_library(session, context.settings)
        rows = list((await session.scalars(select(Photo).order_by(Photo.id))).unique())
        for photo in rows:
            store_annotation(photo, PhotoAnnotation.model_validate(ANNOTATION), "m")
        await session.commit()
        return [photo.id for photo in rows]


@pytest.fixture
async def served(context: AppContext) -> AsyncIterator[str]:
    """The album's API on a real port, run on this test's loop so it shares the engine."""
    config = uvicorn.Config(
        build_app(context), host="127.0.0.1", port=0, log_level="warning", lifespan="on"
    )
    server = uvicorn.Server(config)
    serving = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(STARTUP_SECONDS):
            while not server.started:
                if serving.done():
                    serving.result()
                    raise AssertionError("uvicorn stopped before it started")
                await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await serving
        await context.board.wait()


@pytest.fixture
def held_scan(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Every scan the API starts waits for the returned event before doing its work."""
    release = asyncio.Event()

    async def scan(session, settings, progress=None):
        if progress is not None:
            progress(0, 1)
        await release.wait()
        return await scan_library(session, settings, progress)

    monkeypatch.setattr(actions, "scan_library", scan)
    return release


def page_load(base: str, photo_ids: list[int]) -> list[str]:
    """Every request the album's first screen makes (`frontend/src/api/client.ts`)."""
    return [
        f"{base}/api/stats",
        f"{base}/api/photos?limit=60&offset=0",
        f"{base}/api/generations",
        *(f"{base}/api/photos/{photo_id}/thumb" for photo_id in photo_ids),
    ]


@pytest.mark.dashboard_e2e
async def test_the_album_serves_its_page_data_before_and_after_a_scan(
    served: str, context: AppContext, held_scan: asyncio.Event
):
    write_photo(context.settings, "new.jpg")
    async with httpx.AsyncClient(base_url=served) as http:
        assert (await http.post("/api/library/scan")).status_code == 202

        # Opened while the worker is still at it: the cheap part answers, and says so.
        before = (await http.get("/api/stats")).json()
        assert before["photos"] == 0
        assert [(job["name"], job["running"]) for job in before["jobs"]] == [("scan", True)]
        assert (await http.get("/api/photos")).json() == {"total": 0, "items": []}

        held_scan.set()
        async with asyncio.timeout(STARTUP_SECONDS):
            await context.board.wait()
        assert not (await http.get("/api/stats")).json()["jobs"][0]["running"]
        page = (await http.get("/api/photos")).json()
        assert page["total"] == 1
        photo_id = page["items"][0]["id"]
        thumb = await http.get(f"/api/photos/{photo_id}/thumb")
        assert thumb.status_code == 200
        assert thumb.headers["content-type"] == "image/webp"
        assert (await http.get(f"/api/photos/{photo_id}")).json()["id"] == photo_id


@pytest.mark.dashboard_perf
async def test_every_page_load_request_is_within_budget_while_a_scan_runs(
    served: str, context: AppContext, held_scan: asyncio.Event
):
    photo_ids = await seed(context, count=3)
    budget = dashboard_tests.budget_seconds(ROOT)
    async with httpx.AsyncClient(base_url=served) as http:
        assert (await http.post("/api/library/scan")).status_code == 202
        try:
            # `too_slow` blocks; off the loop, so the server on it can answer.
            said = [
                await asyncio.to_thread(dashboard_tests.too_slow, url, budget)
                for url in page_load(served, photo_ids)
            ]
            jobs = (await http.get("/api/stats")).json()["jobs"]
            assert jobs[0]["running"], "the scan finished before the timing did"
        finally:
            held_scan.set()
    assert [line for line in said if line] == []
