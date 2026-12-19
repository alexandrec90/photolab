"""The album, opened on this machine the way devkit's task opens it, end to end.

In both end-to-end tiers (`scripts/e2e.py`, `.claude/rules/local-e2e.md`). It needs the
Docker daemon for Postgres, node for Vite, uv and a `.env`. The `PR Gate`'s `E2E` job has
all of those on ubuntu-latest (`ci_e2e`, `scripts/e2e.py --ci`), so every default-branch
commit shows whether the album opens, scans, serves and stops with its terminal there.
It stays `local` too, because what it was written to catch is Windows: uvicorn's default
loop killing psycopg, a venv's redirector `python.exe`, and a stop that orphans the real
`node` and `python` and leaves them holding the ports. A Windows runner cannot stand in,
since its Docker cannot run the Linux Postgres image `scripts/album.py` starts. It is the
run CLAUDE.md asks for after any change to how the album starts or stops.

`scripts/album.py` is started under a stand-in for the terminal, which is then killed
alone, as closing the terminal does. The album is pointed at spare ports, a library of one
photo in a temporary folder and a database of its own on the album's Postgres, created
for the run and dropped after it, so a run can neither collide with an open album nor
touch the one whose annotations cost money to produce.
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, make_url, text

from tests.conftest import database_url, jpeg_bytes
from tests.test_album_script import SCRIPT, album

pytestmark = [pytest.mark.local, pytest.mark.ci_e2e]

ROOT = Path(__file__).resolve().parent.parent

# A first open on this machine may sync the venv and install the frontend.
READY_SECONDS = 300
# A first start pulls the Postgres image; a wedged Docker engine never answers at all.
# `scripts/e2e.py --measure-postgres-bound` lowers it, so its check need not wait 300s.
POSTGRES_SECONDS = float(os.environ.get("E2E_POSTGRES_SECONDS", "300"))
SCAN_SECONDS = 60
STOP_SECONDS = 60
POLL_SECONDS = 0.5

# What devkit's task runs the album under: the machine's interpreter, not the venv's. On
# Windows a venv's `python.exe` is a redirector that starts the real one as its child, so a
# terminal run under it is two processes: killing the one Popen holds left the real one
# alive, and the album, watching its own parent, never saw its terminal close.
MACHINE_PYTHON = getattr(sys, "_base_executable", sys.executable)

# The terminal devkit's task opens: it starts the album and waits, and nothing else.
TERMINAL = (
    "import subprocess, sys; "
    "album = subprocess.Popen([sys.executable, sys.argv[1], '--no-open']); "
    "open(sys.argv[2], 'w').write(str(album.pid)); "
    "album.wait()"
)


def spare_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def answers(port: int) -> bool:
    """Whether anything accepts a connection on `port`, over either loopback family."""
    try:
        with socket.create_connection(("localhost", port), timeout=1):
            return True
    except OSError:
        return False


def tail(log: Path, lines: int = 60) -> str:
    try:
        text_ = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(no output)"
    return "\n".join(text_.splitlines()[-lines:])


def wait_for(check: Callable[[], bool], seconds: float, what: str, log: Path) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(POLL_SECONDS)
    pytest.fail(f"{what} within {seconds:.0f}s; the album printed:\n{tail(log)}")


def kill_tree(pid: int) -> None:
    """End `pid` and every process it started; it is gone or never was, either way."""
    if sys.platform == "win32":
        subprocess.run(  # noqa: S603 - a pid this test started
            ["taskkill", "/T", "/F", "/PID", str(pid)],  # noqa: S607 - a Windows built-in
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_bounded(
    argv: list[str], *, cwd: Path, timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run `argv` for at most `timeout` seconds, its output in a file, never a pipe.

    `subprocess.run(timeout=...)` kills only the process it started, then reads its pipes
    to the end. On Windows `docker` starts `docker-compose.exe` as a child, which inherits
    the pipes and outlives the kill, so that read waited as long as the child: 505s on a
    300s bound in QA. A file has no end to wait for, and the whole tree is killed.
    """
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out:
        process = subprocess.Popen(  # noqa: S603 - the docker shutil.which found
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=sys.platform != "win32",
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(process.pid)
            process.wait()
            raise
        out.seek(0)
        return subprocess.CompletedProcess(argv, code, out.read(), "")


def start_postgres(
    run: Callable[..., subprocess.CompletedProcess[str]] = run_bounded,
    which: Callable[[str], str | None] = shutil.which,
    seconds: float = POSTGRES_SECONDS,
) -> str:
    """Start the album's Postgres as album.py does; why it did not start, or "" when it did.

    Every way it fails is named, never raised: the nightly run once met a machine whose
    Docker Desktop was mid-reinstall, and the red it sent said only `FileNotFoundError`.
    The wait is bounded because a wedged engine answers nothing, and a `--wait` on it
    held the tier, and this machine, for as long as nobody stopped it.
    """
    docker = which("docker")
    if docker is None:
        return "docker is not on PATH -- is Docker Desktop installed?"
    try:
        started = run(
            [docker, "compose", "up", "--detach", "--wait", "db"], cwd=ROOT, timeout=seconds
        )
    except subprocess.TimeoutExpired:
        return f"docker compose up did not finish within {seconds:.0f}s -- is Docker's engine answering?"
    except OSError as error:
        return f"docker could not run: {error}"
    if started.returncode:
        detail = (started.stderr or started.stdout or "")[-2000:]
        return f"the album's Postgres did not start -- is Docker Desktop running?\n{detail}"
    return ""


@pytest.fixture
def album_database() -> Iterator[str]:
    """A database of the run's own on the album's Postgres, which this starts as album.py does."""
    problem = start_postgres()
    if problem:
        pytest.fail(problem)
    url = make_url(database_url())
    name = f"photolab_e2e_{uuid.uuid4().hex[:12]}"
    admin = create_engine(url, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield url.set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def force_stop(pid: int) -> None:
    """End an album the test could not stop the proper way, and what it started."""
    if sys.platform == "win32":
        subprocess.run(  # noqa: S603 - a pid this test started
            ["taskkill", "/T", "/F", "/PID", str(pid)],  # noqa: S607 - a Windows built-in
            capture_output=True,
            check=False,
        )
    else:
        # The album turns an interrupt into stopping its servers' process groups.
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            pass


@pytest.fixture
def vite_lock() -> Iterator[Path]:
    """A Vite dev lock on the frontend that Vite cannot prove stale, removed after the run.

    `album.py` force-stops Vite, so Vite's exit handler never deletes its lock. Once Windows
    gives that pid to a process whose start time Vite cannot read, the lock reads as live
    and the next album refused to start. The test's own pid, with no start time, is that
    case on every platform.
    """
    frontend = ROOT / "frontend"
    lock = frontend / "node_modules" / ".vite" / "lock" / f"e2e-{uuid.uuid4().hex}.json"
    lock.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "command": "dev",
        "root": frontend.as_posix(),
        "configFile": (frontend / "vite.config.ts").as_posix(),
        "mode": "development",
        "pid": os.getpid(),
        "urls": {"local": ["http://localhost:1/"], "network": []},
    }
    lock.write_text(json.dumps(record), encoding="utf-8")
    try:
        yield lock
    finally:
        lock.unlink(missing_ok=True)


def test_the_album_opens_scans_serves_and_stops_with_its_terminal(
    album_database: str, vite_lock: Path, tmp_path: Path
):
    library = tmp_path / "library"
    library.mkdir()
    original = jpeg_bytes((30, 140, 200), (96, 64))
    (library / "lake.jpg").write_bytes(original)
    data = tmp_path / "data"
    data.mkdir()
    api_port, page_port = spare_port(), spare_port()
    env = os.environ | {
        "DATABASE_URL": album_database,
        "PHOTO_LIBRARY_DIR": str(library),
        "PHOTO_LIBRARY_HOST_DIR": str(library),
        "PHOTOLAB_DATA_DIR": str(data),
        "PHOTOLAB_DATA_HOST_DIR": str(data),
        "APP_HOST_PORT": str(api_port),
        "FRONTEND_HOST_PORT": str(page_port),
    }
    log, pid_file = tmp_path / "album.log", tmp_path / "album.pid"
    with log.open("w", encoding="utf-8") as output:
        terminal = subprocess.Popen(  # noqa: S603 - this test's own constants, not input
            [MACHINE_PYTHON, "-c", TERMINAL, str(SCRIPT), str(pid_file)],
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    album_pid = 0
    gone = threading.Event()

    def watch() -> None:
        album.wait_for_exit(album_pid)
        gone.set()

    try:
        wait_for(pid_file.is_file, 30, "the album did not start", log)
        album_pid = int(pid_file.read_text(encoding="utf-8"))
        threading.Thread(target=watch, daemon=True).start()
        page = f"http://localhost:{page_port}"
        with httpx.Client(base_url=page, timeout=10) as http:

            def ready() -> bool:
                if gone.is_set():
                    pytest.fail(f"the album exited before it was up:\n{tail(log)}")
                try:
                    return http.get("/api/stats").status_code == 200
                except httpx.HTTPError:
                    return False

            # Through Vite's proxy, so both servers and the migrations are up.
            wait_for(ready, READY_SECONDS, f"{page}/api/stats did not answer", log)
            shell = http.get("/")
            assert shell.status_code == 200
            assert '<div id="root">' in shell.text

            assert http.post("/api/library/scan").status_code == 202
            wait_for(
                lambda: http.get("/api/photos").json()["total"] == 1,
                SCAN_SECONDS,
                "the scan did not list the library's one photo",
                log,
            )
            (photo,) = http.get("/api/photos").json()["items"]
            image = http.get(f"/api/photos/{photo['id']}/image")
            assert image.status_code == 200
            assert image.content == original
            thumb = http.get(f"/api/photos/{photo['id']}/thumb")
            assert thumb.status_code == 200
            assert thumb.headers["content-type"] == "image/webp"

        # Closing the terminal ends it alone: Windows does not kill a child with its parent.
        terminal.kill()
        terminal.wait()
        if not gone.wait(STOP_SECONDS):
            pytest.fail(f"the album outlived its terminal by {STOP_SECONDS}s:\n{tail(log)}")
        wait_for(
            lambda: not answers(api_port) and not answers(page_port),
            10,
            f"a server still holds port {api_port} or {page_port} after the album stopped",
            log,
        )
    finally:
        if terminal.poll() is None:
            terminal.kill()
            terminal.wait()
        # Never once it has gone: its pid may since be someone else's.
        if album_pid and not gone.is_set():
            force_stop(album_pid)
