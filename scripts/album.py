#!/usr/bin/env python3
"""Open the album: Postgres in Docker, the rest on this machine, until the terminal closes.

The entrypoint for devkit's "Photolab: Open Album" task, and just as good by hand:

    python scripts/album.py [--no-open] [--port N]

It is also photolab's dashboard in devkit's `devkit-dashboards` gateway
(`scripts/dashboards.py` there, registered in its `projects.toml`): the gateway holds
`FRONTEND_HOST_PORT`, runs this with `--no-open --port <free port>` on the first request
and kills the tree after half an hour idle. While it holds the port, a run by hand fails
on Vite's `strictPort`; open the gateway's page instead.

Not all in Docker, because the `codex` and `claude` commands and their logins are out here,
and AI images and subscription annotation both need them. A run here also has the machine's
whole memory, which the sharper cut-out model needs.

Three things follow from how devkit's dispatcher runs a task, the same three as ibkr_trader's
`ui-task.py`:

  - **Stdlib only.** It starts under the machine's `python`, not the project's, so nothing
    installed can be imported here. The servers get the project's interpreter through `uv`.
  - **Close the terminal to stop it.** `log-wrap.py` starts this with no console, so Ctrl+C
    never arrives, and closing the terminal ends only `log-wrap.py`: Windows does not kill a
    child with its parent. So this watches the process that launched it, and stops with it.
    Run by hand, that process is your shell, and Ctrl+C works too.
  - **The whole tree stops.** See `stop_tree`.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

_DEFAULT_API_PORT = "8007"
_DEFAULT_FRONTEND_PORT = "5180"

# Where a `.venv` waits while its replacement is built. devkit's `venv_pin.py`, which does the
# same before the nightly tier, uses this folder too.
REPLACED_VENV = Path("logs") / "replaced-venv"

# A first run downloads Python packages and may install the frontend.
_READY_TIMEOUT_SECONDS = 180
_POLL_SECONDS = 0.5

# How long a stopping server gets to finish before it is killed, and how often that is checked.
_STOP_GRACE_SECONDS = 5.0
_STOP_POLL_SECONDS = 0.02

# Windows: the right to wait on a process, and "wait forever".
_SYNCHRONIZE = 0x0010_0000
_INFINITE = 0xFFFF_FFFF


def read_dotenv(text: str) -> dict[str, str]:
    """`KEY=value` lines, which is all `.env` holds. Here, not python-dotenv: see the top."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and not key.startswith("#"):
            found[key.strip()] = value.strip().strip("\"'")
    return found


def settings_file(root: Path) -> Path:
    """`.env`, else the committed `.env.example`, whose defaults run an album with no photos.

    Read in place, never copied: every server gets its values through the environment, and
    a copy would look like choices someone made. Without this the dashboard on a PC nobody
    had set up answered 503, where it can say what is missing instead.
    """
    dotenv = root / ".env"
    return dotenv if dotenv.is_file() else root / ".env.example"


def build_environment(
    dotenv: dict[str, str], inherited: dict[str, str], frontend_port: int | None = None
) -> dict[str, str]:
    """`.env` under the process's own environment, plus what wires the two servers together.

    `frontend_port` is `--port`, which wins over both: devkit's dashboard gateway holds
    `FRONTEND_HOST_PORT` itself and hands this script a free port to serve Vite on.
    """
    merged = dotenv | inherited
    api_port = merged.get("APP_HOST_PORT", _DEFAULT_API_PORT)
    merged["API_PROXY_TARGET"] = f"http://127.0.0.1:{api_port}"
    if frontend_port is not None:
        merged["VITE_PORT"] = str(frontend_port)
    else:
        merged["VITE_PORT"] = merged.get("FRONTEND_HOST_PORT", _DEFAULT_FRONTEND_PORT)
    return merged


def python_prefix(uv: str | None, root: Path = ROOT) -> list[str]:
    """What runs the project's Python. `uv run` also builds a `.venv` a fresh checkout lacks."""
    if uv:
        return [uv, "run", "python"]
    folder = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    candidate = root / ".venv" / folder
    return [str(candidate)] if candidate.is_file() else [sys.executable]


def pinned_python(root: Path) -> str:
    """`[python] version` in `.devkit.toml`, or "" where nothing pins one."""
    try:
        manifest = tomllib.loads((root / ".devkit.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    return str(manifest.get("python", {}).get("version", ""))


def venv_version(root: Path) -> str:
    """The Python the checkout's `.venv` was built on, or "" without one that says."""
    try:
        text = (root / ".venv" / "pyvenv.cfg").read_text(encoding="utf-8")
    except OSError:
        return ""
    found = re.search(r"^version(?:_info)?\s*=\s*(\d+(?:\.\d+)*)", text, re.MULTILINE)
    return found[1] if found else ""


def on_pin(version: str, pin: str) -> bool:
    """Whether `version` is the pinned one, as far as the pin says: 3.14.2 is on 3.14."""
    return f"{version}.".startswith(f"{pin}.")


def venv_in_use(venv: Path) -> bool:
    """Whether a program runs from `venv`: Windows refuses to open one for writing."""
    for python in venv.glob("Scripts/python*.exe"):
        try:
            with python.open("r+b"):
                pass
        except OSError:
            return True
    return False


def ready_python(
    uv: str | None, root: Path, env: dict[str, str], run: Callable[..., Any] = subprocess.run
) -> list[str]:
    """`python_prefix` on the project's pinned Python, its `.venv` rebuilt if the pin moved.

    `uv run` alone keeps any `.venv` that `requires-python` allows, and that is a floor: the
    dashboard's PC went on serving the album on 3.12 after the project moved to 3.14.

    The old `.venv` is set aside whole rather than left to uv, which deletes it in place and
    on Windows stops half way at a file in use. It goes back if the new one cannot be built
    (no network, say): an album on the old Python beats no album.
    """
    prefix, pin = python_prefix(uv, root), pinned_python(root)
    if not uv or not pin:
        return prefix
    pinned = [uv, "run", "--python", pin, "python"]
    built = venv_version(root)
    if not built or on_pin(built, pin):
        return pinned
    venv, aside = root / ".venv", root / REPLACED_VENV
    try:
        if venv_in_use(venv):
            raise PermissionError
        aside.parent.mkdir(exist_ok=True)
        if aside.exists():
            shutil.rmtree(aside)
        venv.rename(aside)
    except OSError:
        print(f"[album] .venv is in use, so still on Python {built}, not {pin}", flush=True)
        return prefix
    print(f"[album] rebuilding .venv on Python {pin}, from {built}", flush=True)
    # Every extra, as README's `uv sync --all-extras` built the one this replaces.
    command = [uv, "run", "--python", pin, "--all-extras", "python", "-V"]
    if run(command, cwd=root, env=env, check=False).returncode:
        shutil.rmtree(venv, ignore_errors=True)
        aside.rename(venv)
        print(f"[album] could not build it, so still on Python {built}", flush=True)
        return prefix
    shutil.rmtree(aside, ignore_errors=True)
    return pinned


def main_checkout(root: Path) -> Path:
    """The checkout `root` hangs off, itself unless it is a worktree: the album's own."""
    found = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(found.stdout.strip()).resolve().parent


def album_servers(root: Path) -> int:
    """How many album servers run from `root`'s own `.venv` now (Windows)."""
    query = (
        "@(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
        "$_.ExecutablePath.StartsWith($env:ALBUM_VENV, 'OrdinalIgnoreCase') -and "
        "$_.CommandLine -match '-m photolab serve' }).Count"
    )
    found = subprocess.run(
        ["powershell", "-NoProfile", "-Command", query],
        env=os.environ | {"ALBUM_VENV": f"{root / '.venv'}{os.sep}"},
        capture_output=True,
        text=True,
        check=True,
    )
    return int(found.stdout)


def measure_python(root: Path, servers: Callable[[Path], int] = album_servers) -> list[str]:
    """What `checks/album-runs-pinned-python.toml` measures. A server cannot outlive its
    `.venv` (`venv_in_use`), so the version that one was built on is the server's too."""
    right = on_pin(venv_version(root), pinned_python(root))
    return [f"on_pin = {int(right)}", f"serving_off_pin = {0 if right else servers(root)}"]


def setup_commands(python: list[str], npm: str, has_node_modules: bool) -> list[list[str]]:
    """What must finish before the servers start."""
    commands = [
        ["docker", "compose", "up", "--detach", "--wait", "db"],
        [*python, "-m", "alembic", "upgrade", "head"],
    ]
    if not has_node_modules:
        commands.append([npm, "--prefix", "frontend", "install", "--no-audit", "--no-fund"])
    return commands


def server_commands(
    python: list[str], node: str, env: dict[str, str]
) -> list[tuple[list[str], Path]]:
    """Each server and where it runs. Vite goes straight to node, with no npm above it.

    `--bypass-lock`, because `stop_tree` ends Vite by force, so Vite's exit handler never
    deletes its lock under `node_modules/.vite/lock`. Once Windows reuses that pid for a
    process whose start time Vite cannot read, the orphan reads as live and every later
    album refused to start. The album is on its own port, and `strictPort` already refuses
    a collision, so the lock guarded nothing here.
    """
    port = env.get("APP_HOST_PORT", _DEFAULT_API_PORT)
    return [
        ([*python, "-m", "photolab", "serve", "--port", port], ROOT),
        ([node, "node_modules/vite/bin/vite.js", "--bypass-lock"], ROOT / "frontend"),
    ]


if sys.platform != "win32":

    def _signal_group(group: int, signum: int) -> bool:
        """Send `signum` to a process group: False if nothing is left. Signal 0 only asks."""
        try:
            os.killpg(group, signum)
        except ProcessLookupError:
            return False
        return True


def stop_tree(server: subprocess.Popen[Any], grace: float = _STOP_GRACE_SECONDS) -> None:
    """End a server and whatever it started, and return once they have gone.

    What Popen holds may only be a parent: on Windows `node` can be nvm's shim and a venv's
    `python` is a redirector, and `uv` is another layer everywhere. Ending that alone leaves
    the real server holding its port. So Windows ends the tree, and elsewhere `run_servers`
    gives each server a session of its own, whose process group this signals: first politely,
    then, for whatever is left after `grace` seconds, not.
    """
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(server.pid)],
            capture_output=True,
            check=False,
        )
    else:
        for signum in (signal.SIGTERM, signal.SIGKILL):
            deadline = time.monotonic() + grace
            alive = _signal_group(server.pid, signum)
            while alive and time.monotonic() < deadline:
                time.sleep(_STOP_POLL_SECONDS)
                server.poll()  # The leader counts as the group until it is reaped.
                alive = _signal_group(server.pid, 0)
    server.wait()


def wait_for_exit(pid: int) -> None:
    """Block until process `pid` has ended; return at once if it already has.

    A handle on Windows, held from the start so that a reused PID cannot pass for the
    launcher, and never `os.kill(pid, 0)` there, which terminates the process it is asked
    about.
    """
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
        if not handle:
            return
        try:
            kernel32.WaitForSingleObject(handle, _INFINITE)
        finally:
            kernel32.CloseHandle(handle)
        return
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        time.sleep(_POLL_SECONDS)


def watch_launcher(pid: int, stop: threading.Event) -> None:
    """Set `stop` once process `pid` ends."""

    def run() -> None:
        wait_for_exit(pid)
        stop.set()

    threading.Thread(target=run, name=f"watch-pid-{pid}", daemon=True).start()


def run_servers(
    commands: list[tuple[list[str], Path]], env: dict[str, str], stop: threading.Event
) -> int:
    """Run both until either stops, or `stop` is set, and then stop what is left."""
    # Windows ignores `start_new_session`. Elsewhere it is what lets `stop_tree` reach the tree.
    servers: list[subprocess.Popen[Any]] = [
        subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)
        for command, cwd in commands
    ]
    try:
        while not stop.is_set() and all(server.poll() is None for server in servers):
            stop.wait(_POLL_SECONDS)
    except KeyboardInterrupt:
        pass
    finally:
        stopped_by_itself = [server.poll() for server in servers]
        for server in servers:
            stop_tree(server)
    return next((code for code in stopped_by_itself if code), 0)


def is_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return bool(response.status == 200)
    except (OSError, urllib.error.URLError):
        return False


def open_when_ready(
    page: str,
    probe: Callable[[str], bool] = is_up,
    show: Callable[[str], Any] = webbrowser.open,
    timeout: float = _READY_TIMEOUT_SECONDS,
) -> bool:
    """Open `page` once the API answers through Vite's proxy, so both servers are up."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if probe(f"{page}/api/stats"):
            show(page)
            return True
        time.sleep(_POLL_SECONDS)
    return False


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the album on this machine.")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    parser.add_argument(
        "--port", type=int, help="serve the album here (default: FRONTEND_HOST_PORT, else 5180)"
    )
    parser.add_argument(
        "--measure-python",
        action="store_true",
        help="start nothing; print whether the album is on its pinned Python",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.measure_python:
        print("\n".join(measure_python(main_checkout(ROOT))))
        return 0
    # Read first: a first run's setup is slow, and the launcher may be gone by its end.
    stop = threading.Event()
    watch_launcher(os.getppid(), stop)
    settings = settings_file(ROOT)
    if not settings.is_file():
        print("[album] no .env, and no .env.example to run on instead", flush=True)
        return 1
    if settings.name != ".env":
        print(
            "[album] no .env, running on .env.example: "
            "copy it and set PHOTO_LIBRARY_HOST_DIR to see your photos",
            flush=True,
        )
    env = build_environment(
        read_dotenv(settings.read_text(encoding="utf-8")), dict(os.environ), args.port
    )
    python = ready_python(shutil.which("uv"), ROOT, env)
    npm = shutil.which("npm") or "npm"
    has_node_modules = (ROOT / "frontend" / "node_modules" / "vite").exists()
    for command in setup_commands(python, npm, has_node_modules):
        code = subprocess.run(command, cwd=ROOT, env=env, check=False).returncode
        if code:
            print(f"[album] failed with {code}: {' '.join(command)}", flush=True)
            return code
    page = f"http://localhost:{env['VITE_PORT']}"
    print(f"[album] {page}  (close this terminal, or Ctrl+C by hand, to stop)", flush=True)
    if not args.no_open:
        threading.Thread(target=open_when_ready, args=(page,), daemon=True).start()
    return run_servers(server_commands(python, shutil.which("node") or "node", env), env, stop)


if __name__ == "__main__":
    raise SystemExit(main())
