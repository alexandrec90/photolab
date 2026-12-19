#!/usr/bin/env python3
"""The end-to-end tiers: the tests that start the album for real, here or on a runner.

The contract `.claude/rules/local-e2e.md` states, which devkit's nightly `devkit-local-e2e`
job runs in this checkout: exit 0 green, anything else red, each failure printed as a
`FAILED <id>` line. With no flag it runs the tests marked `local`, which need this
workstation: they start the album natively on Windows the way `scripts/album.py` does,
which is the run the Docker stack never showed (CLAUDE.md, "The Docker run hides Windows").

`--ci` runs the tests marked `ci_e2e` instead, under the same contract: end-to-end tests a
hosted runner can run, which the `PR Gate` workflow's `E2E` job runs on the default branch
with Docker, node and a `.env` built from `.env.example`. `addopts` deselects both markers
from every other run. A test may carry both, when a Linux runner shows most of what it
checks and only this workstation shows the rest.

**A skip is a failure under the scheduler** (`DEVKIT_E2E` set): the checkout is the one
the tests were written for, so nothing has a reason left to skip. By hand a skip is listed
and does not fail the run by itself.

**A run that executed nothing is red**, whoever ran it: a green from zero tests is a skip
reported as a pass.

**A fixture error is printed as `FAILED` too.** pytest's own line for one says `ERROR`,
and the failing id is what the fix pass groups by, so a Docker daemon that is down would
otherwise be signed by an exit code alone.

**It runs the checkout's own `.venv` interpreter through `uv run`**, which builds the
`.venv` a checkout lacks and brings a stale one up to `uv.lock`, as `scripts/album.py`
does. The scheduler's checkout once had no `.venv` at all, so the run fell back to the
machine's Python and died importing Pillow before a test ran. With no `uv` on PATH it is
the `.venv` interpreter as it stands, else the Python running this, which is why the
script itself is stdlib only (`.claude/rules/task-scripts.md`). The junit report stays
in `logs/e2e-junit.xml`.

Usage:
    python scripts/e2e.py                                      # the whole local tier
    python scripts/e2e.py tests/test_album_e2e.py::test_x      # those alone, still in the tier
    python scripts/e2e.py --ci                                 # the tier CI runs
    python scripts/e2e.py --measure-postgres-bound             # checks/e2e-postgres-start-bounded.toml
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT = REPO_ROOT / "logs" / "e2e-junit.xml"

# Spelled as devkit's `e2e-pass.ENV_FLAG` spells it.
ENV_FLAG = "DEVKIT_E2E"
MARKER = "local"
CI_MARKER = "ci_e2e"
CI_FLAG = "--ci"

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"

# Windows opens a console for a console program a window-less parent starts, so a nightly
# run would put one on the desktop. 0 everywhere else, and absent from `subprocess` there.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class Case:
    """One test from the junit report, named as pytest's summary names it."""

    ident: str
    outcome: str
    message: str = ""


def venv_python(root: Path, fallback: str, windows: bool = os.name == "nt") -> str:
    """The checkout's own `.venv` interpreter, else `fallback`. Pure but for one stat."""
    candidate = root / ".venv" / ("Scripts/python.exe" if windows else "bin/python")
    return str(candidate) if candidate.is_file() else fallback


def python_prefix(
    root: Path, fallback: str, uv: str | None, windows: bool = os.name == "nt"
) -> list[str]:
    """What runs the project's Python: `uv run` with the dev extra, which holds pytest.

    `--frozen` installs what `uv.lock` says without rewriting it, so a run never leaves
    the scheduler's checkout dirty and unable to fast-forward. Pure but for one stat.
    """
    if uv:
        return [uv, "run", "--frozen", "--extra", "dev", "python"]
    return [venv_python(root, fallback, windows)]


def pytest_id(classname: str, name: str) -> str:
    """`tests.test_x.TestY` + `test_z` as `tests/test_x.py::TestY::test_z`. Pure.

    A collection error has no classname and holds the module as its name, which is
    already the best id there is. A space in a parametrized id would end the id the fix
    pass reads, so it becomes an underscore.
    """
    name = name.replace(" ", "_")
    parts = classname.split(".") if classname else []
    modules = [i for i, part in enumerate(parts) if part.startswith("test_")]
    if not modules:
        return name
    module = modules[0] + 1
    return "::".join(["/".join(parts[:module]) + ".py", *parts[module:], name])


def cases(report: Path) -> list[Case]:
    """Every case in a pytest junit report; unreadable is none, an empty run to `verdict`."""
    try:
        root = ET.parse(report).getroot()  # noqa: S314 - pytest's own report, written just now
    except (OSError, ET.ParseError):
        return []
    found = []
    for case in root.iter("testcase"):
        ident = pytest_id(case.get("classname", ""), case.get("name", "?"))
        ended = next((e for e in case if e.tag in ("failure", "error", "skipped")), None)
        if ended is None:
            found.append(Case(ident, PASSED))
        else:
            outcome = SKIPPED if ended.tag == SKIPPED else FAILED
            found.append(Case(ident, outcome, ended.get("message", "")))
    return found


def _first_line(message: str) -> str:
    return message.strip().splitlines()[0] if message.strip() else "no reason given"


def split_args(argv: Sequence[str]) -> tuple[str, list[str]]:
    """`(marker, named ids)`: `--ci` anywhere picks the CI tier, the rest are ids. Pure."""
    named = [arg for arg in argv if arg != CI_FLAG]
    return (CI_MARKER if len(named) < len(argv) else MARKER), named


def verdict(
    code: int, found: Sequence[Case], strict: bool, marker: str = MARKER
) -> tuple[int, list[str]]:
    """`(exit code, lines to print)` for pytest's `code` and the cases it reported. Pure.

    pytest printed its own `FAILED` lines, which `failed` here repeats: its report does
    not say which of them were `ERROR`, and a repeat of an id is the same signature.
    """
    skips = [case for case in found if case.outcome == SKIPPED]
    ran = [case for case in found if case.outcome != SKIPPED]
    lines = [f"FAILED {c.ident} - {_first_line(c.message)}" for c in ran if c.outcome == FAILED]
    word = "FAILED" if strict else "SKIPPED"
    lines += [f"{word} {c.ident} - skipped: {_first_line(c.message)}" for c in skips]
    if not ran:
        lines.append(f"e2e: no {marker} test executed, which is not a pass")
        return (code or 1), lines
    if strict and skips:
        lines.append(f"e2e: {len(skips)} test(s) skipped under the scheduled run")
        return (code or 1), lines
    return code, lines


def pytest_argv(
    python: Sequence[str], report: Path, named: Sequence[str] = (), marker: str = MARKER
) -> list[str]:
    """The argv to run. Pure. `-m` comes after `addopts`, so it replaces their deselection."""
    return [
        *python,
        "-m",
        "pytest",
        *(named or ["tests"]),
        "-m",
        marker,
        "--tb=short",
        "-q",
        "-rfE",
        # This tier must not rewrite the last-failed set `run-tests.py --changed` reads.
        "-p",
        "no:cacheprovider",
        f"--junitxml={report}",
    ]


def borrow_dotenv(root: Path) -> Path | None:
    """Copy `.env.example` to a missing `.env`; the path made, for `main` to remove after.

    The album, the tests' `DATABASE_URL` and `docker compose` all read `.env`, which is
    gitignored, so the scheduler's checkout may have none: the run then died in setup on
    "DATABASE_URL is not set". The `PR Gate`'s `E2E` job copies the same file before its
    run. An existing `.env` is this machine's own and is never touched.
    """
    dotenv, example = root / ".env", root / ".env.example"
    if dotenv.exists() or not example.is_file():
        return None
    shutil.copyfile(example, dotenv)
    return dotenv


def _printable(text: str) -> str:
    """ASCII, so a by-hand run on a cp1252 console cannot die printing a traceback."""
    return text.encode("ascii", "backslashreplace").decode("ascii")


def main(
    argv: list[str] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    env: Mapping[str, str] = os.environ,
    which: Callable[[str], str | None] = shutil.which,
) -> int:
    args = sys.argv[1:] if argv is None else argv
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.unlink(missing_ok=True)
    if MEASURE_FLAG in args:
        return measure_postgres_bound(env, which)
    marker, named = split_args(args)
    python = python_prefix(REPO_ROOT, sys.executable, which("uv"))
    borrowed = borrow_dotenv(REPO_ROOT)
    if borrowed:
        print("e2e: no .env, running with a copy of .env.example", flush=True)
    try:
        # Captured and re-printed rather than inherited: a window-less child that captures
        # nothing writes to its hidden console, not to the pipe the pass reads.
        done = runner(
            pytest_argv(python, REPORT, named, marker),
            cwd=REPO_ROOT,
            env={**env, "PYTHONUTF8": "1"},
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=NO_WINDOW,
        )
    finally:
        if borrowed:
            borrowed.unlink(missing_ok=True)
    print(_printable(done.stdout or ""), end="", flush=True)
    print(_printable(done.stderr or ""), end="", file=sys.stderr, flush=True)
    code, lines = verdict(done.returncode, cases(REPORT), bool(env.get(ENV_FLAG)), marker)
    for line in [*unreported(REPORT, done), *lines]:
        print(_printable(line), flush=True)
    if REPORT.is_file():
        print(f"e2e: report in {REPORT.relative_to(REPO_ROOT).as_posix()}", flush=True)
    return code


# `--measure-postgres-bound`, for checks/e2e-postgres-start-bounded.toml: the album e2e test
# against a `db` that never turns healthy, the hold it puts on the machine measured.
MEASURE_FLAG = "--measure-postgres-bound"
BOUND_TEST = (
    "tests/test_album_e2e.py::test_the_album_opens_scans_serves_and_stops_with_its_terminal"
)
NEVER_HEALTHY = REPO_ROOT / "tests" / "compose" / "never-healthy-db.yml"
BOUND_PROJECT = "photolab-bound-check"
BOUND_SECONDS = 30
# The measurement's own bound, so a hold that never ends is measured, not joined.
MEASURE_LIMIT = 900


def bound_env(env: Mapping[str, str]) -> dict[str, str]:
    """`env` pointing `docker compose` at the never-healthy `db`, in its own project. Pure."""
    return {
        **env,
        "COMPOSE_FILE": str(NEVER_HEALTHY),
        "COMPOSE_PROJECT_NAME": BOUND_PROJECT,
        "E2E_POSTGRES_SECONDS": str(BOUND_SECONDS),
        "PYTHONUTF8": "1",
    }


def measure_lines(seconds: float, output: str) -> list[str]:
    """The check's `name = value` lines for a run that took `seconds` and printed `output`. Pure."""
    named = f"did not finish within {BOUND_SECONDS}s" in output
    return [f"hold_seconds = {seconds:.0f}", f"named = {int(named)}"]


def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(  # noqa: S603 - a pid this script started
            ["taskkill", "/T", "/F", "/PID", str(pid)],  # noqa: S607 - a Windows built-in
            capture_output=True,
            check=False,
            creationflags=NO_WINDOW,
        )
    else:
        try:
            os.killpg(pid, 9)
        except ProcessLookupError:
            pass


def measure_postgres_bound(
    env: Mapping[str, str], which: Callable[[str], str | None] = shutil.which
) -> int:
    """Run the album e2e test against a `db` that never turns healthy; print its hold.

    Output goes to a file, never a pipe, and the whole tree is killed at `MEASURE_LIMIT`:
    what is measured is a hold that might not end, and a pipe a surviving child holds
    would make this script hold too.
    """
    argv = pytest_argv(python_prefix(REPO_ROOT, sys.executable, which("uv")), REPORT, [BOUND_TEST])
    run_env = bound_env(env)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out:
        started = time.monotonic()
        process = subprocess.Popen(  # noqa: S603 - this checkout's own pytest
            argv,
            cwd=REPO_ROOT,
            env=run_env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            creationflags=NO_WINDOW,
            start_new_session=os.name != "nt",
        )
        try:
            process.wait(timeout=MEASURE_LIMIT)
        except subprocess.TimeoutExpired:
            _kill_tree(process.pid)
            process.wait()
        seconds = time.monotonic() - started
        out.seek(0)
        output = out.read()
    docker = which("docker")
    if docker:
        subprocess.run(  # noqa: S603 - the docker shutil.which found
            [docker, "compose", "down", "--timeout", "1"],
            cwd=REPO_ROOT,
            env=run_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=120,
            creationflags=NO_WINDOW,
        )
    print(_printable(output[-4000:]), flush=True)
    for line in measure_lines(seconds, output):
        print(line, flush=True)
    return 0


def unreported(report: Path, done: subprocess.CompletedProcess[str]) -> list[str]:
    """The line saying the run never reached pytest's report, when it did not: the command
    and its exit code, so a run that printed nothing is not read as an empty tier. A first
    run in a fresh tree said only "no local test executed" and pointed at a report that did
    not exist, which hid the real error until the run was repeated (598a3a8b)."""
    if report.is_file():
        return []
    said = "" if (done.stdout or done.stderr or "").strip() else ", and printed nothing"
    command = " ".join(str(arg) for arg in done.args)
    return [f"e2e: no report was written: `{command}` exited {done.returncode}{said}"]


if __name__ == "__main__":
    sys.exit(main())
