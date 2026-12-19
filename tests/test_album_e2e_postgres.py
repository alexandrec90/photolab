"""`start_postgres`, the e2e fixture's start of the album's Postgres, without Docker.

Its own module because `tests/test_album_e2e.py` is deselected from every run but the
e2e tiers, and these need nothing from the machine: every way it fails must name itself.
"""

import subprocess
import sys
import time

import pytest

from tests.test_album_e2e import run_bounded, start_postgres

DOCKER = "/bin/docker"


def found(_name: str) -> str:
    return DOCKER


def finished(code: int, stdout: str = "", stderr: str = ""):
    calls: list[tuple[list[str], dict]] = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, code, stdout, stderr)

    return run, calls


def test_a_started_postgres_is_no_problem_and_runs_the_docker_that_was_found():
    run, calls = finished(0)
    assert start_postgres(run=run, which=found, seconds=7) == ""
    [(argv, kwargs)] = calls
    assert argv == [DOCKER, "compose", "up", "--detach", "--wait", "db"]
    assert kwargs["timeout"] == 7


def test_no_docker_on_path_is_named_and_nothing_runs():
    run, calls = finished(0)
    problem = start_postgres(run=run, which=lambda _name: None)
    assert "docker is not on PATH" in problem
    assert calls == []


def test_a_failed_start_carries_what_docker_said():
    run, _ = finished(1, stderr="Cannot connect to the Docker daemon")
    problem = start_postgres(run=run, which=found)
    assert problem.startswith("the album's Postgres did not start")
    assert "Cannot connect to the Docker daemon" in problem


def test_a_failed_start_with_no_output_still_names_itself():
    run, _ = finished(1)
    assert start_postgres(run=run, which=found).startswith("the album's Postgres did not start")


def test_an_engine_that_never_answers_is_a_timeout_not_a_hang():
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    problem = start_postgres(run=run, which=found, seconds=5)
    assert "did not finish within 5s" in problem


def test_the_default_run_is_the_bounded_one():
    assert start_postgres.__defaults__[0] is run_bounded


def test_run_bounded_returns_the_exit_code_and_all_the_output(tmp_path):
    done = run_bounded(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
        ],
        cwd=tmp_path,
        timeout=60,
    )
    assert done.returncode == 3
    assert "out" in done.stdout
    assert "err" in done.stdout


# A parent that starts a child and waits, as `docker` starts `docker-compose.exe`: the child
# inherits the output and beats into a file for as long as it lives.
PARENT = (
    "import subprocess, sys, time; "
    "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
    "time.sleep(120)"
)
CHILD = (
    "import sys, time\n"
    "while True:\n"
    "    open(sys.argv[1], 'a').write('.'); print('beat', flush=True); time.sleep(0.1)\n"
)


def test_a_child_holding_the_output_neither_outlasts_the_bound_nor_survives_it(tmp_path):
    beats = tmp_path / "beats"
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_bounded([sys.executable, "-c", PARENT, CHILD, str(beats)], cwd=tmp_path, timeout=3)
    # `subprocess.run` here waited out the child: 505s on a 300s bound in QA.
    assert time.monotonic() - started < 30
    time.sleep(1)
    count = beats.stat().st_size
    assert count > 0
    time.sleep(1)
    assert beats.stat().st_size == count, "the child outlived the bound"


@pytest.mark.parametrize("error", [FileNotFoundError(2, "gone"), PermissionError(13, "denied")])
def test_a_docker_that_cannot_be_started_is_named_not_raised(error):
    def run(argv, **kwargs):
        raise error

    assert start_postgres(run=run, which=found).startswith("docker could not run")
