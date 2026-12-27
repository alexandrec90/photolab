"""The move from Redis 7 to 8 on real servers: the guard, the carry, and the way back.

Needs only Docker, so it runs on a hosted runner (`scripts/e2e.py --ci`). The stack is a
compose project of its own on a spare port, seeded under Redis 7 with one key of each type.
"""

import socket
import subprocess
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from tests.test_redis_major import ROOT, redis_major

pytestmark = pytest.mark.ci_e2e

COMPOSE = ROOT / "docker-compose.yml"
SEED = [
    ["SET", "text", "caf\u00e9 \u2603"],
    ["SET", "expiring", "later", "EX", "86400"],
    ["RPUSH", "list", "a", "b", "c"],
    ["HSET", "hash", "one", "1", "two", "2"],
    ["SADD", "set", "x", "y"],
    ["ZADD", "ranked", "1.5", "low", "9", "high"],
    ["XADD", "stream", "1-1", "field", "value"],
    ["-n", "3", "SET", "elsewhere", "kept"],
]
HELD = {"db0": 7, "db3": 1}


@dataclass
class Stack:
    project: str
    run: Callable
    # A `redis_major.Service`, which mypy cannot name in a module loaded from its path.
    old: Any


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[Stack]:
    """A stack on Redis 7 holding `SEED`, and nothing of it left afterwards."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    project = f"photolab-redis-{uuid.uuid4().hex[:8]}"
    run = redis_major.run_in(ROOT, {"REDIS_HOST_PORT": str(port)})
    override = redis_major.old_version_override(tmp_path)
    compose = ["docker", "compose", "--project-name", project, "--file", str(COMPOSE)]
    volumes: set[str] = set()

    def tracked(command):
        done = run(command)
        # Each recreation leaves the volume before it behind, by design. Collect them all.
        found = redis_major.find_service(run, project) if command[1] == "compose" else None
        if found:
            volumes.add(found.volume)
        return done

    try:
        up = [*compose, "--file", str(override), "up", "--detach", "--wait", "redis"]
        redis_major.must(tracked, up, "starting Redis 7")
        old = redis_major.find_service(run, project)
        assert old is not None
        for command in SEED:
            redis_major.ask(run, old.container, *command)
        yield Stack(project, tracked, old)
    finally:
        run([*compose, "down"])
        if volumes:
            run(["docker", "volume", "rm", *volumes])


def value(stack: Stack, *command: str) -> str:
    service = redis_major.find_service(stack.run, stack.project)
    return redis_major.ask(stack.run, service.container, *command)


def version(stack: Stack) -> str:
    return value(stack, "INFO", "server").split("redis_version:")[1].split(".")[0]


def test_the_new_version_refuses_the_old_data_then_serves_it_once_carried(stack, tmp_path):
    redis_major.ask(stack.run, stack.old.container, "SAVE")
    upgrade = ["docker", "compose", "--project-name", stack.project, "--file", str(COMPOSE)]
    stack.run([*upgrade, "up", "--detach", "redis"])
    refused = redis_major.find_service(stack.run, stack.project)
    # Compose hands the new container the old anonymous volume, which is what the guard is for.
    assert refused.volume == stack.old.volume
    stack.run(["docker", "wait", refused.container])
    assert "scripts/redis_major.py" in stack.run(["docker", "logs", refused.container]).stderr

    report = redis_major.carry(stack.run, stack.project, COMPOSE, tmp_path / "backup")

    assert report["status"] == "carried over", report
    assert report["held"]["keys"] == HELD
    assert version(stack) == "8"
    assert value(stack, "GET", "text") == "caf\u00e9 \u2603"
    assert value(stack, "ZRANGE", "ranked", "0", "-1").split() == ["low", "high"]
    assert int(value(stack, "TTL", "expiring")) > 0
    assert value(stack, "SET", "written", "after") == "OK"
    assert report["volume"] != report["old_volume"] == stack.old.volume
    assert stack.run(["docker", "volume", "inspect", stack.old.volume]).returncode == 0
    # What it saved is its own, so it starts again.
    redis_major.must(stack.run, [*upgrade, "restart", "redis"], "restarting")
    redis_major.must(stack.run, [*upgrade, "up", "--detach", "--wait", "redis"], "coming back")
    assert value(stack, "GET", "written") == "after"
    again = redis_major.carry(stack.run, stack.project, COMPOSE, tmp_path / "again")
    assert again["status"] == "already carried over"


def test_a_failed_comparison_puts_redis_7_back_with_its_data(stack, tmp_path):
    def loses_a_key(command):
        done = stack.run(command)
        service = redis_major.find_service(stack.run, stack.project)
        if command[-1] == "keyspace" and service and command[2] == service.container:
            return subprocess.CompletedProcess(command, 0, "db0:keys=6\r\n", "")
        return done

    report = redis_major.carry(loses_a_key, stack.project, COMPOSE, tmp_path / "backup")

    assert (report["status"], report["running"]) == ("failed", redis_major.OLD_IMAGE), report
    # Redis 8 had started: it is the comparison that failed, not something before it.
    assert "the new server holds" in report["error"]
    assert version(stack) == "7"
    assert redis_major.keyspace(value(stack, "INFO", "keyspace")) == HELD
