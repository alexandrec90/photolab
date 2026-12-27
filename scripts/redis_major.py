#!/usr/bin/env python3
"""Carry this machine's Redis 7 data over to Redis 8, with a way back.

The `redis` service in docker-compose.yml refuses to start on a dump an older major wrote.
This is what carries that dump over, on a machine whose stack has one:

    python scripts/redis_major.py

1. has the running server save, and copies its dump to a backup folder;
2. loads that backup into a throwaway Redis 7 and a throwaway Redis 8, and compares every
   key and value (`DEBUG DIGEST`). Nothing of the stack has been touched until they match;
3. recreates the service on Redis 8 with a new volume holding the dump 8 wrote;
4. counts its keys, and puts Redis 7 back on the backup if they differ or it did not start.

A machine with no Redis container, or one already carried over, is left as it is. The old
volume and the backup are never written to again and never deleted; both are named in
`logs/redis-major.json`, which every run writes. Stop whatever writes to Redis first: a
write after step 1 is only in the old volume.

Standard library only, so the machine's own Python runs it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
ARTIFACT = REPO / "logs" / "redis-major.json"
BACKUPS = Path.home() / "backups" / "photolab-redis"
SERVICE = "redis"
OLD_IMAGE = "redis:7-alpine"
NEW_IMAGE = "redis:8-alpine"
NEW_MAJOR = 8
DUMP = "/data/dump.rdb"
COMMAND_SECONDS = 180
START_ATTEMPTS = 60

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


class MigrationError(Exception):
    """A step that did not do what the next one relies on."""


@dataclass(frozen=True)
class Service:
    """The stack's Redis container, as Docker describes it."""

    container: str
    image: str
    volume: str
    status: str
    port: str


def run_in(root: Path, env: Mapping[str, str]) -> Runner:
    def run(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
        # Files, not pipes: `docker compose` runs a child that outlives a timeout's kill
        # and would hold a pipe open.
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            code = subprocess.run(
                command,
                cwd=root,
                env={**os.environ, **env},
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                timeout=COMMAND_SECONDS,
                check=False,
            ).returncode
            out.seek(0)
            err.seek(0)
            texts = [stream.read().decode("utf-8", "replace") for stream in (out, err)]
        return subprocess.CompletedProcess(list(command), code, *texts)

    return run


def must(run: Runner, command: Sequence[str], what: str) -> str:
    done = run(command)
    if done.returncode != 0:
        raise MigrationError(f"{what} failed: {(done.stderr or done.stdout).strip()[-2000:]}")
    return done.stdout.strip()


def written_by(dump: bytes) -> int | None:
    """The major of the Redis that wrote an RDB file, from its header."""
    found = re.search(rb"redis-ver.(\d+)\.", dump[:64], re.DOTALL)
    return int(found.group(1)) if found else None


def keyspace(info: str) -> dict[str, int]:
    """Keys per database, from `INFO keyspace`."""
    return {name: int(keys) for name, keys in re.findall(r"^(db\d+):keys=(\d+)", info, re.M)}


def find_service(run: Runner, project: str) -> Service | None:
    labels = {"project": project, "service": SERVICE}
    filters = [f"--filter=label=com.docker.compose.{key}={value}" for key, value in labels.items()]
    found = must(run, ["docker", "ps", "--all", "--quiet", *filters], "listing containers").split()
    if not found:
        return None
    if len(found) > 1:
        raise MigrationError(f"{project} has {len(found)} Redis containers: {', '.join(found)}")
    detail: dict[str, Any] = json.loads(
        must(run, ["docker", "inspect", found[0]], "reading the container")
    )[0]
    volumes = [mount["Name"] for mount in detail["Mounts"] if mount["Destination"] == "/data"]
    if not volumes:
        raise MigrationError(f"container {found[0]} keeps /data in no volume")
    bound = (detail["HostConfig"].get("PortBindings") or {}).get("6379/tcp") or [{}]
    return Service(
        container=found[0],
        image=detail["Config"]["Image"],
        volume=volumes[0],
        status=detail["State"]["Status"],
        port=bound[0].get("HostPort", ""),
    )


def wait_for(run: Runner, container: str, sleep: Callable[[float], None]) -> None:
    """Until the server has loaded its dump: it answers PING with an error before that."""
    for _ in range(START_ATTEMPTS):
        done = run(["docker", "exec", container, "redis-cli", "ping"])
        if done.returncode == 0 and done.stdout.strip() == "PONG":
            return
        sleep(1)
    logs = run(["docker", "logs", "--tail", "20", container])
    raise MigrationError(f"Redis did not answer: {(logs.stdout + logs.stderr).strip()[-2000:]}")


def ask(run: Runner, container: str, *command: str) -> str:
    """`redis-cli` exits 0 on an error reply without `-e`."""
    return must(run, ["docker", "exec", container, "redis-cli", "-e", *command], " ".join(command))


def rehearse(
    run: Runner, image: str, dump: Path, sleep: Callable[[float], None], saved: Path | None = None
) -> dict[str, object]:
    """What `image` makes of `dump`, in a container and volume of its own.

    `saved` is where to put the dump that server then writes, if anywhere.
    """
    debug = ["redis-server", "--enable-debug-command", "yes"]
    create = ["docker", "create", "--network", "none", image, *debug]
    container = must(run, create, f"creating a throwaway {image}").splitlines()[-1]
    try:
        must(run, ["docker", "cp", str(dump), f"{container}:{DUMP}"], "copying the backup in")
        must(run, ["docker", "start", container], f"starting a throwaway {image}")
        wait_for(run, container, sleep)
        held: dict[str, object] = {
            "keys": keyspace(ask(run, container, "INFO", "keyspace")),
            "digest": ask(run, container, "DEBUG", "DIGEST"),
        }
        if saved:
            ask(run, container, "SAVE")
            must(run, ["docker", "cp", f"{container}:{DUMP}", str(saved)], "copying the new dump")
        return held
    finally:
        # Its volume is the one this function created with it, never the stack's.
        run(["docker", "rm", "--force", "--volumes", container])


def old_version_override(folder: Path) -> Path:
    """Compose's own service on the old image, without the guard that refuses its data."""
    override = folder / "redis-7.yml"
    service = {"image": OLD_IMAGE, "command": ["redis-server"]}
    # JSON is YAML, and the standard library writes only the first.
    override.write_text(json.dumps({"services": {SERVICE: service}}), encoding="utf-8")
    return override


def replace(
    run: Runner, project: str, files: Sequence[Path], dump: Path, sleep: Callable[[float], None]
) -> Service:
    """Recreate the service on a new volume holding `dump`. The old volume is left behind."""
    compose = ["docker", "compose", "--project-name", project]
    for file in files:
        compose += ["--file", str(file)]
    fresh = ["up", "--no-start", "--no-deps", "--force-recreate", "--renew-anon-volumes", SERVICE]
    must(run, [*compose, *fresh], "recreating the service")
    service = find_service(run, project)
    if service is None:
        raise MigrationError("compose recreated the service and left no container")
    must(run, ["docker", "cp", str(dump), f"{service.container}:{DUMP}"], "copying the dump in")
    must(run, ["docker", "start", service.container], "starting the service")
    wait_for(run, service.container, sleep)
    return service


def carry(
    run: Runner,
    project: str,
    compose_file: Path,
    backup: Path,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, object]:
    """Carry the data over and report what happened; `status` says which way it went."""
    service = find_service(run, project)
    if service is None:
        return {"status": "no Redis container here"}
    # On the new image it is either past this or refused by the guard, which reads as running
    # for a moment at each restart and has no server to ask.
    if service.status == "running" and service.image != NEW_IMAGE:
        ask(run, service.container, "SAVE")
    backup.mkdir(parents=True)
    dump = backup / "dump.rdb"
    copied = run(["docker", "cp", f"{service.container}:{DUMP}", str(dump)])
    if copied.returncode != 0:
        if "could not find the file" in copied.stderr.lower():
            return {"status": "its volume holds no dump", "old_volume": service.volume}
        raise MigrationError(f"backing the dump up failed: {copied.stderr.strip()[-2000:]}")
    major = written_by(dump.read_bytes())
    if major is None:
        raise MigrationError(f"{dump} does not say which Redis wrote it")
    if major >= NEW_MAJOR:
        return {"status": "already carried over", "volume": service.volume}
    report: dict[str, object] = {"backup": str(dump), "old_volume": service.volume}
    new_dump = backup / f"dump-{NEW_MAJOR}.rdb"
    before = rehearse(run, OLD_IMAGE, dump, sleep)
    after = rehearse(run, NEW_IMAGE, dump, sleep, saved=new_dump)
    report["held"] = before
    if after != before:
        raise MigrationError(f"{NEW_IMAGE} reads {after} where {OLD_IMAGE} reads {before}")
    try:
        started = replace(run, project, [compose_file], new_dump, sleep)
        live = keyspace(ask(run, started.container, "INFO", "keyspace"))
        if live != before["keys"]:
            raise MigrationError(f"the new server holds {live}, not {before['keys']}")
    except (MigrationError, OSError, subprocess.SubprocessError) as error:
        report |= {"status": "failed", "error": str(error)}
        try:
            old = replace(run, project, [compose_file, old_version_override(backup)], dump, sleep)
            report |= {"running": OLD_IMAGE, "volume": old.volume}
        except (MigrationError, OSError, subprocess.SubprocessError) as second:
            report["running"] = f"nothing: {second}"
        return report
    return report | {"status": "carried over", "volume": started.volume}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--project", default="photolab", help="the stack's compose project")
    parser.add_argument("--backups", type=Path, default=BACKUPS, help=f"defaults to {BACKUPS}")
    args = parser.parse_args(argv)
    backup = args.backups / time.strftime("%Y%m%d-%H%M%S")
    try:
        service = find_service(run_in(REPO, {}), args.project)
        # The port the stack has, whichever checkout's `.env` this runs beside.
        env = {"REDIS_HOST_PORT": service.port} if service and service.port else {}
        report = carry(run_in(REPO, env), args.project, REPO / "docker-compose.yml", backup)
    except (MigrationError, OSError, subprocess.SubprocessError) as error:
        # Raised only before the stack is touched, so what ran before still does.
        report = {"status": "failed", "error": str(error), "running": "as before"}
    ARTIFACT.parent.mkdir(exist_ok=True)
    ARTIFACT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"redis-major: {report['status']}; see {ARTIFACT}")
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
