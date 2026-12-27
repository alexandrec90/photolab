"""`scripts/redis_major.py` against a stand-in Docker: every way it can go, and what it
leaves behind. `tests/test_redis_major_e2e.py` runs it against the real one.
"""

# run-tests: reads docker-compose.yml

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "redis_major.py"

spec = importlib.util.spec_from_file_location("redis_major", SCRIPT)
assert spec is not None
assert spec.loader is not None
redis_major = importlib.util.module_from_spec(spec)
sys.modules["redis_major"] = redis_major
spec.loader.exec_module(redis_major)

DUMP_7 = b"REDIS0012\xfa\tredis-ver\x067.4.11\xfa\nredis-bits\xc0@"
DUMP_8 = b"REDIS0014\xfa\tredis-ver\x068.12.2\xfa\nredis-bits\xc0@"
COMPOSE = Path("docker-compose.yml")


class FakeDocker:
    """Containers by id. The stack's is `stack-<n>`; a throwaway is `spare-<image>`."""

    def __init__(self, dump: bytes | None = DUMP_7, status: str = "running"):
        self.stack: str | None = "stack-0"
        self.status = status
        self.image = "redis:7-alpine"
        self.dumps: dict[str, bytes] = {} if dump is None else {"stack-0": dump}
        self.info = {"redis:7-alpine": "db0:keys=3,expires=0", "redis:8-alpine": "db0:keys=3"}
        self.live = "db0:keys=3"
        self.silent: set[str] = set()
        self.broken_compose = 0
        self.cp_error = "Could not find the file /data/dump.rdb in container stack-0"
        self.commands: list[list[str]] = []

    def __call__(self, command):
        self.commands.append(list(command))
        code, out, err = getattr(self, "do_" + command[1])(list(command[2:]))
        return subprocess.CompletedProcess(command, code, out, err)

    def ran(self, *words: str) -> list[list[str]]:
        return [command for command in self.commands if set(words) <= set(command)]

    def do_ps(self, _args):
        return 0, self.stack or "", ""

    def do_inspect(self, args):
        detail = {
            "Mounts": [{"Destination": "/data", "Name": f"volume-of-{args[0]}"}],
            "Config": {"Image": self.image},
            "State": {"Status": self.status},
            "HostConfig": {"PortBindings": {"6379/tcp": [{"HostPort": "6386"}]}},
        }
        return 0, json.dumps([detail]), ""

    def do_create(self, args):
        return 0, "spare-" + args[2], ""

    def do_start(self, _args):
        return 0, "", ""

    do_rm = do_start

    def do_logs(self, _args):
        return 0, "", "Fatal error loading the DB"

    def do_cp(self, args):
        source, target = args
        if target.endswith(":" + redis_major.DUMP):
            self.dumps[target.rsplit(":", 1)[0]] = Path(source).read_bytes()
            return 0, "", ""
        container = source.rsplit(":", 1)[0]
        if container not in self.dumps:
            return 1, "", self.cp_error
        Path(target).write_bytes(self.dumps[container])
        return 0, "", ""

    def do_exec(self, args):
        container, asked = args[0], args[2:]
        if asked == ["ping"]:
            return (1, "", "refused") if container in self.silent else (0, "PONG\n", "")
        if asked[1:] == ["SAVE"]:
            if container == "spare-redis:8-alpine":
                self.dumps[container] = DUMP_8
            return 0, "OK", ""
        if asked[1] == "DEBUG":
            return 0, "abc123", ""
        return 0, "# Keyspace\r\n" + self.info.get(container[6:], self.live) + "\r\n", ""

    def do_compose(self, _args):
        if self.broken_compose:
            self.broken_compose -= 1
            return 1, "", "no such image"
        self.stack = f"stack-{len(self.ran('compose'))}"
        return 0, "", ""


def carry(docker: FakeDocker, tmp_path: Path) -> dict:
    return redis_major.carry(docker, "photolab", COMPOSE, tmp_path / "b", sleep=lambda _s: None)


def test_the_data_ends_on_the_new_version_in_a_volume_of_its_own(tmp_path):
    docker = FakeDocker()
    report = carry(docker, tmp_path)
    assert report["status"] == "carried over"
    assert report["held"] == {"keys": {"db0": 3}, "digest": "abc123"}
    assert docker.dumps["stack-1"] == DUMP_8
    assert (report["old_volume"], report["volume"]) == ("volume-of-stack-0", "volume-of-stack-1")
    assert Path(report["backup"]).read_bytes() == DUMP_7


def test_only_throwaway_containers_lose_their_volume(tmp_path):
    docker = FakeDocker()
    carry(docker, tmp_path)
    removed = [command[-1] for command in docker.ran("rm")]
    assert removed == ["spare-redis:7-alpine", "spare-redis:8-alpine"]
    assert not docker.ran("down")


def test_a_running_server_saves_before_its_dump_is_copied(tmp_path):
    docker = FakeDocker()
    carry(docker, tmp_path)
    save = docker.commands.index(docker.ran("stack-0", "SAVE")[0])
    assert save < docker.commands.index(docker.ran("cp")[0])


@pytest.mark.parametrize("status", ["restarting", "running"])
def test_a_server_the_guard_stopped_is_carried_from_its_volume(tmp_path, status):
    docker = FakeDocker(status=status)
    docker.image = "redis:8-alpine"
    assert carry(docker, tmp_path)["status"] == "carried over"
    assert not docker.ran("stack-0", "SAVE")


def test_a_new_version_that_reads_something_else_never_touches_the_stack(tmp_path):
    docker = FakeDocker()
    docker.info["redis:8-alpine"] = "db0:keys=2"
    with pytest.raises(redis_major.MigrationError, match="reads"):
        carry(docker, tmp_path)
    assert not docker.ran("compose")
    assert len(docker.ran("rm")) == 2


def test_fewer_keys_once_live_puts_the_old_version_back_on_the_backup(tmp_path):
    docker = FakeDocker()
    docker.live = "db0:keys=1"
    report = carry(docker, tmp_path)
    assert (report["status"], report["running"]) == ("failed", "redis:7-alpine")
    assert docker.dumps["stack-2"] == DUMP_7
    override = json.loads((tmp_path / "b" / "redis-7.yml").read_text(encoding="utf-8"))
    assert override["services"]["redis"]["image"] == "redis:7-alpine"
    assert str(tmp_path / "b" / "redis-7.yml") in docker.ran("compose")[-1]


def test_a_new_version_that_does_not_start_is_named_and_the_old_one_put_back(tmp_path):
    docker = FakeDocker()
    docker.silent = {"stack-1"}
    report = carry(docker, tmp_path)
    assert "Fatal error loading the DB" in report["error"]
    assert report["running"] == "redis:7-alpine"


def test_a_put_back_that_fails_too_says_nothing_runs(tmp_path):
    docker = FakeDocker()
    docker.broken_compose = 2
    report = carry(docker, tmp_path)
    assert report["status"] == "failed"
    assert report["running"].startswith("nothing: ")


def test_a_machine_with_no_redis_is_left_alone(tmp_path):
    docker = FakeDocker()
    docker.stack = None
    assert carry(docker, tmp_path) == {"status": "no Redis container here"}
    assert not (tmp_path / "b").exists()


def test_a_volume_with_no_dump_has_nothing_to_carry(tmp_path):
    docker = FakeDocker(dump=None, status="exited")
    assert carry(docker, tmp_path)["status"] == "its volume holds no dump"


def test_a_copy_that_fails_otherwise_is_not_read_as_no_data(tmp_path):
    docker = FakeDocker(dump=None)
    docker.cp_error = "no space left on device"
    with pytest.raises(redis_major.MigrationError, match="no space left"):
        carry(docker, tmp_path)


def test_a_second_run_changes_nothing(tmp_path):
    docker = FakeDocker(dump=DUMP_8)
    assert carry(docker, tmp_path)["status"] == "already carried over"
    assert not docker.ran("compose")


def test_a_dump_that_names_no_version_stops_it(tmp_path):
    with pytest.raises(redis_major.MigrationError, match="which Redis wrote it"):
        carry(FakeDocker(dump=b"not a dump"), tmp_path)


def test_the_service_is_read_as_docker_describes_it():
    assert redis_major.find_service(FakeDocker(), "photolab") == redis_major.Service(
        container="stack-0",
        image="redis:7-alpine",
        volume="volume-of-stack-0",
        status="running",
        port="6386",
    )


def test_two_redis_containers_are_not_guessed_between():
    docker = FakeDocker()
    docker.stack = "one\ntwo"
    with pytest.raises(redis_major.MigrationError, match="2 Redis containers"):
        redis_major.find_service(docker, "photolab")


def test_a_server_still_loading_is_asked_again():
    answers = iter([(1, "LOADING"), (0, "PONG\n")])
    slept: list[float] = []

    def run(command):
        code, out = next(answers)
        return subprocess.CompletedProcess(command, code, out, "")

    redis_major.wait_for(run, "one", slept.append)
    assert slept == [1]


def test_a_rehearsal_that_fails_still_removes_its_container(tmp_path):
    docker = FakeDocker()
    docker.silent = {"spare-redis:8-alpine"}
    dump = tmp_path / "dump.rdb"
    dump.write_bytes(DUMP_7)
    with pytest.raises(redis_major.MigrationError, match="did not answer"):
        redis_major.rehearse(docker, "redis:8-alpine", dump, lambda _s: None)
    assert docker.ran("rm") == [["docker", "rm", "--force", "--volumes", "spare-redis:8-alpine"]]


def test_the_service_starts_only_once_its_new_volume_holds_the_dump(tmp_path):
    docker = FakeDocker()
    dump = tmp_path / "dump.rdb"
    dump.write_bytes(DUMP_8)
    service = redis_major.replace(docker, "photolab", [COMPOSE], dump, lambda _s: None)
    assert service.container == "stack-1"
    recreate = docker.ran("compose")[0]
    assert {"--no-start", "--renew-anon-volumes"} <= set(recreate)
    verbs = [command[1] for command in docker.commands]
    assert verbs.index("cp") < verbs.index("start")


def test_the_writer_is_read_from_the_header():
    assert redis_major.written_by(DUMP_7) == 7
    assert redis_major.written_by(DUMP_8) == 8
    assert redis_major.written_by(b"REDIS0014") is None


def test_keys_are_counted_per_database():
    info = "# Keyspace\r\ndb0:keys=12,expires=1,avg_ttl=5\r\ndb3:keys=1,expires=0\r\n"
    assert redis_major.keyspace(info) == {"db0": 12, "db3": 1}
    assert redis_major.keyspace("# Keyspace\r\n") == {}


def test_the_script_moves_to_the_image_compose_names():
    assert f"image: {redis_major.NEW_IMAGE}\n" in (ROOT / "docker-compose.yml").read_text("utf-8")


def test_compose_keeps_redis_data_in_an_unnamed_volume():
    text = (ROOT / "docker-compose.yml").read_text("utf-8")
    service = text[text.index("\n  redis:\n") : text.index("\n  app:\n")]
    assert "\n      - /data\n" in service


def test_the_runner_returns_both_streams_and_the_code(tmp_path):
    code = "import os, sys; print(os.environ['A']); print('bad', file=sys.stderr); sys.exit(3)"
    done = redis_major.run_in(tmp_path, {"A": "b"})([sys.executable, "-c", code])
    assert (done.returncode, done.stdout.strip(), done.stderr.strip()) == (3, "b", "bad")


@pytest.mark.parametrize(
    ("docker", "code", "status"),
    [(FakeDocker(), 0, "carried over"), (FakeDocker(dump=b"junk"), 1, "failed")],
)
def test_main_writes_what_happened_and_keeps_the_stacks_port(
    docker, code, status, tmp_path, monkeypatch
):
    given = []
    monkeypatch.setattr(redis_major, "ARTIFACT", tmp_path / "logs" / "redis-major.json")
    monkeypatch.setattr(redis_major, "run_in", lambda _root, env: given.append(env) or docker)
    assert redis_major.main(["--backups", str(tmp_path / "backups")]) == code
    report = json.loads((tmp_path / "logs" / "redis-major.json").read_text(encoding="utf-8"))
    assert report["status"] == status
    assert given[-1] == {"REDIS_HOST_PORT": "6386"}
