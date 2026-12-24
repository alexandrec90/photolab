import ast
import http.server
import importlib.util
import shutil
import socket
import subprocess
import sys
import threading
import time
import venv
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "scripts" / "album.py"

spec = importlib.util.spec_from_file_location("album_script", SCRIPT)
assert spec is not None
assert spec.loader is not None
album = importlib.util.module_from_spec(spec)
sys.modules["album_script"] = album
spec.loader.exec_module(album)

HOLDER = (
    "import socket, sys, time; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); "
    "open(sys.argv[1], 'w').write(str(s.getsockname()[1])); time.sleep(60)"
)
WRAPPER = "import subprocess, sys; subprocess.run([sys.executable, '-c', sys.argv[1], sys.argv[2]])"
SLEEPS = [sys.executable, "-c", "import time; time.sleep(60)"]


def test_it_imports_only_the_standard_library():
    # devkit's dispatcher starts it under the machine's python, not the project's.
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported = {
        name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
        )
    }

    assert imported <= set(sys.stdlib_module_names)


def test_read_dotenv_keeps_values_and_skips_the_rest():
    text = '# a comment\n\nA=1\nB = two\nC="three"\nURL=postgres://x:y@h/db?a=b\nnot a line\n'

    assert album.read_dotenv(text) == {
        "A": "1",
        "B": "two",
        "C": "three",
        "URL": "postgres://x:y@h/db?a=b",
    }


def test_environment_lets_the_real_environment_win_over_dotenv():
    merged = album.build_environment({"A": "dotenv", "B": "dotenv"}, {"A": "real"})

    assert (merged["A"], merged["B"]) == ("real", "dotenv")


def test_environment_points_the_frontend_at_this_checkouts_ports():
    merged = album.build_environment({"APP_HOST_PORT": "8107", "FRONTEND_HOST_PORT": "5280"}, {})

    assert merged["API_PROXY_TARGET"] == "http://127.0.0.1:8107"
    assert merged["VITE_PORT"] == "5280"


def test_environment_serves_vite_on_the_port_the_dashboard_gateway_hands_it():
    merged = album.build_environment(
        {"APP_HOST_PORT": "8107", "FRONTEND_HOST_PORT": "5280"},
        {"FRONTEND_HOST_PORT": "5281"},
        61234,
    )

    assert merged["VITE_PORT"] == "61234"
    assert merged["API_PROXY_TARGET"] == "http://127.0.0.1:8107"


def test_environment_has_defaults_for_a_bare_clone():
    merged = album.build_environment({}, {})

    assert merged["API_PROXY_TARGET"] == "http://127.0.0.1:8007"
    assert merged["VITE_PORT"] == "5180"


def test_python_prefix_prefers_uv_which_also_provisions():
    assert album.python_prefix("uv") == ["uv", "run", "python"]


def test_python_prefix_finds_the_venv_without_uv(tmp_path):
    folder = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    interpreter = tmp_path / ".venv" / folder
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()

    assert album.python_prefix(None, tmp_path) == [str(interpreter)]


def test_python_prefix_falls_back_to_what_is_running(tmp_path):
    assert album.python_prefix(None, tmp_path) == [sys.executable]


def _checkout(root: Path, pin: str = "3.14", built: str = "3.12") -> Path:
    """A checkout pinned to `pin` whose `.venv` was built on `built`; "" leaves one out."""
    if pin:
        (root / ".devkit.toml").write_text(f'[python]\nversion = "{pin}"\n', encoding="utf-8")
    if built:
        (root / ".venv").mkdir()
        (root / ".venv" / "pyvenv.cfg").write_text(f"version_info = {built}\n", encoding="utf-8")
    return root


class _Uv:
    """Stands in for `subprocess.run`: builds the `.venv` uv would, or fails half way."""

    def __init__(self, root: Path, code: int = 0):
        self.root, self.code = root, code
        self.commands: list[list[str]] = []

    def __call__(self, command, **_):
        self.commands.append(command)
        (self.root / ".venv").mkdir()
        (self.root / ".venv" / "pyvenv.cfg").write_text("version_info = 3.14.2\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, self.code)


PINNED = ["uv", "run", "--python", "3.14", "python"]


def test_a_venv_the_pin_has_moved_past_is_rebuilt_on_the_pin(tmp_path):
    """The dashboard's PC served the album on 3.12 after the project had moved to 3.14."""
    uv = _Uv(_checkout(tmp_path))

    assert album.ready_python("uv", tmp_path, {}, uv) == PINNED
    assert uv.commands == [["uv", "run", "--python", "3.14", "--all-extras", "python", "-V"]]
    assert album.venv_version(tmp_path) == "3.14.2"
    assert not (tmp_path / album.REPLACED_VENV).exists()


def test_a_venv_that_cannot_be_rebuilt_is_put_back(tmp_path, capsys):
    uv = _Uv(_checkout(tmp_path), code=2)

    assert album.ready_python("uv", tmp_path, {}, uv) == ["uv", "run", "python"]
    assert album.venv_version(tmp_path) == "3.12"
    assert "could not build" in capsys.readouterr().out


def test_a_venv_in_use_is_left_alone(tmp_path, monkeypatch, capsys):
    uv = _Uv(_checkout(tmp_path))
    monkeypatch.setattr(album, "venv_in_use", lambda _: True)

    assert album.ready_python("uv", tmp_path, {}, uv) == ["uv", "run", "python"]
    assert uv.commands == []
    assert album.venv_version(tmp_path) == "3.12"
    assert "in use" in capsys.readouterr().out


@pytest.mark.parametrize("built", ["3.14", "3.14.2", ""])
def test_a_venv_on_the_pin_or_not_built_yet_is_not_moved(tmp_path, built):
    uv = _Uv(_checkout(tmp_path, built=built))

    assert album.ready_python("uv", tmp_path, {}, uv) == PINNED
    assert uv.commands == []


def test_without_uv_or_a_pin_the_python_is_the_one_there(tmp_path):
    uv = _Uv(_checkout(tmp_path, pin=""))

    assert album.ready_python("uv", tmp_path, {}, uv) == ["uv", "run", "python"]
    _checkout(tmp_path, built="")
    assert album.ready_python(None, tmp_path, {}, uv) == [sys.executable]
    assert uv.commands == []


@pytest.mark.parametrize(
    ("version", "agrees"), [("3.14", True), ("3.14.2", True), ("3.12.14", False), ("3.1", False)]
)
def test_a_version_agrees_as_far_as_the_pin_says(version, agrees):
    assert album.on_pin(version, "3.14") is agrees


def test_a_running_interpreter_marks_its_venv_in_use_on_windows(tmp_path):
    """Elsewhere a running program's files can be moved, so nothing there is in use."""
    windows = sys.platform == "win32"
    venv.create(tmp_path / "v")
    assert not album.venv_in_use(tmp_path / "v")
    python = tmp_path / "v" / ("Scripts/python.exe" if windows else "bin/python")
    sleeper = subprocess.Popen(  # noqa: S603 - the interpreter this test just made
        [python, *SLEEPS[1:]], start_new_session=True
    )
    try:
        assert album.venv_in_use(tmp_path / "v") is windows
    finally:
        album.stop_tree(sleeper)


@pytest.mark.parametrize(
    ("built", "servers", "expected"),
    [
        ("3.12", 1, ["on_pin = 0", "serving_off_pin = 1"]),
        ("3.12", 0, ["on_pin = 0", "serving_off_pin = 0"]),
        ("3.14.2", 1, ["on_pin = 1", "serving_off_pin = 0"]),
    ],
)
def test_measuring_says_whether_the_album_is_on_its_pin(tmp_path, built, servers, expected):
    root = _checkout(tmp_path, built=built)

    assert album.measure_python(root, lambda _: servers) == expected


def test_measuring_reads_the_checkout_a_worktree_hangs_off(tmp_path):
    main, tree = tmp_path / "main", tmp_path / "tree"
    main.mkdir()
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    for arguments in (
        ["init", "-q"],
        [*identity, "commit", "-q", "--allow-empty", "-m", "x"],
        ["worktree", "add", "-q", "--detach", str(tree)],
    ):
        command = [shutil.which("git") or "git", *arguments]
        subprocess.run(command, cwd=main, check=True)  # noqa: S603 - this test's own commands

    assert album.main_checkout(tree) == main.resolve()
    assert album.main_checkout(main) == main.resolve()


def test_album_servers_counts_those_of_this_checkouts_venv(tmp_path, monkeypatch):
    asked = {}

    def run(command, env, **_):
        asked.update(query=command[-1], venv=env["ALBUM_VENV"])
        return subprocess.CompletedProcess(command, 0, stdout="2\r\n")

    monkeypatch.setattr(album.subprocess, "run", run)

    assert album.album_servers(tmp_path) == 2
    assert asked["venv"].startswith(str(tmp_path / ".venv"))
    assert "photolab serve" in asked["query"]


def test_pinned_python_is_the_manifests_or_nothing(tmp_path):
    assert album.pinned_python(tmp_path) == ""
    _checkout(tmp_path, built="")
    assert album.pinned_python(tmp_path) == "3.14"
    (tmp_path / ".devkit.toml").write_text("[python\n", encoding="utf-8")
    assert album.pinned_python(tmp_path) == ""


def test_setup_starts_only_the_database_in_docker():
    commands = album.setup_commands(["uv", "run", "python"], "npm", has_node_modules=True)

    assert commands[0] == ["docker", "compose", "up", "--detach", "--wait", "db"]
    assert commands[1] == ["uv", "run", "python", "-m", "alembic", "upgrade", "head"]
    assert len(commands) == 2


def test_setup_installs_the_frontend_only_when_it_is_missing():
    commands = album.setup_commands(["python"], "npm", has_node_modules=False)

    assert commands[-1][:4] == ["npm", "--prefix", "frontend", "install"]


def test_servers_never_widen_past_loopback():
    (api, _), _ = album.server_commands(["python"], "node", {"APP_HOST_PORT": "8107"})

    assert api == ["python", "-m", "photolab", "serve", "--port", "8107"]
    assert "--host" not in api


def test_vite_runs_directly_so_that_stopping_it_really_stops_it():
    _, (frontend, cwd) = album.server_commands(["python"], "node", {})

    assert frontend[0] == "node"
    assert cwd.name == "frontend"


def test_vite_neither_writes_nor_obeys_a_lock_its_forced_stop_would_orphan():
    _, (frontend, _) = album.server_commands(["python"], "node", {})

    assert "--bypass-lock" in frontend


def test_run_servers_stops_the_other_when_one_exits(tmp_path):
    quick = [sys.executable, "-c", "raise SystemExit(4)"]

    code = album.run_servers(
        [(SLEEPS, tmp_path), (quick, tmp_path)], dict(album.os.environ), threading.Event()
    )

    assert code == 4


def test_stopping_a_server_stops_what_it_started(tmp_path):
    # On Windows `node` can be nvm's shim and a venv's python is a redirector, so what Popen
    # holds is a parent, and ending only that leaves the real server holding its port.
    port_file = tmp_path / "port"
    wrapper = [sys.executable, "-c", WRAPPER, HOLDER, str(port_file)]
    quick = [
        sys.executable,
        "-c",
        "import pathlib, sys, time\n"
        "path = pathlib.Path(sys.argv[1])\n"
        "while not path.exists() or not path.read_text(): time.sleep(0.05)",
        str(port_file),
    ]

    album.run_servers(
        [(wrapper, tmp_path), (quick, tmp_path)], dict(album.os.environ), threading.Event()
    )

    try:
        socket.create_connection(("127.0.0.1", int(port_file.read_text())), timeout=1).close()
    except OSError:
        return
    raise AssertionError("the real server outlived the stop")


def test_stopping_a_server_kills_what_will_not_stop(tmp_path):
    port_file = tmp_path / "port"
    stubborn = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " + HOLDER
    server = subprocess.Popen(  # noqa: S603 - this test's own constants, not input
        [sys.executable, "-c", WRAPPER, stubborn, str(port_file)], start_new_session=True
    )
    deadline = time.monotonic() + 10
    while not (port_file.exists() and port_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.02)

    album.stop_tree(server, grace=0.5)

    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", int(port_file.read_text())), timeout=1).close()


def test_stop_tree_is_harmless_on_a_server_that_already_ended():
    server = subprocess.Popen([sys.executable, "-c", "raise SystemExit(5)"])
    server.wait()

    album.stop_tree(server)

    assert server.returncode == 5


def test_wait_for_exit_returns_when_the_process_ends():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
    waiter = threading.Thread(target=album.wait_for_exit, args=(process.pid,), daemon=True)
    if sys.platform != "win32":
        # A child nobody has reaped still has a PID there; reap it, as a real launcher's
        # parent would.
        threading.Thread(target=process.wait, daemon=True).start()

    waiter.start()
    waiter.join(timeout=10)

    assert not waiter.is_alive()
    process.wait()


def test_wait_for_exit_leaves_a_live_process_alone():
    # The trap this guards against: `os.kill(pid, 0)` on Windows terminates the process.
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    waiter = threading.Thread(target=album.wait_for_exit, args=(process.pid,), daemon=True)

    waiter.start()
    waiter.join(timeout=0.5)

    assert waiter.is_alive()
    assert process.poll() is None
    process.kill()
    process.wait()


def test_closing_the_terminal_stops_the_servers(tmp_path):
    # From a task, the launcher ending is the only signal there is: no Ctrl+C ever arrives.
    launcher = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
    threading.Thread(target=launcher.wait, daemon=True).start()
    stop = threading.Event()

    album.watch_launcher(launcher.pid, stop)
    code = album.run_servers([(SLEEPS, tmp_path)], dict(album.os.environ), stop)

    assert stop.is_set()
    assert code == 0


class _Answers(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200 if self.path == "/api/stats" else 503)
        self.end_headers()

    def log_message(self, *_) -> None:
        pass


def test_is_up_asks_the_real_thing():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Answers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    try:
        assert album.is_up(f"{base}/api/stats")
        assert not album.is_up(f"{base}/other")
    finally:
        server.shutdown()
        server.server_close()


def test_is_up_is_false_when_nothing_listens():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    assert not album.is_up(f"http://127.0.0.1:{port}/api/stats")


def test_open_when_ready_waits_for_both_servers():
    answers = iter([False, True])
    opened: list[str] = []

    done = album.open_when_ready("http://album", lambda _: next(answers), opened.append)

    assert done
    assert opened == ["http://album"]


def test_open_when_ready_gives_up_quietly():
    opened: list[str] = []

    assert not album.open_when_ready("http://a", lambda _: False, opened.append, timeout=0)
    assert opened == []


def test_parse_args_can_skip_the_browser():
    assert album.parse_args(["--no-open"]).no_open
    assert not album.parse_args([]).no_open


def test_parse_args_takes_a_port_and_defaults_to_none():
    assert album.parse_args(["--port", "61234"]).port == 61234
    assert album.parse_args([]).port is None


def test_main_runs_on_the_example_without_a_dotenv(tmp_path, monkeypatch, capsys):
    """The dashboard host's checkout had no `.env`, and the album answered 503 over it."""
    (tmp_path / ".env.example").write_text("PHOTO_LIBRARY_HOST_DIR=./photos\n", encoding="utf-8")
    monkeypatch.setattr(album, "ROOT", tmp_path)
    given = []

    def run(command, env, **_):
        given.append(env["PHOTO_LIBRARY_HOST_DIR"])
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(album.subprocess, "run", run)
    monkeypatch.delenv("PHOTO_LIBRARY_HOST_DIR", raising=False)

    assert album.main(["--no-open"]) == 7, "it got as far as the setup steps"
    assert given == ["./photos"]
    said = capsys.readouterr().out
    assert "no .env" in said
    assert "PHOTO_LIBRARY_HOST_DIR" in said
    assert not (tmp_path / ".env").exists(), "the person's own file is theirs to write"


def test_a_dotenv_wins_over_the_example(tmp_path):
    (tmp_path / ".env.example").write_text("A=example\n", encoding="utf-8")
    assert album.settings_file(tmp_path) == tmp_path / ".env.example"
    (tmp_path / ".env").write_text("A=mine\n", encoding="utf-8")
    assert album.settings_file(tmp_path) == tmp_path / ".env"


def test_main_says_what_to_do_with_neither_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(album, "ROOT", tmp_path)

    assert album.main([]) == 1
    assert ".env.example" in capsys.readouterr().out


def test_main_stops_at_a_setup_step_that_fails(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("A=1\n", encoding="utf-8")
    monkeypatch.setattr(album, "ROOT", tmp_path)
    monkeypatch.setattr(
        album.subprocess, "run", lambda *_, **__: subprocess.CompletedProcess([], 7)
    )

    assert album.main(["--no-open"]) == 7
    assert "docker compose up" in capsys.readouterr().out
