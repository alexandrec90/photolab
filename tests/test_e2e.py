"""`scripts/e2e.py`, the local tier's runner, and the deselection that keeps the tier local."""

import ast
import importlib.util
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "e2e.py"

spec = importlib.util.spec_from_file_location("e2e_script", SCRIPT)
assert spec is not None
assert spec.loader is not None
e2e = importlib.util.module_from_spec(spec)
sys.modules["e2e_script"] = e2e
spec.loader.exec_module(e2e)

REPORT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
  <testcase classname="tests.test_album_e2e" name="test_opens" time="1.0"/>
  <testcase classname="tests.test_album_e2e" name="test_scans" time="1.0">
    <failure message="AssertionError: no photo&#10;more detail">trace</failure>
  </testcase>
  <testcase classname="tests.test_album_e2e" name="test_db" time="0.1">
    <error message="failed on setup with Docker down">trace</error>
  </testcase>
  <testcase classname="tests.test_album_e2e.TestStop" name="test_ports" time="0.0">
    <skipped message="no node" type="pytest.skip">skip</skipped>
  </testcase>
</testsuite></testsuites>
"""


def write_report(path: Path, body: str = REPORT) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_it_imports_only_the_standard_library():
    # The scheduler may start it under the machine's python, not the project's.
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

    assert imported <= set(sys.stdlib_module_names) | {"__future__"}


@pytest.mark.parametrize(
    ("windows", "relative"), [(True, "Scripts/python.exe"), (False, "bin/python")]
)
def test_venv_python_prefers_the_checkouts_own_interpreter(
    tmp_path: Path, windows: bool, relative: str
):
    interpreter = tmp_path / ".venv" / relative
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("", encoding="utf-8")

    assert e2e.venv_python(tmp_path, "fallback", windows=windows) == str(interpreter)


def test_venv_python_falls_back_without_a_venv(tmp_path: Path):
    assert e2e.venv_python(tmp_path, "fallback", windows=True) == "fallback"


def test_python_prefix_goes_through_uv_with_the_dev_extra_and_the_lock_untouched(
    tmp_path: Path,
):
    # Regression: the scheduler's checkout had no `.venv`, so the machine's Python ran the
    # tier and died importing PIL in conftest before a single test executed.
    prefix = e2e.python_prefix(tmp_path, "fallback", "uv")

    assert prefix == ["uv", "run", "--frozen", "--extra", "dev", "python"]


def test_python_prefix_without_uv_is_the_venv_else_the_fallback(tmp_path: Path):
    assert e2e.python_prefix(tmp_path, "fallback", None, windows=True) == ["fallback"]

    interpreter = tmp_path / ".venv" / "Scripts/python.exe"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("", encoding="utf-8")

    assert e2e.python_prefix(tmp_path, "fallback", None, windows=True) == [str(interpreter)]


@pytest.mark.parametrize(
    ("classname", "name", "expected"),
    [
        ("tests.test_x", "test_y", "tests/test_x.py::test_y"),
        ("tests.test_x.TestY", "test_z", "tests/test_x.py::TestY::test_z"),
        ("", "tests.test_broken", "tests.test_broken"),
        ("tests.test_x", "test_y[a b]", "tests/test_x.py::test_y[a_b]"),
    ],
)
def test_pytest_id_names_a_case_as_pytests_summary_does(classname, name, expected):
    assert e2e.pytest_id(classname, name) == expected


def test_cases_reads_every_outcome(tmp_path: Path):
    found = e2e.cases(write_report(tmp_path / "junit.xml"))

    assert found == [
        e2e.Case("tests/test_album_e2e.py::test_opens", e2e.PASSED),
        e2e.Case(
            "tests/test_album_e2e.py::test_scans",
            e2e.FAILED,
            "AssertionError: no photo\nmore detail",
        ),
        e2e.Case(
            "tests/test_album_e2e.py::test_db", e2e.FAILED, "failed on setup with Docker down"
        ),
        e2e.Case("tests/test_album_e2e.py::TestStop::test_ports", e2e.SKIPPED, "no node"),
    ]


@pytest.mark.parametrize("body", [None, "<testsuites><unclosed"])
def test_cases_of_a_missing_or_broken_report_is_none(tmp_path: Path, body: str | None):
    report = tmp_path / "junit.xml"
    if body is not None:
        write_report(report, body)

    assert e2e.cases(report) == []


def test_verdict_keeps_a_green_run_green():
    code, lines = e2e.verdict(0, [e2e.Case("t.py::a", e2e.PASSED)], strict=True)

    assert (code, lines) == (0, [])


def test_verdict_prints_each_failure_and_error_as_a_failed_line():
    found = [
        e2e.Case("t.py::a", e2e.PASSED),
        e2e.Case("t.py::b", e2e.FAILED, "boom\nsecond line"),
        e2e.Case("t.py::c", e2e.FAILED, ""),
    ]

    code, lines = e2e.verdict(1, found, strict=False)

    assert code == 1
    assert lines == ["FAILED t.py::b - boom", "FAILED t.py::c - no reason given"]


@pytest.mark.parametrize("found", [[], [e2e.Case("t.py::a", e2e.SKIPPED, "no docker")]])
def test_verdict_makes_a_run_that_executed_nothing_red(found):
    code, lines = e2e.verdict(0, found, strict=False)

    assert code != 0
    assert lines[-1] == "e2e: no local test executed, which is not a pass"


def test_verdict_lists_a_skip_by_hand_without_failing():
    found = [e2e.Case("t.py::a", e2e.PASSED), e2e.Case("t.py::b", e2e.SKIPPED, "no node")]

    assert e2e.verdict(0, found, strict=False) == (0, ["SKIPPED t.py::b - skipped: no node"])


def test_verdict_fails_a_skip_under_the_scheduler():
    found = [e2e.Case("t.py::a", e2e.PASSED), e2e.Case("t.py::b", e2e.SKIPPED, "no node")]

    code, lines = e2e.verdict(0, found, strict=True)

    assert code != 0
    assert lines[0] == "FAILED t.py::b - skipped: no node"


def test_pytest_argv_selects_the_tier_after_addopts(tmp_path: Path):
    argv = e2e.pytest_argv(["py"], tmp_path / "r.xml")

    assert argv[:4] == ["py", "-m", "pytest", "tests"]
    assert argv[argv.index("tests") + 1 : argv.index("tests") + 3] == ["-m", "local"]
    assert f"--junitxml={tmp_path / 'r.xml'}" in argv


def test_pytest_argv_runs_named_ids_in_place_of_the_whole_tier(tmp_path: Path):
    argv = e2e.pytest_argv(["py"], tmp_path / "r.xml", ["tests/test_album_e2e.py::test_x"])

    assert "tests" not in argv
    assert argv[3:6] == ["tests/test_album_e2e.py::test_x", "-m", "local"]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], (e2e.MARKER, [])),
        (["t.py::a"], (e2e.MARKER, ["t.py::a"])),
        (["--ci"], (e2e.CI_MARKER, [])),
        (["--ci", "t.py::a"], (e2e.CI_MARKER, ["t.py::a"])),
        (["t.py::a", "--ci"], (e2e.CI_MARKER, ["t.py::a"])),
    ],
)
def test_split_args_picks_the_tier_and_keeps_the_ids(argv, expected):
    assert e2e.split_args(argv) == expected


def test_pytest_argv_selects_the_ci_tier_when_asked(tmp_path: Path):
    argv = e2e.pytest_argv(["py"], tmp_path / "r.xml", marker=e2e.CI_MARKER)

    assert argv[argv.index("tests") + 1 : argv.index("tests") + 3] == ["-m", "ci_e2e"]


def test_verdict_names_the_ci_tier_when_it_executed_nothing():
    code, lines = e2e.verdict(0, [], strict=True, marker=e2e.CI_MARKER)

    assert code != 0
    assert lines[-1] == "e2e: no ci_e2e test executed, which is not a pass"


def fake_runner(report: Path, code: int, body: str | None, calls: list[dict[str, Any]]):
    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"argv": argv, **kwargs})
        if body is not None:
            write_report(report, body)
        return subprocess.CompletedProcess(argv, code, stdout="pytest said\n", stderr="")

    return run


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    report = tmp_path / "logs" / "e2e-junit.xml"
    monkeypatch.setattr(e2e, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(e2e, "REPORT", report)
    return report


def test_main_prints_the_failures_and_exits_red(isolated: Path, capsys):
    calls: list[dict[str, Any]] = []

    code = e2e.main([], runner=fake_runner(isolated, 1, REPORT, calls), env={})

    out = capsys.readouterr().out
    assert code == 1
    assert "pytest said" in out
    assert "FAILED tests/test_album_e2e.py::test_scans - AssertionError: no photo" in out
    assert "SKIPPED tests/test_album_e2e.py::TestStop::test_ports - skipped: no node" in out
    assert "e2e: report in logs/e2e-junit.xml" in out
    assert calls[0]["env"]["PYTHONUTF8"] == "1"
    assert calls[0]["creationflags"] == e2e.NO_WINDOW
    assert calls[0]["cwd"] == isolated.parent.parent


def test_main_runs_pytest_through_uv_when_it_is_on_path(isolated: Path):
    calls: list[dict[str, Any]] = []
    runner = fake_runner(isolated, 0, REPORT, calls)

    e2e.main([], runner=runner, env={}, which=lambda name: f"/bin/{name}")

    assert calls[0]["argv"][:8] == [
        "/bin/uv",
        "run",
        "--frozen",
        "--extra",
        "dev",
        "python",
        "-m",
        "pytest",
    ]


def test_main_is_red_under_the_scheduler_for_a_skip(isolated: Path):
    body = REPORT.replace("<failure", "<!--").replace("</failure>", "-->")
    body = body.replace("<error", "<!--").replace("</error>", "-->")

    assert e2e.main([], runner=fake_runner(isolated, 0, body, []), env={}) == 0
    assert e2e.main([], runner=fake_runner(isolated, 0, body, []), env={"DEVKIT_E2E": "1"}) != 0


def test_borrow_dotenv_copies_the_example_when_there_is_no_env(tmp_path: Path):
    (tmp_path / ".env.example").write_text("DATABASE_URL=postgresql://x\n", encoding="utf-8")

    made = e2e.borrow_dotenv(tmp_path)

    assert made == tmp_path / ".env"
    assert made.read_text(encoding="utf-8") == "DATABASE_URL=postgresql://x\n"


def test_borrow_dotenv_never_touches_an_existing_env(tmp_path: Path):
    (tmp_path / ".env.example").write_text("A=example\n", encoding="utf-8")
    (tmp_path / ".env").write_text("A=mine\n", encoding="utf-8")

    assert e2e.borrow_dotenv(tmp_path) is None
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "A=mine\n"


def test_borrow_dotenv_without_an_example_makes_nothing(tmp_path: Path):
    assert e2e.borrow_dotenv(tmp_path) is None
    assert not (tmp_path / ".env").exists()


def test_main_runs_a_checkout_without_env_on_the_example_and_removes_it(isolated: Path, capsys):
    root = isolated.parent.parent
    (root / ".env.example").write_text("DATABASE_URL=postgresql://x\n", encoding="utf-8")
    seen: list[bool] = []
    inner = fake_runner(isolated, 0, REPORT, [])

    def runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append((root / ".env").is_file())
        return inner(argv, **kwargs)

    e2e.main([], runner=runner, env={})

    assert seen == [True]
    assert not (root / ".env").exists()
    assert "no .env, running with a copy of .env.example" in capsys.readouterr().out


def test_main_keeps_an_existing_env(isolated: Path):
    root = isolated.parent.parent
    (root / ".env.example").write_text("A=example\n", encoding="utf-8")
    (root / ".env").write_text("A=mine\n", encoding="utf-8")

    e2e.main([], runner=fake_runner(isolated, 0, REPORT, []), env={})

    assert (root / ".env").read_text(encoding="utf-8") == "A=mine\n"


def test_main_with_ci_runs_the_ci_tier_under_the_same_contract(isolated: Path, capsys):
    calls: list[dict[str, Any]] = []

    code = e2e.main(["--ci"], runner=fake_runner(isolated, 1, REPORT, calls), env={})

    argv = calls[0]["argv"]
    assert argv[argv.index("tests") + 2] == "ci_e2e"
    assert "--ci" not in argv
    assert code == 1
    assert "FAILED tests/test_album_e2e.py::test_scans - AssertionError: no photo" in (
        capsys.readouterr().out
    )


def test_main_with_ci_fails_a_skip_under_devkit_e2e(isolated: Path):
    body = REPORT.replace("<failure", "<!--").replace("</failure>", "-->")
    body = body.replace("<error", "<!--").replace("</error>", "-->")
    strict = {"DEVKIT_E2E": "1"}

    assert e2e.main(["--ci"], runner=fake_runner(isolated, 0, body, []), env=strict) != 0


def test_main_with_ci_is_red_when_nothing_ran(isolated: Path, capsys):
    code = e2e.main(["--ci"], runner=fake_runner(isolated, 0, None, []), env={})

    assert code != 0
    assert "no ci_e2e test executed" in capsys.readouterr().out


def test_main_is_red_when_pytest_wrote_no_report_even_with_a_stale_one(isolated: Path, capsys):
    isolated.parent.mkdir()
    write_report(isolated, REPORT.replace("<failure", "<!--").replace("</failure>", "-->"))

    code = e2e.main([], runner=fake_runner(isolated, 0, None, []), env={})

    assert code != 0
    assert "no local test executed" in capsys.readouterr().out


def test_main_says_when_the_run_never_reached_pytests_report(isolated: Path, capsys):
    # 598a3a8b: a first run in a fresh tree named a report that did not exist.
    def silent(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(["uv", "run", "pytest"], 2, stdout="", stderr="")

    code = e2e.main([], runner=silent, env={})

    out = capsys.readouterr().out
    assert code != 0
    assert "e2e: no report was written: `uv run pytest` exited 2, and printed nothing" in out
    assert "report in" not in out


def test_unreported_is_quiet_once_the_report_exists(tmp_path: Path):
    report = tmp_path / "r.xml"
    loud = subprocess.CompletedProcess(["uv"], 1, stdout="", stderr="error: stale lock\n")
    assert e2e.unreported(report, loud) == ["e2e: no report was written: `uv` exited 1"]
    report.write_text("<testsuites/>", encoding="utf-8")
    assert e2e.unreported(report, loud) == []


def test_the_default_run_deselects_the_tier_and_registers_its_marker():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    options = config["tool"]["pytest"]["ini_options"]
    addopts = shlex.split(options["addopts"])

    assert addopts[addopts.index("-m") + 1] == "not local and not ci_e2e"
    for tier in (e2e.MARKER, e2e.CI_MARKER):
        assert any(marker.startswith(f"{tier}:") for marker in options["markers"])


def test_the_album_e2e_test_is_in_both_tiers():
    tree = ast.parse((ROOT / "tests" / "test_album_e2e.py").read_text(encoding="utf-8"))
    marks = [
        ast.unparse(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets)
    ]

    assert marks == ["[pytest.mark.local, pytest.mark.ci_e2e]"]


def test_the_pr_gate_runs_the_ci_tier_on_the_default_branch_only():
    gate = (ROOT / ".github" / "workflows" / "pr-gate.yml").read_text(encoding="utf-8")
    job = gate[gate.index("\n  e2e:") :]

    assert "uv run python scripts/e2e.py --ci" in job
    assert "github.event_name != 'pull_request'" in job
    assert "needs: devkit-drift" in job


def test_bound_env_points_compose_at_the_never_healthy_db_in_its_own_project():
    env = e2e.bound_env({"PATH": "/bin", "COMPOSE_PROJECT_NAME": "photolab"})
    assert env["PATH"] == "/bin"
    assert env["COMPOSE_FILE"] == str(e2e.NEVER_HEALTHY)
    assert e2e.NEVER_HEALTHY.is_file()
    assert env["COMPOSE_PROJECT_NAME"] == e2e.BOUND_PROJECT != "photolab"
    assert env["E2E_POSTGRES_SECONDS"] == str(e2e.BOUND_SECONDS)


@pytest.mark.parametrize(
    ("output", "named"),
    [
        ("Failed: docker compose up did not finish within 30s -- is it?", 1),
        ("1 passed", 0),
        ("", 0),
    ],
)
def test_measure_lines_print_the_hold_and_whether_it_was_named(output, named):
    assert e2e.measure_lines(41.6, output) == ["hold_seconds = 42", f"named = {named}"]


def test_main_with_the_measure_flag_measures_instead_of_running_the_tier(isolated, monkeypatch):
    seen: list[Any] = []
    monkeypatch.setattr(e2e, "measure_postgres_bound", lambda env, which: seen.append(env) or 0)

    def runner(*_args, **_kwargs):
        raise AssertionError("the tier ran")

    assert e2e.main([e2e.MEASURE_FLAG], runner=runner, env={"A": "1"}) == 0
    assert seen == [{"A": "1"}]


def test_measure_postgres_bound_prints_the_hold_of_what_it_ran(isolated, monkeypatch, capsys):
    said = "docker compose up did not finish within 30s"
    monkeypatch.setattr(
        e2e, "pytest_argv", lambda *_a, **_k: [sys.executable, "-c", f"print({said!r})"]
    )

    assert e2e.measure_postgres_bound({}, which=lambda _name: None) == 0

    out = capsys.readouterr().out
    assert said in out
    assert "named = 1" in out
    seconds = int(out.split("hold_seconds = ")[1].split()[0])
    assert 0 <= seconds < 30


def test_measure_postgres_bound_ends_a_run_that_outlasts_its_own_limit(
    isolated, monkeypatch, capsys
):
    monkeypatch.setattr(e2e, "MEASURE_LIMIT", 2)
    monkeypatch.setattr(
        e2e, "pytest_argv", lambda *_a, **_k: [sys.executable, "-c", "import time; time.sleep(60)"]
    )

    e2e.measure_postgres_bound({}, which=lambda _name: None)

    out = capsys.readouterr().out
    assert "named = 0" in out
    assert 2 <= int(out.split("hold_seconds = ")[1].split()[0]) < 30
