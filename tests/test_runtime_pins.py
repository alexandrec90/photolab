"""Each runtime is pinned in several files, and they name one version.

A pin left behind says nothing: CI passes on the old interpreter while the image ships the
new one. No updater moves these together, so this is what notices half a move.
"""

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))


def workflow_pins(text: str, runtime: str) -> set[str]:
    """Every literal `<runtime>-version:` a workflow sets; an expression is not a pin."""
    return set(re.findall(rf"^\s*{runtime}-version:\s*['\"]?(\d[\d.]*)", text, re.MULTILINE))


def image_pins(text: str, image: str) -> set[str]:
    """The version of every `FROM <image>:` or `image: <image>:` line."""
    return set(re.findall(rf"^\s*(?:FROM|image:)\s+{image}:(\d[\d.]*)", text, re.MULTILINE))


def _read(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def _workflow_pins(runtime: str) -> set[str]:
    found = (workflow_pins(path.read_text(encoding="utf-8"), runtime) for path in WORKFLOWS)
    return set().union(*found)


def test_python_is_one_version_everywhere():
    pinned = {tomllib.loads(_read(".devkit.toml"))["python"]["version"]}
    assert _workflow_pins("python") == pinned
    assert image_pins(_read("Dockerfile"), "python") == pinned


def test_node_is_one_version_everywhere():
    pinned = image_pins(_read("docker-compose.yml"), "node")
    assert len(pinned) == 1
    assert _workflow_pins("node") == pinned


def test_redis_is_one_major_everywhere():
    pinned = image_pins(_read("docker-compose.yml"), "redis")
    assert len(pinned) == 1
    in_ci = (
        image_pins(path.read_text(encoding="utf-8"), "mirror.gcr.io/library/redis")
        for path in WORKFLOWS
    )
    assert set().union(*in_ci) == pinned


def test_a_pin_left_behind_is_seen():
    text = 'with:\n  python-version: "3.12"\nwith:\n  python-version: 3.14\n'
    assert workflow_pins(text, "python") == {"3.12", "3.14"}


def test_an_expression_and_a_comment_are_not_pins():
    text = "  python-version: ${{ inputs.python-version }}\n  # python-version: 3.11\n"
    assert workflow_pins(text, "python") == set()


def test_images_are_read_from_a_dockerfile_and_from_compose():
    assert image_pins("FROM python:3.14-slim AS base\nFROM base AS dev\n", "python") == {"3.14"}
    assert image_pins("    image: node:26-alpine\n    image: redis:7\n", "node") == {"26"}
