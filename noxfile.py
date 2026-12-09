#!/usr/bin/env -S uv run --script  # noqa: EXE001
# /// script
#    dependencies = ["nox", "nox-uv"]
# ///
"""Nox setup."""

import os
import re
import shutil
from pathlib import Path

import nox
from nox_uv import session

nox.needs_version = ">=2024.3.2"
nox.options.default_venv_backend = "uv"

DIR = Path(__file__).parent.resolve()

# =============================================================================
# Linting


@session(uv_groups=["lint"], reuse_venv=True, default=True)
def lint(s: nox.Session, /) -> None:
    """Run the linter."""
    s.notify("precommit")
    s.notify("pylint")
    s.notify("mypy")


@session(uv_groups=["lint"], reuse_venv=True)
def precommit(s: nox.Session, /) -> None:
    """Run the pre-commit hooks (via prek)."""
    # Not a real commit -- no-commit-to-branch would always fail here.
    # Merge into any SKIP already set, rather than clobber it.
    skip = ",".join(filter(None, [os.environ.get("SKIP"), "no-commit-to-branch"]))
    s.run("prek", "run", "--all-files", *s.posargs, env={"SKIP": skip})


@session(uv_groups=["lint"], reuse_venv=True)
def pylint(s: nox.Session, /) -> None:
    """Run PyLint."""
    s.run("pylint", "src/jaxmore", *s.posargs)


@session(uv_groups=["lint"], reuse_venv=True)
def mypy(s: nox.Session, /) -> None:
    """Run mypy."""
    s.run("mypy", "src/jaxmore", *s.posargs)


# =============================================================================
# Testing


@session(uv_groups=["test"], reuse_venv=True, default=True)
def test(s: nox.Session, /) -> None:
    """Run the unit and regular tests."""
    s.notify("pytest", posargs=s.posargs)


@session(uv_groups=["test"], reuse_venv=True)
def pytest(s: nox.Session, /) -> None:
    """Run the unit and regular tests."""
    s.run("pytest", *s.posargs)


@session(uv_groups=["test"], reuse_venv=True)
def benchmark(s: nox.Session, /) -> None:
    """Run benchmark tests."""
    s.run(
        "pytest",
        "tests/benchmark/",
        "--benchmark-enable",
        "--benchmark-json=benchmark-results.json",
        *s.posargs,
    )


# =============================================================================
# Documentation


@session(uv_groups=["docs"], reuse_venv=True)
def docs(s: nox.Session, /) -> None:
    """Build the docs. Pass "--serve" to serve them instead."""
    if "--serve" in s.posargs:
        s.run("zensical", "serve", *(a for a in s.posargs if a != "--serve"))
        return

    s.run("zensical", "build", "--clean", "--strict", *s.posargs)

    # A code block that raises is rendered as a traceback on its page, and the
    # build still succeeds. Look for those, since they are broken examples.
    broken = [
        str(page.relative_to(DIR))
        for page in DIR.joinpath("site").rglob("*.html")
        if "Traceback (most recent call last)"
        in re.sub(r"<[^>]+>", "", page.read_text(encoding="utf-8"))
    ]
    if broken:
        s.error("A code block failed to run on: " + ", ".join(broken))


# =============================================================================
# Build


@session(uv_groups=["build"])
def build(s: nox.Session, /) -> None:
    """Build an SDist and wheel."""
    build_path = DIR.joinpath("build")
    if build_path.exists():
        shutil.rmtree(build_path)

    s.run("python", "-m", "build")


# =============================================================================

if __name__ == "__main__":
    nox.main()
