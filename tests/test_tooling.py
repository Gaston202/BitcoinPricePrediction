"""Developer tooling stays in sync: the pre-commit hook and CI must run the same ruff."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pre_commit_and_ci_pin_the_same_ruff_version() -> None:
    # CI installs the version from requirements-dev.txt; pre-commit uses its own `rev`. If they differ, a commit
    # formatted by the hook can fail `ruff format --check` in CI (or the reverse).
    requirements = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    hook = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    pinned = re.search(r"^ruff==(\S+)$", requirements, re.MULTILINE).group(1)
    rev = re.search(r"ruff-pre-commit\s+rev:\s*v(\S+)", hook).group(1)
    assert rev == pinned
