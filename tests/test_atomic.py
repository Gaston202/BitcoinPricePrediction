"""Writers replace files atomically, so the dashboard never reads half a results or data file."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from src.atomic import atomic_path

ROOT = Path(__file__).resolve().parents[1]
WRITERS = {"to_csv", "to_parquet", "savefig", "write_text", "write_bytes", "to_json", "dump"}


def test_the_target_appears_only_complete(tmp_path):
    target = tmp_path / "metrics.csv"
    target.write_text("old\n")
    with atomic_path(target) as tmp:
        pd.DataFrame({"a": [1, 2]}).to_csv(tmp, index=False)
        assert target.read_text() == "old\n"  # a reader still sees the old file while the new one is written
    assert target.read_text() == "a\n1\n2\n"
    assert [p.name for p in tmp_path.iterdir()] == ["metrics.csv"]


def test_a_failed_write_keeps_the_old_file_and_leaves_no_temp_file(tmp_path):
    target = tmp_path / "metrics.csv"
    target.write_text("old\n")
    with pytest.raises(RuntimeError), atomic_path(target) as tmp:
        tmp.write_text("half")
        raise RuntimeError("disk full")
    assert target.read_text() == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["metrics.csv"]


def test_a_half_written_file_is_never_listed_by_a_glob(tmp_path):
    with atomic_path(tmp_path / "fig.png") as tmp:
        tmp.write_bytes(b"half")
        assert tmp.parent == tmp_path and list(tmp_path.glob("*.png")) == []
    assert [p.name for p in tmp_path.glob("*.png")] == ["fig.png"]


def _direct_writes(path: Path) -> list[str]:
    """Calls that write a file without atomic_path: their target is anything but the `tmp` it yields."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in WRITERS):
            continue
        f = node.func
        if f.attr in ("write_text", "write_bytes"):
            target = f.value
        elif f.attr == "dump":  # joblib.dump(obj, path); json.dump writes to an open handle, never a path
            if not (isinstance(f.value, ast.Name) and f.value.id == "joblib"):
                continue
            target = node.args[1]
        else:
            target = node.args[0] if node.args else None
        if target is None:  # df.to_json() returning a string
            continue
        if not (isinstance(target, ast.Name) and target.id == "tmp"):
            found.append(f"{path.relative_to(ROOT)}:{node.lineno} {ast.unparse(node)[:80]}")
    return found


def test_every_writer_in_src_and_scripts_writes_atomically():
    files = [*ROOT.joinpath("src").rglob("*.py"), *ROOT.joinpath("scripts").rglob("*.py")]
    assert [w for f in files for w in _direct_writes(f)] == []
