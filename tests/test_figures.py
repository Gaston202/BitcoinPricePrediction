"""Every figure the report, slides and guide embed has a producer, so `make all` can rebuild it.

The figures are PNGs in reports/figures/; a notebook or src/visualization/final_figures.py writes each one with
`save(fig, "<name>")`. When a notebook is rewritten, a figure the report still uses can lose its producer
silently: the PNG stays, but nothing regenerates it.
"""

import json
import re
from pathlib import Path

from src.visualization.final_figures import FIGURES

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = ("build_report.py", "build_slides.py", "build_guide.py")
NAME = r"\d\d_[a-z0-9_]+"


def _used_by_the_documents() -> set[str]:
    text = "".join((ROOT / "tools" / "report" / b).read_text() for b in BUILDERS)
    return set(re.findall(rf'"({NAME})\.png"', text)) | set(re.findall(rf'figure\("({NAME})"', text))


def _saved_by_the_notebooks() -> set[str]:
    names = set()
    for nb in (ROOT / "notebooks").glob("0*.ipynb"):
        code = "".join("".join(c["source"]) for c in json.loads(nb.read_text())["cells"] if c["cell_type"] == "code")
        names |= set(re.findall(rf'save\([^,]+,\s*"({NAME})"', code))
    return names


def test_every_figure_the_documents_use_has_a_producer():
    produced = _saved_by_the_notebooks() | set(FIGURES)
    assert _used_by_the_documents() - produced == set()
