"""Export the final-report figures (agent pipeline, verdict under both fills, forward test) to reports/figures/.

python scripts/make_final_figures.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.visualization.final_figures import make_all  # noqa: E402
from src.visualization.style import apply_style  # noqa: E402

if __name__ == "__main__":
    apply_style()
    for name in make_all():
        print(f"reports/figures/{name}.png")
