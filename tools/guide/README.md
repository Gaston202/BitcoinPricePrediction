# Project guide builder

`build_guide.py` extends the 16-page project guide with the final phases and writes `docs/project_guide.pdf`. Every
figure comes from `reports/figures/` (run `make figures notebooks` first).

```bash
python -m venv .venv-guide && . .venv-guide/bin/activate
pip install -r tools/guide/requirements.txt
python tools/guide/build_guide.py docs/project_guide.pdf
```

- **Run it from the repository root, with the full git history:** it reads the original guide from commit `4e23f2a`,
  so it never extends an already-extended guide.
- **Fonts:** it uses the Arial fonts in `/System/Library/Fonts/Supplemental` (macOS). On another system, point
  `FONTS` at a folder with `Arial.ttf`, `Arial Bold.ttf` and `Arial Italic.ttf`.

The final report and slides are not built from this repository.
