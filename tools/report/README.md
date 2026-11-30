# Report, slide and guide builders

The final deliverables are built by script from the midterm versions, so they can be rebuilt after a figure or a number
changes. The midterm files are never modified. Every figure comes from `reports/figures/` (run the notebooks first).

| Script | Input | Output |
|---|---|---|
| `build_report.py` | `Crypto_Prediction_Midterm_Report_v5.docx` (the midterm report) | `Crypto_Prediction_Final_Report_v6.docx` |
| `build_slides.py` | `inputs/slides_v3_staged.pptx` (see below) | `Crypto_Prediction_Final_Presentation_v4.pptx` |
| `build_guide.py` | `docs/project_guide.pdf` as of commit `4e23f2a` (read from git) | the extended `docs/project_guide.pdf` |

```bash
python -m venv .venv-report && . .venv-report/bin/activate
pip install -r tools/report/requirements.txt
python tools/report/build_report.py ~/Desktop/Crypto_Prediction_Midterm_Report_v5.docx Final_Report_v6.docx
python tools/report/build_slides.py tools/report/inputs/slides_v3_staged.pptx Final_Presentation_v4.pptx
python tools/report/build_guide.py docs/project_guide.pdf
```

- **Run them from the repository root.** `build_report.py` refuses to overwrite an existing output unless you pass `--force`.
- **`build_guide.py` needs the full git history** (it reads the 16-page guide from commit `4e23f2a`, so it never
  extends an already-extended guide) and the Arial fonts in `/System/Library/Fonts/Supplemental` (macOS). On another
  system, point `FONTS` at a folder with `Arial.ttf`, `Arial Bold.ttf` and `Arial Italic.ttf`.
- **`inputs/slides_v3_staged.pptx`** is the midterm deck v3 plus six duplicated layout slides for the new content. It was
  made with the pptx skill's `add_slide.py`: after v3's slide 15, duplicates of v3 slides 11, 7, 11, 8, 12 and 11, then
  v3's slides 16-19. `build_slides.py` fills it by slide and shape id, so it depends on exactly this layout.

Check after rebuilding: the three outputs' text is identical to the delivered files when nothing changed (verified on
30 Nov 2026).
