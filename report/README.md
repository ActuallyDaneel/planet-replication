# Report

The TMLR reproducibility report. `main.tex` is the template from `tmlr-report-template/` filled in for Claim 1
(the model-design ablation). The template folder itself is unchanged.

## Rebuilding the numbers and figures

The tables in `tables/` and the figures in `figures/` are generated from the raw ablation output in
`../ablation_results/runs/ablation`. Don't edit them by hand: rerun the scripts.

```bash
python -m venv .venv-report && .venv-report/Scripts/pip install -r report/requirements.txt   # once
.venv-report/Scripts/python report/scripts/analyze.py    # data/*.csv, data/numbers.json, tables/*.tex
.venv-report/Scripts/python report/scripts/figures.py    # figures/*.pdf
```

Run both from the repository root. Pass `--root <folder>` if the results live elsewhere. The scripts read only the
small files (CSV, JSON, `episodes_compact.npz`, `reward_error_example.npz`), never checkpoints or stored episodes.

| Script | Writes |
|---|---|
| `scripts/analyze.py` | `data/summary.csv` (scores at episodes 100/250/500), `gaps.csv` (Welch 95% CIs), `random_baseline.csv`, `tuning.csv`, `prediction.csv`, `diagnostics.csv`, `early_late.csv`, `final_runs.csv`, `numbers.json` (compute), and every `tables/*.tex` |
| `scripts/figures.py` | `learning_curves`, `final_scores`, `prediction`, `diagnostics`, `tuning_curves`, `frames` |
| `scripts/common.py` | Paths, labels, colours, and the paper's Figure 4 values (read off the plot by eye) |
| `scripts/planner.py` | Claim 3 (planner study): `tables/planner.tex` (full grid, appendix), `tables/planner_summary.tex`, `figures/planner.pdf` and `data/planner_numbers.json`, from the committed `runs/study/*/results.jsonl` and `runs/study/study.log` |

Claim 3 needs only the committed study results, not `ablation_results`:

```bash
.venv-report/Scripts/python report/scripts/planner.py
```

`data/` and the LaTeX build files are not committed (see the root `.gitignore`); rerun the scripts and LaTeX to
get them. The generated `tables/`, `figures/` and the compiled `main.pdf` are committed.

## Compiling

```bash
cd report && latexmk -pdf main.tex
```

## For teammates

- Orange `[Teammate: ...]` marks space reserved for Claims 2–4: the abstract, introduction, scope, results,
  discussion and conclusion each have one. Red `[...]` marks what the group still has to fill in: emails,
  student IDs and the check of Igor's contribution line.
- **Page budget:** main content (title to end of Conclusion) may be 8–12 pages. Claim 1 currently ends at the top of
  page 9, which leaves about 3.5 pages for Claims 2–4. If space runs out, `tables/prediction.tex`, the diagnostics
  figure or the tuning table can move to the appendix.

## Poster

`poster/poster.pptx` is the UZH A0 portrait template (`uzh-scientific-poster-a0-en.potx`, variant 2) filled with
Claim 1. Rebuild it after `analyze.py`:

```bash
.venv-report/Scripts/python report/scripts/poster_figures.py   # poster/fig_*.png, sized to the template's slots
.venv-report/Scripts/python report/scripts/build_poster.py     # poster/poster.pptx
```

The chart and the results table are native PowerPoint objects, so they can be edited in PowerPoint. Rebuilding
overwrites manual edits, so make text changes in `build_poster.py` (or edit the finished file and stop rebuilding).
