# reports/

| Folder | Milestone | Due | Deliverable |
|---|---|---|---|
| `m2_poster/` | M2 | **Dec 6, 2026, 8pm ET** | Poster (40×27 in PNG/JPG) + video (< 4 min) with preliminary results, on Canvas and the showcase form. Requirements and abstract draft: [`m2_poster/README.md`](m2_poster/README.md) |
| `m3_paper/` | M3 | Dec 14, 2026 | NeurIPS-format report, 7–12 pages, ≥ 7 references, plus code |

The submitted M1 proposal and team charter are in [`../docs/`](../docs/).

## M3 paper

The report is [`m3_paper/Brace_Yourself_M3_report.pdf`](m3_paper/Brace_Yourself_M3_report.pdf): NeurIPS 2024 style (`neurips_2024.sty`, preprint option, course footer), 12 pages including references and appendix.

Build, from the repo root:

```bash
python scripts/paper_extras.py          # extra tables from the scored files (needs results/scored/)
python reports/m3_paper/make_assets.py  # figures/*.pdf and tables/*.tex, from results/tables/ only
cd reports/m3_paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

- Every table and figure in the paper is generated from the committed `results/tables/` CSVs by `make_assets.py`; numbers in the prose were checked against the same files.
- `references.bib` keeps the 16 M1-proposal references, with author lists completed, plus the tools, models and statistics cited.
- LaTeX build files and `main.pdf` are gitignored; copy `main.pdf` to `Brace_Yourself_M3_report.pdf` after a rebuild.
