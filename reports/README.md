# reports/

| Folder | Milestone | Due | Deliverable |
|---|---|---|---|
| `m2_poster/` | M2 | **Dec 6, 2026, 8pm ET** | Poster (40×27 in PNG/JPG) + video (< 4 min) with preliminary results, on Canvas and the showcase form. Requirements and abstract draft: [`m2_poster/README.md`](m2_poster/README.md) |
| `m3_paper/` | M3 | Dec 14, 2026 | NeurIPS-format report, 7–12 pages, ≥ 7 references, plus code |

The submitted M1 proposal and team charter are in [`../docs/`](../docs/).

## M3 paper

- Use the official NeurIPS LaTeX style. Download `neurips_20XX.sty` from the NeurIPS site, or start from the Overleaf template, and commit it next to `main.tex`.
- [`m3_paper/references.bib`](m3_paper/references.bib) is seeded with the 16 references from the M1 proposal. The literature review must cite Kumar et al. 2026 ("Structure Tax") and state our gap: they used prompting only, with no constrained decoding and no varied field names.
- Figures come from `results/figures/` and tables from `results/tables/`. Never type a number into the paper by hand when it can be generated.
- LaTeX build files are gitignored.
