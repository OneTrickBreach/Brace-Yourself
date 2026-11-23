# notebooks/

Use notebooks for exploration only, such as eyeballing outputs, pilot checks and draft plots. Anything that produces a number for the poster or the paper must live in `src/` or `scripts/`, so it can be rerun.

## Conventions

- **Naming:** `NN-initials-short-description.ipynb`, for example `01-ib-pilot-key-order.ipynb` or `02-pg-gsm8k-errors.ipynb`.
- **Clear outputs before committing.** This keeps diffs small and keeps raw model outputs out of git. To clear them, use *Kernel → Restart & Clear Output*, or run `jupyter nbconvert --clear-output --inplace <nb>`.
- **Import from the package** (`from brace.scoring.validity import check_json_output`). Don't copy code into cells.
