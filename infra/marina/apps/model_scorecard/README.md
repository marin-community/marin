# Model Scorecard

A static Marina app that shows selected models' scores on the eval-policy chat benchmarks
([#10197](https://github.com/marin-community/marin/issues/10197)) on a 0–100 scale. Each score links
to its run in EvalDash, or to the raw results in Filer when the result is not an eval run (for example
a regrade). Model names link to the Hugging Face revision that was evaluated; a model stored outside the
Hub shows its location on hover.

[scorecard.yaml](scorecard.yaml) is the source of truth for the page notice, the column groups, the rows
and the run behind each cell. Each cell is labeled `official` (run under the eval-policy pin),
`unofficial` (run from Marin main outside the pin) or `candidate` (run under a candidate policy from its
integration branch); the legend lists the labels in use. [scorecard.json](scorecard.json) is generated
from it and checked in, so a release never reads EvalDash or object storage.

## Add a model or update a cell

1. Edit `scorecard.yaml`: add the model with the `location` and `revision` from its serve config, then
   give each eval a `run_id`, a `source` URI with a `score`, or a `missing` reason.
2. Regenerate the data from the repository root. This reads each run's record from EvalDash, which
   adds the metrics it ingests from the run's results and the run's step status, and needs a cached
   Marin login:

   ```bash
   uv run python infra/marina/apps/model_scorecard/build_data.py
   ```

   The script uses the published EvalDash measurement, including the eval-policy metric selection.
   It rejects incomplete runs, runs whose eval does not match the column, and runs whose model or
   revision does not match the row.
3. Run the tests and open a PR with both files:

   ```bash
   cd infra/marina && uv run pytest apps/model_scorecard
   ```

## Release

After the change merges, release from a clean checkout at current `main`:

```bash
uv run marina release-status infra/marina/apps/model_scorecard --json
uv run marina apps versions 58367197-a444-4cbd-b080-5ffd8d0b8034 --json
uv run marina release infra/marina/apps/model_scorecard --base-version CURRENT_VERSION --json
```

Preview a change locally with `uv run marina release infra/marina/apps/model_scorecard --local --json`.
