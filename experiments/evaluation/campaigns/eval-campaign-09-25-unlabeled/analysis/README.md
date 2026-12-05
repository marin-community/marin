# Campaign analysis

`snowball_tournament/pairwise.py` selects one Snowball-lineage checkpoint from
all Snowball and Grug candidate rows in the campaign tracker. It requires a
complete observed candidate panel after excluding FinanceBench, PIQA, and
TriviaQA. A benchmark is decisive only when the adjusted 95% confidence
interval for the paired score difference excludes zero; all other outcomes are
ties. Comparisons use the full-precision aggregate recovered from durable trial
evidence; the tracker's three-decimal score is presentation-only. The tool
writes the benchmark-level decisions, complete pairwise table, ranking, cell
statistics, and input hashes.

`critical_difference/plot.py` adapts the September 17 campaign's
`release-figures/generate_release_figures.py`. It plots the selected checkpoint
against the 13 non-Snowball baselines in `critical_difference/baseline_flops.csv`.
It reads each scored archive and any audited recovered metrics, then writes the
cell-level uncertainty table, FLOP table, rank tables, and uncontrolled and
FLOP-controlled critical-difference figures. The output README records the
common benchmark panel and tracker-snapshot hash.

*(Historical note: the campaign's `sotopia_length_control/rank.py` script depended on the retired `vendor/harbor` runtime and has been removed; reproducing it requires the historical Marin commit recorded in the campaign release document.)*

Run the tournament before plotting. Both commands and their required inputs are
specified in the campaign release document's “Reproduce the Snowball tournament
and critical-difference figures” section. These scripts report the results in
the supplied tracker; they do not attest policy conformance.
