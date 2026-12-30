# Experiments

At the [infrastructure level](lazy-artifacts.md), an experiment is a DAG
of typed artifact handles to be materialized. Conceptually, an **experiment** represents a
unit of inquiry with a particular hypothesis or goal. Marin issues that track experiments
use the `experiment` label
(e.g., [#72](https://github.com/marin-community/marin/issues/72)).

An experiment might involve testing whether one optimizer is better than another in a
controlled setting, or trying out different tokenizers or data quality filtering schemes.
Regardless, an experiment consists of a DAG of steps.

The [experiments directory](https://github.com/marin-community/marin/tree/main/experiments)
contains launchers and shared pipeline code. For a runnable example, see the
[DCLM 7B/1x reproduction](https://github.com/marin-community/marin/blob/main/experiments/tutorials/exp1078_reproduce_dclm_7b1x.py).
See [Experiment evidence and records](../dev-guide/experiment-records.md) for where to
record results and how to preserve reproducibility.

Running each experiment produces provenance records for every artifact it builds.
