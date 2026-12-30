# Eval policy `marin-2027-01-11`

The January 11 draft starts with the [December 10 policy](../marin_2026_12_10/README.md) settings.
Track proposed changes in [#14013](https://github.com/marin-community/marin/issues/14013).

The launcher runs one agent benchmark at a time per server. This keeps other benchmarks from
[slowing down generation during timed trials](https://github.com/marin-community/marin/issues/13731#issuecomment-7924960888).
Each benchmark keeps its [task concurrency](evaluations.yaml) and deadlines. Up to four chat
benchmarks can run together on a separate server.

To inspect the draft, run

```bash
uv run python -m experiments.evaluation.cli policy show --policy marin-2027-01-11
```
