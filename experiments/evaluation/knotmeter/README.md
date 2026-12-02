# Snowball 64K AgentX benchmark

The recipe pins Snowball's model and tokenizer revisions, the released AgentX
harness, and the Weka trace revision and checksum. Prepare the replay once on
CPU. Run it against both servers using the same receipt and accelerator type.

For an Iris job, pass `agentx_environment()` from
`experiments.evaluation.knotmeter.iris_environment` as the job's `environment`.
Use the `workload` module as the CPU preparation entry point. For a colocated
server and profiler, pass the server's workspace extras to
`agentx_environment(extras=...)` and launch the profiler from that job. Iris
installs the pinned harness in `.agentx-venv` during setup.

To prepare or profile from a local checkout, first provision the same venv by
running `bash experiments/evaluation/knotmeter/setup-agentx.sh` from the repository
root.

```bash
uv run python -m experiments.evaluation.knotmeter.workload \
  --series experiments/evaluation/knotmeter/snowball-v01-tpu-64k.yaml \
  --output /tmp/agentx-prepare

uv run python -m experiments.evaluation.knotmeter.profile \
  --workload /tmp/agentx-prepare/workload.json \
  --url http://127.0.0.1:38197 \
  --concurrency 128 \
  --output /tmp/agentx-profile
```

The preparation command defaults to the active region's temporary bucket. It
commits the receipt in a fresh FineStore manifest on each build or cache
renewal, then updates the recipe's locator. Pass the exported `workload.json`
or its `manifest_uri` to `--workload`. The compressed native cache stays in
object storage. Run preparation and profiling in the same storage region. The
profiler verifies the archive checksum and requires an AgentX native cache hit.
Run it on the server's host with the checkpoint revision in the recipe, a 65,536-token context, and
equivalent CPU allocations for both implementations. Use the same three-minute
measurement and compare output tokens per second, p90 time to first token, and
the request error rate in `aiperf_artifacts/profile_export_aiperf.json`.

The profiler commits bounded exports to `results.finestore` under the output
directory. Use `--results-store` to retain them at another FineStore URI. Larger
exports remain in the output directory. Iris runs send the benchmark configuration
and summary metrics to Finelog.
