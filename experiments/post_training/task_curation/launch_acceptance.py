# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit the acceptance-control jobs for published conversion releases in-region.

The acceptance runs the recorded negative controls against the converted graders
on the Daytona EVAL account (ruling 2026-11-29). The job environment carries the
eval org's API key and the judge keys: Iris resolves each secret spec at
submission — the submitting host has ADC, the worker does not — and delivers the
values as file secrets or environment variables the harnesses read.
"""

import argparse
import os
import subprocess

from rigging.secrets import resolve_secret_spec

RAW_SCRIPT = "https://raw.githubusercontent.com/marin-community/marin/{revision}/experiments/post_training/task_curation/run_acceptance.sh"
EVAL_KEY_SPEC = "gcp-secret://projects/hai-gcp-models/secrets/DAYTONA_EVAL_API_KEY/versions/latest"
JUDGE_KEY_SPEC = "gcp-secret://projects/hai-gcp-models/secrets/OPENAI_API_KEY/versions/latest"
TOGETHER_KEY_SPEC = "gcp-secret://projects/hai-gcp-models/secrets/TOGETHER_API_KEY/versions/latest"


def _required_env(name: str, what: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"missing {what}: set {name} in the environment (source secrets.env) before launching")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="The landed marin revision to run at.")
    parser.add_argument("--source-id", required=True, help="The cohort source id.")
    parser.add_argument("--release-repo", required=True, help="The published conversion release repo.")
    parser.add_argument("--job-name", required=True, help="The Iris job name.")
    parser.add_argument("--sample", default="12", help="How many tasks to accept.")
    parser.add_argument(
        "--offset", default="0", help="Skip this many tasks before sampling (a mixed cohort's tail family)."
    )
    parser.add_argument("--cpu", default="8")
    parser.add_argument("--memory", default="32GB")
    parser.add_argument("--disk", default="128GB")
    parser.add_argument("--timeout", default="259200", help="Job timeout in seconds (default: three days).")
    args = parser.parse_args()

    # The controls' task machines run on the Daytona EVAL account (ruling
    # 2026-11-29): Iris resolves the eval key spec at submission — the submitting
    # host has ADC, the worker does not — and delivers the key to the worker as
    # a file secret, which is the get_secret path the factory reads first.
    # The judge keys come from GSM; a missing key is a tooling bug, not a reason to skip.
    # The Together key serves the Together-judged harness families (magicoder, the
    # nemotron-gym judged cohorts, cfbench); their graders read it from the host env.
    judge_key = resolve_secret_spec(JUDGE_KEY_SPEC).value
    together_key = resolve_secret_spec(TOGETHER_KEY_SPEC).value

    script_url = RAW_SCRIPT.format(revision=args.revision)
    command = (
        f"mkdir -p /workspace && curl -fsSL {script_url} -o /workspace/run_acceptance.sh && "
        f"bash /workspace/run_acceptance.sh {args.revision} {args.source_id} {args.release_repo}"
        f" {args.sample} {args.offset}"
    )
    argv = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=cw-us-east-02a",
        "job",
        "run",
        "--secret",
        "HF_TOKEN",
        "env:HF_TOKEN",
        "--secret",
        "DAYTONA_EVAL_API_KEY",
        EVAL_KEY_SPEC,
        "--env-vars",
        "DAYTONA_API_URL",
        "https://app.daytona.io/api",
        "--env-vars",
        "DAYTONA_TARGET",
        "us",
        "--env-vars",
        "OPENAI_API_KEY",
        judge_key,
        "--env-vars",
        "TOGETHER_API_KEY",
        together_key,
        "--no-wait",
        "--job-name",
        args.job_name,
        "--replicas",
        "1",
        "--cpu",
        args.cpu,
        "--memory",
        args.memory,
        "--disk",
        args.disk,
        "--enable-extra-resources",
        "--priority",
        "interactive",
        "--no-preemptible",
        "--timeout",
        args.timeout,
        # The Daytona API throttles sandbox creation under fleet-wide churn; a
        # throttled attempt must retry (the throttle clears in seconds) instead
        # of failing the whole job on one transient error.
        "--max-retries",
        "3",
        "--",
        "bash",
        "-c",
        command,
    ]
    completed = subprocess.run(argv)
    if completed.returncode:
        raise SystemExit(completed.returncode)
    print(f"acceptance job submitted: /benfeuer/{args.job_name}")


if __name__ == "__main__":
    main()
