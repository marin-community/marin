# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the SAMPLE QC campaign for the taskspec re-pin's staged panels.

The driver runs as an Iris job at interactive priority; the pinned V4 reviewer
serves as the campaign's own child jobs at the same priority (the campaign
module owns that submission). The queue, the panels and the review artifacts
live in the region.
"""

import argparse
import subprocess

from iris.cluster.client import resolve_job_user

from experiments.post_training.task_curation.full_qc import (
    REVIEWER_SERVING_GPU_TYPE,
    SAMPLE_REVIEWER_VERSION,
)
from experiments.post_training.task_curation.judges import require_review_serving_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="The landed marin revision to run at.")
    parser.add_argument("--queue-uri", required=True, help="The frozen queue URI (object storage).")
    parser.add_argument("--queue-sha256", required=True, help="The frozen queue's sha256.")
    parser.add_argument("--output-root", required=True, help="The review artifacts' output root.")
    parser.add_argument("--review-cache", required=True, help="The reviewer request cache root.")
    parser.add_argument("--job-name", default="atlas-taskspec-sample-qc")
    parser.add_argument("--user", help="Iris namespace for this driver and its child jobs.")
    parser.add_argument(
        "--target-cluster",
        default="cw-rno2a",
        help="The cluster the campaign runs on; the judge serving needs the GPU flavors "
        "(coordinator ruling 3:08 AM EST: cw-rno2a H100s first, else cw-us-east-08a GB200s - the "
        "CPU-only interactive flavors at cw-us-east-02a cannot schedule the 4x-GPU vLLM serve).",
    )
    parser.add_argument("--cpu", default="16")
    parser.add_argument("--memory", default="64GB")
    parser.add_argument("--disk", default="300GB")
    parser.add_argument(
        "--max-retries",
        default="3",
        help="The driver task's retries: a Kueue preemption of the judge serving kills the "
        "in-flight attempt, and the retry resumes from the review cache instead of re-reviewing "
        "(the v3 campaign died on a preemption with max-retries 0).",
    )
    parser.add_argument("--timeout", default="259200", help="Job timeout in seconds (default: three days).")
    args = parser.parse_args()
    require_review_serving_root(args.target_cluster, gpu_type=REVIEWER_SERVING_GPU_TYPE[SAMPLE_REVIEWER_VERSION])
    user = resolve_job_user(args.user)

    script_uri = (
        "https://raw.githubusercontent.com/marin-community/marin/"
        f"{args.revision}/experiments/post_training/task_curation/run_sample_qc.sh"
    )
    command = (
        f"mkdir -p /workspace && curl -fsSL {script_uri} -o /workspace/run_sample_qc.sh && "
        f"bash /workspace/run_sample_qc.sh {args.revision} {args.queue_uri} {args.queue_sha256} "
        f"{args.output_root} {args.review_cache}"
    )
    argv = [
        "uv",
        "run",
        "--no-sync",
        "iris",
        "--cluster=marin",
        "job",
        "run",
        "--no-wait",
        f"--target-cluster={args.target_cluster}",
        "--no-sync",
        "--secret",
        "HF_TOKEN",
        "env:HF_TOKEN",
        "--secret",
        "CW_KEY_ID",
        "env:CW_KEY_ID",
        "--secret",
        "CW_KEY_SECRET",
        "env:CW_KEY_SECRET",
        "--cpu",
        args.cpu,
        "--memory",
        args.memory,
        "--disk",
        args.disk,
        "--enable-extra-resources",
        "--priority",
        "interactive",
        "--timeout",
        args.timeout,
        "--max-retries",
        args.max_retries,
        "--job-name",
        args.job_name,
        "--user",
        user,
        "--",
        "bash",
        "-c",
        command,
    ]
    completed = subprocess.run(argv)
    if completed.returncode:
        raise SystemExit(completed.returncode)
    print(f"sample qc job submitted: /{user}/{args.job_name}")


if __name__ == "__main__":
    main()
