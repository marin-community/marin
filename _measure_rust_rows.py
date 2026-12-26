#!/usr/bin/env python3
"""Measure the declared RustEvo2 population in-region: every retained row's own reference solution.

Installs the pinned toolchains, then compiles each row's reference solution with its test program
exactly as the grader does, using the declaration's own rejection rules. Reports the pass count and
the first error line of every failure.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.post_training.task_curation.datasets import rustevo2
from experiments.post_training.task_curation.datasets import rustevo2_grade as grader

HOME = Path.home()
RUSTUP_HOME = HOME / ".rustup"
CARGO_HOME = HOME / ".cargo"
ENV = {
    "PATH": f"{CARGO_HOME}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": str(HOME),
    "RUSTUP_HOME": str(RUSTUP_HOME),
    "CARGO_HOME": str(CARGO_HOME),
}


def run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=ENV, **kwargs)


def main() -> None:
    script = Path(tempfile.mkdtemp()) / "rustup-init.sh"
    script.write_bytes(subprocess.run(["curl", "-sSf", "https://sh.rustup.rs"], capture_output=True).stdout)
    run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "1.84.0"])
    install = run(
        [str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", *rustevo2.TOOLCHAINS, "--profile", "minimal", "--no-self-update"]
    )
    print(f"[measure] toolchains exit={install.returncode}", flush=True)

    from huggingface_hub import hf_hub_download

    tasks_path = hf_hub_download(
        repo_id=rustevo2.REPO, filename=rustevo2.TASKS_FILE, revision=rustevo2.REVISION, repo_type="dataset"
    )
    apis_path = hf_hub_download(
        repo_id=rustevo2.REPO, filename=rustevo2.API_DOCS_FILE, revision=rustevo2.REVISION, repo_type="dataset"
    )
    task_rows = json.loads(Path(tasks_path).read_text())
    api_rows = json.loads(Path(apis_path).read_text())
    grader.RUSTUP_HOME = RUSTUP_HOME

    def score(index: int) -> tuple[int, str, str]:
        data = dict(task_rows[index])
        api = api_rows[index]
        rejection = rustevo2._rejection(data, api)
        toolchain = str(api.get("to_version") or "")
        if rejection is not None:
            return index, "rejected", rejection.reason
        try:
            ok, detail = grader.compile_and_test_stdlib(
                data["code"].strip() + "\n", data["test_program"], toolchain
            )
        except grader.HarnessDefect as error:
            return index, "fail", f"harness defect: {error}"
        return index, "pass" if ok else "fail", detail

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(score, range(len(task_rows))))
    counts = {"pass": 0, "fail": 0, "rejected": 0}
    reasons: dict[str, int] = {}
    for _, outcome, detail in results:
        counts[outcome] += 1
        if outcome == "rejected":
            reasons[detail] = reasons.get(detail, 0) + 1
    print(f"[measure] rows={len(results)} {json.dumps(counts)}", flush=True)
    print(f"[measure] rejection reasons={json.dumps(reasons, sort_keys=True)}", flush=True)
    for index, outcome, detail in results:
        if outcome == "fail":
            first = " | ".join(line for line in detail.strip().splitlines()[:3])
            print(
                f"[measure] FAIL idx={task_rows[index].get('task_idx')} {api_rows[index].get('to_version')}: {first[:400]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
