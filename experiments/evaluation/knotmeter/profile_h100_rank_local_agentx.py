# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise one H100 EP4 native worker with long, exact-token AgentX prompts."""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

from experiments.evaluation.knotmeter.replicated_h100_probe import wait_ready

MODEL = "open-athena/Marin-Snowball-67B-A2B-v0.1"
COMPILE_EVENT = re.compile(r"Compiling jit\(([^)]+)\)")
REUSED_PROMPT_TOKENS = re.compile(r"Reused (\d+) prompt tokens")
MODEL_REVISION = "adc0078a19a4383bc998fcdb43867b3360baf5f3"
WEIGHT_DIGESTS = {
    "config.json": "c7e1e7ac08e7b8b712d2728596765d2a5f954a7372ba1090cf87709e5fa9fbd5",
    "model.safetensors.index.json": "7737eed0ad5faa748e709ae9fb7dfb1baded1e5a18b2d811cf13f69776b4869d",
}
WORKER_OPTIONS = (
    "--accelerator",
    "h100x4",
    "--attention",
    "gpu",
    "--decode-layers",
    "unrolled_split_cache",
    "--decode-experts",
    "separate",
    "--decode-token-layout",
    "packed",
    "--kv-sharding",
    "expert_local",
    "--kv-append",
    "separate",
    "--kv-cache-contexts",
    "16",
    "--window-cache-pages",
    "4096",
    "--prefix-cache",
    "recent_prompts",
    "--concurrency",
    "32",
    "--max-seqs-in-prefill",
    "4",
    "--max-tokens-per-round",
    "32",
    "--max-rounds",
    "16",
    "--max-unrolled-prefill-tokens",
    "65536",
    "--prefill-buckets",
    "512",
    "1024",
    "2048",
    "4096",
    "8192",
    "16384",
    "32768",
)


async def complete_wave(url: str, cases: list[dict], wave: str) -> dict:
    """Return wall time and strict input/output accounting for one concurrent wave."""
    async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
        started = time.monotonic()

        async def complete(case: dict) -> dict:
            sent = time.monotonic()
            prompt, num_output = case["prompt"], case["output_tokens"]
            response = await client.post(
                f"{url}/v1/completions",
                headers={"X-Request-ID": f'{wave}-{case["request_id"]}', "X-Session-ID": case["affinity"]},
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "max_tokens": num_output,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "seed": 42,
                    "ignore_eos": True,
                    "stream": False,
                },
            )
            response.raise_for_status()
            usage = response.json()["usage"]
            actual = usage["prompt_tokens"], usage["completion_tokens"]
            if actual != (len(prompt), num_output):
                raise ValueError(f'{case["request_id"]} returned {actual}, expected {(len(prompt), num_output)}')
            return {
                "request_id": case["request_id"],
                "prompt_tokens": actual[0],
                "output_tokens": actual[1],
                "seconds": time.monotonic() - sent,
            }

        requests = await asyncio.gather(*(complete(case) for case in cases))
        return {"wave": wave, "seconds": time.monotonic() - started, "requests": requests}


def stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for name, expected in WEIGHT_DIGESTS.items():
        if hashlib.sha256((args.weights / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected {name} from Snowball revision {MODEL_REVISION}")
    fixture_bytes = args.prompts.read_bytes()
    fixture = json.loads(fixture_bytes)
    cases = fixture["requests"]
    if not cases or max(len(case["prompt"]) for case in cases) < 63_000:
        raise ValueError("The smoke fixture must exercise a 63K+ prefill")
    args.output.mkdir(parents=True, exist_ok=False)
    env = os.environ | {"IRIS_OUTPUT_DIR": str(args.output), "JAX_PLATFORMS": "cuda,cpu"}
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".95")
    env["JAX_LOG_COMPILES"] = "1"
    worker = [
        sys.executable,
        "-m",
        "experiments.evaluation.knotmeter.native_snowball_probe",
        "--weights",
        str(args.weights),
        "--ready-file",
        str(args.output / "ready"),
        *WORKER_OPTIONS,
    ]
    results = {
        "source_sha": env.get("AGENTX_ENGINE_SOURCE"),
        "model_revision": MODEL_REVISION,
        "fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "workload_sha256": fixture["source_sha256"],
        "worker_options": WORKER_OPTIONS,
    }
    print(f"AGENTX_NATIVE_SMOKE_START {json.dumps(results)}", flush=True)
    with (args.output / "worker.log").open("w") as worker_log, (args.output / "hbm.csv").open("w") as hbm_log:
        hbm = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,memory.used,memory.free",
                "--format=csv,nounits",
                "--loop-ms=500",
            ],
            stdout=hbm_log,
        )
        try:
            started = time.monotonic()
            process = subprocess.Popen(worker, env=env, stdout=worker_log, stderr=subprocess.STDOUT)
            try:
                (url,) = wait_ready([process], [args.output])
                results["ready_seconds"] = time.monotonic() - started
                results["waves"] = []
                with (args.output / "worker.log").open("rb") as phase_log:
                    phase_log.seek(0, os.SEEK_END)
                    for wave in ("fresh", "first_prefix_hit", "warmed_prefix_hit"):
                        timing = asyncio.run(complete_wave(url, cases, wave))
                        recent_log = phase_log.read().decode(errors="replace")
                        compiled = COMPILE_EVENT.findall(recent_log)
                        timing["compiled_functions"] = sorted(set(compiled))
                        timing["compile_events"] = len(compiled)
                        timing["reused_prompt_tokens"] = sum(map(int, REUSED_PROMPT_TOKENS.findall(recent_log)))
                        results["waves"].append(timing)
                        (args.output / "result.json").write_text(json.dumps(results, indent=2) + "\n")
                        print(f"AGENTX_NATIVE_SMOKE_WAVE {json.dumps(timing)}", flush=True)
            finally:
                stop(process)
        finally:
            stop(hbm)

    with (args.output / "hbm.csv").open(newline="") as samples:
        rows = csv.reader(samples)
        next(rows, None)
        minimum_free = {}
        for _, ordinal, _, free in rows:
            gpu, free_mib = int(ordinal), int(free)
            minimum_free[gpu] = min(free_mib, minimum_free.get(gpu, free_mib))
    results["min_hbm_free_mib_by_gpu"] = minimum_free
    (args.output / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"AGENTX_NATIVE_SMOKE_HBM {json.dumps(minimum_free)}", flush=True)


if __name__ == "__main__":
    main()
