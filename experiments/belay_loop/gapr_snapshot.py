# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snapshot of the belay-wn ledger's ladder arms, for node gapr's read (gapr_read.py).

Compute hosts cannot see the campaign ledger ($RLOOP_RECORDS mirrors state/plan/theory only), so the read runs on a
committed copy of the rows it needs. This keeps every done, running or queued row whose command runs ``arm.sh ... ladder``,
with the fields the read uses and a small subset of metrics. Standard library only (it runs where the ledger is).

    python3 experiments/belay_loop/gapr_snapshot.py <ledger.jsonl> experiments/belay_loop/gapr_ledger.jsonl
"""

from __future__ import annotations

import json
import sys
import time

KEEP_FIELDS = ("id", "node", "arm", "command", "commit", "status", "hardware", "pool", "device", "tracking_url",
               "finished_at", "flags")  # fmt: skip
KEEP_METRICS = ("validation_loss", "paloma_macro_loss", "steps", "effective_logit_scale_read_step", "seed", "r0_mult",
                "mc_init_mult", "lr_mult", "matrix_wd", "aux_wd", "logit_mult", "grad_accum_microbatches", "resumed",
                "first_copy_in_index", "tokens_per_second", "radius_ratio", "hidden_norm_total",
                "effective_logit_scale_end", "elr_fh_applied", "elr_knob_applied", "elr_shape_applied",
                "elr_matrix_post_warmup_mean_factor", "hardware_h100")  # fmt: skip


def main(src: str, dst: str) -> None:
    n_in = n_out = 0
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            n_in += 1
            r = json.loads(line)
            # running / queued rows are kept too, so the read can list the pairs still to land
            if r.get("status") not in ("done", "running", "queued") or " ladder " not in f" {r.get('command', '')} ":
                continue
            out = {k: r.get(k) for k in KEEP_FIELDS}
            out["run_tag"] = (r.get("progress_metrics") or {}).get("run")
            out["metrics"] = {k: v for k, v in (r.get("metrics") or {}).items() if k in KEEP_METRICS}
            g.write(json.dumps(out, sort_keys=True) + "\n")
            n_out += 1
    meta = {"source": src, "rows_in": n_in, "rows_kept": n_out, "taken_at_unix": time.time(),
            "taken_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}  # fmt: skip
    with open(dst.replace(".jsonl", ".meta.json"), "w") as g:
        json.dump(meta, g, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
