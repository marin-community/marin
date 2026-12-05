# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export a trained head (`train`'s OUTPUT/head<i>: f32 .npy leaves and config.json) as the checkpoint of vLLM's
GrugMoE MTP drafter: config.json (model_type "grug_moe_mtp", architecture "GrugMoeMTPModel") and model.safetensors
(BF16 weights in torch [out, in] layout without a "model." prefix; q_gain stays F32).

    python -m experiments.grug.moe_hero_ep.mtp.export --head OUTPUT/head0 --output HEAD_DIR [--qmax Q]

`qmax` is the largest |q| the drafter's attention receives (the eval metric "qmax"); the FP8 query scale is the next
power of two >= 1.5 * qmax / 448. It defaults to the largest qmax of the head's evals (eval.jsonl next to the head).
"""

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import draccus
import ml_dtypes
import numpy as np
from safetensors.numpy import save_file

from experiments.grug.moe_hero_ep.mtp.head import HEAD_CONFIG_FILE, HeadConfig, MtpHead

MODEL_TYPE = "grug_moe_mtp"
ARCHITECTURE = "GrugMoeMTPModel"
WEIGHTS_FILE = "model.safetensors"
EVAL_LOG = "eval.jsonl"
FP8_E4M3_MAX = 448.0
# Headroom of the FP8 query scale over the largest query seen in eval.
Q_SCALE_HEADROOM = 1.5


def drafter_tensors(leaves: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Head leaves (JAX [in, out]) -> the drafter's tensors (torch Linear [out, in])."""
    bf16 = ml_dtypes.bfloat16

    def linear(x: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(x.T).astype(bf16)

    return {
        "e_norm.weight": leaves["e_norm"].astype(bf16),
        "h_norm.weight": leaves["h_norm"].astype(bf16),
        "w_in.weight": linear(leaves["w_in"]),
        "a_norm.weight": leaves["a_norm"].astype(bf16),
        "q_proj.weight": linear(leaves["w_q"]),
        "q_gain": leaves["q_gain"].astype(np.float32),
        "gate.weight": linear(leaves["w_gate"]),
        "o_proj.weight": linear(leaves["w_o"]),
        "m_norm.weight": leaves["m_norm"].astype(bf16),
        "gate_up.weight": np.concatenate([linear(leaves["w_g"]), linear(leaves["w_u"])], axis=0),
        "down.weight": linear(leaves["w_d"]),
    }


def q_scale_for(qmax: float) -> float:
    return float(2.0 ** math.ceil(math.log2(max(Q_SCALE_HEADROOM * qmax / FP8_E4M3_MAX, 1e-8))))


def drafter_config(cfg: HeadConfig, qmax: float) -> dict:
    return {
        "model_type": MODEL_TYPE,
        "architectures": [ARCHITECTURE],
        "hidden_size": cfg.hidden,
        "num_attention_heads": cfg.heads,
        "num_key_value_heads": cfg.kv_heads,
        "head_dim": cfg.head_dim,
        "intermediate_size": cfg.mlp_dim,
        "sliding_window": cfg.window,
        "kv_layer": cfg.kv_layer,
        "rope_theta": cfg.rope_theta,
        "rope_fused": True,
        "max_position_embeddings": cfg.max_positions,
        "rms_norm_eps": cfg.eps,
        "vocab_size": cfg.vocab,
        "q_scale": q_scale_for(qmax),
        "num_hidden_layers": 1,
        "num_nextn_predict_layers": 1,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }


def logged_qmax(head_dir: Path) -> float:
    """The largest qmax the head's evals logged (eval.jsonl next to OUTPUT/head<i>)."""
    head_index = int(head_dir.name.removeprefix("head"))
    log = head_dir.parent / EVAL_LOG
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    values = [r["qmax"] for r in rows if r["head"] == head_index]
    if not values:
        raise ValueError(f"no qmax for head {head_index} in {log}; pass qmax")
    return max(values)


def export(head_dir: str, output: str, qmax: float | None = None) -> dict:
    """Write the drafter checkpoint of the head in `head_dir` to `output`; returns its config."""
    src = Path(head_dir)
    cfg = HeadConfig(**json.loads((src / HEAD_CONFIG_FILE).read_text())["head"])
    leaves = {name: np.load(src / f"{name}.npy") for name in (f.name for f in dataclasses.fields(MtpHead))}
    config = drafter_config(cfg, logged_qmax(src) if qmax is None else qmax)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    save_file(drafter_tensors(leaves), str(out / WEIGHTS_FILE))
    (out / "config.json").write_text(json.dumps(config, indent=1))
    return config


@dataclass(frozen=True)
class ExportConfig:
    head: str
    """A head directory written by the trainer (OUTPUT/head<i>)."""
    output: str
    qmax: float | None = None
    """Largest |q| at the drafter's attention input; None reads it from the head's eval.jsonl."""


@draccus.wrap()
def main(config: ExportConfig) -> None:
    print(json.dumps(export(config.head, config.output, config.qmax)))


if __name__ == "__main__":
    main()
