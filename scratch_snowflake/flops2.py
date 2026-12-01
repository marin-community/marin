"""Find the lm_flops_per_token variant that reproduces #10753's C = 3 * fpt * D constants, then apply it to the ladder.

D per Snowflake rung is the logged cumulative throughput/total_tokens at the end of lce-262k (W&B
marin-community/snowball-ladder-lce-sft). #10753: C(d1024) = 1.212e21, C(Snowball) = 1.650e23.
"""

import json

from levanter.utils.flop_utils import lm_flops_per_token

META = "/Users/dml/.claude/jobs/d6afba72/tmp/snowflake/meta/"
NAMES = {
    "d512": "Snowflake-d512-Base-262K-2026.10.19",
    "d768": "Snowflake-d768-Base-262K-2026.10.19",
    "d1024": "Snowflake-d1024-Base-262K-2026.10.19",
    "snowball": "snowball-67b-a2b-base-262k-qk175-skew8",
}
TOKENS = {"d512": 105_825_435_648, "d768": 308_518_322_176, "d1024": 250_758_561_792}


def fpt(key: str, seq_len: int, global_every: int | None, lm_head: bool) -> float:
    c = json.load(open(META + NAMES[key] + ".config.json"))
    value = lm_flops_per_token(
        hidden_dim=c["hidden_size"],
        intermediate_dim=c["moe_intermediate_size"],
        num_layers=c["num_hidden_layers"],
        num_kv_heads=c["num_key_value_heads"],
        num_heads=c["num_attention_heads"],
        seq_len=seq_len,
        vocab_size=c["vocab_size"],
        glu=True,
        num_experts=c["num_experts"],
        num_shared_experts=1,
        num_experts_per_tok=c["num_experts_per_tok"],
        shared_intermediate_dim=c["shared_expert_intermediate_size"],
        sliding_window=c["sliding_window"] if global_every else None,
        global_every=global_every,
        head_dim=c["head_dim"],
    )
    return value if lm_head else value - 2 * c["hidden_size"] * c["vocab_size"]


for seq in (4096, 8192):
    for ge in (None, 4):
        for head in (True, False):
            f = fpt("d1024", seq, ge, head)
            ratio = fpt("snowball", seq, ge, head) / f
            print(f"seq {seq} global_every {ge} lm_head {head}: C(d1024) {3 * f * TOKENS['d1024']:.3e} "
                  f"(target 1.212e21); implied Snowball tokens {1.650e23 / (3 * f * ratio) / 1e12:.2f}T")

# Chosen: seq 8192, every fourth layer global, LM head included. Its Snowball/d1024 ratio implies 9.93T Snowball tokens
# (#10753: 9.97T), so it matches rdolmedo's ratios up to a constant; scale to his absolute d1024 value.
scale = 1.212e21 / (3 * fpt("d1024", 8192, 4, True) * TOKENS["d1024"])
for key in ("d512", "d768", "d1024"):
    print(key, f"{scale * 3 * fpt(key, 8192, 4, True) * TOKENS[key]:.4e}")
print("snowball 1.650e23 (#10753)")
