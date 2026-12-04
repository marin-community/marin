# Job 5 (SHARED_AUTOTUNE=1, order best attn combo best). best: reference (09c34e8568). attn: flash-attention residuals
# named for remat (hc/attn, 09c34e8568 + 96aa9f2149). combo: attn plus the retuned ragged_dot tiles (hc/combo).
HC=/work/openathena-ihodes/asartran/mfu-hillclimb
arm_best() { ARM_CODE=$HC/code-09c34e8568; }
arm_attn() { ARM_CODE=$HC/code-0c6bed756c; }
arm_combo() { ARM_CODE=$HC/code-2d9f1e57fd; }
