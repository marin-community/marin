# Job 6 (SHARED_AUTOTUNE=1, order best dq best). best: the branch's current best (3dd8e510b4 = attention residual
# naming + retuned ragged_dot tiles); its two arms double as the fresh rerun of the best recipe. dq: best plus 256x64
# dQ tiles from attention sweep 12645 (hc/dqtiles, 51d2f26376).
HC=/work/openathena-ihodes/asartran/mfu-hillclimb
arm_best() { ARM_CODE=$HC/code-3dd8e510b4; }
arm_dq() { ARM_CODE=$HC/code-51d2f26376; }
