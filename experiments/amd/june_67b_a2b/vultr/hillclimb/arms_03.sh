# Job 3. best: reference (09c34e8568 = 2badb26fea + log-dir fix). bestprof / attnprof: 2-step profiles at steps
# 12-13 of best and of the attention-residual naming (c443633478). lhs: best plus the latency-hiding scheduler,
# collectives started as early as possible, pipelined all-reduce and while-loop double buffering.
HC=/work/openathena-ihodes/asartran/mfu-hillclimb
arm_best() { ARM_CODE=$HC/code-09c34e8568; }
arm_bestprof() { ARM_CODE=$HC/code-09c34e8568; ARM_ARGS="--profile-steps 2 --profile-start 12"; }
arm_attnprof() { ARM_CODE=$HC/code-c443633478; ARM_ARGS="--profile-steps 2 --profile-start 12"; }
arm_lhs() {
  ARM_CODE=$HC/code-09c34e8568
  ARM_XLA="--xla_gpu_enable_latency_hiding_scheduler=true --xla_gpu_experimental_collective_start_as_early_as_possible=true \
--xla_gpu_enable_pipelined_all_reduce=true --xla_gpu_enable_while_loop_double_buffering=true"
}
# norsave: timing diagnostic only (e70b073708): the expert choice not saved under remat, as in soak 12476 (21.72 s/step
# on jax 0.12.0 before the routing fix). Training is wrong in this arm.
arm_norsave() { ARM_CODE=$HC/code-e70b073708; }
