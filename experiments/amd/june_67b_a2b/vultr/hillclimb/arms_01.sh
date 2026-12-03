# Job 1. best: build 642 + Marco's 23 flags, 16 x 4 (code 2badb26fea). bestprof: the same with a 2-step profile
# at steps 12-13. mb8: 8 microbatches of 8. attnsave: the flash-attention residuals saved under remat (submit checkout, after 96aa9f2149).
HC=/work/openathena-ihodes/asartran/mfu-hillclimb
arm_best() { ARM_CODE=$HC/code-2badb26fea; }
arm_bestprof() { ARM_CODE=$HC/code-2badb26fea; ARM_ARGS="--profile-steps 2 --profile-start 12"; }
arm_mb8() { ARM_CODE=$HC/code-2badb26fea; ARM_ARGS="--microbatches 8"; }
arm_attnsave() { :; }  # the submit checkout
