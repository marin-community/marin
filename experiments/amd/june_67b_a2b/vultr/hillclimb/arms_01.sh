# Job 1: the current best (build 642 + Marco's flags, 16 x 4) with a 2-step profile at steps 12-13, and 8 microbatches of 8.
arm_best() { :; }
arm_bestprof() { ARM_ARGS="--profile-steps 2 --profile-start 12"; }
arm_mb8() { ARM_ARGS="--microbatches 8"; }
