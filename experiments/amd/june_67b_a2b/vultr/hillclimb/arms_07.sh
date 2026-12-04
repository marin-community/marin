# Job 7 (SHARED_AUTOTUNE=1, order best zloss dropless zdrop): the best recipe under June's production settings that
# the soak launcher omits. Not candidates. All arms run the submit checkout. zloss: logit z-loss at 1e-4, as June's
# phase A. dropless: expert-shard capacity 2.0 and transport capacity 2.0 (pair pool 0.83 of the local tokens), against
# 1.0 and 1.1; train/router/dropped_assignments must read 0.
arm_best() { :; }
arm_zloss() { ARM_ARGS="--z-loss-weight 1e-4"; }
arm_dropless() { ARM_ARGS="--capacity-factor 2.0 --transport-capacity-factor 2.0"; }
arm_zdrop() { ARM_ARGS="--z-loss-weight 1e-4 --capacity-factor 2.0 --transport-capacity-factor 2.0"; }
