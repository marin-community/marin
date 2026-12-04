# Job 8 (SHARED_AUTOTUNE=1, order best dropless zdrop): the June-settings arms that job 7 could not finish, after a
# GPU hang in its dropless arm. Not candidates. All arms run the submit checkout. dropless: expert-shard capacity 2.0
# and transport capacity 2.0, against 1.0 and 1.1; train/router/dropped_assignments must read 0. zdrop adds the logit
# z-loss at 1e-4, as June's phase A.
arm_best() { :; }
arm_dropless() { ARM_ARGS="--capacity-factor 2.0 --transport-capacity-factor 2.0"; }
arm_zdrop() { ARM_ARGS="--z-loss-weight 1e-4 --capacity-factor 2.0 --transport-capacity-factor 2.0"; }
