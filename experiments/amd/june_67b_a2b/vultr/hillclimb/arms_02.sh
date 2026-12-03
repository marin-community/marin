# Job 2: three remat candidates, each alone on top of the job-1 best code (2badb26fea).
# w13: save the expert gate|up concatenation (19c53cb0b8). xsa: exclusive self attention on the grouped GQA view
# (780049f136). routing: save ring_filtered's integer routing maps (2baee0d771).
HC=/work/openathena-ihodes/asartran/mfu-hillclimb
arm_best() { ARM_CODE=$HC/code-2badb26fea; }
arm_w13() { ARM_CODE=$HC/code-19c53cb0b8; }
arm_xsa() { ARM_CODE=$HC/code-780049f136; }
arm_routing() { ARM_CODE=$HC/code-2baee0d771; }
