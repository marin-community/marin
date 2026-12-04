#!/bin/bash
# Submit one serve-and-sample job for a GB200-sized model: cw-us-east-08a, interactive priority (never production
# there), from an export of origin/chris/eval-policy-2026-11-30 with scratch_nap copied in. The thinking setting is
# each config's thinking_off_template_kwargs (Trinity has none: it always reasons).
# Usage: sweep_gb200.sh <deepseek|glm|command|inkling|beam|mistral|k2|trinity> <tag> [extra args, e.g. --limit 12 or --exclude ...]
SRC=/Users/dml/.claude/jobs/d6afba72/tmp/nap/chris_src
ME=/Users/dml/src/marin/marin/.claude/worktrees/agent-acb1f3fc3a747c837
key=$1 tag=$2
shift 2
M=experiments/evaluation/serve/models
gpu=GB200x4 cluster=cw-us-east-08a priority=interactive
case $key in
# DeepSeek is H100-sized, but its config stages weights locally first, which only this branch's serving code does
# (streaming them timed out the plain serve command), so it runs here on Reno at production priority.
deepseek) yaml=$M/deepseek-ai/DeepSeek-V4.1-Flash-1017.yaml kwargs='{"enable_thinking": false}'
  gpu=H100x8 cluster=cw-rno2a priority=production ;;
glm) yaml=$M/zai-org/GLM-5.3-Flash.yaml kwargs='{"reasoning_effort": "low"}' ;;
command) yaml=$M/CohereLabs/command-a-plus-05-2026-bf16.yaml kwargs='{"reasoning_effort": "none"}' ;;
inkling) yaml=$M/thinkingmachines/Inkling-2-Small.yaml kwargs='{"reasoning_effort": "none"}' ;;
beam) yaml=$M/reflection/Beam-1.0-501B-A23B.yaml kwargs='{"reasoning_effort": "minimal"}' ;;
mistral) yaml=$M/mistralai/Mistral-Large-4-1T-A52B.yaml kwargs='{"reasoning_effort": "low"}' ;;
k2) yaml=$M/IFM/K2-Horizon-375B-A23B.yaml kwargs='{"reasoning_effort": "low"}' ;;
trinity) yaml=$M/arcee-ai/Trinity-Large-Thinking.yaml kwargs='' ;;
*) echo "unknown model key $key"; exit 1 ;;
esac
mkdir -p "$SRC/scratch_nap"
cp "$ME"/scratch_nap/{__init__,sample,sample_api,serve_and_sample,grade,parse}.py "$SRC/scratch_nap/" 2>/dev/null
cd "$SRC" || exit 1
R=s3://marin-us-east-02a/marin/experiments/hinted-scaling-laws/next-action-probe
bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh bash -c '
uv run --project "$0" iris --cluster=marin job run --no-wait --target-cluster "$8" --priority "$9" \
  --cpu 4 --memory 16GB --enable-extra-resources --job-name "nap-gb-$1$5" \
  -e CW_KEY_ID "$CW_KEY_ID" -e CW_KEY_SECRET "$CW_KEY_SECRET" -e HF_TOKEN "$HF_TOKEN" \
  -- python -m scratch_nap.serve_and_sample --model-config "$2" --gpu "$7" --target-cluster "$8" \
     --priority "$9" --label "api_$1" --requests "$3/inputs/subset20k/requests_messages_subset.json.gz" \
     --out "$3/results-api" --tag "$5" --template-kwargs "$4" $6
' "$ME" "$key" "$yaml" "$R" "$kwargs" "$tag" "$*" "$gpu" "$cluster" "$priority" 2>&1 | grep -v "^I2026\|scopes" | tail -3
