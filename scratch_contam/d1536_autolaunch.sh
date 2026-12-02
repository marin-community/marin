#!/bin/bash
# Wait for d1536's 65K phase final checkpoint (a complete, permanent step-121631), then launch the five d1536
# contamination SFTs (4 nodes, context axis 4) with their export + eval pipelines. Run from the dml/contam-hinted
# worktree root. Leaves the LCE watcher's own clean d1536 SFT alone.
CK=s3://marin-us-east-08a/marin/grug/hinted-lce25-d1536-ctx65k/2026.12.01/checkpoints/step-121631
C=/Users/dml/.claude/jobs/d6afba72/tmp/contam
while true; do
  meta=$(bash /Users/dml/.claude/jobs/d6afba72/tmp/with_cw_env.sh uv run python -m rigging.fsutil.cli cat "$CK/metadata.json" 2>/dev/null)
  if grep -q "121631" <<<"$meta" && grep -q "is_temporary *false" <<<"$meta"; then break; fi
  sleep 300
done
echo "$(date -u +%FT%TZ) d1536 65K checkpoint complete: $CK"
D1536_INIT=$CK bash $C/launch_all.sh 32880 d1536:tot d1536:num25 d1536:num50 d1536:num75 d1536:num100
for a in tot num25 num50 num75 num100; do
  nohup bash $C/placement_report.sh contam-d1536-$a 4 gb95bc0 > $C/logs/placement_d1536_$a.log 2>&1 &
done
echo "$(date -u +%FT%TZ) launched d1536 contamination arms"
