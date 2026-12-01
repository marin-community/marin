"""Print logged throughput/total_gflops and tokens for the Snowflake ladder's pretrain, LCE and Snowball runs."""

import sys

import wandb

api = wandb.Api(timeout=120)
for project, pattern in [
    ("marin-community/snowball-ladder-lce-sft", "snowball-overtrained"),
    ("marin-community/marin", "june_prep_moe_may_d(512|768|1024)"),
]:
    try:
        runs = api.runs(project, filters={"display_name": {"$regex": pattern}})
        for run in runs:
            s = run.summary
            print(
                project,
                run.name,
                run.state,
                s.get("global_step", s.get("_step")),
                s.get("throughput/total_gflops"),
                s.get("throughput/total_tokens"),
                flush=True,
            )
    except Exception as error:  # noqa: BLE001 - report and continue to the next project
        print(project, "error", error, file=sys.stderr)
