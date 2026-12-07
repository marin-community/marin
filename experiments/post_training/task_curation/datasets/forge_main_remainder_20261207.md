# GLM Taskforge main-split remainder, 2026-12-07

The [intake manifest](forge_main_remainder_20261207.json) pins the 378
accepted environments outside the original 4,000-task Forge cohort.
The remainder is the set difference between the 4,378 exported accepts and
the task IDs in the Atlas's pinned source parquet. The 4,000 IDs in that parquet
match the original selection ledger from PR #11601, which superseded #11596.

The original coverage rule left 134 clean accepts below the selection tier.
The other 244 accepts carried reviewer notes or missing evidence. The inventory
preserves the original selection reason, grading evidence summary, exported
record URI and digest for every task so the two groups can be reviewed separately.

The existing Forge converter lowered all 378 tasks. It restores the authored
machine images and corrects workspace resource paths using the same conversion
as the original cohort. Campaign evidence records execution in Forge's own
sandboxes. The draft payload remains a private intake artifact pending a
licensed source pin and Atlas qualification.

[Private cohort artifacts in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Fatlas%2Fdraft-intake%2Ftaskforge-20261207-v1%2Fglm-candidate)
