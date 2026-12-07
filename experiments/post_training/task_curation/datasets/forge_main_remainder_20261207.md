# GLM Taskforge main-split remainder, 2026-12-07

The [intake manifest](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Fatlas%2Fdraft-intake%2Ftaskforge-20261207-v1%2Fglm-candidate%2Fsource-manifest.json)
covers 7,759 accepted environments outside the original 4,000-task Atlas
cohort from #11601, which superseded #11596.

| Acceptance route | Environments |
| --- | ---: |
| Original confirmation export, outside the Atlas pin | 378 |
| Later confirmations | 446 |
| Postmortem rebuilds | 6,756 |
| Leftover reruns | 179 |
| **Total** | **7,759** |

The census reads terminal states from the main-split confirmation, rebuild
and leftover roots. It finds 11,759 unique accepted IDs across those roots.
Three IDs were accepted in both November 13 and November 17 rebuilds. The
inventory retains both locations and uses the November 17 task for each.
Another 13,381 IDs have an acceptance in the initial generation run alone.
Those initial acceptances are outside the follow-up cohort.

The 378 original-export rows include 134 clean accepts below the coverage cutoff
and 244 with reviewer notes or missing evidence. They use the existing Forge
lowered export with authored images and corrected workspace resource paths.
The 7,381 follow-up rows preserve the authored TaskSpecs and graders, with
each selected workpiece's SHA-256, origin and historical confirmation evidence
recorded in the inventory. The manifest binds the census, staging scripts and
Parquet parts by SHA-256. Its own SHA-256 is
`f7cfe8b3495dbe3a5c4b182149125d8d56425bea7a0b0f6e8ee9a7f7114bb7d9`.

The follow-up inventory contains 7,012 clean accepts. All 7,381 follow-ups
carry confirmation evidence with at least eight solver trial entries. The
Atlas qualification input contains 7,698 tasks. The 61 native decision-model
tasks remain in the historical inventory and were excluded from qualification.

The private OpenMDW 1.1 candidate preserves the original review-note and
missing-evidence flags as `forge.review_notes` and `forge.missing_evidence`.
There are 464 tasks with review notes and 147 with missing evidence, with 608
distinct flagged tasks. The historical ledger covers the full staged cohort and
links to the original workpieces. [Licensed GLM candidate and historical ledger](https://huggingface.co/datasets/open-athena/forge-main-remainder-candidate-20261207/tree/b2d85dbc6994d7500ee3386189b687f72e4fdcc3)

The initial Atlas conversion retained 6,922 tasks, including 409 with at least
one historical flag. It recorded 775 missing environment declarations and one
grader environment mismatch. Within-source deduplication removed zero rows.
One sampled golden replay failed because its output directory was missing. The
repaired candidate creates that directory in the oracle replay. A canary
reproduced the golden reward of 1 and the no-op reward of 0.

The repaired grader for `d20.exposure.event/11` creates a result file owned by
its unprivileged subprocess and removes the file after each trial. The
targeted retest scored the recorded reference 1.0 and the no-op 0.0. The
candidate manifest binds the repaired grader and the control receipt.
Atlas admission requires the full qualification run. [Grader retest receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Fatlas%2Ftaskforge-intake%2F2026.12.07.1%2Fglm%2Fgrade-permissions-repair%2Fcontrols.json)
