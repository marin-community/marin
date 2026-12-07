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
Parquet parts by SHA-256.

The private artifacts are staged for Atlas intake. A licensed source pin and
Atlas qualification remain pending.
