# Kimi rich Taskforge cohort, 2026-12-07

The [intake manifest](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Fatlas%2Fdraft-intake%2Ftaskforge-20261207-v1%2Frich-candidate%2Fmanifest.json) pins 1,025 accepted
environments from the canonical rich Taskforge campaign as of 14:31:22 UTC.
Kimi generated the proposals. Taskforge authored and validated the environments.

The snapshot joins the frozen intake ledger and campaign scope-screen list to
terminal accepted Taskforge checkpoints. It covers 6,646 unique assigned
proposals. Guided pilots and comparison runs have separate output roots.
The inventory records each accepted proposal URI, state URI and state SHA-256.
Each of the four Parquet parts carries the authored TaskSpec with the canonical
proposal slot as row ID and the checkpoint digest as provenance. The manifest pins
the census and staging scripts by SHA-256. Its own SHA-256 is
`874833139f19e04b7fc1c4969033988ba0a156e5220521c8af50a83c6c0c895b`.

TaskSpec schema validation on the Atlas base passed for 836 rows. The private
OpenMDW 1.1 qualification input pins those rows. The 189 native decision-model
tasks remain in the historical inventory and were excluded from qualification.
The staged workpieces carried no review notes or missing-evidence flags.
[Licensed Kimi rich candidate and historical ledger](https://huggingface.co/datasets/open-athena/taskforge-kimi-rich-candidate-20261207/tree/9cb77048bbada95b72441191648956315815f940)

The initial Atlas conversion retained 719 tasks after recording 117 missing
environment declarations. Within-source deduplication removed zero rows. One
sampled collect grader needed its declared ShellSim actor and Linux image
grader, and its golden replay needed to create the output directory. A canary
with the corrected routing and replay reproduced the golden reward of 1 and the
no-op reward of 0. Atlas admission requires the full qualification run.

[Private cohort artifacts in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Frl-data%2Fatlas%2Fdraft-intake%2Ftaskforge-20261207-v1%2Frich-candidate)
