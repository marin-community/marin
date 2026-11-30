---
title: "Mochi 50-step RL data-mix campaign"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/91"
related_issues: ["https://github.com/marin-community/marin/pull/12329"]
research_branch: "codex/91-mochi-rl-data-campaign"
marin_base_revision: "46e0c1b502bb0467b98bae922552ece67d6d984e"
archive_template_revision: "3846d697465e8629294936c6a29e2061bb1c296d"
status: active
---

# Mochi 50-step RL data-mix campaign

## Question and decision criteria

- **Goal and why it matters:** find which RL data sources and mixtures improve Mochi most per RL step. The answer chooses the RL data mix for the next long-loop runs.
- **Baseline and alternatives:**
  - The baseline is the config and data of Mochi RL run `.131` (`long-loop-mochi-exp4-dspark-rl-2026.11.25.131`); its Micro210 seal comes from the Mochi lane.
  - The alternatives are 100 candidate mixes of 4–8 sources at equal weight, from the holiday Atlas burndown (marin #12329): v2 and v3, 50 each.
- **Evidence needed to choose:**
  - Micro210 score of each run's best-by-validation checkpoint (canonical policy, #10197 scoring).
  - Train reward over steps 1–10 vs 41–50.
  - Best validation step.
  - Signs of broken data, such as all-zero or all-one rewards, grader errors or infrastructure-absent rollouts.
- **Constraints:**
  - The RL config is fixed. Only the curriculum changes.
  - 50 optimizer steps per run, with no time cap.
  - 3 runs going at once, at production priority on the cw-us-east-08a GB200s, with 128 GPUs each (48 trainer + 80 rollout).
  - Zone free space on the cw-us-east-08a object storage stays above 15%. Below that, campaign checkpoints are pruned, always keeping each run's best and final checkpoints.
- **Rules for choosing mixes:**
  - Each mix has at least 2 SWE/agentic families and at least 2 competition-math families.
  - Each source has at least 500 tasks.
  - Sources saturated at the start of RL are left out: nemotron_if (0.97) and openscience (0.92).
  - The queue follows human ratings: High, then Medium, then Low; Skip never runs.
  - Mixes with a source whose stored grader predates fixes on main (#12329 review) run after all clean mixes.
  - Mixes run as listed, including sources Pending in the served R40 catalog, at their declared pins. Each run records which of its sources diverge from the catalog.

## Baseline

- Date: 2026-11-25
- Run: Mochi RL `.131` (Exp4 DSpark); step-34 best-by-val export; Micro210 eval child succeeded 2026-11-26. The sealed score will be added here when the Mochi lane publishes it.
- Config: DSpark (4 draft tokens), TP1/BF16 engines with CUDA graphs, 48 trainer + 80 rollout GB200, the .131 initializer, drain and rolling defaults.

## Entries

### 2026-11-26 13:30 UTC - Campaign start and launcher validation

- Question or hypothesis: set up a fixed-config, data-only RL ablation that is cheap enough to run about 50 mixes in a week.
- Published source revision: the campaign launcher landed at `a97c1a1198`. Setup fixes followed at `219b720287` (inherit the parent cluster for nested CPU stages) and `390c5e318b` (verify task_sha256 against the exact published JSON bytes, not canonicalized JSON).
- Configuration: the .131 recipe with a `--mix-id` argument that resolves sources through the Atlas catalog, `--max-steps 50` and no learning-clock callback.
- External inputs:
  - candidate mixes `mix_candidates_v2.csv` and `mix_candidates_v3.csv`, plus the source table `rl_sources_on_main.csv` (holiday burndown, #12329);
  - the saturation evidence table from the .129 and .131 per-route rewards.
- Result:
  - The launcher validation passed: native recipe and graph dry runs, plus 58 landing tests.
  - Six first-wave roots (.502–.507) failed before any GPU allocation on the two setup defects above. No training happened, and they are not counted as runs.
  - The first wave is relaunching with fresh versions.
- Evidence: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/preparation/2026.11.26.1/launcher-validation-final.json`.
- Interpretation: none yet.
- Next decision: when the first three runs reach 50 steps, compare their reward curves and Micro210 against `.131`.

### 2026-11-26 13:16 UTC - Campaign update

Wave 1 setup: the as-listed ruling (user, 11/26) reached the campaign owner after it had launched two Available-only mixes under the earlier interim rule: v2-mix-032 (.511) and v2-mix-006 (.512), both clean queue entries. They keep running. v2-mix-033 and v2-mix-009 run next under the as-listed ruling. v2-mix-011's RST source failed its integrity contract and runs only if that can be fixed.

### 2026-11-26 13:35 UTC - Campaign update

Wave 1 setup, third defect: roots .511 (v2-mix-032), .512 (v2-mix-006) and .513 (v2-mix-008) built their training pools (76,083 and 23,114 tasks for the first two), then failed the real-agent CPU gate before any GPU allocation. NL2Bash's local verifier asks for disk/GPU allocations it cannot get, and e2egit validation has no selected machine. This is a runtime-vs-validator precedence bug in the campaign tooling. It is being fixed at the root, with no requirements stripped and no RL config change. Relaunch order: v2-mix-033 and v2-mix-009 under the as-listed ruling, then the next runnable mixes.

### 2026-11-26 14:32 UTC - Campaign update

Wave 1 launched under the as-listed ruling: v2-mix-033 (.514), v2-mix-009 (.515) and v2-mix-017 (.516), all on landed b0457a312f, all in data prep and the agent gate. The catalog divergence is recorded per run. Separate finding (R41 survey evidence): 25 Atlas sources, 22 of them Available, declare a host-image grader with a disk quota that no production backend can host. Local cannot enforce the quota and image backends are not candidates. A host-image to container-image conversion is being built so they can run faithfully. Mixes that contain those sources may fail the agent gate until it lands.

### 2026-11-26 14:45 UTC - Campaign update

Wave 1 relaunched on mixes with no known grader blocker: v2-mix-006 (.517), v2-mix-015 (.518) and v2-mix-043 (.519), on landed 96a2d65926, all in data prep. Mixes containing a disk-quota (HostImage + storage_mb) grader, the unsupported RST contract, or a missing binding wait for the disk-root fix: v2-mix-033, 009, 011, 017 and others. Grafana links are added when each run's RL child is placed.

### 2026-11-26 15:11 UTC - Campaign update

The user rated the v3 mixes. v2 and v3 now form one queue of 78 runnable mixes (21 v3 Skips dropped): clean mixes first, High (2) > Medium (15) > Low (15), then mixes with a stale-grader source (High 7 / Medium 17 / Low 22). Runs .520 (v2-mix-006), .521 (v2-mix-015) and .522 (v2-mix-043) were resubmitted after the secret-resolution fix 2e8d58e119.

### 2026-11-26 18:13 UTC - Campaign update

The run table moved to the body of issue #91, which is now the single source of truth for run state. The tracker artifact mirrors it, and runs.csv is retired.

### 2026-11-26 19:51 UTC - Campaign update

Reset: trainer layout PP12 to PP16 (64 trainer + 80 rollout = 144 GB200) after OOMs in .527 and .528. Every earlier run retired and its checkpoints deleted; the queue restarts from the first 3 runnable mixes. Another OOM halts the queue for review.

### 2026-11-27 16:28 UTC — Final-checkpoint protocol and storage readiness

The user authorized a protocol change at 11:15–11:16 EST: **validation dropped, final checkpoint is the deliverable, user-authorized 2026-11-27**. New launches will have no holdout validation, validation evaluations, or best-by-val selection. They must save every five steps, keep at most two rolling checkpoints (latest and one previous resume fallback), and always save the final step. Export and canonical Micro210 use the final checkpoint. Micro210 scoring and coverage requirements do not change.

This takes effect at the first new campaign root after implementation, tests and loop-push. No root under this protocol has been submitted yet; its actual identity will be recorded at submission. This is a comparability break alongside the earlier repeat-stall-stop cutover (`f163b89b94`, qualified at `ef09a1e250`). It supersedes the original best-by-validation decision criterion above. The PP16 reset already changed each run to 144 GB200 (64 trainer + 80 rollout).

For finished runs .532 (v3-mix-048) and .534 (v2-mix-043), use final step 50; both final exports already succeeded. For running .540 (v3-mix-036), leave its config unchanged, let it finish, and export/evaluate its final checkpoint, ignoring its best-by-val selection. No new export or evaluation was submitted for this record.

The immediate storage audit removed **zero objects and freed 0 TiB**. At 2026-11-27 16:28 UTC, both finished runs' retain_campaign_checkpoints stages were still running, with 15 final-native copy objects staged each and no completed copy manifest or retention artifact. Their source checkpoints remain protected until retention succeeds. The obsolete .532 step-18 checkpoint is 4,292,491,064,101 bytes (3.904 TiB), deferred until that condition is met. .534 has only final step 50. Running .540 has only best step 3 and latest step 45, so the immediate rule to remove checkpoints older than its protected best and latest selects no objects. Final checkpoints, pending evaluation inputs, .131, the SFT conservation copy and other owners' objects were untouched.

The deletion ledger is unchanged (SHA256 `730ccc1ddb08184841b2192901c84b34180a99109458e1e7f1089facb14aed91`). Exact key/size inventories and the no-deletion receipt will support reconciliation if the maintained retention stage removes temporary checkpoints itself. Evidence: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/storage/2026.11.27T1628/operator/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fstorage%2F2026.11.27T1628%2Foperator%2F)).

Next: implement and qualify the new protocol and fix the .711 LOCAL disk lease race before another GPU launch. The reader fix is landed at `cb0907513c16b86ff498a7e74a12c8e2a11a3bac`; the lease-race diagnosis remains a hypothesis pending a failing regression and privileged Linux proof.

### 2026-11-27 17:12 UTC — Final-only protocol and guardian cleanup landed

The no-validation policy and two-checkpoint retention landed through loop-push at [`6c915ab36e`](https://github.com/marin-community/marin/commit/6c915ab36edfa1da764471acf9c1d7eed645d426). Campaign pools now keep every source row in training, publish no validation parquet, and record a zero-size holdout. The native launch has no validation inputs, evaluation callback or best-checkpoint selection. It exports the latest final checkpoint, saves every five steps, keeps two rolling states and saves on train end even off cadence. The pool fingerprint includes the protocol era so older holdout pools cannot be adopted silently.

The companion guardian fix `e14de3760b` accepts FileNotFoundError only when concurrent cleanup has already removed the allocation directory. Other cleanup failures still propagate. A deterministic two-cleaner reproduction fails on the clean previous source `cb0907513c`; current tests also check that PermissionError and a missing child in a surviving directory fail closed. This follows the user's 11:51 EST direction to fix and launch, without another regional guardian qualification campaign. The fix is CPU-regression-tested; the first fresh production launch will test it operationally.

Checks: 37 final focused tests and 37 post-rebase landing tests passed; 50 related tests passed before the final targeted edits. Lint and types passed. All six advisory lanes and composer completed, with 36 inherited findings and none on the change. The required affected runner had 1,989 passes, 12 failures and three skips in Harbor, then stopped before the root suite. All 12 failures reproduced independently on clean parent `cb0907513c`; this is not a broad pass.

Two standard regional CPU pool builds were submitted once, at production on 08a with zero GPUs:

- `/benfeuer/mochi-campaign-pool-proof-v2-mix-009-2026-11-27-712`, accepted 17:10:23 UTC.
- `/benfeuer/mochi-campaign-pool-proof-v3-mix-014-2026-11-27-713`, accepted 17:10:57 UTC.

These fresh data artifacts restore the former 200 holdout rows to training at unchanged source pins. They are the existing campaign pool dependency, not extra guardian qualification jobs. Actual completion, fresh native validation, normal real-agent admission and protected snapshot checks remain pending before RL submission. No new RL/GPU root exists yet, so the effective first run under the new protocol is still pending. Record its actual identity at submission.

Existing .540 is unchanged. Its final checkpoint, and final step50 for .532/.534, remain the authorized deliverables. The two final50 retention copies showed payload growth over 12m53s: +200,258,012,043 bytes (.532) and +266,996,354,619 bytes (.534), with no completed manifests at 2026-11-27 16:41 UTC. Byte growth proves copying activity, not verified retention completion. No cancellation or deletion was needed. Evidence is under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/protocol/2026.11.27.1/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fprotocol%2F2026.11.27.1%2F)).

### 2026-11-27 17:27 UTC — Two final-only RL coordinators submitted

The first submitted coordinator configured for the user-authorized no-validation/final-checkpoint protocol is `/benfeuer/mochi-campaign-v2-mix-009-2026.11.27.712` (submission receipt 17:23:27 UTC). The second is `/benfeuer/mochi-campaign-v3-mix-014-2026.11.27.713` (17:26:00 UTC). Both use landed source `6c915ab36edfa1da764471acf9c1d7eed645d426`, production priority on 08a, 144 planned GB200 GPUs per run (64 trainer + 80 rollout), 50 steps, and repeat-stall-stop enabled. This records the effective protocol boundary by submitted run identity; GPU admission and training have not been established.

Each new pool root and its prepare_pools child succeeded with exit0. Full-row proofs and serial candidate native validations passed: mix-009 has 83,495 training rows; v3-mix-014 has 111,790. Both have zero holdout rows and preserve the declared source pins. These are fresh full-population artifacts, not silent reuse of older holdout pools. The regional real-agent, credential and vocabulary gate still precedes each GPU child. GPU child IDs, driver execution IDs, initial sync and optimizer metrics remain unavailable at this milestone.

Fresh conservative reference registries protected every currently existing provider snapshot plus current sandbox and verified pool references. The maintained purge check completed for each submission with zero deletions; its account quota readback was zero free RL snapshot slots and 36 free EVAL slots. No quota headroom was inferred from deletion counts or reclaimed. These checks do not establish that a future source requiring a missing snapshot can be admitted.

A fresh final50 copy inventory at 17:17:47 UTC showed continued progress over 36m32s: .532 staged payload rose by 603,485,743,275 bytes to 1,628,964,581,486 bytes; .534 rose by 536,747,400,699 bytes to 1,634,154,361,710 bytes. Both had 27 staged objects, only step50 groups, and no completed copy manifests. This proves movement during that interval, not verified preservation completion. No job cancellation or checkpoint deletion occurred.

The root IDs are reported in the issue table and STATUS for coordinator/watchdog registration; watchdog acceptance is not yet confirmed. Existing .540 and other owners' data are unchanged. No local timer or poller was installed. Evidence: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/protocol/2026.11.27.2/` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fprotocol%2F2026.11.27.2%2F)).

## Run table

The run table lives in one place, the body of [marin-logbooks #91](https://github.com/marin-community/marin-logbooks/issues/91). It is updated there with `campaign-runs set` and is not copied here.


### 2026-11-28 14:40 EST — Pause the data sweep; study LR and step count

The coordinator changed the decision: hold every unstarted data mix and let
in-flight training/export/evaluation finish. All 55 queued or pool-ready rows
in #91 are held with the requested pause note. The qualified mix032/.730 pool
is retained; its RL root was never submitted. No pool was deleted.

The new subset of marin #12103 holds .715's recorded round fixed. .715's
initializer is the exp3-v5-bankadam HF export at step 2100, not the hero 400407
export. Its source is 8a9c698f6326db7c2799bad221a5c1768cd1e2b0; its recorded plan
SHA256 is 1d8751db06e67eecb72d2b98c70f57fb6bf152219e5693e5b62332b8c7ee2d3f.
The immutable .709 training pool manifest is pinned at
52ce81fbcc804e7a9a027bc8d5985b566ca550b431370d231f121c9f08d4cdea.

Arm S uses MuonH 1e-5 for 150 updates; L3 uses 3e-5 for 50; L10 uses 1e-4 for 50.
Adam remains exactly 2.307692307692308e-6 in all arms, with constant schedule,
clip 0.5, staleness 3, and 64 prompts × 8 samples. Native parameter-group construction
uses an explicit Adam max_lr override; no coupling was found. This subset
intentionally fixes Adam rather than maintaining the wider issue's LR ratio.

Validation ruling: sample 200 rows uniformly without replacement across the full
.715 pool using its recorded curriculum seed 20261020, record membership in
curriculum metadata, and leave every selected row in training. All arms reuse
one frozen cohort. .715 has no validation curve: control comparisons use train
reward and Micro210, while validation compares the new arms. The cohort
preparation copies and verifies every training parquet byte-for-byte.

Source commit fe2be0a02e adds the canonical artifact main and pinned control
configuration. Four focused tests and lint/types pass; mandatory advisory has
no correctness finding. The sole new style finding concerns the cohort
publication routine; its linear single-artifact responsibility was retained
under the rule's exception. Broad affected tests are still running at this
entry, with failures pending classification; this is not a broad test pass.
No new arm or cohort job has been submitted at this entry.

The existing five-update checkpoint cadence is retained. Validation runs at
50/100/150, with raw-score best selection and the existing coverage eligibility
rule. S's 50/100 checkpoints are protected for required evaluations; best and
final native inputs remain for read-only drift measurement. Frozen Micro210
runs on S step 50 (control replicate), S step 150 and distinct best, and each LR arm's
final/distinct best. Training/inference mismatch KL must not be called KL to
the initializer; the latter is unavailable when not logged.

Reserved Arm S root: /benfeuer/mochi-lr-s-150-2026.11.28.731. Shared-cohort CPU
root: /benfeuer/mochi-lr-validation-2026.11.28.731. Both were sent to the
coordinator before submission. Publication, regional cohort qualification,
native validation and the protected snapshot purge still precede allocation.
L3 then L10 take freed slots as .726/.728 finish. Drift jobs use the maintained
update-magnitude branch at or after 99d4565c24, in-region on interactive CPUs,
and report stage and per-update relative movement. No local poller, scheduler
or automation is installed.


Archive maintenance: the existing research branch's source had diverged from
the actual long-loop runtime at more than 100 merge-conflict paths. This merge
preserves both published histories and every logbook entry, while aligning the
entire source snapshot to the exact experiment source fe2be0a02e. It avoids
constructing an untested mixture of trainer/optimizer/runtime versions.
Inherited CI workflows remain removed. Previous source snapshots remain
reachable through the first-parent archive history.


### 2026-11-28 14:47 EST — Validation classified before allocation

The broad affected runner selected 174 files and reached 1,380 passes and
14 skips before its existing 600-second session limit. Seven failures all
reproduced on clean parent827878353a: a stale native CPU-evaluation fixture,
two preset hash expectations, Mac-incompatible local runtime/grader checks,
and two existing SFT launcher expectations. Eight optional-native collection
errors resolve with the proper SkyRL import paths, Hydra and Ray dependencies
(190 tests collected). This is incomplete broad coverage, not a broad pass.
The four new cohort/control tests and lint/type checks pass. No assertions,
markers or timeouts were relaxed. Source landing runs the focused tests again;
actual regional cohort qualification and native launch validation remain
required before any new GPU allocation.


### 2026-11-28 15:02 EST — Frozen cohort committed; entry-point regressions caught before GPU allocation

The CPU cohort root /benfeuer/mochi-lr-validation-2026.11.28.731 and worker
prepare_validation_pool-fd271541 succeeded. The cohort retains all 93,338
training rows and every original training-file SHA. It adds 200 validation
rows that remain in training, using seed 20261020. Its manifest SHA is
82ff040bd017d812c29d8321ebcda777dcbef6f7d9f9ba3ca9fb3157f843433d.
The pre-submit protected purge deleted zero snapshots (RL zero free, EVAL27
free); no pool or model was removed.

The first native dry-run rejected the documented arm value because Click's
Enum choice exposed member names. Inspection also found that the combined
training/best/final graph needed one explicit coordinator name. Commit
8b2362c1fd fixes these entry-point bindings without changing any model, pool
or optimizer setting. Six focused/affected tests pass, including parsing the
public CLI and routing the real evaluation graph from an adopted producer.
Native composition and advisory review are in progress before live submission.
The qualified cohort does not need rebuilding.

Step-50 scoring avoids duplicates: after terminal selection, the normal best
score supplies S50 when that is best; otherwise one standalone S50 evaluation
is required in addition to best/final. Thus policies50/150 and a distinct best
are scored once each; the S50 score may be recorded after training reaches150.
Its native checkpoint remains protected meanwhile. No new RL root exists at
this entry. The existing in-flight data runs remain unchanged.


### 2026-11-28 15:23 EST — Arm S admitted; data sweep remains held

Arm S root `/benfeuer/mochi-lr-s-150-2026.11.28.731` was accepted at
15:10:36 EST from source 8b2362c1fdd3eb8958d1905fec560920f2a21d50.
The actual-agent/vocabulary CPU preflight succeeded. Its 144-GB200 child
`mochi-lr-steps-lr-s-150-2026.11.28.731-ad6ad2130cb1` is running on
cw-us-east-08a with all 36 tasks joined at 15:21 EST. No completed training
step or reward has yet been established. Both root and actual child were
registered with the coordinator. L3 and L10 remain unsubmitted until existing
.726/.728 training slots free; their native dry-runs pass.

All three rendered native plans preserve Adam 2.307692307692308e-6, clip 0.5,
staleness 3, batch 64x8, constant schedule with zero warmup, and compiled
inference. Only the arm's MuonH LR or update count changes from .715's control,
with the explicitly shared validation/checkpoint protocol. S uses MuonH1e-5
for150 updates, evaluation50/100/150 and permanent checkpoints50/100 plus
best/final. Its duplicate-safe Micro210 selection remains as documented above.
Six focused/affected tests and lint/types pass. Advisory has no new finding;
all reported findings in its final pass predate the arm files. Broad test
coverage remains incomplete as classified above.

The first local submit command failed before constructing an Iris request
because DAYTONA_TARGET was not in the environment. The exact root prefix had
no jobs; the failed attempt and reconciliation were preserved. Setting the
already configured target to `us` allowed one accepted submission of the same
source/config/version, with no prior checkpoint or runtime to resume.
Fresh conservative snapshot purges before both invocations deleted nothing.
The shared cohort is qualified and unchanged: 93,338 training rows, 200
validation rows still in training, seed20261020, manifest SHA82ff040bd017d812c29d8321ebcda777dcbef6f7d9f9ba3ca9fb3157f843433d.

All55 queued/pool-ready data mixes remain held; .730 RL was never submitted
and no pools were deleted. Latest .726 reward mirror reaches37 (latest28-37
raw mean0.65498046875); .728 reaches3 (partial1-3 mean0.42216796875).
These reward mirrors do not alone establish full training completion markers.
.719 standalone Micro210 is still in flight. .721 export50 succeeded16/16
at about15:18 EST with its native HF completion manifest committed, SHA
cc64ea3f07389d3764555261c7854d8dc996b9e189aa4189de316cb6d22691b0.
Canonical standalone Micro210 recovery is registered and being submitted;
its immutable old source still requires the native-manifest binding recovery.
No training configuration, export, or weights are duplicated.


### 2026-11-28 15:31 EST — Recovery eval admitted; drift pairs prepared

The .721 canonical recovery evaluation was accepted at15:24:09 EST as
`/benfeuer/rl-data-campaign-v2-mix-019-micro210-2026.11.27.721-coordinator-693a961d`.
Its actual-agent preflight succeeded and GPU child `a950f96cb03f` is running
on all4 tasks at15:29 EST. The existing step50 export was reused. .719's
standalone evaluation remains running; neither score is available yet.
The continuing data runs advance: .726 completed39 at15:26:50 EST, with raw
reward mean0.651640625 over30-39; .728 completed4 at15:26:42 EST, with partial
mean0.412939453125 over1-4. The tracker records the windows explicitly.

Arm S is still starting: all36 tasks are joined, but the driver reports0/80
inference engines ready at15:30 EST with about22 minutes of its existing
startup budget remaining. There is no first optimizer update yet. Earlier
operator shorthand referring to48 engines described repeated log lines rather
than the actual configured total; the real plan has80 rollout engines.

Three drift pairs are prepared in source commit
f0f8453d85fcaed32257f18044ab3bed3a88e4b6 on branch
`benfeuer/mochi-lr-drift-20261128`, based on the tool author's latest branch
commit0db181feb0 (after99d4565c24). Each starts at the actual exp3-v5 step2100
export and ends at the rendered permanent final native policy: S .731/150,
L3 planned .732/50 and L10 planned .733/50. Pin checks against all three native
plans pass. File-scoped lint and whole-project Pyrefly pass; broader branch
lint reports15 pre-existing errors in the author's unchanged debug_align.py.
No measurement runs before its final checkpoint commits. These pending pairs
remain on a separate preparation branch so the author's default full-stage
measurements do not acquire future checkpoint inputs. Incorporate them into
the latest author branch before measurements, and verify L3/L10's accepted
versions still match. No drift job has been submitted.


### 2026-11-28 16:30 EST — .728 is limited by Calibforge yield and task tails

The marin hub confirms .728 full step5 at16:25:22 EST. Its rollout batch5
finished16:04:28, policy training16:09:27, and checkpoint save16:25:21.
The checkpoint took947.22 seconds; it is committed. All36 tasks are running,
with no Iris failures or preemptions. No run or recipe was changed or cancelled.
Arm S first completed step1 at16:02:20 EST, then2/3/4 at16:06:08,
16:10:21 and16:15:25. .726 reached44 at16:14:57.

The slowdown is primarily usable rollout supply. .728 steps2-4 spent1321,
1941 and2004 seconds waiting for generation batches (75-84% of step wall time);
policy training took231-273 seconds. Batch5 waited2262.8 seconds, trained
for299.9 seconds, then paid the checkpoint cost. Recent .726 policy training
takes186-198 seconds and most batches wait much less for admission.

Hub native `rollout_group_disposition` events over09:00-16:25 EST resolve783
Calibforge group fates:638 fully masked,80 below minimum group size,65 consumed.
The consumed65 groups are13 per batch across five batches, matching the fixed
20% agentic-route share; the other sources supplied255 consumed groups.
Only8.30% of observed Calibforge group fates yielded consumed work. Rejected
Calibforge groups generated24.28 million response tokens, compared with15.25
million in its consumed groups. This is an admission-yield measurement,
not a sandbox-creation error rate. Fully masked groups can reflect lack of
usable training signal as well as infrastructure failure; the aggregate does
not identify every rejection's underlying cause.

Across .728's first four consumed batches,255/2048 trajectories were infra
errors(12.45%);602/2048 failed across all categories(29.39%). Step4 alone had
67 infra errors,188 submission failures and2 rollout failures among512;
189 trajectories hit total-turn timeout. Generation p95 is about1771 seconds.
A separate339-call native sample over15:00-16:25 has call-duration p95
1802.9 seconds, with95 calls at least1700 seconds. The configured task limit
is1800 seconds. The long task tail and repeated rejected-group refill explain
the30-40-minute non-checkpoint cycles.

The Ray-deduplicated task error history contains26 Daytona command timeouts,
17 environment-start timeouts,10 malformed-target-URL failures,6 Unauthorized
failures,5 snapshot-quota failures(maximum40), and4 verifier timeouts. Observed
interrupted task prefixes are contrastive_solver/multi_solver. These are log
counts without a complete sandbox-attempt denominator. Neither a true sandbox
creation failure rate nor attribution of all masked groups is available from
this telemetry. Consumed step4 setup p95 is2.55 seconds, but that excludes
rejected attempts. No claim that sandbox creation is healthy follows from it.

All80 engine series are fresh for each run over16:10-16:25 EST. Partitioned
cumulative generation counters show no resets: .728 generated2.715 million
tokens(~3017/s total) and .72613.378 million(~14865/s total). Engine queue
timeouts are zero and median waiting requests are zero in the consumed-step
metrics. There is no evidence of dead inference engines; low useful supply
and task behavior account for the observed utilization difference.

Keep .728 unchanged through50 under the wind-down and let-RL-run directives.
A straight-line forecast from the current cycles is about28 more training
hours plus checkpoints/export, roughly30-35 hours remaining if rates persist.
This fits the approximately44 hours remaining on the48-hour job limit, but
is much slower than .726. Preserve the low-yield and failure-contamination
caveats when interpreting its reward/evaluation. Do not shorten timeouts,
remove Calibforge or change route shares mid-run. L3 takes the next freed .726
slot; the coordinator received the proposal that L10 can take the next free
training slot if L3 finishes before .728. No change to launch order was made.

Queries used the marin hub `log` and `telemetry_v1.marinskyrl` namespaces,
exact driver keys, and execution UID iris:6ffc4e281b3ff007 for .728. Native
admission-event counts are direct counts; imported vLLM counters use per-series
LAG with resets excluded, retaining cluster/job/execution/attributes identity.
Local bounded query outputs and scalar summaries are under lr-step-count/
diagnosis728-*.jsonl outside Git. The source recipe remains09d9069b02.


### 2026-11-28 17:07 EST — Calibforge masking taxonomy and affected-run audit

Calibforge masking audit, 09:00 EST–16:52:45 EST on 2026-11-28. Hub: 931 recorded group fates. Retention: 802 sampled trajectories join to those fates; 4 additional retained trajectories have no fate in this cutoff and are excluded from the tables. No run changes. The user ruled that .728 continues unchanged to50/export/Micro210, with a Calibforge-contaminated label.

The original finding remains verified: **742/787 sampled Calibforge trajectories** fail grading because `/tests/test.sh` is missing(exit127). In this later joined sample it is **755/802 (94.14%)**. These are sample frequencies, not a complete rejected-trajectory census.

Mechanism correction from submitted source09d9069b02: `fully_masked` means `trainable_count==0`, computed from final loss masks. It does **not** require zero baseline contributors. `group_is_fully_excluded_from_training` is a separate helper checking both. `below_minimum_group_size` checks baseline contributors against the minimum; .728 uses RLOO-N with configured minimum2. Both rejection conditions can hold; the event reports the primary one. Zero verifier reward alone does not mask a trajectory, and the later RLOO advantage filter does not explain these admission events.

Per recorded hub step; source: native group-disposition events. "Rows*" is configured8×groups, an inference. Counts are groups with an observed fate, not all produced/pending groups. The event lacks lease batch_id; with lookahead, rejected groups can belong to a different assigned batch than this driver-drain step. A step with0 consumed groups is partial at this cutoff.

| Hub step | Group fates | Consumed | Fully masked | Below min | Rows* | Sampled rows | Proven mixed |
|---|---|---|---|---|---|---|---|
| 1 | 206 | 13 | 178 | 15 | 1648 | 176 | 3 |
| 2 | 118 | 13 | 88 | 17 | 944 | 113 | 0 |
| 3 | 139 | 13 | 114 | 12 | 1112 | 128 | 5 |
| 4 | 174 | 13 | 143 | 18 | 1392 | 147 | 6 |
| 5 | 146 | 13 | 115 | 18 | 1168 | 118 | 2 |
| 6 | 87 | 13 | 71 | 3 | 696 | 71 | 0 |
| 7 | 61 | 0 | 54 | 7 | 488 | 49 | 1 |
| Total | 931 | 78 | 763 | 90 | 7448 | 802 | 17 |

Observed trajectory classes behind each fate; source: retained archive JSON joined by UID to hub fates. Missing-script, environment-start and Daytona-timeout rows have zero loss masks. Timeout and other-eligible columns have positive loss masks; they are not masking causes. "Unseen*" uses configured8×groups minus retained rows. No unseen cause is imputed.

| Step | Group fate | Missing script | Env start timeout | Daytona timeout | Eligible timeout | Eligible other | Unseen* |
|---|---|---|---|---|---|---|---|
| 1 | fully masked | 148 | 1 | 0 | 0 | 0 | 1275 |
| 1 | below min | 11 | 0 | 0 | 2 | 2 | 105 |
| 1 | consumed | 7 | 0 | 0 | 5 | 0 | 92 |
| 2 | fully masked | 82 | 0 | 0 | 0 | 0 | 622 |
| 2 | below min | 19 | 0 | 0 | 1 | 0 | 116 |
| 2 | consumed | 7 | 0 | 0 | 4 | 0 | 93 |
| 3 | fully masked | 96 | 2 | 0 | 0 | 0 | 814 |
| 3 | below min | 9 | 0 | 1 | 0 | 0 | 86 |
| 3 | consumed | 8 | 0 | 0 | 12 | 0 | 84 |
| 4 | fully masked | 117 | 0 | 1 | 0 | 0 | 1026 |
| 4 | below min | 15 | 0 | 0 | 6 | 0 | 123 |
| 4 | consumed | 6 | 0 | 0 | 2 | 0 | 96 |
| 5 | fully masked | 92 | 1 | 0 | 0 | 0 | 827 |
| 5 | below min | 19 | 0 | 0 | 0 | 0 | 125 |
| 5 | consumed | 3 | 0 | 0 | 3 | 0 | 98 |
| 6 | fully masked | 63 | 0 | 0 | 0 | 0 | 505 |
| 6 | below min | 2 | 0 | 0 | 0 | 0 | 22 |
| 6 | consumed | 4 | 0 | 0 | 2 | 0 | 98 |
| 7 | fully masked | 42 | 0 | 1 | 0 | 0 | 389 |
| 7 | below min | 5 | 0 | 0 | 1 | 0 | 50 |

Totals and solver types for the joined retained sample; source: archive metadata plus deterministic pool UID replay. Missing-script rows record exception_type=VerifierRuntimeError, verifier reason="Grader did not write a reward file" and stderr missing /tests/test.sh. Daytona timeout rows retain generic exception_type=TaskMachineError; the inner class is read from stored diagnostic text. Solver types are mapped from exact pool order after replaying prompt filtering: all1357 Calibforge rows survive(max1572tokens); runtime filtered dataset size102026 gives global UID offset100669. This is a reconstruction from recorded pool/config, not a field stored in the hub event.

| Observed trajectory class | Count | % sample | contrastive_solver | multi_solver | other |
|---|---|---|---|---|---|
| Missing /tests/test.sh; exit127 | 755 | 94.14% | 559 | 196 | 0 |
| EnvironmentStartTimeoutError | 4 | 0.50% | 3 | 1 | 0 |
| DaytonaTimeout in stored diagnostics | 3 | 0.37% | 3 | 0 | 0 |
| total_turn_timeout; verifier verified; loss eligible | 38 | 4.74% | 33 | 5 | 0 |
| Other verified; loss eligible | 2 | 0.25% | 2 | 0 | 0 |

Whole-group attribution: **17 groups are proven mixed** because at least two sampled trajectories have different classes. **0 groups are proven homogeneous**: no group has all8 trajectories retained(maximum retained per group=4). The other914 whole-group causes remain unidentified. For mixed groups, the pair below is the top two observed classes; unseen trajectories may change their true ranking or add another cause.

| Observed mixed pair | Groups | Recorded steps/counts |
|---|---|---|
| total_turn_timeout + verifier_missing_tests_test_sh | 13 | 1:1, 3:5, 4:5, 5:1, 7:1 |
| environment_start_timeout + verifier_missing_tests_test_sh | 2 | 1:1, 5:1 |
| eligible_or_other + verifier_missing_tests_test_sh | 1 | 1:1 |
| daytona_timeout + verifier_missing_tests_test_sh | 1 | 4:1 |

All-fate solver totals from pool reconstruction: contrastive_solver=700, multi_solver=231. A per-UID metadata artifact records every fate, task_id, task type, sampled causes, observed mixed status and missing trajectory count.

Group totals: consumed78/931(8.38%), fully masked763/931(81.95%), below minimum90/931(9.67%). Observed trajectory coverage is802/7448(10.77%) of the configured physical-row population; 17 mixed groups is a lower bound.

Coverage limits: `object_store_root=null`, so trainable payloads use Ray memory. Both payload writers discard the full rejected payload when verdict.trainable is false. Although verdict/GroupDisposition compute masked_reasons, the legacy hub event drops them and retains only uid/tokens/dwell plus step/source/fate attributes. Sampled trajectory records do not serialize TrainingDisposition.reason, baseline_eligible, original GradeResult.status, complete rollout-failure details or behavior-logprob availability. They preserve verifier reason/status/diagnostics and final masks for sampled rows. `verified` cannot distinguish original GRADED from SUBMISSION_FAILURE; those per-Calibforge counts are unavailable. Consumed batch dumps contain only selected training rows, not rejected groups; their3.7–9.6GB files were not downloaded. Logs are Ray-deduplicated and lack UID/repetition joins, so their error counts cannot be assigned to every group or batch.

Rule-specific conclusions: verifier-runtime/missing-script masks are directly observed. No-verdict, verifier-unavailable, missing-logprob and empty-response categories have0 observations in this sample, with unknown unretained frequencies. Overlong filtering is disabled, so it is not a mask cause in this run. preserve_logprobs_on_timeout=true; timeout alone is not a mask cause, and all sampled timeout rows are loss-eligible. Missing required logprobs on an otherwise trainable row is a fatal contract error; no such event is established. There is no evidence justifying a complete population table for the unseen causes.

The original816-archive receipt lists every immutable archive URI and SHA256 and reproduces742/787 exactly. Its snapshot was reconstructed uniquely from a saved813-key listing plus3 archives matching the original20,164,333-byte/1179-record totals, then verified by re-reading all archives. The receipt documents that reconstruction. Data sources and cutoff are included in the JSON summary. The forward-only telemetry fix will preserve the omitted rejection metadata; running jobs remain unchanged.

Campaign exposure audit: six of78 queued mix definitions include smartie-calibforge-rebuilt. Only two mix families have submitted RL attempt roots in the retained Iris history. The four submitted roots are below; quota is the configured source weight, not an observed successful-training share. The .714 missing-script frequency was not independently audited; its contamination flag is based on source membership and the user ruling.

| Run | Mix | Calibforge target weight | Primary state | Micro210 |
|---|---|---|---|---|
| .516 | v2-mix-017 | 20% | CPU preflight failed; no GPU child | No evaluation |
| .713 | v3-mix-014 | 20% | GPU child failed; no evaluated result | No evaluation |
| .714 | v3-mix-014 | 20% | Training50/export succeeded; canonical recovery evaluation complete | 0.601401 pooled; 425/434 scored; Calibforge-contaminated |
| .728 | v2-mix-017 | 20%;13/64 groups per consumed batch | In flight; user ruled50/export/Micro210 unchanged | Pending; Calibforge-contaminated |

The other four source-containing mixes are held and have no Iris RL root in the prefix inventory: v3-mix-045(12.5%),v2-mix-004(25%),v2-mix-035(14.2857%),v3-mix-005(25%). Cached .703/.710 plans for mix017 have no submitted root in that history. These unrun/planned cases have no contaminated training result or Micro210 score. .715 and its LR-arm control pool contain no Calibforge source.

Exact original archive receipt: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/calibforge-audit/2026.11.28.165245/original-742-of-787-archive-receipt.json`, SHA256 `4847d2520d4f18429a2fc4cd919f4239cd22cc91ba21a55598f80184f6001323`. Every original archive URI and SHA256 is listed in that receipt. The verified repair-lane handoff used exact Rhizome session routing; no model data changed.

Per-UID metadata artifact: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/calibforge-audit/2026.11.28.165245/masking728-group-taxonomy.json`. [Open in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fcalibforge-audit%2F2026.11.28.165245%2Fmasking728-group-taxonomy.json). This contains metadata only, with no task prompts, responses or checkpoint payloads.

The user now explicitly requires L3 to take .726's freed slot and L10 the next training vacancy. The future-only telemetry fix will land both as a clean main PR and on long-loop via loop-push, with behavior tests and validation. No running job is restarted or modified.


## 2026-11-28 17:36 EST — .719 final evaluation, .726 OOM, future telemetry repair

The canonical standalone .719 final-50 Micro210 completed successfully. Its pooled scored-attempt mean is **0.5862276597139805**, with 431 scored of 434 attempts; three TB2 attempts were unscored. This is not binary pass@1. It is 0.0108723403 below the recorded SFT baseline 0.5971 and 0.0256627610 below .715's 0.6118904207. The frozen policy digest `9d850b9f05c13c7a56df4c0bd9db23e7c805c505018cd330b175519ddca2057e` and final-50 model manifest `82938a378e1026246c0f4540cae1539d4225997517cb9726f60ad63a1621f88a` were preserved. The terminal artifact confirms GPU child `a15041601ab5` succeeded at 17:14:13 EST; the root artifact step sealed at 17:15:05 EST. [EvalDash](https://marina.oa.dev/evaldash/runs/rl-data-campaign%2Fv2-mix-033%2Fmicro210-2026.11.27.719-2026.11.23-together) publication and its `record.json` readback confirm success with 20 metric and coverage tasks. The .721 evaluation remained running at 17:30 EST.

The .726 training task 0 was OOMKilled with exit 137 after full step 49; 35 siblings failed because of coscheduling. Native checkpoint 45 contains `trainer_state.pt`, `data.pt` and `policy/`; native checkpoint 50 and an export child are absent. The coordinator approved recovery from 45 to 50 and L3 after a memory comparison, with at least 25% headroom. The required request is `ceil(696.147 × 1.25) = 871 GiB`. Ready GB200 nodes have about 955.455 GiB allocatable, but current effective pod requests leave at most 813.085 GiB, with no node currently fitting 871 GiB. Physical capacity can fit after other work releases. No workload changed and no new job was submitted under that capacity condition.

The [memory report with exact SQL](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Foom726%2F2026.11.28.1730%2Fmemory-comparison-report.md) (`s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/oom726/2026.11.28.1730/memory-comparison-report.md`) shows .726 post-save floors rising roughly 396→448 GiB across steps 5–45, with non-monotone intervals. A separate surge begins during step-49 training and reaches 696 GiB at 17:00 EST. No step-50 save start was recorded; at 16:58:31 the driver entered the wait for batch 50. Driver-node Ray object-store usage of 1.38–13.57 GiB cannot account for the roughly 250 GiB surge. Process RSS and pinned-allocator attribution are missing from the selected logs, so the responsible allocation remains unresolved ([incident 1116](https://marina.oa.dev/echo/wiki/1116)).

Arm S's post-save-5 floor was about 432 GiB; save 10 reached 455 GiB and its latest sample at 17:26 was 446 GiB, against a 704 GiB request. The .728 latest sample was 392 GiB, with a 425 GiB peak. Two S checkpoints cannot establish safety through 150 steps. Both runs continue unchanged: S completed full step 11 at 17:28:40 EST and .728 full step 7 at 17:15:02 EST.

Future rejection telemetry is published in [marin #12450](https://github.com/marin-community/marin/pull/12450), head `b2122d0d7a2d8456358e997759b320422c8b830f`, and landed through loop-push on long-loop at `d1fa4cadeb39d189a4d38154264e286032c0698e`. Group events retain masked exception counts, the primary rejection, assigned batch and generating policy. Rejected groups retain per-row task, source, verifier, grade, stop and eligibility summaries when `payload=None`. Main's 49 affected tests and 13 focused tests passed; long-loop lint, types and 19 behavior cases passed. Existing runs were unchanged. The main PR is open with `agent-generated` and `agentic-lint` labels and no reviewer requests. Advisory findings were fixed or answered. No local poller or automation was started.


## 2026-11-28 18:01 EST — L3 submitted with measured memory; full-state recovery prepared

L3 was accepted once at **17:57:02 EST** as `/benfeuer/mochi-lr-3e-5-2026.11.28.732`, source `d0f0621e8e1928a36b5eecad037e29fd2eba08f9`, with 813 GiB and 144 GB200s at PRODUCTION priority on 08a. The coordinator revised the earlier 871 GiB requirement to the largest schedulable request of at least 800 GiB; this entry supersedes that sizing requirement, not the historical memory measurements. The snapshot gate deleted nothing and reported 24 RL and 26 evaluation slots free. At 17:58, regional CPU preflight `long-loop-eval-preflight-2fc0cc9e` was running; GPU admission and training progress were not yet established.

The same source adds explicit `from_path` support to the typed native-checkpoint contract. The prepared recovery `.734` imports .726's committed step 45, restores optimizer and rollout/data state, keeps the absolute step count, and stops at 50. It reuses qualified pool `.723` and receives a fresh 48-hour runtime clock. Its root was registered before submission, but it remains unsubmitted while S, .728 and L3 occupy the three training lanes. The first L3 batch is still pending; no claim of three healthy training streams follows merely from three submitted roots.

The maintained host-memory switch was enabled in the recipe but had no policy-worker caller. New source connects its existing sampler to one policy worker per host, at 60-second intervals, with shutdown owned by telemetry lifetime. `HOST_RAM_BREAKDOWN` reports cgroup usage, process RSS buckets, shared memory and that worker's pinned allocator bytes. The coordinator's escalation threshold is 750 GiB. Existing S and .728 source/configuration are unchanged. At 17:54, S used 454.111 GiB (peak 455.114) and .728 399.372 GiB (peak 424.813); neither showed the rapid .726 terminal surge.

Both native dry-runs passed at 813 GiB. Landing through loop-push passed lint/types, 20 campaign/LR tests, 127 native cases, source-link checks and a strict documentation build. Three native failures independently reproduce on unchanged base `d1fa4cadeb`: two incomplete W&B fakes and one credential-dependent fixture. They were excluded from the landing rerun; the full native suite is not claimed green. Final advisory findings were in source files identical to that base, outside the seven changed files. [Validation record](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Foom726%2F2026.11.28.1758%2Fmemory813-validation-summary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/oom726/2026.11.28.1758/memory813-validation-summary.json`.

The research branch now preserves the exact runtime files from the landed source, alongside this notebook; only archive workflow removals and logbook files differ. S's [per-step diagnostics through step 14](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-metrics%2F2026.11.28.1758%2Farm-s-perstep-summary.json) are stored at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-metrics/2026.11.28.1758/arm-s-perstep-summary.json`. Initializer KL is not logged; behavior-policy log-ratio KL is a different metric. Validation begins at step 50. L10 remains pending, so the three-arm submission comment on marin #12103 is still deferred as instructed.

### 2026-11-28 18:13 EST — L3 starts, full-step progress and telemetry review follow-up

L3 root `/benfeuer/mochi-lr-3e-5-2026.11.28.732` passed its CPU preflight and all 36 GPU tasks joined at 18:00 EST. The GPU child is `mochi-lr-steps-lr-3e-5-2026.11.28.732-a46c9f8c60d5`, execution `iris:63c92f0bb0c4296e`. It runs the published `d0f0621e8e1928a36b5eecad037e29fd2eba08f9` source at 813 GiB with the exact .715 initializer, unchanged Adam rate and frozen cohort731. Engine startup is in progress; no full training step has been confirmed. Task0 was 20.76 GiB/current and 27.96 GiB/peak at 18:09:49 EST. The maintained host-memory attribution switch is enabled; its first policy-worker breakdown is pending. The 750 GiB escalation threshold still applies.

Native hub `work_completed` events with `work_kind=policy_step` confirm Arm S full15 at 18:08:48.661 EST and .728 full8 at 17:58:48.612 EST. Their own raw training-reward means are S1–10=0.4968646815, S6–15=0.5103501936 and .7281–8=0.4282104492 (partial initial window). At 18:11 EST S task0 was 469.78 GiB/current,471.62 GiB/peak after checkpoint15; .728 was 394.40 GiB/current,424.81 GiB/peak. These are container working-set samples, not Python RSS or proof of long-run safety. Both continue unchanged.

The reviewed telemetry follow-up is main [PR12450](https://github.com/marin-community/marin/pull/12450), head `af7f6707a66a940f1ce83cf1ce967564face6942`. It registers the behavior tests in the existing SkyRL CI job and skips summary collection/transfer when rollout spans are disabled. Seventeen focused tests passed on main; the CI `skyrl-wheel` job passed. The long-loop port landed via loop-push at `d468abae1526092a2322447fbc689b7b4b37b930`, with lint and 23 focused tests passing. Running jobs retain their submitted source. This archive preserves the runtime follow-up while keeping inherited workflows removed.

Recovery734 remains preregistered and validated, but unsubmitted because S/.728/L3 occupy all three training slots. The explicit native45→50 from_path plan retains optimizer, data cursor and rollout state and uses 813 GiB with a fresh runtime clock. L10 remains pending. The all-arms #12103 submission comment waits until all three arms have actually been submitted. The allocation behind .726's terminal surge remains unresolved; [incident1116](https://marina.oa.dev/echo/wiki/1116) now records the revised capacity ruling and L3 submission.

### 2026-11-28 19:52 EST — Full-step refresh and forward host-memory attribution repair

| Run | Latest full step and EST time | Initial raw-reward window | Latest raw-reward window | Task0 current / peak GiB at 19:50 EST |
| --- | --- | --- | --- | --- |
| .728 / v2-mix-017 | 10, 19:40:39.153 | 1–10: 0.43396484375 | 1–10: 0.43396484375 | 412.874 / 438.394 |
| S / .731 | 27, 19:50:05.216 | 1–10: 0.4968646815417 | 18–27: 0.5147837753107 | 475.109 / 485.034 |
| L3 / .732 | 8, 19:44:56.604 | 1–8, partial: 0.493277635544 | 1–8, partial: 0.493277635544 | 434.091 / 434.091 |

L3's first full step completed at **18:47:30.387 EST**. The full-step source is the marin hub's native `telemetry_v1.marinskyrl/work_completed` with `work_kind=policy_step`; reward means use each exact GPU job's `training_metric_value` / `reward/avg_raw_reward` and unique step. Memory is attempt0 `iris.task` container working set, distinct from cgroup `memory.current` (which includes reclaimable cache). No sampled task0 peak exceeded 750 GiB. S and .728 retain their submitted sources and requests. .728 remains Calibforge-contaminated and runs unchanged under the user's ruling.

L3's first `HOST_RAM_BREAKDOWN` was 18:21:31.392 EST on s6gtxs64. It and the 19:51 samples reported `cgroup=n/a`, `pinned=n/a` and zero RSS buckets. An independent query for S returned no breakdown events; its submitted source predates policy-monitor wiring. Running jobs were unchanged.

The coordinator approved a forward-only repair for .734/L10. Read-only taskexec found the actual membership under `kubepods.slice/.../cri-containerd-....scope/worker`; that subgroup has `memory.max=max`, while its container parent enforces 872,952,102,912 bytes (813 GiB). The old reader used the mount root, where the memory files were absent. The parent has no direct PIDs, so the process census must include descendant cgroups. Separately, the installed PyTorch 2.11 host allocator uses `allocated_bytes.current` / `active_bytes.current`; the old `.all.current` lookup produced unavailable pinned values.

The repair resolves membership through mountinfo, accounts at the tightest visible ancestor limit, enumerates per-PID driver/policy/Ray RSS, and records the sampling policy worker's pinned allocation and active bytes. RSS totals may double-count shared pages; pinned counters are for the named sampler PID, not all policy ranks. A read-only real-Linux probe recovered the 813 GiB cap and nonzero driver/policy/Ray RSS with no unreadable PIDs. Its standalone interpreter lacked PyTorch, so it is not a live policy pinned-memory measurement. The allocator keys are verified through the installed API source and fake allocator boundary in the filesystem behavior tests.

Six filesystem cases cover cgroup v1/v2 with host-root, subtree-mounted and namespace-root layouts, plus two existing worker telemetry tests: eight pass. Mechanical lint, docs source links and strict MkDocs pass. The affected suite passed 37 and failed two native-preset hash checks; both reproduce independently with identical hashes on unchanged base `d468abae1526092a2322447fbc689b7b4b37b930`. Advisory review completed; its two task findings were fixed with named records, while 44 findings were verified against identical source blobs on the landing base.

.721's standalone Micro210 remains running, four tasks, zero failures/preemptions, with 428/434 episodes progressed and decoding continuing at 19:51 EST; no terminal score is available. .730's CPU pool root and preparation child succeeded, but its pool remains held and no data-ablation RL root was submitted. Recovery .734 remains preregistered, validated and unsubmitted under the three-training-root limit; it and L10 must use the repaired source and fresh admission/purge checks.

Evidence: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/host-attribution/2026.11.28.2000/` ([check-in summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fhost-attribution%2F2026.11.28.2000%2Fcheckin-summary.json)). S/L3 per-step rewards, clip fractions, importance weights, behavior-ratio statistics and entropy are retained in `arm-perstep-summary.json` and the companion native metric file. Validation is not scheduled before50; initializer KL is not logged and behavior-ratio KL is not labeled as initializer KL.

The repair landed via `loop-push` at **`1d6114d2332272b73d8e27b39331de794888ffb0`**, with the focused tests, lint and docs gates passing on the landing head. .734/L10 adopt it when submitted; running jobs remain on their submitted revisions.

### 2026-11-28 20:40 EST — .721 final Micro210 sealed

Run .721 (v2-mix-019), final step 50, completed its standalone canonical Micro210. The exact GPU terminal reports succeeded at 20:28:51.600 EST; the coordinator observed root success at 20:32 EST. Its pooled scored-attempt mean is **0.5613785183702378**, with **432/434 attempts scored**; the two unscored attempts are in tb2-recovery. This is the native `eval/all/avg_score`, not binary pass@1. Compared with the recorded SFT score of 0.5971 it is −0.0357214816; compared with control .715 score of 0.6118904207 it is −0.0505119023. This comparison does not establish the cause of the difference.

[EvalDash](https://marina.oa.dev/evaldash/runs/rl-data-campaign%2Fv2-mix-019%2Fmicro210-2026.11.27.721-2026.11.23-together) publication reports published=true with 20 metric and 20 coverage tasks. Reading back record.json confirms succeeded, 432 scored / 434 attempted and the intended model manifest `cc64ea3f07389d3764555261c7854d8dc996b9e189aa4189de316cb6d22691b0` plus frozen policy `9d850b9f05c13c7a56df4c0bd9db23e7c805c505018cd330b175519ddca2057e`. No retraining, re-export or duplicate evaluation was performed.

The same hub refresh confirms .728 at full step 11 at 20:04:22.861 EST, S at full step 33 at 20:36:47.340 EST and L3 at full step 12 at 20:33:08.558 EST. Their own raw-reward initial 1–10 / latest 10 means are .728: 0.43396484375 / 0.452998046875 (latest 2–11), S: 0.4968646815417 / 0.5271424489675 (latest 24–33), and L3: 0.5094974366239 / 0.5109455147453 (latest 3–12). These update #91; running jobs continue unchanged.

Small result summary and native final metrics: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/results/2026.11.28.2040/` ([Filer summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fresults%2F2026.11.28.2040%2Feval721-result-summary.json)). The terminal remains at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign/v2-mix-019/micro210/2026.11.27.721/terminal.json`; EvalDash record at `s3://marin-us-east-02a/marin/evals/rl-data-campaign/v2-mix-019/micro210-2026.11.27.721-2026.11.23-together/record.json`. Only small metadata was read locally.

### 2026-11-29 02:57 EST — L3 trains successfully; L10 submitted in the freed slot

The hub confirms .728 full22 at 02:51:14.930 EST and S full72 at 02:47:50.905 EST; Iris reports 36/36 tasks running for both with zero failures or preemptions. L3 completed training: full50 at 02:13:25.314 EST, and its separate export50 child has been running since 02:37:31.623 EST. Micro210 follows in its registered graph; no duplicate evaluation was launched. L3's terminal task0 sample at 02:35:46 was 146.446 GiB current / 542.150 GiB peak, not a live training sample. S current/peak at 02:50 were 536.854/554.063 GiB; .728 was 409.948/443.145 GiB at 02:51. No peak crossed 750 GiB.

Raw reward means (own native metrics): .728 initial1–10=0.43396484375 and latest13–22=0.42029296875; S initial1–10=0.4968646815417 and latest63–72=0.5416325358224; L3 initial1–10=0.5094974366239 and final41–50=0.5515447523535. L3's best_checkpoint.json confirms best step50, eligible=true, validation mean0.5271739130435,184/194 scored, expected200 and minimum180. S's first validation at50 was0.4644808743169 with183/194 scored. Six cohort rows are absent from each primary aggregate; the cause remains unestablished. These are in-training validation results, not Micro210.

Coordinator registration and approval preceded the single L10 submission: root `/benfeuer/mochi-lr-1e-4-2026.11.29.733`, accepted **02:56:05.078 EST** on published source **`1d6114d2332272b73d8e27b39331de794888ffb0`**. The native dry-run passed: MuonH1e-4, Adam2.307692307692308e-6, constant zero-warmup schedule, clip0.5, staleness3, batch64x8, same .715 initializer and frozen cohort731,50 steps. Allocation is 144 GB200s at production priority on08a with813GiB and maintained host-memory attribution enabled every60 seconds. The fresh known-campaign OOM scan passed; live S/.728 had no failure and L3 succeeded. The maintained protected snapshot purge deleted0 (RL22/eval14 free). No pool was deleted. Native preflight and GPU admission are pending observation.

All three LR arms have now been submitted. .734 takes the next training vacancy after L10, under the coordinator ruling; it remains unsubmitted. The data sweep stays paused and .730's successful pool stays held.

L10 receipt and native plan are under `lr-step-count/arm-lr-1e-4-2026.11.29.733/` in the task's operational directory. Published source is already pinned above; small submission receipts will be stored in-region. The authorized L3 initializer-export→native-final50 CPU drift measurement is being prepared from the latest measurement-author branch, with watchdog preregistration required before submission.

### 2026-11-29 03:04 EST — L10 GPU startup and L3 drift measurement accepted

L10 passed CPU preflight `d6f5d173`. Its actual GPU child is `mochi-lr-steps-lr-1e-4-2026.11.29.733-aac775916648`, submitted at 03:00:01 EST; Iris confirms all 36 tasks running, zero failures and preemptions. Native execution identity is `iris:c066aae7d408376f`. No first full optimizer step or host-memory breakdown has been confirmed yet. The required single arm-submission comment is posted on [marin #12103](https://github.com/marin-community/marin/issues/12103#issuecomment-7252809099).

The coordinator preregistered and approved `/benfeuer/mochi-update-magnitude-lr-3e-5`; it was accepted at **03:02:30 EST** and Iris reports one CPU task running. The command runs `measure.py --pairs lr-3e-5 --out s3://marin-us-east-08a/marin/users/benfeuer/mochi-update-magnitude/results`, with `--extra pipeline`, 16 CPU cores, 128 GiB RAM, 256 GB disk, interactive priority on 08a, 12-hour timeout and no automatic retries. Checkpoint access is read-only. Source is exactly approved commit `f0f8453d85fcaed32257f18044ab3bed3a88e4b6`, based on the latest measurement-author revision `0db181feb05aed7f3914ce10f05e090cb2a58b27`. The pair compares the actual initializer export2100 with L3's final native50 over 50 applied updates. Report both stage and per-update relative movement for as-stored and BF16 lands, using the author's fixed sample. These are sampled group measurements, not a full-model dense census. Results are pending.

The first drift CLI invocation failed locally while resolving `env:CW_KEY_ID`, before job creation. A fresh Iris prefix query confirmed no job existed; the failed attempt and log were retained, the approved credential source loaded, and the corrected invocation accepted the registered root. It did not restart a running job. The separate published registry revision `c0e09a71fe` corrects L10's future pair path to its accepted calendar version `2026.11.29.733`; L3's submitted measurement uses the exact approved earlier revision.

S's observed task0 peak rose from 519 GiB at full51 to 554 GiB at full72, against its unchanged 704 GiB request. This remains below the 750 GiB escalation threshold; the trend was reported to the coordinator. Running training jobs remain unchanged, and .734 waits for the next training vacancy after L10.

### 2026-11-29 03:28 EST — L3 initializer-to-final drift measured

The registered regional CPU measurement succeeded. Its fixed sample compares the actual initializer export2100 to L3 final native50 on approved source `f0f8453d85fcaed32257f18044ab3bed3a88e4b6`. Expert alignment was identity. The headline as-stored endpoint movement is **0.0922% attention, 0.0814% expert banks and 0.0914% shared/dense MLP**.

The denominator is the sampled initializer weight norm. “Net/update” below is the 50-step endpoint displacement divided by 50, not the mean norm of the 50 actual updates. The [recorded .131 baseline](https://github.com/marin-community/marin/issues/12438#issuecomment-7244349198) is a single adjacent 33→34 update on a different run/data mix. The ratios are descriptive interval-normalized comparisons; they do not isolate the causal effect of increasing MuonH LR. A matched same-pool 50-update control drift has not been measured.

| Group | L3 stage rel | L3 net/update | .131 adjacent-step rel | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Attention | 9.221897e-04 | 1.844379e-05 | 1.010209e-05 | 1.826× |
| Expert banks | 8.142751e-04 | 1.628550e-05 | 9.112407e-06 | 1.787× |
| Shared/dense MLP | 9.139777e-04 | 1.827955e-05 | 1.003941e-05 | 1.821× |
| Router | 1.091776e-04 | 2.183551e-06 | 3.410020e-06 | 0.640× |
| Norm scales | 2.185741e-05 | 4.371482e-07 | 3.365959e-07 | 1.299× |
| Embedding/output | 1.774517e-05 | 3.549033e-07 | 5.586281e-07 | 0.635× |

Rounding both endpoints to BF16 gives:

| Group | BF16 stage rel | BF16 net/update |
| --- | ---: | ---: |
| Attention | 7.648598e-04 | 1.529720e-05 |
| Expert banks | 6.649898e-04 | 1.329980e-05 |
| Shared/dense MLP | 7.443126e-04 | 1.488625e-05 |
| Router | 7.038379e-05 | 1.407676e-06 |
| Norm scales | 1.670251e-05 | 3.340502e-07 |
| Embedding/output | 4.316704e-06 | 8.633408e-08 |

Coverage: 942 valid metric rows (471 slices in each land), plus four failed `attn_gate` slice records at layers0/16/32/47 with the known shape mismatch. The conv/gate aggregate is partial and its sample differs from the baseline, so its ratio is omitted. These are the author's fixed sampled groups, not a full-model dense census. All six headline groups have matching element and tensor coverage to the baseline. No Micro210 effect is inferred from the drift measurement.

Outputs: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-update-magnitude/results/summary-20261129T081005.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-update-magnitude%2Fresults%2Fsummary-20261129T081005.json)) and `rows-20261129T081005.jsonl`. Baseline raw summary is `summary-20261128T150044.json`, pair `rl-131-33to34`. The comparison, coverage and interval caveat are saved at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-metrics/2026.11.29.0328/l3-drift-comparison.json`. Only small result metadata was read locally; checkpoints stayed in-region and read-only.

### 2026-11-29 04:07 EST — Matched-window correction and step-25 measurement ownership

The [author's matched-window result on #12438](https://github.com/marin-community/marin/issues/12438#issuecomment-7253492532) supersedes the interim ~1.8× MuonH comparison in the 03:28 entry. That earlier ratio used L3's initializer→50 endpoint divided by 50 against a one-update campaign baseline. The new control is S's same initializer→50, on the same .715 pool, with Adam fixed. Over matched 50-update windows, tripling MuonH LR gives **3.06–3.10× movement in the MuonH groups**, while sampled Adam groups remain **1.00–1.01×**. L3's raw absolute movement has not changed.

| Group | L3 stage rel | S stage rel | L3 endpoint/50 | S endpoint/50 | Matched ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention (MuonH) | 9.221897e-04 | 3.015838e-04 | 1.844379e-05 | 6.031676e-06 | 3.058× |
| Expert banks (MuonH) | 8.142751e-04 | 2.628628e-04 | 1.628550e-05 | 5.257257e-06 | 3.098× |
| Shared/dense MLP (MuonH) | 9.139777e-04 | 2.991665e-04 | 1.827955e-05 | 5.983331e-06 | 3.055× |
| Router (Adam) | 1.091776e-04 | 1.083437e-04 | 2.183551e-06 | 2.166874e-06 | 1.008× |
| Embedding/output (Adam) | 1.774517e-05 | 1.779946e-05 | 3.549033e-07 | 3.559893e-07 | 0.997× |
| Conv/gate (partial Adam sample) | 3.271471e-05 | 3.269386e-05 | 6.542943e-07 | 6.538772e-07 | 1.001× |
| Norm scales (mixed) | 2.185741e-05 | 1.195290e-05 | 4.371482e-07 | 2.390580e-07 | 1.829× |

These remain window nets, not averages of the individual update norms; gradient-direction cancellation can vary between runs. Equal window lengths remove the earlier comparison's unequal-window confound. The conv/gate group has matching partial coverage on both sides, with the shared known `attn_gate` exclusions. Movement does not establish a Micro210 benefit. The original unequal-window table is retained above as history and is superseded as an LR comparison.

The #91 L3 tracker note and its drift comment were corrected in place; the #12103 arm note now cites the matched result. The source summaries are `summary-20261129T081005.json` (L3) and `summary-20261129T085908.json` (S windows), under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-update-magnitude/results/`. The corrected comparison is `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-metrics/2026.11.29.0407/l3-matched-window-comparison.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-metrics%2F2026.11.29.0407%2Fl3-matched-window-comparison.json)).

Step-25 ownership was explicitly deduplicated by the coordinator: the measurement author owns already registered `/benfeuer/mochi-update-magnitude-lr-1e-4-init25`, pair `lr-1e-4-0to25` on maintained source `12f25aed8b`. The campaign agent will not submit another job. The coordinator will wake that worker after L10 native25 commits; no local poller or tight wake was installed. L10 was at full2 at03:57:55.835 EST when checked, so the capture is future work.

S init→25 is unavailable: direct fsutil listing returned FileNotFoundError, and the checkpoint-root listing at04:05 EST contained only global_step50,75,80 plus metadata. That fact was sent to the measurement author. The later matched 50-update L10:S comparison will use retained S50. No live retention or running job was changed.

L3's export succeeded; its Micro210 child `mochi-lr-steps-lr-3e-5-micro210-2026.11.28.732-a99dd5b07b12` is running since03:49:55.475 EST. The root is waiting on that child, not stalled, and no duplicate eval was launched.

### 2026-11-29 06:02 EST — Add ratio-preserving LR arms; audit consumed seeds and group rates

The original L3/L10 arms held ordinary Adam at 2.307692307692308e-6 while increasing MuonH. They change the control's 4.333333:1 MuonH:Adam base-rate ratio. The additional L3r/L10r arms preserve it by scaling both base rates. Existing runs continue unchanged. The new fill order is L3r, then L10r, then the .734 full-state recovery. All three training slots remain occupied; neither new root has been submitted. The coordinator noted the exact roots, and watchdog registration will precede actual submission.

| Arm | MuonH and AdamH/output-head LR | Ordinary Adam LR | Updates | Planned root |
| --- | ---: | ---: | ---: | --- |
| .715 control / S | 1e-5 | 2.307692307692308e-6 | 50 / 150 | Existing runs |
| L3 | 3e-5 | 2.307692307692308e-6 | 50 | Existing .732 |
| L10 | 1e-4 | 2.307692307692308e-6 | 50 | Existing .733 |
| L3r | 3e-5 | 6.923076923076923e-6 | 50 | `/benfeuer/mochi-lr-3e-5-ratio-2026.11.29.735` |
| L10r | 1e-4 | 2.307692307692308e-5 | 50 | `/benfeuer/mochi-lr-1e-4-ratio-2026.11.29.736` |

The first four rows were checked against each run's actual post-staging `consumed-config.yaml`, rather than its launch template. The two new rows are native-validated plans; consumed-config verification remains pending until launch. Native routing sends `output_layer`/`output_proj`/`lm_head` to `grug_adamh`, which inherits the MuonH LR. Embeddings, routers, short convolutions, attention gates and ordinary scalar/vector parameters use the separate Adam LR; matrix groups use MuonH. No extra group LR multiplier is present. Consequently, the original L3/L10 arms already scaled the AdamH output head as well as MuonH matrices. They hold ordinary Adam fixed.

Source **`9902954d44bfba947dd08a441ef308bdbc53942f`** landed on `benfeuer/long-loop-prototype` via `loop-push`. It adds the two named arms to the existing artifact main, with the requested explicit Adam values. Both final native dry-runs passed with 813 GiB and the existing 144-GB200 production geometry; six existing launcher tests passed. The advisory review completed; all 40 findings concern unchanged integration-base blobs outside this two-file change. The scientific recipe comparison to each original L3/L10 arm differs only in ordinary Adam LR. Initializer export2100, frozen pool/cohort731, clip0.5, staleness3, batch64x8, constant zero-warmup schedule, fifty updates, checkpoint/export/best-and-final Micro210 path and maintained host breakdown remain identical. No runtime job was changed.

Use the existing artifact entrypoint with `--arm lr-3e-5-ratio --version 2026.11.29.735` or `--arm lr-1e-4-ratio --version 2026.11.29.736`, `--coordinator-memory 813GiB` and the qualified cohort731 URI. The guarded one-shot operator supplies fresh admission, protected snapshot-purge and exact-root checks before `--run`. No local poller or automation was installed. The measurement author confirmed ownership of matched initializer→native-final50 drift for both new arms, comparing against S's `lrs-0to50`; pairs will use verified consumed checkpoint roots after launch. That worker also retains sole ownership of the existing L10 step-25 measurements.

**Seed audit:** actual consumed configs for .715, .731, .732 and .733 all resolve `run.seed`, curriculum seed, curriculum sampling seed, data sampling seed and trainer seed to **20261020**. Validation seed is also20261020. Both planned new arms resolve the same values. These are not independent-seed repetitions. Training request sampling has no explicit seed; validation sampling seed is null. Native vLLM engines derive their seed from trainer seed plus engine index × data-parallel size plus data-parallel rank. Training sampling uses temperature0.7/top-p1.0. Fixed base seeds do not establish identical trajectories across async routing/batching and environment/tool timing; the runs are not deterministic replay experiments. No seed was changed.

Small audit receipts with exact consumed-config URIs and SHA-256s are published under `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-metrics/2026.11.29.0600/`: `ratio-existing-consumed-group-rates.json`, `ratio-planned-native-audit.json` and `seed-consumed-summary.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-metrics%2F2026.11.29.0600%2F)). Only small metadata files were read locally; model weights and checkpoints stayed in-region.

### 2026-11-29 06:56 EST — Typed score backfill and shared-seed interpretation

The campaign tracker now enforces integer step/count fields, decimal-only reward/score fields, status enums, and notes of at most300 characters. S targets150 updates; every other row targets50. All83 current rows pass the new schema and target-step check. Future submissions write a compact latest-state note; full receipts remain in issue comments and regional metadata.

Three older rounded scores were backfilled from their exact published EvalDash records. The pooled scored-attempt reward is reconstructed as the sum of each benchmark reward times its scored count, divided by the total scored count. It is not an unweighted benchmark mean or binary pass rate.

| Mix | Full-precision pooled reward | Scored / attempted |
| --- | ---: | ---: |
| v2-mix-043 (.534) | 0.5997642678125514 | 428 / 434 |
| v3-mix-048 (.532) | 0.5727710961272950 | 429 / 434 |
| v3-mix-036 (.540) | 0.5842943123134698 | 433 / 434 |

The typed coverage counts were also filled for v2-mix-019 (.721):432; v2-mix-026 (.715):422; and v2-mix-033 (.719):431. Their existing native pooled scores were retained. Exact EvalDash record URIs, SHA-256s and reconstruction method are in `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-metrics/2026.11.29.typed-backfill/typed-score-backfill-receipt.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-metrics%2F2026.11.29.typed-backfill%2Ftyped-score-backfill-receipt.json)). Six edited notes are147–181 characters and put the latest state first.

The count audit exposed a separate .719 consistency issue: its EvalDash benchmark rewards weighted by the recorded scored counts reconstruct0.5885478453288298, while its native logged `eval/all/avg_score` is0.5862276597139805. Both report431 scored, and the difference is1/431. The native tracker score was retained; the discrepancy was sent to the coordinator for reconciliation. No replay or score replacement was performed.

The [#12103 arm note](https://github.com/marin-community/marin/issues/12103#issuecomment-7252809099) now explicitly states that the original issue specified a fixed `adam_lr`/`lr` ratio. Original L3/L10 departed from that design by keeping ordinary Adam fixed while scaling MuonH and AdamH output-head rates. L3r/L10r restore the specified ratio. S's step-50 replicate measures **rollout/async variance under a shared seed**, rather than independent-seed variance. All base seeds remain20261020. This wording is also corrected in the launcher guide on landed source `1cb837972522f3dd6317c6431d21e8aa1820a7ac`; executable launch behavior is identical to9902954d44. No running job changed.


### 2026-11-29 09:04 EST — L3 final evaluation, S validation history and cgroup launch gate

L3 `.732` completed its canonical final-step50 Micro210 at07:58 EST: **0.5667113167907867**, **432/434 scored**, with two infrastructure exclusions. [EvalDash](https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-3e-5%2Fmicro210-2026.11.28.732-2026.11.23-together) published20 metric and coverage tasks. The native pooled result equals the weighted EvalDash record. Model-manifest SHA256 is `522b8830fee7114da688d71d5bee1744ad56257722e09b3f9868e02ddffaa306`; frozen policy SHA256 is `9d850b9f05c13c7a56df4c0bd9db23e7c805c505018cd330b175519ddca2057e`. Training used source `d0f0621e8e`, the recorded .715 initializer and cohort731, MuonH/AdamH3e-5 and ordinary Adam2.307692307692308e-6,144 GB200s on08a at production priority. The score difference from control .715 is−0.04517910391734514; coverage differs432 versus422, so this subtraction is descriptive. Matched 50-update movement remains3.06–3.10× for MuonH groups and approximately1× for ordinary Adam groups; the earlier unequal-window comparison remains superseded.

The coordinator requested raw reward windows without interpretation. The following data comes from each run's own marin-hub `telemetry_v1.marinskyrl` `training_metric_value` channel `reward/avg_raw_reward`, bounded by full policy-step completion markers. Control .715's50 values were independently re-read in two bounded hub queries. Values below are means over the indicated optimizer steps.

| Window | S .731 | Control .715 | L10 .733 |
| --- | ---: | ---: | ---: |
| 1–10 | 0.496864681542 | 0.491504981806 | 0.505511969077 |
| 11–20 | 0.526357594328 | 0.508337814832 | 0.512207191214 |
| 21–30 | 0.528632090741 | 0.519268584212 | — |
| 31–40 | 0.527660279449 | 0.520823197667 | — |
| 41–50 | 0.539384577553 | 0.511727291010 | — |
| 51–60 | 0.527499578766 | — | — |
| 61–70 | 0.550338614395 | — | — |
| 71–80 | 0.567170465039 | — | — |
| 81–90 | 0.562650748239 | — | — |
| 91–100 | 0.555283057154 | — | — |

At the08:01 cutoff, partial S101–104 mean was0.562048294575; partial L10 21–27 mean was0.525668956490. The08:54 refresh completes S101–110 at0.5746612843041814 and L10 21–30 at0.5031946117892353. S validation50 was0.4644808743169399; validation100 was0.4918032786885246. Both scored183 of194 attempted from the nominal200-row in-training subset, with11 excluded; the six rows outside the attempted aggregate remain a coverage limitation. `best_checkpoint.json` confirms step100, and the typed tracker was corrected. Control .715 has no validation curve.

Read-only task0 cgroup probes distinguish kernel charges from Iris sampled working-set values. At08:29 S's raw container peak was648.169GiB against704GiB, with151.928GiB `memory.stat/percpu` and58,216 dying memory-controller groups. At08:56 its raw peak was658.625GiB, current631.564GiB, `percpu`155.083GiB and59,425 dying memory groups (118,872 total dying descendants). These are observed kernel counters on `6.17.13-155-gdec5393c-coreweave-arm64`, rather than summed process RSS. The kernel file-cache lifetime mechanism is consistent with the [upstream memcg report](https://lore.kernel.org/linux-mm/ebdhvcwygvnfejai5azhg3sjudsjorwmlcvmzadpkhexoeq3tb@5gj5y2exdhpn/); the exact retained-page source has not been proven. Static S/L10 FD inventories do not establish an FD leak. No live process, checkpoint or job was changed.

Coordinator433/436/442 supersedes the earlier queue and memory proposal. S continues unchanged. Keep three training roots; L10r `.736` takes the next training vacancy, then recovery `.734`. L3r `.735` is extended to250 updates and remains blocked until a tested fix is landed and a future live run shows flat dying-cgroup counts for at least one hour. Its planned protocol adds validation before training (step0) and every25 updates, EMA-window5 best selection, and separate unseen-so-far/already-trained validation task-ID reporting. The200 validation rows remain in training. Record the extra step25 `eval_drain` versus L3. Preregister an early standalone step50 export/Micro210, then reuse that result for coincident best/final selections. MuonH/AdamH3e-5, ordinary Adam6.923076923076923e-6, initializer export2100, cohort731 and seed20261020 remain fixed. The protocol implementation and cgroup fix are not yet landed or production-verified.

Small evidence files are at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-metrics/2026.11.29.0900/`: `l3-micro210-result-summary.json`, `reward-windows-and-validation-0810.json`, and `hourly-0900-summary.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-metrics%2F2026.11.29.0900%2F)). The issue table remains the sole run-state record; this entry records the scientific evidence and changed launch decision.


### 2026-11-29 09:59 EST — S ends early; L10 GPU OOM; cgroup candidate fails its kernel bound

The user's early-end ruling supersedes the approved S resume. S completed116 optimizer updates (last full116 at09:43:43 EST) before the root was stopped at09:46:13. Its final **committed** native checkpoint is115; best validation is100. Keep native50,100 and115 and the validation history; no resume is planned. S's complete validation curve remains50→0.4644808743169399 and100→0.4918032786885246, with183 scored/194 attempted/200 nominal each, minimum180. It stopped before the150 evaluation.

The measured kernel allocation slope changed the memory decision: from08:29:45 to09:38:06, per-CPU charges rose151.928→161.333GiB, or8.256089GiB/hour. The09:38 raw cgroup peak was667.991882GiB against704GiB, with61,819 dying memory groups. Full-step cadence including saves was9.6–11min; the forecast crossed704 around step138–141 and projected715.5–722.3GiB at150. This forecast prompted a resume proposal, then the user chose to end S. Iris's sampled working-set peak642.992GiB differs from the raw cgroup peak.

| Run | Full step and time EST | Latest raw reward window | State |
|---|---|---|---|
| S .731 |116 at09:43:43|107–116:0.5623419664740897|Ended early; final native115, best100|
| L10 .733 |32 at09:07:58|23–32:0.4181961627924431|Failed09:25:19; latest native30|
| .728 |34 at09:24:20|25–34:0.468505859375|Running unchanged; Calibforge-contaminated|

L10 failed in `MegatronPolicyWorkerBase.ppo_train` backward on actor2 (DP0/SP2/TP0/PP0, world64/PP16). The original exception is **CUDA OutOfMemoryError**: allocation5.62GiB with4.11GiB free on a184.30GiB GPU; process usage180.17GiB, PyTorch allocation148.75GiB. Task0 exited1 and35 siblings were coscheduled failures. This is separate from S's host-kernel leak. The latest checkpoint marker is30. No recovery is launched under the user's hold.

The cgroup candidate landed on long-loop via `loop-push` at [3259894265](https://github.com/marin-community/marin/commit/3259894265c9c9b65760776cd3793e624c679d3a), preserving disk-pool extensions and explicitly enabling factory-owned reuse in persistent native/Taskforge workers. Eleven focused tests and mechanical lint pass. The clean-main change is [draft PR12466](https://github.com/marin-community/marin/pull/12466), with `agent-generated` and no reviewer requests. Its real08a CPU test `mochi-cgroup-reuse-v2-20261129-cpu` executed32 machine lifetimes but **failed** its dying-descendant bound. The candidate is not qualified. Follow-up [9c617df058](https://github.com/marin-community/marin/commit/9c617df0586e7e7178b7244ff9a2be850ceacb44) records controller counters even on timeout without changing the bound; a new registered diagnostic is requested. No one-hour live qualification exists. Broad local validation was stopped at the user's request; it moves to an in-region CPU job. Local checks are limited to lint and focused tests with at most two workers.

Standalone policy-only S exports are submitted: `/benfeuer/mochi-s-early-export-100-20261129` at09:53:33 and `/benfeuer/mochi-s-early-export-50-20261129` at09:55:13, source3259894265, each64 policy GB200s/813GiB on08a at production priority, with no rollout gang. Frozen Micro210 jobs for100 and50 are registered and await verified exports. No model weights were downloaded to the Mac.

**All new training is held** until the cgroup fix lands and passes live verification. The new order after clearance is **L3r-250, L10r, .734 recovery**. L3r-250 retains the planned step0 anchor,25-step validation cadence, EMA5 selection, prompt-exposure strata and early50 Micro210; its protocol implementation remains unfinished. .728 continues unchanged. [Incident1116](https://marina.oa.dev/echo/wiki/1116) tracks host-memory evidence. Small receipts and exact query-derived step/reward data: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-metrics/2026.11.29.1000/hourly-1000-summary.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-metrics%2F2026.11.29.1000%2Fhourly-1000-summary.json)).


### 2026-11-29 10:25 EST — bounded cgroups pass the short Linux regression; ARM verification prepared

The diagnostic rerun exposed32 dying perf-event groups but zero dying memory-controller groups after32 machine lifetimes. The teardown order killed the aggregate cgroup before the host launcher could reap guest init. The follow-up lets the launcher reap for a bounded interval before force cleanup. On [main-PR source5607c2c9d4](https://github.com/marin-community/marin/commit/5607c2c9d457d488e5e5b5006bf9321d4179c106), the unchanged real32-machine test passed:2 total dying groups (perf-event),0 dying memory groups, and1 online machine boundary. No test bound was relaxed. The final port [7e8f6a9b85](https://github.com/marin-community/marin/commit/7e8f6a9b85ee8479eaada38df3d53304f8d51baf) landed through loop-push, with11 focused tests and lint passing; disk-pool cleanup is retained.

The short proof used amd64 kernel7.0.14; S used arm64 kernel6.17.13. That platform gap prevents releasing the training hold. The coordinator approved a dedicated ARM soak, not training:8 concurrent LOCAL machines, factory pool16, unique cached4KB fixture files kept live, a strict aarch64/kernel6.17 gate, and cgroup/per-CPU/PID samples. The experimental driver is `cgroup_soak.py` beside this notebook. It collects66 minutes after a five-minute warmup, with one sampling-interval margin (approximately72 minutes total), and fails promptly if the regression bounds are exceeded. It reserves4 CPU/16GiB/64GB for90 minutes; one GB200 is requested to place the CPU-only workload on the affected hardware. Execution success alone does not qualify the launch: review the full post-warmup series for a flat dying count over at least one hour. Source files and worker bridges are byte-identical to landed7e8. The exact soak root is `/benfeuer/mochi-cgroup-arm64-soak-20261129`; watchdog registration is pending before submission.

The regional broad head run completed: Harbor1994 passes/3 failures, workspace924 passes/59 failures/16 errors/2 skips. The fresh environment lacks optional OmegaConf/SkyRL imports in several cases. Do not call these inherited based on the Mac results. A second registered CPU job, `/benfeuer/mochi-cgroup-affected-base-20261129-cpu`, started10:16:48 and runs the identical head-selected paths/markers/8-worker budget at unchanged1cb837972522f3dd6317c6431d21e8aa1820a7ac. Compare Linux failure/error node sets after completion. Main PR12466 remains draft. All new training stays held; L3r-250 is first after qualification, with its approved protocol changes still to land as a descendant of the fix.

### 2026-11-29 11:09 EST — retained-cache ARM proof is running; early exports complete

The first ARM soak matched S's aarch64 `6.17.13-155-gdec5393c-coreweave-arm64` platform and ran thousands of machine lifetimes with bounded counters, but its cgroup `memory.stat.file` stayed zero. It therefore did not exercise the retained-cache mechanism. The coordinator approved stopping it. GNU `cat` can use in-kernel file copying; that is a possible explanation, not a measured syscall attribution. The fixture now uses a complete machine page (64 KiB on this host), forces a Python userspace read, keeps the input files alive, and requires positive charged file cache after warmup. Main PR head `7917a95148` and landed long-loop `c82684e328` carry the stronger regression. Runtime implementation remains byte-identical to `7e8f6a9b85`.

Replacement `/benfeuer/mochi-cgroup-arm64-soak-v2-20261129` was accepted at 10:47:16 EST from driver `13c3886d8c`, with the same placement-only GB200, 4 CPU/16 GiB/64 GB/90-minute request. The 66-minute post-warmup clock restarted. At 12.04 post-warmup minutes it had completed 22,536 machine lifetimes: dying memory groups remained 0, total dying groups ranged 15–16, per-CPU charge was 22,729,280→22,731,616 bytes, and retained file cache reached 455,213,056 bytes. No guest PIDs or zombies remained. This is useful coverage and bounded-growth evidence, not the completed qualification gate.

The initial broad Linux head/base workspace environments differed. A matched delta job, `/benfeuer/mochi-cgroup-delta-20261129-cpu`, reran all 14 differing cases under identical environment isolation on head `3259894265` and base `1cb8379725`: 1 Harbor and 13 workspace tests passed on each. The original differences were not reproduced; this is not a claim that the broad suites are green.

All three standalone exports succeeded on all 16 tasks: S best-val100, S50 and L10 native30. Their canonical Micro210 roots are registered or awaiting refreshed watchdog confirmation before submission. S100's native model-manifest SHA-256 is `7f78700ad3fba6ef4795b3e2bf52db45d7f45d8fc6be09eca0e4d4edcf51e707`. No weights were downloaded to the Mac. S remains ended early, L10 remains failed without resume, and `.728` continues unchanged: full36 at10:32:22 EST, latest27–36 raw reward0.4616536458333333, task0 current413.8 GiB/peak455.1 GiB at10:49.

The L3r-250 protocol candidate is `440c4bb10c`, descended from the landed fix. It adds the step-0 anchor, validation every25 updates, EMA5 selection, stable source/task exposure history recorded only after successful optimizer dispatch, resumable history, and separate seen/unseen validation metrics. Native50 is pinned. The archive's per-step sampling and64 MiB cap are unchanged; the run budget becomes16.375 GiB to cover the longer training and validation history. The extra step25 eval_drain remains a protocol difference from L3. Best/final/comparison checkpoints share the frozen evaluation path. An early `micro210-step-50-early` result is reused only after verifying model/tokenizer, frozen policy, route, serving profile, full-cohort identity and a committed artifact record; frozen fingerprint pins remain intact.

Five new native behavior cases and15 terminal/launcher/reuse cases pass locally at two workers. Two completed advisory reviews reported42/40 findings, all byte-identical to integration-parent files outside this protocol change. The first regional protocol test bundle omitted support modules and cannot validate the head. Its replacement uses a checked6,681-file inventory including those modules; broad suites and the native250 dry-run run regionally. The protocol is not yet landed or training-qualified. All new training remains held; after clearance the order is L3r-250, L10r, then `.734`.


### 2026-11-29 11:45 EST — canonical evaluations are running; native250 validation remains a gate

All three S100/S50/L10native30 exports succeeded. Initial evaluation wrappers failed before GPU allocation because the Together credential was not bound under `JUDGE_API_KEY`; the next wrappers had the alias but lacked the parent's required container profile. These are submission failures, not model scores. Their terminal instances remain recorded. The corrected R3 submissions use the maintained `marin.rl.cli._coordinator_request` and `FrayIrisClient.submit`, preserving the canonical graph, route, secret-source resolution and privileged profile, with the standard named regional storage/tracking credentials. S100 R3 was accepted11:27:22, S50 at11:28:09 and L10native30 at11:29:26 EST. Each regional CPU preflight succeeded; GPU children started11:30:25,11:31:01 and11:32:13 respectively. Roots end `micro210-100-20261129-r3`, `micro210-50-20261129-r3` and `micro210-30-20261129-r3`. Results are pending.

Protocol candidate `cbadf313fc` adds the canonical judge alias to required submission credentials, with four real coordinator cases rejecting a missing external alias before allocation. The regional full comparison reported579 head passes/40 failures/4 errors versus572/39/4 on the parent. The43 common failures/errors remain baseline limitations. The sole head-only SFT export failure required `GIT_COMMIT` because Iris source bundles omit `.git`; with explicit source revisions the focused SFT case passes on both head and parent. Native suites had79 head passes and73 parent passes, with exactly15 identical failure IDs and exception causes. These counts supersede the earlier mistaken base-pass count70.

The full native250 dry run caught an incorrect three-argument `prefix_join` call in the new comparison graph. It is fixed, and the regression now constructs the full ratio-arm graph. Sixteen local graph/terminal cases and21 regional focused cases pass. The corrected native validator then reached the runtime W&B credential requirement and stopped because the CPU validation wrapper only bound storage credentials. A credential-complete regional retry is prepared with the same source, explicit813 GiB training allocation, no `--run`, and no broad-suite rerun. The protocol is not landed or launch-qualified until that native validation completes. The initializer's native manifest exists, so a best step0 result can use the same declared manifest binding.

The ARM retained-cache soak remains in progress. At46.16 post-warmup minutes/67,112 machine lifetimes, dying memory groups remain0, total dying groups range14–16, per-CPU charge is22,729,280→22,726,944 bytes, every sampled retained file charge is positive, and no guest PIDs/zombies remain. The required66-minute observation is not complete. All new training stays held; no data pools or protected checkpoints were changed.

### 2026-11-29 12:06 EST — retained-cache ARM qualification and native250 validation passed

The corrected ARM soak `/benfeuer/mochi-cgroup-arm64-soak-v2-20261129` succeeded on aarch64 kernel `6.17.13-155-gdec5393c-coreweave-arm64`, running the landed `7e8f6a9b85` implementation. It completed94,296 machine lifetimes over72 minutes, with3973.004 seconds after warmup. All67 post-warmup samples were reviewed: dying memory cgroups stayed0, total dying descendants stayed14–16, online descendants stayed8, and no live guest PIDs or zombies remained. Retained file cache was126,025,728–467,468,288 bytes and per-CPU charge stayed22,726,944–22,801,696 bytes. These bounded counters satisfy the approved one-hour live qualification on the affected kernel. The earlier fixture with zero retained charge remains an invalid cache qualification, as recorded above.

The [durable qualification receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fcgroup-qualification%2F20261129-arm64-v2%2Fqualification.json) is `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/cgroup-qualification/20261129-arm64-v2/qualification.json`. It records hashes of all four runtime/worker bridge files and the raw archive at the same prefix, `outputs.tar.zst`, SHA256 `15b256d13bf2b7b3008e45732ce41b255a1d13c640d583fe3449b4bf86bffb5b`. Production training memory remains a separate verification; this soak does not prove that every component of the earlier `.726` host-memory surge has the same cause.

Credential-complete `/benfeuer/mochi-l3r250-finalcheck-r2-20261129-cpu` also succeeded. The real native validator accepted250 updates, MuonH3e-5/ordinary Adam6.923076923076923e-6, constant schedule, clip0.5, step0 and every25 validation, EMA5, pinned native50, seen/unseen exposure reporting, and64 policy+80 rollout GB200 geometry. Its small output archive is `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/cgroup-qualification/20261129-native250/outputs.tar.zst`. The protocol landed via `loop-push` at `cbadf313fcf0420071d4ee3ee39c6b14d9e873da`; required lint and20 focused tests passed. Main cgroup PR12466 is ready for review with all executed CI checks passing; it has not been merged.

The exact L3r250 root `/benfeuer/mochi-lr-3e-5-ratio-2026.11.29.735` has been sent to the coordinator for watchdog registration before fresh submission gates. It has not yet been submitted at this entry. Allocation is144 GB200 PRODUCTION on08a with813GiB trainer host memory. Initializer, shared pool/cohort, seed and scientific controls remain as specified above. Fill order remains L3r250, L10r, then734 recovery, with at most three training roots. S100/S50/L10native30 canonical R3 Micro210 jobs are running; `.728` continues unchanged with its Calibforge caveat.

### 2026-11-29 12:16 EST — L3r-250 submitted on the qualified cgroup implementation

The coordinator registered `/benfeuer/mochi-lr-3e-5-ratio-2026.11.29.735` after reviewing both completed gates. The guarded artifact-main submission was accepted at 12:15:22.113860 EST from clean landed source `cbadf313fcf0420071d4ee3ee39c6b14d9e873da`. Parent and regional Iris views both report the root pending at 12:15:43, without failures. A local manifest precheck initially stopped before submission because its approved storage environment had not been loaded; it was rerun with that environment bound, with no prior attempt or receipt present. No model state changed in that precheck.

The fresh compiled launch verifies 36 nodes × 4 GB200, production priority on `cw-us-east-08a`, 813 GiB host memory per task, 48-hour training timeout, 250 updates, seed20261020, the actual `.715` initializer export2100, and the unchanged shared `.731` pool/cohort manifest. MuonH and its inherited output head use3e-5; ordinary Adam uses6.923076923076923e-6, preserving13:3. The constant schedule, clip0.5, batch64×8 and staleness3 remain fixed. Validation runs before training and every25 steps, with EMA5 selection and seen/unseen-so-far reporting. Native50 is pinned; canonical Micro210 is planned at50 and best/final250 with identity-checked reuse. The extra step25 eval_drain remains a protocol difference from L3. All four cgroup implementation/worker-bridge hashes match the qualified runtime; the protected-snapshot submission gate deleted zero snapshots.

The exact submitted command was `python /Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count/submit.py --phase arm --arm lr-3e-5-ratio --version 2026.11.29.735 --registered-root /benfeuer/mochi-lr-3e-5-ratio-2026.11.29.735 --pool-uri s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/validation-pool/2026.11.28.731 --coordinator-memory 813GiB --ruling-message 88d9cbd90b849b52068d1170955be051`, using the current worktree imports and approved named credentials. This helper calls the maintained `experiments.post_training.long_loop.mochi_lr_steps` artifact main with `--run` and retains the native launch and acceptance receipt in the campaign operational directory. The typed tracker row is submitted, steps0, target250; reward and validation values remain empty until telemetry exists.

L10r `/benfeuer/mochi-lr-1e-4-ratio-2026.11.29.736` has been requested for refreshed watchdog registration before taking the third available training slot. It remains unsubmitted, with50 steps and both learning rates scaled10× on the same fixed source. Recovery `.734` follows it as capacity frees, with registration first. The drift lane owns subsequent measurements and will receive verified checkpoint paths from consumed configuration after startup. The three earlier canonical S100/S50/L10native30 Micro210 GPU children remain running at12:15; `.728` continues unchanged. No local polling or scheduling service was installed.

### 2026-11-29 12:33 EST — L10r activation placement approved before launch

The coordinator registered `.736` and requested a prelaunch CUDA-memory comparison with failed L10. The 813 GiB host request and cgroup repair do not address GPU activation memory. L10's resolved configuration already used microbatch1, full/uniform per-layer recomputation, PP16/CP4/EP4 and cache emptying. Its failed PP0 actor requested5.62 GiB with4.11 GiB free and only497.24 MiB reserved-but-unallocated; allocator fragmentation is not established as the cause. L10r's original memory controls were unchanged, so submission was held pending this explicit decision.

The coordinator approved `trainer.policy.megatron_config.transformer_config_kwargs.grug_checkpoint_cpu_offload=true` for L10r only. This maintained Grug option uses pinned CPU storage for non-final pipeline stages' saved checkpoint inputs, including the embedding stage. It preserves batch, sequence limits, topology, learning rates, clipping and update count; it is an operational memory-placement difference from L10. The existing maintained PP2 GPU test compares offload on/off loss, exported weights and response logprobs with1e-5 tolerances. This is prior implementation coverage, not a newly measured full-scale memory result.

The single-arm setting and its operational documentation landed through `loop-push` at `3a068b4755c2f211c0e33b8b615d825699af7272`, descendant of the qualified cgroup runtime and `.735` source. Required lint and16 focused launch/terminal tests pass. The source is published before `.736` execution. A fresh native launch validation is running before submission. Monitor first-step GPU headroom, pinned host RAM and step time; offload adds host pressure and transfers. The ratio arm remains50 updates, MuonH/head1e-4 and ordinary Adam2.307692307692308e-5, with all other scientific controls fixed. Running `.735` keeps its original submitted source and no activation-offload change.

### 2026-11-29 12:35 EST — L10r submitted with approved activation offload

L10r `/benfeuer/mochi-lr-1e-4-ratio-2026.11.29.736` was accepted at12:34:30.707656 EST from clean landed `3a068b4755c2f211c0e33b8b615d825699af7272`. The real native validator accepted the complete launch with `grug_checkpoint_cpu_offload=true`, full/uniform recomputation,50 updates,813 GiB host memory and36×4 GB200 on08a production priority. MuonH/output head1e-4 and ordinary Adam2.307692307692308e-5 preserve the control ratio. Initializer export2100, shared pool/cohort731, seed20261020, batch64×8, clip0.5, staleness3, constant schedule and canonical best/final Micro210 remain unchanged.

The guarded submission used the same published helper as `.735`, with `--arm lr-1e-4-ratio --version 2026.11.29.736 --registered-root /benfeuer/mochi-lr-1e-4-ratio-2026.11.29.736 --coordinator-memory 813GiB`, the unchanged validation-pool URI and the coordinator's offload ruling. Both controller views had no existing root before submission; the source was clean and already landed. The native plan and receipt are retained in the campaign operational directory. The typed tracker is submitted,0/50. This is an operational activation-memory-placement difference from L10, not a changed training hyperparameter. Full-scale GPU savings and host costs are pending measurement at the first steps.

At12:34, L3r250 `.735` had passed its regional CPU gate and all36 GPU tasks were running under child `mochi-lr-steps-lr-3e-5-ratio-2026.11.29.735-aca300c23b7a`. Its regional `resolved-launch.yaml` verifies250 steps, original no-offload memory placement, shared seed and exact optimizer rates. The drift owner received the verified native checkpoint root. No first full step is claimed during startup. The three training slots are now `.728`, `.735` and `.736`; `.734` remains behind them until a vacancy and refreshed watchdog registration. S and L10 remain unresumed; data pools remain held.

### 2026-11-29 13:27 EST — L10 native30 Micro210 sealed at0.023153633491311214

The canonical R3 L10 native30 evaluation and its coordinator succeeded. Native `terminal.json` records successful completed finalization and the committed artifact binds model-manifest `355697b801acb644964024b94353ab720bcf54be29ae80bf02096d0647d7b2df`, matching the existing step30 export. Frozen Micro210 policy digest remains `9d850b9f05c13c7a56df4c0bd9db23e7c805c505018cd330b175519ddca2057e`. No evaluation settings or model inputs were changed to obtain this result.

Pooled raw reward is **0.023153633491311214**, with **432 of434 scored**. Native `eval/all/avg_score` and the independently coverage-weighted EvalDash task rewards agree exactly. The two unscored rows are Humaneval+. The native length-stop fraction is0.6175115207373272. This is the **native30 checkpoint**, after training ultimately failed CUDA OOM following full32; it is not a fifty-step result. Delta against the `.715` control score0.6118904207081318 is−0.5887367872168207. The score and CUDA failure alone do not identify the causal mechanism of the quality loss.

[EvalDash](https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-1e-4%2Fmicro210-step-30-2026.11.29.733-2026.11.23-together). Native aggregate: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/lr-1e-4/micro210-step-30/2026.11.29.733/exports/dumped_evals/ad7cc2911ca4/eval_only/aggregated_results.jsonl`, SHA256 `4bdc22b191c5e599ca4f2e2ef977f09c196b5b31b3caef4fa4b61c268bcf9a6f`. EvalDash `record.json` SHA256 `dc79dff491441f5f011f4d8eeef7bda1e22ef54775177d0123ee4684cf3f05bf`. [Small verified summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-l10-native30%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-l10-native30/summary.json`.

The typed `.733` row in#91 now has that exact numeric `micro210`, integer `micro210_scored=432`, and the EvalDash link. Training status remains failed at32 with no resume; its latest committed native checkpoint remains30. The coordinator received the exact score/count/link immediately after the agreement and identity checks.


### 2026-11-29 14:11 EST — user keeps L10r through all50 updates

The coordinator relayed the explicit user ruling: L10r `.736` runs its full50 steps with no early stop. Continue recording its length-stop fraction alongside training reward and memory/timing diagnostics, and run the submitted canonical best/final export and Micro210 graph at completion. Poor reward or a high length-stop fraction does not trigger an early stop. The submitted recipe and approved checkpoint-input CPU offload remain unchanged; no duplicate terminal evaluation is launched. The ruling is recorded in the typed tracker note and the#12103 arm record.

### 2026-11-29 16:04 EST — live rows refreshed; S50 replicate sealed; missing sandbox tools flagged

The hub's latest full updates are `.728`44 at15:25:08 EST and L3r250 `.735`18 at15:59:10. L3r's first completed step was13:36:35.394 EST; it is advancing rather than stuck at startup. Its first1–10 raw-reward mean is0.49243139901422434 and latest9–18 mean0.524717996988734. Task0 working set/attempt peak is438.4/456.7 GiB at16:00. `.728` latest35–44 mean is0.4351529947916667 and working set/peak418.7/457.7 GiB. Typed tracker steps/reward windows are refreshed. No sampled task0 peak exceeds750 GiB.

L10r `.736` remains unstarted: all36 GPU tasks are SchedulingGated in Kueue, which reports insufficient unused GPU/RDMA quota in the `cw-tas` flavor. The current per-podset shortages are20/84/100, not a sum or a physical-capacity estimate. Its CPU preflight succeeded, but no worker runtime has started, so first-step GPU headroom, pinned-host pressure and update time are not yet available. The full50/no-early-stop ruling remains active; `.734` stays behind the three-root limit.

S50's canonical R3 GPU evaluation succeeded and has a completed terminal plus committed artifact. **Pooled score0.598958413785565,432/434 scored**; EvalDash independently coverage-weights to0.5989584137855651, a floating-point rounding difference. Model-manifest `c4557477bd1123a77c4be3df0e302f3cdcd20ebe8ce667816f59aebb3b817ae0` matches the original S50 export and frozen policy digest remains unchanged. Two TB2 rows are unscored. Delta versus control `.715` is−0.012932006922566797. This is the rollout/async variance replicate under a shared seed. S best100 remains running; the primary S tracker metric remains reserved for best100, with S50 identified separately in the note and discussion.

[EvalDash S50](https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-s-150%2Fmicro210-step-50-2026.11.28.731-2026.11.23-together). [Verified summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-s50%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-s50/summary.json`. Aggregate SHA256 `1441b3a59f11d0c14fcfc107a9ae1feeb8d69658406b889d8c55ff7bef934788`; EvalDash record SHA256 `d4526f044b7d5dc28ff6ca000bce68bb6c8749181277513fb275cedf51ce44cd`.

A separate runtime defect was found during the status check: `.735` logs repeatedly report math_tir task startup failures, `TaskMachineError(FileNotFoundError: skopeo)`. A bounded15:03–16:03 EST hub selection contains754 matching log rows across at least two rollout-worker PIDs. These are retry/log events, not a distinct-trajectory count. A read-only task0 probe confirms the live rollout PID exists and cannot find skopeo in its PATH; skopeo, bubblewrap and umoci are also absent in the exec environment. The coordinator was notified immediately. Training still advances from other rollouts; the affected task population and earlier-run coverage require measurement. Source Dockerfile contains the dependencies, so image/provenance is under investigation. No pod, task, placement or runtime has been changed or cancelled. Qualification of a corrected pinned runtime and a possible full-state resume are proposals awaiting a ruling.


### 2026-11-29 16:20 EST — matched runtime defect is inherited; future-only qualification prepared

Read-only comparison uses each run's interval from completed step1 to completed step18, covering17 completed-update intervals and excluding L3r's initial validation anchor. Missing-skopeo math_tir startup log-event counts are control7151501, S7311665, L31638, L101337 and L3r7351582, or88.29/97.94/96.35/78.65/93.06 events per interval. L3r is within the inherited range and3.4% below L3. These are forwarded log rows, not deduplicated trajectory counts or failure percentages; source-level group telemetry merges dataset variants and does not isolate math_tir. [Exact bounds and SQL](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fsandbox-toolchain%2F20261129%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/sandbox-toolchain/20261129/`, preserve the selection.

All five actual resolved configurations enable classification with defaultMASK and no overrides. TaskMachineError is infrastructure: no loss eligibility and no RLOO-baseline contribution. The internal optimization reward becomes0 for diagnostics, but the sample is dropped from the objective rather than trained as a zero. The coordinator accepted caseA: leave current `.735` and `.736` runtime/configuration unchanged. [Bug12489](https://github.com/marin-community/marin/issues/12489) and [incident1120](https://marina.oa.dev/echo/wiki/1120) track the future-only repair. No current job has been cancelled, resumed or patched.

Candidate source `f00c0df45155abef5fa1a46195477cf0d37c07b6` selects the maintained November29 multi-architecture task-image index `867a7158fbfa8d95ffe137bfb3b768f8557c51e7224d6f50db7c0df271b58b14`, built from main `f892f7017f` in workflow46249008292. Registry manifests show Python3.12.16 on both AMD64/ARM64. The inherited September20 index uses3.12.14; mutablelatest is single-architecture and was rejected. A LOCAL-enabled node now checks bwrap/skopeo/umoci before starting Ray. Four external-shell regression cases pass; required lint passes. This candidate is not landed until live cold-image qualification succeeds.

The adjacent `sandbox_toolchain_check.py` is published before execution. Each regional CPU job will check actual architecture, interpreter and binary versions, then prepare a previously uncached digest-pinned Alpine OCI image, create/run/close three native LOCAL sandboxes, verify fresh writable state and record the resolved architecture-specific manifest. ARM additionally requires the affected6.17 kernel. The coordinator registered `/benfeuer/mochi-local-toolchain-arm64-20261129-cpu` (one GB200 for placement only,4 CPU/16 GiB/32 GB/30 minutes,privileged) and `/benfeuer/mochi-local-toolchain-amd64-20261129-cpu` (4 CPU/16 GiB/32 GB/30 minutes,privileged). Neither performs training, GPU compute or checkpoint writes.


### 2026-11-29 16:25 EST — future sandbox runtime qualified on both architectures and landed

Both registered cold-OCI qualification jobs succeeded from published source `8340473203945decffcbe627e85270a90d4df50a`. ARM ran aarch64 on the affected `6.17.13-155-gdec5393c-coreweave-arm64` kernel; AMD64 ran x86_64/kernel7.0.14. Both actually used system Python3.12.16 and exposed bubblewrap0.12.0, skopeo1.18.0 and umoci0.4.7. Each prepared the previously uncached Alpine index, resolved the native architecture manifest, and created/ran/closed three fresh LOCAL sandboxes with successful command output and independent writable state. ARM/AMD64 image-manifest digests are `e77b401c86e6d0651b12ca45dea812bdf6ffca3b6e16662b7c116180e56ec9f7` and `2d8a11041a92082ba21e364dec73559ce44f1de69b60fa68315f6d3774e59117`. Neither job trained, computed on a GPU or wrote checkpoints.

The qualified image pin and LOCAL pre-Ray executable check landed through `loop-push` at **`f00c0df45155abef5fa1a46195477cf0d37c07b6`** on `benfeuer/long-loop-prototype`. Required lint and all12 focused shell-preflight/launcher tests passed on the landing head. The tested image-preparation and runtime source files are unchanged by landing. The first optional local launcher check lacked Hydra; with the explicit maintained Hydra1.3.2/OmegaConf2.3 dependencies, all8 launcher cases passed. This was test-environment setup, not a runtime fallback.

[Durable qualification](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fsandbox-toolchain%2F20261129%2Fqualification.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/sandbox-toolchain/20261129/qualification.json`, records both platform proofs. Adjacent archives `arm64-outputs.tar.zst` and `amd64-outputs.tar.zst` have SHA256 `63b68fc6aae5f85631a306bc1f31f529cf7725ea5f0e56ce9063932585c82684` and `14e2726d6672daec117effdb404b5016c2fe9ac0b52bfe3e335bcb163769f22e`.

The fix applies to future integration-branch submissions. Existing `.735`/`.736` remain on their original matched runtime, as explicitly ruled. No cluster default, controller, running pod or checkpoint was changed. [Main issue12489](https://github.com/marin-community/marin/issues/12489) remains open because the integration landing is not a main-branch promotion. The coordinator received the exact branch SHA and proof. S best100 is still pending its seal at the last check; S50 remains the separately identified0.598958413785565 replicate.


### 2026-11-29 16:28 EST — S best100 Micro210 sealed; both planned S evaluations complete

S best-validation100 sealed at **0.5986567358758292**, with **431/434 scored**. Native pooled reward and independently coverage-weighted EvalDash agree exactly. The terminal reports successful completed finalization at16:10:53.704 EST and the artifact is committed; manifest `7f78700ad3fba6ef4795b3e2bf52db45d7f45d8fc6be09eca0e4d4edcf51e707` matches the best100 export and the frozen policy digest is unchanged. Three TB2 rows are unscored. Both S100 and S50 R3 coordinators succeeded.

[Best100 EvalDash](https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-s-150%2Fmicro210-step-100-2026.11.28.731-2026.11.23-together). [Verified summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-s100%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-s100/summary.json`. Native aggregate SHA256 `95a68acbb61683847f5a35ba012d0116f987dfa85cdea239c1c7e6d74cadcbff`; EvalDash record SHA256 `ee0909dc4512bace38df13ed9b5e18b151696ab7bc0a86278d2ffaf3e0919062`.

The separately labelled step50 shared-seed rollout/async replicate is0.598958413785565 (432/434). Best100 minus50 is−0.0003016779097357869, with differing scored coverage; best100 minus control715 is−0.013233684832302584. These are observed pooled differences, not a significance claim. The primary S tracker now stores best100's exact numeric score, integer431 scored, best_val_step100 and EvalDash link. Training remains stopped early at116 full updates/final committed115, with no resume. Native50/100/115 are retained; no new evaluation was duplicated. The coordinator received score/count/link immediately after verification.

### 2026-11-29 16:33 EST — L3r step0 validation anchor verified

The actual hub records L3r250 step0 validation at13:13:15.191 EST: pooled reward0.453551912568306,183 scored/194 attempted (200 nominal). This is the only validation observation through full19; it clears the180-scored coverage requirement and is recorded as best_val_step0. Next validation is25, retaining EMA5 and the in-training seen/unseen split. The exact bounded query and three raw metric rows are retained operationally as `735-anchor-val.sql` and `735-anchor-val.jsonl`; no value is inferred from the initializer's Micro210 score.


### 2026-11-29 18:04 EST — L10r admitted; hourly training and validation refreshed

L10r `.736` task0 has Iris `started_at` **17:41:54.198 EST**; all36 GPU tasks are verified running at18:00. The coordinator reports that user-authorized batch preemption released the racks, with receipts on [#8925](https://github.com/marin-community/marin/issues/8925). No preemption was performed by this lane. No completed policy step or training reward exists in the bounded hub query through18:00; first-step GPU headroom, pinned-host memory cost and update duration remain pending initialization. Task0 current/attempt peak is18.8/22.1 GiB. This start timestamp is Iris task state, not a separately measured Kueue admission transition.

The actual regional consumed configuration is verified: initializer `.715` export2100, shared `.731` cohort, seed20261020, MuonH/head1e-4, ordinary Adam2.307692307692308e-5,50 updates,813 GiB and36×4 GB200. Checkpoint-input CPU offload is true; host-memory attribution is enabled every60 seconds, compilation/graphs remain enabled, and inherited error masking is unchanged. Resolved-config SHA256 is `78f622261ccadd6f7da162fc0d77857fb63d15b2e9523dc77ec8aec0982f49c6`. The verified native checkpoint root was sent to the drift owner. Current matched runtime is unchanged; no future image fix was applied to this existing arm. The full50/no-early-stop ruling remains active.

At18:00, `.728` is full47 at17:26:36.835 EST, mean raw reward38–47=0.43620442708333335, current/peak428.0/457.7 GiB. It has not reached50 and no export or terminal Micro210 child exists yet. It continues unchanged with the Calibforge caveat. L3r250 `.735` is full29 at17:50:02.575, mean20–29=0.5354144833073861, current/peak444.5/468.3 GiB. Typed rows are refreshed; no task0 sample exceeds750 GiB. `.734` remains behind the three-root limit until a vacancy and fresh registration.

L3r validation25 completed17:30:26.269 EST: pooled **0.4808743169398907**,183 scored/194 attempted (200 nominal). Unseen-so-far:0.4775280898876405,178/189; already-trained:0.6,5/5. Step0 was0.453551912568306,183/194. These are in-training exposure strata, not a held-out split. Best-by-validation step25 is recorded, with the configured EMA5 selection retained. Native50 remains pinned for the planned early export/Micro210 and drift measurement. [Admission receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-l10r-admission%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-l10r-admission/summary.json`; [validation receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-l3r-val25%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-l3r-val25/summary.json`.


### 2026-11-29 19:10 EST — .728 advances to49; L10r completes its first updates

The apparent .728 stall was a stale tracker view. The hub records full48 at18:03:35.932 EST and full49 at18:51:52.772, after full47 at17:26:36.835. The last two intervals are36m59s and48m17s. Task0 logs at19:00 show active policy50 rollout leasing and vLLM decoding; all36 tasks run without a new failure. Leased-group counters describe in-flight lookahead, not ready or admitted groups. Full50, final checkpoint, export and Micro210 remain pending. Training continues unchanged with its Calibforge contamination caveat.

| Run | Latest full step and EST | Raw-reward window | Task0 current / attempt peak GiB |
|---|---|---|---|
| .728 | 49,18:51:52.772 | 40–49:0.44942708333333325 | 423.2 /457.7 |
| L3r250 .735 | 36,18:58:30.176 | 27–36:0.5671820561980384 | 456.2 /470.0 |
| L10r .736 | 4,18:45:33.104 | 1–4:0.5211999036307463, partial | 384.0 /384.1 |

L10r's first full step completed18:29:50.575 EST. Subsequent full steps completed18:33:19.328,18:40:20.535 and18:45:33.104. The first-to-fourth cadence is5m14s per completed-step interval, not pure optimizer time. Per-step admitted-sequence length-stop fractions are0,0,0.001953125 and0.0234375, with complete stop-reason coverage. The first1–10 tracker reward remains empty until ten updates exist; its live reward field explicitly labels the partial1–4 mean. No task0 sample exceeds750 GiB.

With the approved L10r-only checkpoint-input CPU offload, policy-worker PID17468 reports pinned allocation60.7967 GiB and active58.5469 GiB. These are that sampler worker's counters, not a four-worker sum. The cgroup charge sample is302.2 GiB against813 GiB; process RSS sums can double-count shared pages. A read-only task0 NVML sample at19:05 reports57.46–58.37 GiB free per GPU at0% utilization, rather than a backward-pass memory peak. These early samples do not establish safety at the later steps where L10 failed. Keep the full50/no-early-stop ruling and all current matched runtimes unchanged.

[Bounded hub queries and numeric receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-hourly1900%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-hourly1900/summary.json`, include exact timestamps, selection SQL, source-file SHA256 inventories and sampled memory observations. Primary data sources are native trainer events in the marin hub, iris.task task0 telemetry, task0 logs and a read-only NVML query. Typed #91 rows are read back at49/36/4. S100/S50 and L10native30 scores remain sealed as previously recorded. L3r validation25/best25 is unchanged. All three training slots remain occupied; .734 awaits a vacancy and fresh registration. No run changes were made.


### 2026-11-29 21:00 EST — .728 finishes training/export; ratio arms advance

The .728 training child succeeded after full50 at **19:36:12.664 EST**. Raw reward at50 is **0.4154296875**; the complete41–50 mean is **0.4437532552083332**. Export50 and the terminal evaluation preflight succeeded. Canonical Micro210 child `rl-data-campaign-v2-mix-017-micro210-2026.11.28.728-aed5eca3ba72` was submitted20:45:58.908 EST and is running under the original root; no score is sealed. Typed #91 is evaluating at50, with best_val_step50 denoting the final-only export. Preserve the Calibforge contamination note; do not interpret it as a clean mix comparison.

| Arm | Full step and last completion EST | Raw-reward mean | Task0 current / attempt peak GiB |
|---|---|---|---|
| L3r250 .735 | 49,20:47:57.449 | 40–49:0.5542463342828009 | 539.2 /555.7 |
| L10r .736 | 15,20:57:51.047 | 6–15:0.45332528274275347 | 416.0 /422.9 |

L10r's complete first1–10 mean is **0.5068471153198238**, now recorded numerically. Admitted-sequence length-stop fractions11–15 are0,0,0.009765625,0.00390625,0, each with complete stop coverage. Both ratio-arm GPU jobs have all36 tasks running and no new failures. Across36 L10r tasks over19:00–21:00, the largest reported host attempt peak is approximately433 GiB on task6; that aggregate query truncates integer GiB, whereas task0's separately recorded peak is422.9414. No observed task exceeds750 GiB.

L10r's read-only task0 NVML sample at21:00 shows56.97–57.85 GiB free per GPU at0% utilization. This is an idle instantaneous observation, not backward-pass peak headroom. HOST_RAM_BREAKDOWN rows in task0 logs are Ray-forwarded: sampled policy workers are on nodes `sd1xxs64` and `sbdtxs64`, reporting76.53/75.04 GiB pinned allocated and58.55 GiB active each, with cgroup charge373.24/367.61 GiB against813 GiB. These are different workers from the prior19:00 sample; they cannot establish a same-worker allocation slope. RSS sums can double-count shared pages. Offload has not produced a measured host-capacity breach through15 steps, but later-step safety remains unproven; L10 failed at32. Keep L10r's full50/no-early-stop ruling and the current matched runtime.

L3r task0 host peak grew from470.0 GiB at19:00 to555.7 GiB at21:00. This is a trend to investigate before projecting a250-step endpoint, rather than evidence identifying an allocator or proving a new leak. Validation25/best25 remains the latest recorded curve point at this snapshot. Native50 is pinned; verify its commit before registering/submitting the early standalone export and Micro210.

[Numeric receipt and exact SQL](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-hourly2100%2Fsummary.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-hourly2100/summary.json`, identify native trainer events and iris.task telemetry from the marin hub plus regional job status, worker-monitor logs and read-only NVML. Typed rows read50/49/15. The coordinator approved .734 for the real training vacancy; exact root `/benfeuer/mochi-campaign-v2-mix-028-2026.11.28.734` and frozen source3a068b4755c2f211c0e33b8b615d825699af7272 were sent for registration. It resumes the original .726 native45 full state with unchanged mix/config,813 GiB and the landed cgroup/runtime fixes, preserving the original matched task image. Fresh dry-run/admission and watchdog acknowledgement precede submission; no recovery has been submitted at this entry.


### 2026-11-29 21:17 EST — user holds recovery; qualify the missing low-edge LR arm

The user prioritizes optimizer configuration over .726 recovery. **Hold .734; it was never submitted.** Its successful native45 dry run remains evidence of readiness, not a launched recovery. The vacancy goes to ratio-preserving `lr-3e-6-ratio`, version2026.11.29.737: MuonH/output-head3e-6 and ordinary Adam6.923076923076923e-7. Preserve initializer715 export2100, shared731 pool/cohort, seed20261020, batch64×8, staleness3, clip0.5 and constant schedule;50 total updates, validation50 and coverage-qualified best/final Micro210. No L10r activation offload is added. The coordinator registered `/benfeuer/mochi-lr-3e-6-ratio-2026.11.29.737` in message383ceaaa5858fbd55f9c5a32f4fd5060.

Launch source [528e07de95e70e902cc27c987b4ee4089d8fe53d](https://github.com/marin-community/marin/commit/528e07de95e70e902cc27c987b4ee4089d8fe53d) is published on `benfeuer/mochi-low-lr-20261129`, directly after frozen3a. The only changes are the new arm/rates, existing configuration-contract test parameters and adjacent recipe documentation. It preserves original task image13519, the landed cgroup reuse/host-attribution code and matched failure classification. Rebasing its launch onto integrationf00 would change the image and LOCAL-tool preflight, so that future repair remains separate. The archive includes the recipe patch; the exact run source is the linked528 commit.

Required lint passed;18 focused recipe/terminal tests passed with at most two local workers. Fresh artifact-main native dry run passed with the original image,64 policy+80 rollout GPUs,813 GiB and no live allocation. Regional actual-agent/data/vocabulary admission still gates the GPU child. Canonical command is `python -m experiments.post_training.long_loop.mochi_lr_steps --arm lr-3e-6-ratio --version 2026.11.29.737 --validation-pool s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/mochi-lr-steps/validation-pool/2026.11.28.731 --coordinator-memory 813GiB --validation-output <receipt-directory> --daytona-target us --snapshot-reference-registry <fresh-conservative-registry> --run`. Submission follows publication of this recipe/record and fresh protection/credential gates; no repeated attempt is allowed without reconciliation.

Current evidence favors the1e-5 control on sealed Micro210:0.6118904207081318 (422/434), versus original L3's0.5667113167907867 (432/434) and L10native30's0.023153633491311214 (432/434). S50 and best100 score0.598958413785565 (432/434) and0.5986567358758292 (431/434). Unequal coverage and shared-seed asynchronous variance preclude a significance claim. L3 validation50 is0.5271739130434783 (184/194,EMA1); S50/100 raw validation0.4644808743169399/0.4918032786885246 (183/194). L3r validation25 raw0.4808743169398907 follows anchor0.453551912568306, with EMA5; its step50 selection is still pending at this snapshot. Those sparse, unequal evaluation schedules do not fulfill #12103's first20-update/EMA5 objective. AdamW needs its own grid to claim an optimizer winner. Snowball needs its own grid for its own configuration; it does not block a provisional Mochi-specific MuonH choice. No LR transfer between optimizers or models is assumed.

L3r committed native50 at21:05:57.511 EST, raw train reward0.6041840682538259 and mean41–50=0.5580293244415169. Early policy-only export `/benfeuer/mochi-l3r-early-export-50-20261129` and canonical Micro210 `/benfeuer/mochi-l3r-early-micro210-50-20261129` await registration. Native50 is pinned. A task0 cgroup read at21:09 finds548.82 GiB current/577.17 peak against813, anon220.64 GiB, file323.64 GiB (mapped308.04 GiB), per-CPU1.07 GiB,410 descendants and zero dying memory descendants. File writeback is0 and dirty~1.25 MiB. This snapshot does not show recurrence of S's dying-cgroup leak; it does not prove later safety. Continue same-pod attribution during the250-step run.


### 2026-11-29 21:20 EST — low-edge .737 submitted on the frozen matched runtime

The canonical artifact main accepted **`/benfeuer/mochi-lr-3e-6-ratio-2026.11.29.737` at21:18:54.644 EST**, source528e07de95e70e902cc27c987b4ee4089d8fe53d. The regional federated root is running with its CPU coordinator initializing at21:19; no GPU training child or completed step exists yet. Regional actual-agent/data/vocabulary admission still precedes training allocation. The native recipe is qualified at the exact rates and original image recorded above. Fresh conservative snapshot protection and the maintained pre-submit purge completed with zero deletions on both provider accounts. No data, model weights or large checkpoint state traversed the Mac.

[Gate receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-low737%2Fqualified.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-low737/qualified.json`; [submission receipt](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-low737%2Fsubmission.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-low737/submission.json`. The typed tracker records submitted0/50 and the exact root. The three training lanes are now .735/.736/.737; .728 only evaluates. **.734 stays held and was never submitted.** .735's native50 early export/Micro210 remain pending exact-root watchdog acknowledgement, rather than silently launching unregistered jobs.


### 2026-11-29 21:34 EST — L10r termination evidence; max-length capacity becomes a layout gate

L10r `.736` completed16 updates, last21:05:01.583 EST, and committed native15. The initiating failure at21:15–21:16 was CUDA OOM during update17 on actor62, PP15/SP2: request2.87 GiB,543.25 MiB free,184.30 GiB device,183.76 GiB process,152.89 GiB allocated by Torch and397.90 MiB unused cache. The preserved driver JSON independently contains the nested original `OutOfMemoryError`. Its deepest surviving stack is Megatron pipeline `backward_step` → `custom_backward` → tensor-parallel recomputation backward → Torch autograd; it does not identify a Python MoE or projection allocation. The35 sibling coschedule terminations are secondary, not evidence of35 hardware faults.

The user's updated rule distinguishes capacity from policy quality: **a legal98,304-response/131,072-context batch must fit, irrespective of LR**. Record the OOM as a layout-capacity defect, not evidence that the LR itself is invalid. Separately, clear sustained policy degradation now permits early termination of any LR arm. L10r qualifies: rewards13–16 are0.3865798593,0.3612706801,0.263671875,0.0817057292; mismatchKLk3 is0.0452779442,0.4335869296,0.8283960646,0.2054728483. First1–10 mean was0.5068471153. These are finite completed-update metrics; gradient norms13–16 are1.0618,1.5983,2.4058,0.2907, without a logged NaN termination. Declare **terminated early**, retaining actual16 full updates and the committed15 export. There is no pre50 validation curve, so15 denotes the retained export step, not a measured best-validation winner. The coordinator registered `mochi-l10r-early-export-15-20261129` and `mochi-l10r-early-micro210-15-20261129`; canonical full Micro210 follows the committed export. No training resume is attempted. The prior full50/no-early-stop ruling is superseded only for clear measured degradation; .735/.737 continue at this snapshot.

Existing trainer-sizing code can fill PP activation slots, warm optimizer state, execute forward/backward/recompute on every rank, and restore model/optimizer/RNG state. However, `.736`'s actual consumed config has no enabled `memory_profile`; the trainer guards it with a default-disabled mapping. Merely documenting the capability did not execute it for this arm. Its synthetic replay also balances experts, explicitly documented as a capacity check rather than a bound on arbitrary expert imbalance. A repaired qualification must exercise full legal shapes and actual replay loads, not assume balanced routing. Existing `logprob_chunk_size=1024` bounds softmax temporaries; no output-projection chunk setting was authored. TP1/BF16 remains mandatory. Compare measured PP/CP layouts and any numerically equivalent token-budget/projection changes before selecting future defaults; no candidate throughput or passing memory bound is claimed yet. .734 stays held, and .737 may continue under the user's explicit exception while current-layout capacity is recorded as unqualified.

Response-length observations support a data-dependent-memory investigation without proving a particular allocator. L10r response means13–16 are15964.7,17374.2,19532.6,19313.4; maxima55525,59817,95718,71331. L10 means28–32 are10701.5,10157.2,17037.6,19241.9,21254.5; maxima57018,62196,90791,96936,98304. Native scalar metrics lack per-expert loads and packing/padding summaries; replay hit/sentinel fractions alone cannot test imbalance. The new `oom_shapes.py` reads saved learner pickles in-region, including failed updates17/33 and step13 baselines, retaining compact route arrays and decoding only attention/response tensors. It publishes per-layer replay assignment histograms, normalized maximum load, worst single-microbatch expert counts and native CP4 alignment/length statistics. Prompt/native-topk routing and allocator scratch remain outside those replay statistics. The dumps are5–11 GB each and never stage through the Mac. CPU interactive job `/benfeuer/mochi-oom-shapes-20261129-cpu` is registered at8CPU/128GiB/128GB/60min, read-only, with small JSON outputs. Source is published before submission.

L3r's registered policy-only step50 export was accepted21:27:16 EST at frozen3a. The initial standalone wrapper failed before backend creation because bucket routing was not configured in its subprocess; a no-job reconciliation preceded the maintained configured `execute_launch` call. No duplicate export was launched. Its registered early Micro210 waits for the committed manifest, using the terminal-reusable name `mochi-lr-steps/lr-3e-5-ratio/micro210-step-50-early` at version735.


The first regional CPU shape-inspection attempt failed during unpickling before publishing statistics: importing the compact-route class executed dataset package imports unavailable in that CPU profile. The forensic reader now reads both exact saved-state containers directly, decoding only the selected CPU tensors; it does not import the training/dataset package. This changes analysis setup, not data or a live run. A separately registered r2 job will use the published corrected source; no r1 result is claimed.


The corrected r2 CPU analysis is registered separately. The coordinator additionally approves at most256 MiB of router-only stress fixtures in campaign S3: no prompts, input token IDs, model weights or checkpoints. The driver extracts the longest and largest per-expert-load microbatch rows from failed updates17/33, removes native all-top-k-zero sentinel positions, and publishes compressed route arrays with SHA256 and shape/source metadata. Genuine expert zero remains in histograms when selected alongside other experts; counting all-zero sentinels as expert0 would create a false imbalance signal. A focused CPU self-check verifies this distinction and the microbatch histograms. The regional analysis precedes the INTERACTIVE64-GPU baseline/chunked probes.128-GPU PP/CP variants remain conditional on whether chunking alone passes10% headroom at acceptable cost. Future recipes must explicitly enable the sizing guard.

L3r has reached full53 at21:43:50 EST; latest44–53 train mean0.5565528812666145. Validation50 is raw0.5300546448087432 (183/194 scored), selected adjusted EMA5 **0.5103825136612022**, best50. Unseen-so-far:0.5287356321839081 (174/185); already-trained:0.5555555555555556 (9/9). The latest mismatchKLk3 stays around0.00055 rather than rising; the improving validation does not meet the clear-degradation early-termination rule. .737's regional preflight succeeded and its144-GPU training child was submitted21:22:25.923; no full step is recorded in the latest snapshot. Both continue unchanged.


### 2026-11-29 22:30 EST — legal maximum batch qualification

The in-region read-only OOM-shapes r2 job succeeded. Both response length and replayed expert concentration rise before the failures; these CPU histograms cannot isolate their individual GPU allocation costs. PP15 covers layers45–47 of48. Expert loads below count valid response replay rows, exclude native-fallback sentinel rows, and are not rank/SP2 runtime allocator measurements.

| Arm/update | Response max | CP4 packed local max | PP15 max expert/mean | Largest microbatch expert tokens |
|---|---:|---:|---:|---:|
| L10r13 | 55,525 | 13,904 | 22.285 | 46,477 |
| L10r14 | 60,380 | 15,496 | 22.338 | 43,949 |
| L10r15 | 95,718 | 23,964 | 31.803 | 94,039 |
| L10r16 | 71,331 | 18,628 | 43.029 | 67,757 |
| L10r17 (failed) | 98,304 | 29,366 | 43.680 | 97,982 |
| L10 13 | 86,617 | 21,668 | 17.695 | 78,101 |
| L10 28 | 57,018 | 14,322 | 18.331 | 53,311 |
| L10 29 | 70,970 | 18,466 | 13.695 | 53,703 |
| L10 30 | 91,076 | 23,128 | 27.085 | 89,450 |
| L10 31 | 96,936 | 24,290 | 34.848 | 94,889 |
| L10 32 | 98,304 | 24,766 | 41.002 | 98,294 |
| L10 33 (failed) | 98,304 | 25,406 | 38.064 | 98,287 |

Source: stored regional training-input TensorBatch payloads, decoded by archived `oom_shapes.py` at0050fd77455325a58d1677f26f37a89560643e97. Four router-only NPZ fixtures total97.96MiB; no prompts, token IDs, weights or checkpoints. Qualified manifest: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-oom-shapes-r2/router-stress-manifest.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-oom-shapes-r2%2Frouter-stress-manifest.json)), SHA256 `aa6b902f8b5ae11749a630d69120ab4ed4bd2d3f1d4d8896a13e6f8249cbd76a`.

Audit: the actual L10/L10r resolved configurations did not enable `memory_profile`, so the documented guard did not run. Existing guard filled real pipeline slots and included backward/optimizer state but used balanced routes. The enhanced guard exercises98304 response tokens within131072 context with balanced and each hash-pinned captured route pattern, restoring model/optimizer/RNG independently. Probe source [351ad912329d7529843b5117fee7af521b63299a](https://github.com/marin-community/marin/commit/351ad912329d7529843b5117fee7af521b63299a) passes required lint and18 focused tests. It reads native .736 step15 through the maintained load API and writes only diagnostic results. TP1/BF16 remains unchanged.

Registered 64-GPU PP16/CP4 baseline and output-projection-chunk1024 probes run first at INTERACTIVE, each16tasks×4GB200,120CPU/813GiB/2TB and2h. They compare legal-maximum routing cases and matched update timing. A10% GPU headroom gate is required. PP24/CP4 (96GPU, replaces invalidPP32 because48layers) and PP16/CP8 (128GPU) remain held until these results are reported. Every future qualified recipe must enable the sizing guard; .737 has explicit permission to continue the existing matched layout. A max-length legal batch OOM is a layout bug; the independently measured .736 reward/KL deterioration remains its early-termination result.

Hub22:25: .735 full58 at22:23:59 EST, train49–58 mean0.5673359647990929, mismatchKLk3 .0006276701, best50. .737 first full22:11:26.690 EST, full4 at22:24:15.644, partial1–4 mean0.5186119246281278, KL .0004169768. No clear degradation signal; continue. Task0 host current/peak at22:28: .735540.70/555.72GiB; .737382.35/382.35GiB, below750GiB alert. Both early exports and .728 Micro210 remain running; no sealed scores or duplicate submissions.


### 2026-11-29 22:40 EST — registered probes and early eval handoffs accepted

The64-GPU INTERACTIVE probes were accepted at22:31:18 EST (base) and22:32:27 (chunk), source351ad912329d7529843b5117fee7af521b63299a. Exact roots: `/benfeuer/mochi-maxlen-pp16-cp4-base-20261129` and `/benfeuer/mochi-maxlen-pp16-cp4-chunk-20261129`. Both16/16 tasks were running at22:38, no failures/preemptions; capacity/timing results are still pending. PP24/CP4 and PP16/CP8 remain unsubmitted. The source .736 launch document is hash-pinned at `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-maxlen/source-736-e19f03c3beca4f8bdf0e3beead1bd6e143062a36c2e6abe613f1bceb60a4c8a7.yaml`. The command runs `experiments.post_training.long_loop.trainer_memory_probe` with max-sequence-length131072, max-response-length98304, the qualified router manifest/SHA above, native .73615 policy and actual failing-update17 input. The maintained Iris SDK uses the production Megatron bootstrap, same13519 image,16×4GB200,120CPU/813GiB/2TB per task,2h, isolated CW/HF/W&B credentials, no rollout engines or checkpoint writes. Submission receipts remain regional under the same20261129-maxlen prefix as `base-submission.json` and `chunk-submission.json`.

Both early exports succeeded. Canonical registered `/benfeuer/mochi-l3r-early-micro210-50-20261129` was accepted22:34:20 EST, artifact `mochi-lr-steps/lr-3e-5-ratio/micro210-step-50-early` version2026.11.29.735 for terminal reuse. `/benfeuer/mochi-l10r-early-micro210-15-20261129` was accepted22:35:21 EST, artifact `mochi-lr-steps/lr-1e-4-ratio/micro210-step-15` version2026.11.29.736. Both use verified frozen manifests, canonical coordinator graph construction and the JUDGE_API_KEY alias; fresh protected snapshot purge deleted0. Regional receipts: `l3r50-eval-submission.json` and `l10r15-eval-submission.json` under20261129-maxlen. .736 remains terminated early/full16 with retained15 evaluated; neither is a training restart. .728 Micro210 still runs, no sealed score yet.

Index bookkeeping correction: PR96 had already merged on2026-11-28 at19:23 EST, so later pushes to its old branch did not update logbooks main. A clean successor [PR97](https://github.com/marin-community/marin-logbooks/pull/97), from current main, refreshes the single #91 record. Advisory review found no issues; renderer and CI validation pass. No PR is merged without authorization. Campaign #91 typed rows and #12103 arm note contain the current steps, termination rule, layout diagnosis and PP24 correction. Coordinator wakes own the next terminal/hourly checks; no local poller is installed.


### 2026-11-29 23:06 EST — initial memory probes did not establish the maximum GPU verdict

Both initial probes failed before completing legal-maximum GPU sizing. The chunked probe rejected its output-projection numerical check at22:48:49: weight-gradient relative L2 **0.018915805965662003** exceeded the unchanged BF16 limit **0.0078125**. This was not an OOM. Audit found that the helper compared128 decoder rows against hard-coded31-token chunks, rather than the candidate's configured1024. It therefore does not establish the candidate1024 behavior. Source097686465b corrects the check to use2049 real decoder rows (two full1024 chunks plus a partial), defers it until a sufficiently long microbatch, and retains gradient norms/max errors in a failed receipt. No tolerance was relaxed.

The baseline's preserved exception is **Ray host-memory prevention**, not CUDA OOM: Ray reported918.58GB/955.71GB (96.1144%) against its95% limit and killed a195.68GB-RSS worker. Four policy workers were each191–196GB RSS. The last64 rank receipts completed balanced85,557 context/85,556 response, cold and warm. Worst warm GPU estimated headroom was **26.86GiB** (rank62; allocated119.42GiB,reserved129.65GiB,total184.30GiB), warm duration31.815s. No131072/98304 or captured-route receipt exists, so there is **no maximum-length GPU capacity verdict**. The root finally failed23:00:02; the driver exception was persisted earlier22:57. The qualified layout remains unresolved, and PP24/CP4/CP8 stay held.

Host attribution distinguishes the probe copies from ordinary training. On sampled probe node `sdstxs64`, the cgroup rose405.09GiB at22:50 to768.82GiB at22:55 during preservation; four largest processes rose101–105GiB to191–196GiB. On `s53txs64`,394.83→769.14GiB over22:49–22:55. The code cloned the entire model, initialized optimizer state and master shards into host RAM before sizing. In actual .736 training telemetry across all36 tasks through its failure, highest pod peak was **435.759765625GiB** (task6), task0 **422.94140625GiB**, versus813GiB requests. This supports snapshot duplication as the excess here, but actual training did not complete the capped update17, so max-length host safety is still unproven.

Published source73062e60bf2768a8825ecdc3f876c826f2e5a9bf stages snapshots with existing `torch.save` local-file facilities, serializing one storage at a time, and restores with `torch.load(mmap=True,map_location='cpu')`; model/optimizer/master/RNG restoration remains exact. Rank-private temporary files stay on regional worker scratch and are removed after the context, no persistent checkpoint is modified. Requested2TB scratch remains explicit. Lint and32 focused tests pass, including success/failure restoration and the next stochastic update. The corrected actual1024 numerical gate is included. These source checks do not prove the resource bound; the rerun must measure it.

Requested exact rerun roots for coordinator registration: `/benfeuer/mochi-maxlen-pp16-cp4-base-r2-20261129` and `/benfeuer/mochi-maxlen-pp16-cp4-chunk-r2-20261129`, same64GPU INTERACTIVE placement,813GiB/2TB per node,2h, read-only native15 and pinned routes. No resubmission before acknowledgement. Larger probes remain unsubmitted.

23:00 training refresh: L3r .735 full60@22:55:12 EST, latest51–60 train mean0.5733014865451389, mismatchKLk3 .0005195618, length-stop .080078125; task0 current554.84/peak565.13GiB. Low .737 full6@22:53:34, partial1–6 mean0.5190937687556125, KL .0004314253, length-stop0; current430.66/peak435.02GiB. No750GiB alert or clear policy degradation. Typed #91 rows updated. Both early Micro210 GPU children are running after preflights succeeded; .728 Micro210 also still running, no sealed scores.


### 2026-11-29 23:12 EST — bounded-preservation reruns submitted

Coordinator registered both exact r2 roots on source73062e60bf and approved submission. `/benfeuer/mochi-maxlen-pp16-cp4-base-r2-20261129` was accepted23:09:43.601 EST; `/benfeuer/mochi-maxlen-pp16-cp4-chunk-r2-20261129` at23:10:43.629 EST. Both are INTERACTIVE64-GPU diagnostics with unchanged813GiB/2TB per node and2h bounds, verified .73615 full policy/optimizer load and pinned route/config inputs. Outputs are isolated under `20261129-maxlen/base-r2` and `chunk-r2`; regional submission receipts are `base-r2-submission.json` and `chunk-r2-submission.json` at the parent prefix. Native checkpoints are read-only; temporary rank-local preservation files are working copies, not published checkpoints.

The reruns must complete the131072-context/98304-response balanced and captured-route cases before qualification. Report sampled host maxima and cumulative kernel pod peaks alongside each case's GPU peaks; host counters are not reset, so a cumulative peak is explicitly an upper bound through that case. No GPU/time result is inferred from the passing CPU tests or initial partial85557 case. PP24/CP4 and PP16/CP8 remain unsubmitted. Both training arms and all three existing Micro210 evals continue unchanged; .734 remains held.


### 2026-11-29 23:53 EST — PP16/CP4 fails the required headroom gate

Base-r2 completed the legal **131072-context/98304-response balanced** case and was rejected by the unchanged10% GPU headroom gate. This was **not CUDA OOM, host OOM or a probe exception**. All64 ranks wrote the full-length case;59 passed and5 failed headroom: ranks2,60,61,62,63. Worst rank60: allocated141232321536B (**131.54GiB**), reserved152074977280B (**141.63GiB**), device197890015232B (**184.30GiB**), estimated headroom16182935552B (**15.07GiB,8.18%**); synthetic warm case82.8265s. There is no failed allocation size to report. The required current-layout gate failed before captured-route cases, so PP16/CP4 is unqualified for the next run even though this balanced case completed.

| Probe/case | GPU outcome | Host pod peak through case |
|---|---|---:|
| Base-r2 balanced85557/85556 |64ranks passed cold+warm | Included in cumulative572.50GiB bound |
| Base-r2 balanced131072/98304 |59passed,5below10%; worst15.07GiB |572.498GiB across all16pods |
| Base-r2 captured routes |Not reached |No case measurement |
| Chunk-r2 real-state numerical check |Rejected before sizing |415.510GiB across all16pods |

Host peaks come from `iris.task.memory_peak_mb` (MiB/1024), covering16 pods per probe; they are cumulative kernel peaks through the case, not reset per-case peaks. Disk preservation eliminated the prior~769GiB/Ray-prevention failure. Full timing cost still needs the matched real-batch updates;82.83s is a synthetic pipeline-filled sizing case, not an RL step.

Chunk-r2 correctly tested2049 real decoder states with configured1024 chunks, but the unfused output-weight gradient relative L2 **0.008363817818462849** exceeds unchanged BF16 limit **0.0078125**. Forward value max error1.54614e-10, hidden-gradient L2 error6.87082e-6; weight-gradient max error7.15256e-7, reference norm0.0002469470, observed0.0002467958. No OOM or capacity receipt exists for this candidate. Per-chunk BF16 gradient rounding is a possible mechanism; it is not yet established. Chunking remains unqualified; the tolerance is unchanged.

Proposed next registered probe: `/benfeuer/mochi-maxlen-pp24-cp4-20261129`, INTERACTIVE96GPU, unchunkedTP1/BF16/CP4/EP4. Native CPU launch/topology gate passes; its policy spans two maintained12-node NVLink slices. A compatibility check found that the original native optimizer uses `dp_reshardable`, which cannot change non-DP geometry on load. The prepared probe therefore uses the already-exported frozen .73615 HF policy (manifestSHA `f53cbd6a11e71c07975d5392185a70865fe5c767d926497f42af9391c50048dc`) with normally initialized, warmed optimizer state. This is memory qualification, not a scientific training resume. The operator is archived as `maxlen_pp24_probe.py`; generated configuration is hash-pinned regionally, runtime source remains73062e60bf. Confirmation is pending for treating a headroom failure (rather than allocation OOM) as the larger-spend condition and for fresh warmed moment values. No96/128-GPU job has been submitted. .734 remains held: its future full-state45 continuation also needs an original-geometry qualified layout or deliberate optimizer-state conversion, never latest-as-initializer.

Live23:49: .735 full65@23:43:31, train56–65 mean0.6031696278561827, KLk3 .0005631305, no clear degradation. .737 full13@23:48:56, first1–10 **0.49841639355641726**, latest4–13 **0.4885929241728909**, KL .0003464927; typed first10 field now filled. All three Micro210 GPU children remain running. .735 cgroup read23:51: current617.52/peak648.14GiB, anon295.55GiB, shmem298.47GiB, inactive_file22.84GiB, percpu1.10GiB, dying0. Shared memory is roughlyflat; anonymous memory has grown since21:09, and existing pinned/active telemetry is being checked. File charge includes shared memory and must not be labeled wholly reclaimable cache. No run changes or750GiB alert.


### 2026-11-30 00:02 EST — PP24 qualification submitted

Coordinator646 approved treating the failed10% margin as disqualifying PP16/CP4, the probe-only frozen step15 Hugging Face policy with a normally initialized optimizer warmed before measurement, and96-GPU INTERACTIVE placement. Chunking is dropped at the unchanged tolerance. `/benfeuer/mochi-maxlen-pp24-cp4-20261129` was accepted **00:01:32.613689 EST**. The registered date29 name is unchanged across midnight. Runtime source73062e60bf2768a8825ecdc3f876c826f2e5a9bf; approved operator sourcef1d5ab3efb374b9d9e43ece8c9dc8cc89715922d was published before execution. ConfigSHA07fe291378bd9d93cf52bc697ff6bf4ee62145e4423373e6a496cb4cea9db73f; frozen step15 model manifestf53cbd6a11e71c07975d5392185a70865fe5c767d926497f42af9391c50048dc. Placement24×4GB200, maintained12+12-node NVLink slices;120CPU/813GiB/2TB per task,2h bound. Receipt `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-maxlen/pp24-submission.json`; outputs at the sibling `pp24-cp4/` prefix. No persistent checkpoint is written.

The run must report balanced and captured-route max cases with GPU peaks and host sampled maxima/cumulative pod peaks. Full matched-batch timing remains pending. .734's held tracker plan now explicitly requires qualified original geometry or a deliberate tested optimizer-checkpoint reshard before a changed-PP full-state native45 continuation; latest-as-initializer is not allowed. No .734 submission or optimizer conversion was performed.

A fresh .735 task0 read at00:00 found current623.024GiB/peak648.141GiB, anonymous294.277GiB, shared-memory298.471GiB, dying0. Anonymous memory is approximatelyflat versus23:51(295.55GiB); no750GiB alert. Existing training and Micro210 jobs stay unchanged.


### 2026-11-30 00:37 EST — PP24 balanced case passes; captured-fixture dtype defect

The PP24 probe failed after the balanced cases with `NotImplementedError: min_all not implemented for UInt16`, at `sizing_captured_replay_routes` while entering the first captured85557 case. The immutable NPZ fixture stores unsigned16-bit expert IDs; the earlier test used a signed dtype. HF15 loading,96-rank sliced topology, real-batch forward and balanced max-capacity all succeeded. This is a probe defect, not a GPU/host OOM or failed maximum-length headroom test.

All96 ranks **passed balanced131072-context/98304-response**. Worst rank94: allocated110950619648B (**103.33GiB**), reserved122817609728B (**114.38GiB**), total197890015232B (**184.30GiB**), estimated headroom43391385600B (**40.41GiB,21.93%**). Its synthetic warm duration was92.9799s. All192 balanced85557 cold/warm measurements also passed. Host cumulative pod peak through the attempt was **469.287109375GiB** across24 pods. The PP24 synthetic case fills24 pipeline slots, whereas PP16 fills16, so their sizing durations are not a matched full-step cost comparison.

Forty-six first-captured-case records had erroneously defaulted to `outcome=passed` while setup raised (durations around0.002s). **All captured-case measurements from this attempt are invalid and excluded**. Captured maximum capacity and full real-batch update timing are still unmeasured; no layout is qualified yet. The preserved driver and rank77 worker exception identify the UInt16 reduction directly.

Published fix `af2ba9e0f5e63de567eeaaee7b3932df16d3f234` converts expert-ID templates to signed64-bit before reduction, retaining expert bounds/distinct-topk checks. The regression now loads the canonical unsigned NPZ and expands actual routes, with signed/unsigned cases. Sizing receipts now mark arbitrary sizing exceptions `outcome=error` plus `error_type`, preserving the original exception. Required lint and33 focused tests pass. No layout, GPU threshold, numerical tolerance or optimizer settings changed.

Requested exact rerun root `/benfeuer/mochi-maxlen-pp24-cp4-r2-20261130`: same96GPU INTERACTIVE12+12 slices, HF15/fresh warmed optimizer,813GiB/2TB/2h, distinct output prefix, sourceaf2ba9e0f5. Await coordinator registration before submission; no CP8 probe or further chunking is planned. Fresh .735 cgroup00:35: current613.117GiB/peak676.906GiB,anon291.091GiB,shmem298.471GiB,dying0. Current anonymous memory is below00:00 and no750GiB alert is present; peak monitoring continues. No active training changes.


### 2026-11-30 00:42 EST — corrected PP24 rerun accepted

Coordinator655 registered/approved `/benfeuer/mochi-maxlen-pp24-cp4-r2-20261130` on fixsourceaf2ba9e0f5. It was accepted **00:41:36.881931 EST**,96GPU INTERACTIVE in12+12 slices, same immutable HF15/fresh-warmed-optimizer policy and813GiB/2TB/2h bounds. The approval-bound operator was published atae3e386383318d279f84ea948683ec400bb8dd60 before compute. Separate result prefix `20261129-maxlen/pp24-cp4-r2/`; regional receipt `pp24-r2-submission.json` at the parent prefix. No threshold, numerical tolerance, layout or training run changed. Balanced and all captured legal-max cases plus real-batch timing still decide qualification; the previous balanced-only pass does not complete it.

Hub00:38: L3r .735 full71@00:36:46, train62–71 mean0.5825617842268382, KLk3 .0005396423, length-stop .11328125; best50 remains pending75 validation. Low .737 full18@00:36:06, train9–18 mean0.510459957164313, KL .0004328140, length-stop .013671875. No clear policy degradation; both continue. All three existing Micro210 GPU children are running00:38, no sealed scores. Typed tracker rows updated71/18.


### 2026-11-30 01:50 EST — PP24 qualifies at legal maximum; adoption approved

`/benfeuer/mochi-maxlen-pp24-cp4-r2-20261130` succeeded24/24 at01:33 EST on published runtimeaf2ba9e0f5. The sealed receipt has `qualification_passed=true`: all96 policy ranks pass all five131072-context/98304-response cases with the frozen step15 policy and a warmed fresh optimizer. No chunking or tolerance change was used.

| Route template | GPU allocated / reserved peak GiB | Minimum GPU margin GiB (%) | Approximate case-window sampled pod maximum GiB |
| --- | --- | --- | --- |
| Balanced |103.33 /115.03|39.95 (21.68%)|449.60|
| L10r update17 row461 |114.84 /120.68|34.55 (18.75%)|452.40|
| L10r update17 row471 |118.53 /125.87|28.93 (15.69%)|475.38|
| L10 update33 row42 |123.63 /130.12|24.18 (13.12%), rank2|453.70|
| L10 update33 row444 |119.14 /125.96|29.79 (16.16%)|453.18|

GPU values are maxima across96 ranks. Host data covers all24 pods, from hub `iris.task.memory_mb` and `memory_peak_mb` (MiB/1024). Case intervals are approximate: only rank0/95 sizing log events are emitted to the driver; intervals include15s padding. Kernel peaks are cumulative, not reset per case:475.38GiB through the captured cases and **512.45GiB across the whole probe**, leaving300.55GiB below the813GiB request. Do not treat sampled case-window values as exact instantaneous case peaks.

The same512-sequence real update17 batch took **557.684648s cold**, then **256.849371s warm**. Both applied the update with zero skips, finite gradient norms and zero DP weight-checksum mismatch. There is no successful PP16 max-batch timing baseline, so no measured slowdown ratio is claimed. Synthetic pipeline-filled durations are not full RL step times.

[Sealed outputs](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-maxlen%2Fpp24-cp4-r2): `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261129-maxlen/pp24-cp4-r2/` (`receipt.json`, `matched-batch-timing.json`, rank sizing receipts). [Derived summary](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261129-maxlen%2Fpp24-qualified-summary.json) at the sibling `pp24-qualified-summary.json` records host alignment limitations and bounded hub queries preserved in the operator campaign directory.

Coordinator667 approved **PP24/CP4/TP1/BF16/EP4, unchunked**, for future Mochi runs, with sizing enabled at131072/98304, pinned stress routes and minimum10% margin. Keeping80 rollout GPUs makes176 total GPUs/44 nodes versus144/36 previously (+22.2% total; policy96 vs64). This cost is approved. Layout/guard landing through loop-push and behavior tests is next; existing .735/.737 runs remain unchanged.

.734 remains held. Its original native45 optimizer is `dp_reshardable` and cannot directly change PP16→24; PP16 misses the margin gate. Coordinator667 approved developing a deliberate conversion through maintained checkpoint load/save, preserving moments, scheduler, dataloader and rollout state at45. A round-trip plus next-update equivalence test must pass before any recovery submission. No converter is claimed tested and no .734 job was submitted. Conversion/proof jobs require exact-name registration first.

Hub01:46: .735 full76@01:46:02, latest67–76 train mean **0.5858782930128124**. Validation75 raw **0.5272282608695652** (184 scored/194 attempted), adjusted EMA5 **0.5183620781283215**, now selected best75, independently confirmed in native `best_checkpoint.json`. Unseen-so-far174/184 score0.5344827586206896; already-trained10/10 score0.401. Validation remains an in-training cohort. Task0 cgroup01:47 current502.795/peak716.328GiB, anon166.372/shmem298.471GiB, dying0; no750GiB alert. .737 full25@01:46:18, latest16–25 mean **0.5067781610165479**; no clear degradation.

Exact eval-child logs01:46 show .728433/434, L3r50401/434, L10r15419/434 completed tasks (not scored counts). Last-hour increases10/23/25; provisional L3r/L10r tail ETAs03:11/02:22 EST. .728's final task432 has continued tool turns, new first-token events and context34955→35389 tokens between01:45:50 and01:46:36; no engine stall demonstrated. Its last completion was01:23:57, so an aggregate-rate final-item ETA is unreliable. All evals continue unchanged; sealed scores remain pending. .728 carries the established Calibforge missing-grader contamination caveat.


### 2026-11-30 02:33 EST — layout landed, native reshard proof prepared, .728 sealed

Future campaign/LR layout and enabled sizing guard landed through loop-push at [392c8b43f2afc14261a6725edff9582826a562e7](https://github.com/marin-community/marin/commit/392c8b43f2afc14261a6725edff9582826a562e7), with required lint and74 focused tests passing on the landing head. The canonical role planner now supports a 24-host policy split12+12, five disjoint four-host rollout engines and44 total hosts. Per-bundle physical rank selectors preserve pipeline slice order; physical role/GPU audits remain. The original control YAML is unchanged. The guard includes the full legal maximum, four pinned captured routes,10% device reserve and qualified checkpoint-input offload. No running arm changed.

The actual .726 native45 `common.pt` is16.2KB: `optimizer_recipe=MuonH:hero_ep_all_experts`, AdamH step45, scheduler num_steps45, constant1e-5 schedule. Its optimizer has **no** distributed `param_state_sharding_type`. The pinned MCore Float16 optimizer maps masters and moments to named sharded model tensors; it does not implement DistributedOptimizer's DP-local serialization. Therefore the prior blanket claim that the dp_reshardable setting rules out a MuonH PP change was overbroad. The actual cross-PP state must be tested. Native common SHA256 is `3f8436db1cd77c958ba8236cc7185ec8d0db53ac9e185da115366659d767f5ff`.

[Proof source76ff056ed7a4a858ec863f4b3798a2f7f5514d6e](https://github.com/marin-community/marin/commit/76ff056ed7a4a858ec863f4b3798a2f7f5514d6e) landed via loop-push after lint and two focused state tests. CPU composition of the **original resolved .726 config** passes for both phases. Tests verify that unchanged weights cannot hide reset moments and that the next update/scheduler state must match a serialized reference. Driver state snapshots use local disk/mmap and bounded tensor comparisons.

Coordinator672 registered `/benfeuer/mochi-optimizer-reshard-72645-pp24-20261130` (96GB200) followed by `/benfeuer/mochi-optimizer-reshard-72645-roundtrip-pp16-20261130` (64GB200), sequential INTERACTIVE,120CPU/813GiB/2TB per host,3h bound each. First phase restores **full native45** onPP24, exercises the enabled max guard, saves native45 through the maintained MCore API and copies data.pt/trainer_state.pt byte-for-byte in-region, then exercises the frozen real46 batch. Second phase loads that converted45 back intoPP16, compares model/master/moment/scheduler/RNG state with original45, then requires the next frozen46 update to match an unconverted original45 reference **exactly**, with no relaxed tolerance. This is a round-trip equivalence proof; it does not claim a separate cross-geometry update-parity comparison. Source45 is read-only. The existing2.8GB retained batch46 and2.1GB data.pt remain in-region; only small metadata was inspected on the Mac. Output adds approximately4TB below `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-reshard-72645/converted/global_step_45`. No .734 training submission is authorized by an unsealed proof.

The operator is archived as `optimizer_reshard_probe.py`; source config is content-pinned as `source-bb14d1c8cb64c33f8be7b5053ae2f11597f368b1bde38a8437384be59768f3fe.yaml` under the same proof prefix. Native CPU gates pass; named credentials were resolved after loading the approved CoreWeave credential environment. Submission follows publication of this operator. The round-trip job is held until the conversion receipt seals successfully.

**.728 Micro210 sealed02:09:30 EST**, with successful EvalDash publication02:10. Pooled score **0.60195450324558**,429/434 scored, independently reproduced from EvalDash's per-benchmark reward×scored counts and the native aggregate. Coverage gaps: oneOT-TBLite, oneSWEbench, threeTB2 items. [EvalDash](https://marina.oa.dev/evaldash/runs/rl-data-campaign%2Fv2-mix-017%2Fmicro210-2026.11.28.728-2026.11.23-together). Its Calibforge missing-grader contamination caveat remains (742/787 sampled trajectories lacked /tests/test.sh). Typed #91 score/count/link now filled. Other eval children02:25: L10r15432/434, L3r50413/434 completed; scores unsealed.

Proof hardening [395437e299f7afd45ae65b836c3b8fe6a47fb439](https://github.com/marin-community/marin/commit/395437e299f7afd45ae65b836c3b8fe6a47fb439) also records and checks distinct physical GPU UUIDs before the native restore. Required lint and both state tests pass again through loop-push. The archived operator pins this descendant; no compute was submitted on the earlier plan.


### 2026-11-30 02:55 EST — native import defect fixed before replacement

The registered96-GPU conversion was accepted02:37:21 EST on source395437e299, then failed during startup before Ray/model initialization or checkpoint I/O. The preserved exception is `optimizer_reshard_probe → mochi_layout → round_runner → ModuleNotFoundError: draccus`. Importing shared constants accidentally pulled the host launch authoring stack into the frozen native runtime. This was a probe defect, not a checkpoint-compatibility, host-memory or GPU-capacity result. No converted checkpoint was created and original45 stayed untouched. The failed attempt and its receipts remain recorded; the64-GPU round-trip job was not submitted.

Fix [a4dcc8a65b8130a0318ad7ebd702153decfc66b9](https://github.com/marin-community/marin/commit/a4dcc8a65b8130a0318ad7ebd702153decfc66b9) passes the router fixture URI/SHA explicitly through the diagnostic CLI, so the native module no longer imports the host launcher. Required lint and three focused tests pass through loop-push. The regression executes the public CLI in a fresh process with draccus, mochi_layout and round_runner imports denied, reproducing the production package boundary. CPU composition of the original resolved config still yields float MuonH1e-5/Adam2.307692307692308e-6.

Replacement `/benfeuer/mochi-optimizer-reshard-72645-pp24-r2-20261130` is prepared with the same approved96GB200 INTERACTIVE/120CPU/813GiB/2TB/3h bounds. The archived `optimizer_reshard_r2_probe.py` pins the fix and guards submission while watchdog registration is pending. Outputs use `convert-r2/` and `converted-r2/global_step_45`, preserving failed-r1 evidence. Original64-GPU round-trip name remains unused and will consume only a matching successful r2 receipt. The actual cross-PP proof is **not yet passed**; .734 stays held.

Latest training sample02:38 EST: .735 full81@02:34:43, train72–81 mean0.5889932479879725, best75 EMA5 0.5183620781283215, KLk3 0.00121577, length-stop0.1640625. Host611.195GiB current/716.328GiB peak, dying0. .737 full31@02:32:54, train22–31 mean0.5196442437915131, KL0.0004751/length-stop0; host449.946/485.274GiB, dying2. No clear policy degradation or750GiB alert. Typed rows refreshed; .728 sealed score/count/link and contamination note remain current.

Additional read-only native-environment check03:04 EST imported the existing Ray launcher and base Megatron policy worker while denying host launch imports; it completed successfully. R2 native CPU planning also passes with the explicit pinned-route arguments. Watchdog registration is still pending; no r2 attempt file or submission exists.

### Exact native import environment gate

The coordinator requested a CPU import check under the replacement GPU job's actual environment specification. The earlier fresh-process regression excludes host-only imports, but was local and does not establish that the Iris environment boots. The prepared CPU operator `reshard_native_import_probe.py` uses the same pinned image `867a7158f`, `extras=["gpu"]`, MEGATRON production setup script, activation, source `a4dcc8a65b`, `PYTHONPATH`, and named secret delivery as the conversion. It runs the exact public module with `--help`, then imports the deferred native worker and Ray launcher without starting Ray, CUDA work, or model/checkpoint I/O. The CPU placement may use a different architecture from GB200; the output records architecture and Python provenance, so it is not a GPU execution proof.

Proposed root `/benfeuer/mochi-reshard-native-import-20261130-cpu`: 8 CPU, 32 GiB RAM, 64 GB disk, 45 minutes, INTERACTIVE on 08a. Registration request `692b5b406fd4d7c381fb1225906bd4b2` is pending; no submission is authorized by elapsed time. The replacement conversion `/benfeuer/mochi-optimizer-reshard-72645-pp24-r2-20261130` also remains unsubmitted until the import gate passes and the coordinator ACKs it. Round-trip and .734 stay held. The R2 operator's round-trip submission check now reads the R2 conversion receipt rather than the failed R1 prefix.

### R2 conversion approved for submission

The coordinator explicitly registered and directed submission of `/benfeuer/mochi-optimizer-reshard-72645-pp24-r2-20261130` in the user turn:96 GB200, INTERACTIVE, at most3 hours. The approved operator pins landed runtime `a4dcc8a65b` and adds a fail-fast CPU import preflight in each task after the exact production setup/activation: public entrypoint `--help`, then native worker and Ray launcher imports. These execute before Ray, model loading or checkpoint I/O, and print a `native_import_check=passed` receipt with interpreter and architecture. Thus the import gate runs in the actual GB200 environment; the separate CPU root remains unsubmitted. This is import verification, not the optimizer proof. The round-trip waits for a passing R2 conversion receipt, and .734 remains held.

R2 was accepted **2026-11-30 03:24:21.840 EST** on runtime `a4dcc8a65b8130a0318ad7ebd702153decfc66b9`. At03:24:35 all24 tasks were building behind a Kueue scheduling gate, with0 failures; no import or checkpoint-restore success is claimed. The one-shot attempt and submission receipt are preserved. Regional receipt: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-reshard-72645/convert-r2-submission.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261130-reshard-72645%2Fconvert-r2-submission.json)). The original45 remains read-only; the round-trip is unsubmitted until the conversion's result receipt passes, and .734 remains held. No local poller is installed; the coordinator has the exact root for terminal/admission wakes.

The exact-environment CPU import preflight **passed on all24 tasks**: Marin hub markers03:25:47–03:26:20 EST, `/app/.venv/bin/python`, Python3.12.16, aarch64. The bounded query of all24 exact task-log keys found24 distinct success markers and no import traceback. This covers public entrypoint startup plus deferred native worker/Ray launcher imports in the production environment, without substituting the Mac environment. All24 tasks were running at03:25 with0 failures. The scientific optimizer conversion remains pending; this receipt only establishes imports. [Import receipt in Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Flr-step-results%2F20261130-reshard-72645%2Fconvert-r2-native-import-result.json), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-reshard-72645/convert-r2-native-import-result.json`. Round-trip and .734 remain held.

### L10r15 sealed result and successful PP24 conversion

L10r's retained native15 Micro210 sealed at **2026-11-30 04:17:03.790 EST** with pooled reward **0.009259259259259259**, **432/434 scored**. The native aggregate exactly equals the scored-count-weighted EvalDash result, and both bind the intended15 export with manifest SHA `f53cbd6a11e71c07975d5392185a70865fe5c767d926497f42af9391c50048dc`. Missing one HumanEvalPlus and one TB2 score;402/434 rollouts hit a length stop (92.6267%). The arm remains terminated early for its measured training reward/KL degradation, full16/committed15; its separate max-length CUDA OOM is a layout defect, and no training resume is planned. [EvalDash](https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-1e-4-ratio%2Fmicro210-step-15-2026.11.29.736-2026.11.23-together). EvalDash's default hardware metadata disagrees with the actual08a GB200 terminal allocation; model binding and score evidence are verified independently.

The PP24 native45 conversion R2 **succeeded24/24** with `passed=true`. Its96 distinct physical GPU ranks passed the maximum-length guard (480 legal-max rank/case measurements; worst13.0685% device headroom), restored their model/master/optimizer/scheduler/RNG snapshots exactly, saved the converted native45, and preserved `data.pt`/`trainer_state.pt` byte-for-byte by SHA256. A frozen source46 batch applied one finite update with zero skips, raw gradient norm0.09688934683799744, in455.574059s. This is not yet the round-trip next-update proof. Source45 remains untouched. During the completed proof a worker node reached768.64/813GiB host memory; reported immediately to the coordinator, no host OOM occurred.

The coordinator's hold on the already registered64-GPU INTERACTIVE round-trip lasts until R2's receipt passes; that condition is now satisfied. Preparing `/benfeuer/mochi-optimizer-reshard-72645-roundtrip-pp16-20261130` on the same landed source `a4dcc8a65b`, with exact comparisons and no relaxed tolerance. .734 remains held until this round-trip proof passes. Original registration: `f791f2fed07e114d0f810bd9a2abac78` (directive672); the operator now records it separately from the R2 conversion ACK.

At04:27 EST: .735 full92(last04:22:00), latest83–92 reward0.6024943893021691, mismatchKL0.0022618855, length-stop0.060546875; best validation remains75/EMA5 0.5183620781283215. Host current579.242/peak716.328GiB, dying0. .737 full44(last04:23:40), latest35–44 reward0.5084037291715665, mismatchKL0.0004883679, length-stop0.001953125; host469.292/485.274GiB, dying1. Step38's reward scalar was absent from metric events, so its own task0 raw-reward log supplied0.5455152529761905 for the exact10-step mean. Neither live arm shows clear policy degradation; no run changes.

L3r's early native50 Micro210 also sealed during this check, **04:30:13.554 EST**, at **0.5943902933885686**, **432/434 scored**. Native aggregate and scored-weighted EvalDash agree exactly; the actual export manifest SHA `5e0bac1be58972adc64e8b5653b4debf2ea5699a7f7ea2c5925ac48c3ec65470` matches the binding. Both missing scores are TB2; length-stop56/434 (12.9032%). This is the early50 result while training continues toward250, not a final/best75 eval. [EvalDash](https://marina.oa.dev/evaldash/runs/mochi-lr-steps%2Flr-3e-5-ratio%2Fmicro210-step-50-early-2026.11.29.735-2026.11.23-together). Its pooled result is0.0276789766 above L3,0.0045681204 below S50, and0.0175001273 below the .715 control; unequal coverage and shared-seed async variance remain relevant. Typed #91 score/count/link updated without changing the arm's training status.

The registered64-GPU round-trip was accepted **04:32:20.492680 EST**, all16 tasks running with0 failures at04:33. Source remains `a4dcc8a65b`; no native checkpoint writes occur in this phase, only rank-local snapshots and bounded proof receipts. Conversion receipt/source/hash checks gate submission and exact comparisons remain unchanged. Regional submission receipt: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-reshard-72645/roundtrip-submission.json`. .734 remains held. Sealed eval summaries: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-results/lr-3e-5-ratio-native50.json` and `.../lr-1e-4-ratio-native15.json`; raw sources stay in their respective eval artifacts.

### Round-trip exact next-update gate failed; isolate A/A repeatability

The64-GPU round-trip failed after38m44s. Preserved `roundtrip-r2/failure.json` identifies `roundtrip_after_update`: `state.models[0].decoder.layers.0.input_layernorm.down_proj.weight`, first reported maximum absolute difference **7.62939453125e-06**, worker15826 on10.186.207.89. This was an exact numerical comparison failure, not startup, CUDA/host OOM, NCCL or a node failure. All64 before-update state comparisons had returned successfully; the second frozen46 update ran, then the final comparison failed. No success receipt exists. Consequently the conversion stage's earlier pass is not an end-to-end optimizer-resume qualification, and .734 remains held. The original45 and converted45 are untouched by this read-only phase.

The failed probe had two coverage limits: its exception receipt lost intermediate update/comparison metrics, and its standard RNG snapshot omitted Megatron's separate CUDA RNG tracker. These do not establish the cause of the tensor mismatch. Landed diagnostic **a73434a70cd94a8ee26a198e457af9fc90d335b9** adds per-stage progress/failure reports, a first exact mismatch for each state component on every rank, the separate tracker, and fresh hash-checked regional batch deserialization for each update. Four focused CPU regressions, the native CLI import regression, CPU recipe composition and required lint pass through loop-push. No equality tolerance was relaxed.

The next proposed probe is **original45→original45 A/A**, not another conversion. `--phase repeat` reloads only the original native45 between two executions of the same frozen46 batch. It distinguishes update nonrepeatability or unsaved runtime state from a conversion-specific effect. New root `/benfeuer/mochi-optimizer-native45-repeat-pp16-20261130`:64 GB200(16×4), INTERACTIVE08a,120 CPU/813 GiB/2 TB per node, at most3h,0 retries; no native checkpoint writes, only local snapshots and small regional proof reports. Exact-root registration request `38a92021b6f3a73605177189c30af1a1` is pending. The published operator `optimizer_native_repeat_probe.py` has `REGISTRATION=PENDING`; no submission until coordinator ACK. The old spent round-trip root will not be retried.

Coordinator ACK `31023b8f07078413814bcab7bea4772c` registers the native45 A/A root:64 GB200 INTERACTIVE08a, at most3h,0 retries. The operator now records that ACK; a fresh matching plan must precede the one-shot submission. .734 remains held regardless of this diagnostic's submission.

The registered A/A probe was accepted **05:26:49.920630 EST** on source `a73434a70cd94a8ee26a198e457af9fc90d335b9`, after operator/ACK publication at33079aa5ac and a fresh passing plan. Initial05:27 state:16 tasks building,0 failures; no replay/import success is claimed. Regional submission receipt: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-reshard-72645/native45-repeat-submission.json`. The old round-trip root's attempt is spent and will not be reused. .734 remains held.

Live05:25 update: .735 full99(last05:20:06.975), latest90–99 train0.5988738908527318, mismatchKL0.0024334368, length-stop0.025390625; best75 unchanged, val100 not yet recorded. Host current584.799/peak716.328GiB, dying0. .737 last full event49 at05:06:44.890, latest40–49 train0.5019799626181403, mismatchKL0.0005559457, length-stop0; host456.289/485.274GiB, dying0. Its final validation is advancing (131/194 at05:24:47) and checkpoint write planning is active; no stall is inferred from the unchanged full-step event. Normal export/Micro210 are pending. No live arm meets the early-termination criterion.

### Low-edge matched50 drift measurement

Verified the drift lane's [#12438 comment7275987367](https://github.com/marin-community/marin/issues/12438#issuecomment-7275987367) against its regional `summary-20261130T103500.json`, pair `lr-3e-6r-0to50`, tool/registry commit `509fbd21c1`. The table uses `as-stored` group relative endpoint norms; per-update is that norm divided by50.

| Sampled group | Stage relative drift | Stage /50 |
|---|---:|---:|
| norm_scales | 3.622406766601392e-06 | 7.244813533202784e-08 |
| router | 3.298147963997599e-05 | 6.596295927995199e-07 |
| attention | 9.387383255697279e-05 | 1.877476651139456e-06 |
| shared_dense_mlp | 9.245841992310082e-05 | 1.849168398462016e-06 |
| attention_conv_gate | 9.735794042668086e-06 | 1.947158808533617e-07 |
| embed_output | 5.354201940775537e-06 | 1.070840388155107e-07 |
| expert_banks | 8.165470742032516e-05 | 1.633094148406503e-06 |

Coverage: layers every 8th + last [0, 8, 16, 24, 32, 40, 47]; experts 0..5 (contiguous group); expert area slab dim2 0..383 x dim3 0..767 (1/64 of each 3072x3072 expert matrix, imposed by the exp3 checkpoint chunk shape); expert layer groups 0-5, 24-29, 42-47; attention rows/cols 0..47; embedding row bands 0-767, 64000-64767, 127488-128255; router layers [0, 1, 16, 17, 32, 33, 46, 47]; norm vectors read in full.

The posted matched-window ratios are0.30–0.31× the1e-5 control across these groups; the ratio-preserving3e-5 ordinary-Adam groups were2.98–3.01×, while trunk-only3e-5 kept those groups near1×. The low-edge Micro210 is still pending: its training child remains active in final validation, with no export/eval child as of05:43 EST.

Source: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-update-magnitude/results/summary-20261130T103500.json` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-update-magnitude%2Fresults%2Fsummary-20261130T103500.json)); SHA256 `a2c1fc9ed2e479da43017f4655e13e449e5ddacd4f531c61a1f78eeb18bd4d74`.

At05:44 the native45 A/A progress receipt is at `original_loaded` with64 ranks; its first PPO replay is pending. No success/failure receipt exists, and .734 remains held.

### A/A failure finding and recovery wind-down

The original45→original45 A/A failed **its numerical comparison after the second update**, not an unrelated runtime stage. All64 ranks matched before the replay, including model/master/moment/scheduler, standard RNG and the separate Megatron CUDA RNG tracker. Both executions used frozen46 SHA `8b40440e5ee7702b64df4516160c8f1725961be8f11c5812e9985dc87ab5d81f`, applied one update with0 skips, and returned identical policy loss0.012568682561163058. Raw gradient norm differed0.09683217853307724→0.0969347134232521 (+0.1058893%). Cold/reference update927.104086s; repeated update166.690126s.

All64 post-update comparisons reported model, optimizer and FP32-master differences. Across each rank's first flagged tensor: BF16 model max-absolute error ranged **7.62939453125e-6–6.103515625e-5**, momentum2.9333432394e-7–2.7947535273e-6, master8.5681676865e-8–3.1478703022e-7. Four ranks first flagged embedding weights;60 flagged a layer's input_layernorm.down_proj.weight. These are first-difference reports per component, not a maximum over every tensor. Scheduler and both RNG categories remained exact after replay. The exact backward kernel is not localized.

Coordinator-accepted finding (ACK `c015256f363232cf10cf73722e420e52`): **"backward/update numerics are not bit-repeatable on this setup (64/64 post-update mismatches from an exact start, up to6.1e-5 BF16); conversion exonerated"**. The earlier7.6e-6 round-trip discrepancy is within this observed baseline execution difference and does not identify conversion corruption. No comparison tolerance was relaxed; preserve the failed exact gates and the passing conversion/state checks together. Regional evidence is under `.../20261130-reshard-72645/native45-repeat/{failure,progress}.json`, with the stopped round-trip's `roundtrip-r2/failure.json` and successful `convert-r2/receipt.json` retained.

The user-reviewed06:25 EST decision **abandons .734**: no resume, no more reshard proofs, and no cancellation of already terminal jobs. Mix028 reached49/50 with steady reward0.642→0.644 and stopped on host OOM. Keep the R2 conversion and proof evidence. PP24 remains the default for future RL runs; .735 continues250 and .737 finishes its normal export/Micro210.

Original .726 checkpoint listing has only40/45 and `latest_ckpt_global_step.txt=45`; native45 has the completed trainer/data files and policy metadata. Registered export/eval roots are `/benfeuer/mochi-mix028-early-export-45-20261130` and `/benfeuer/mochi-mix028-early-micro210-45-20261130` (ACK c015...). The maintained policy-only export plan passes: originalPP16 geometry16×4 GB200,813GiB/node, production08a,2h; no training/optimizer resume or Hub publication. Micro210 uses the canonical coordinator, frozen prepared tasks/serving profile and the completed45 export's manifest. It cannot be submitted before export success. #91 is labeled **evaluated at step45, run stopped at49/50 on host OOM** once the result seals; until then the row records evaluation target45 and no recovery.

The original-native45 export was accepted **06:32:16.478826 EST**, sourcea734, `/benfeuer/mochi-mix028-early-export-45-20261130`; all16 policy-only tasks running with0 failures at06:33. The registered canonical Micro210 root waits for export success and its actual manifest pin; its complete operator is published and needs no new permission. No training recovery or additional proof will run.

Latest06:33 telemetry: .735 full102, latest93–102 train0.5834631874016725, mismatchKL0.0025145744996644126, length-stop0.01953125. Val100 raw **0.5054347826086957** (184/194), EMA5 **0.5129922784509384**; selected best remains75/EMA5 0.5183620781283215. At100, unseen-so-far **0.5028901734104047**,173/183; already-trained **0.5454545454545454**,11/11, history complete. Current host06:35 is566.570GiB, peak716.328, limit813, dying11; no750GiB alert and no clear policy degradation. Continue250 as directed.

.737 completed50 and its training child succeeded; final41–50 train **0.5018384848976752**, mismatchKL0.0005036296543143859, length-stop0. Val50 raw/EMA1 **0.4349663561076604**,184/194. The native50 export child started05:52:58 EST and is running; normal Micro210 follows. Hub full-step timestamps can precede receipt of late eval telemetry; the final validation log completed194/194 at05:49:30. Typed #91 now records50/exporting and the final reward window. No duplicate standalone eval is launched.


### 2026-11-30 06:55 EST — Paired validation and collapse telemetry from existing artifacts

The decision is learning efficiency on the shared validation cohort. This is a 200-row in-training subset (194 effective attempted rows), not a held-out split. `.715` has no native validation curve: Arm S `.731` supplies the 1e-5 comparator. Seven scored dumps (S50/100, L3-50, L3r50/75/100, low50) reconstruct their published means and counts exactly; source/task IDs join rows, unavailable verifier verdicts are excluded. Rewards equal normalized verifier scores for every included row. The extra L3r step-0 dump is archived as an anchor.

`extract_validation_scores.py` streams the small existing native JSONLs and retains score/identity/error metadata only. `paired_validation_analysis.py --input <metadata-directory>` produces all ten requested paired differences, plus the three L3r unseen-at-both comparisons: 10,000 percentile row-bootstrap resamples, NumPy RNG seed 20261130, B minus A. The complete L3r first-training-step map is read from the 905,709-byte native100 trainer_state.pt, not inferred from absent events; its reconstructed single-checkpoint unseen counts and scores exactly match all three published exposure strata. S/L3/low did not persist this complete exposure history, so their unseen comparison is unavailable in this extraction. Paired intervals measure row sampling, not independent training-seed or async replication; ten comparisons are unadjusted.

At50, higher3e-5 minus S1e-5 is +0.065574 with95% CI[0.010929,0.120219], n183, for both trunk and ratio arms. Low3e-6 to3e-5 improves +0.0922 to+0.0927 (CIs positive). S100 minus S50 is +0.027322[-0.021858,0.076503]; L3r75 minus50 +0.000055[-0.054536,0.049290]; L3r100 minus50 -0.021858[-0.076503,0.032787]. There is no clear additional improvement after50 in these paired intervals. Protocol differs: L3r has step0 and step25 drain, val25/EMA5; S/L3/low validate50/EMA1.

Bounded hub queries `collapse_metric_inventory.sql` and `collapse_series.sql` recover every completed update: L10 1–32, L10r1–16, L3r1–103 as06:41 EST. L10 mismatchKL rises .00929/.01107/.03025/.08338/.27651/.43792 at25–30; reward then falls .55236/.31648/.15295/.00957 at29–32. L10rKL .00603/.04528/.43359/.82840 at12–15 precedes reward .38658/.36127/.26367/.08171 at13–16. Rawgradnorm peaks2.10338/2.40577; mean staleness near collapse is2.59–2.97. L3r maximum mismatchKL across103steps .00344058. Recorded PPO clip ratio is0 throughout, a different quantity from gradient clipping. **Gradient-clipped fraction, router entropy, and per-expert load concentration are not logged as per-step scalar series.** Policy-token entropy and router-replay hit/sentinel fractions are available, but cannot substitute for router entropy/concentration. Temporal order supports, but does not establish, the movement-times-staleness off-policy hypothesis; the staleness1 arm is the requested intervention. Legal-max OOMs remain a layout finding independently of this policy degradation.

All metadata, per-row deltas, all-step CSV/JSON, query output and figure: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-paired-val-collapse/` (inventory.json has sizes/SHA256s). No new GPU jobs were used. Raw prompts/responses remain solely in the existing native eval trace roots. A new1e-4 ratio/staleness1 arm is queued pending coordinator registration and ordinary PP24 native gates; no `.734` resume or additional reshard proof.


### 2026-11-30 07:08 EST — Registered staleness-1 intervention; storage guard takes priority

Coordinator780 registers `/benfeuer/mochi-lr-1e-4-ratio-stale1-2026.11.30.738`. Recipe landed on long-loop at `bfedcba875cc75301ecfa3a6dfae2e11018c483c`, required lint and8 focused tests pass. It reuses the L10r rates (MuonH/head1e-4, ordinary Adam2.307692307692308e-5), pool731, seed20261020, initializer2100,64x8 batch, clip0.5 and50 updates; maximum rollout staleness is1 rather than3. Validation is every25, retaining L10r EMA1 and no step0; exposure history is enabled. The qualified PP24/CP4/TP1/BF16/EP4 layout allocates96 policy+80 rollout GPUs,813GiB, with max131072/98304 pinned-route guard enabled. Native composition passes, source YAML SHA415dfd57d468b6644e245b58a27c435995460d4dafb4dd6144e99bc8fbf71f2a, compiledc356ee00441e1d43b8ecdaab1b6c42096dba393d06a6d62539f248c7d5e1a5dc.

Coordinator790 explicitly selects the qualified default image867a7158 with the repaired LOCAL toolchain; do not pin old13519. This image change and PP24 vs originalL10r PP16 are operational comparison caveats alongside val25. The controlled experimental variable is staleness, but the comparison is not runtime-identical. `staleness1_738_operator.py` invokes the canonical artifact main, fresh protected-snapshot registry and one-attempt journal. It checks the zone storage guard and sample freshness immediately before submission. Early termination requires clear measured policy degradation, then best available committed export/full Micro210, no resume.

At11:43:37UTC the zone collector reports73.2/500TiB free (14.6%), below15%. Coordinator784 orders campaign-only pruning; final/best and pending inputs are protected. Unambiguous obsolete .717step25, .726step40 and Sstep50 total11.7120313656TiB; their expiry/eval/drift holds are complete and latest/best replacements were checked. Coordinator788 also authorizes `.735` native50 after its sealed eval/drift, retaining HF50, rolling/latest and best75. This adds3.904TiB; about18% is sufficient and no protected final/best/other-owner data is to be deleted just to meet20%. `.738` remains unsubmitted while deletion/collector verification runs.


### 2026-11-30 07:15 EST — Campaign intermediates pruned, final/best/pending states preserved

The authorized exact-key pruning completed at07:14:50 EST: **300 objects, 17,170,079,915,821 bytes = 15.616096712457 TiB**, all verified absent. The four prefixes were .717native25 (expired hold; final30 kept), .726native40 (pending native45 kept), S native50 (eval/drift complete; best100/final115/HF50 kept), and .735native50 (coordinator788 explicitly releases it; best75/rolling/latest/HF50 kept). Every deletion is recorded in the existing campaign/deletions.csv with URI, byte count and the reason encoded in its status. Ledger SHA256 `deb3cdd86c0554090be6d6929b2c350c298f8438ce321ebc070e2e2874ac3319`. No final/best, pending73750/72645 export input, analysis traces, S1/SFT400407, proof/r2 conversion, or other-owner objects were deleted.

Receipts, exact-key plans and journals plus ledger snapshot: `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/storage/20261130/`. These bytes are logical object deletion, not a substitute for the zone capacity measurement. [Ops collector46416835125](https://github.com/marin-community/marin/actions/runs/46416835125) was dispatched07:15; .738 remains unsubmitted until the new sample clears15%. Coordinator788 accepts approximately18% instead of deleting protected objects to force20%.


### 2026-11-30 07:18 EST — Physical quota remains below guard after verified pruning

The dispatched collector succeeded, but the fresh12:15:56UTC/07:15:56EST sample reports **72.4443161786TiB free of500 (14.4888632357%)**, versus73.2394TiB/14.6479% at11:43:37UTC. Thus the verified15.6160967125TiB logical deletion has not translated into the expected reported quota headroom. The bucket-level delta is marin-us-east-08a+0.7928154661TiB, hero-checkpoints+0.0022821201TiB, rhoarnet unchanged. The source collector reads the CoreWeave `billing:object_storage_used_bytes:total` gauge; deletion/usage-accounting lag is a hypothesis, not an established explanation. Routed GetBucketVersioning returns an empty configuration, so enabled bucket versioning is not indicated. A local observability token is unavailable; the successful workflow is the capacity authority.

**.738 remains registered, fully prepared and unsubmitted:** its guard correctly refuses below15%. No attempt.json or live root exists, and no protected final/best or unrelated objects are deleted to force a number. Coordinator received both measured result and read-only diagnosis; wake this lane after a new≥15% collector sample or an explicit revised ruling. No local poller is installed. Native45 mix028 export remains running as07:16; its canonical Micro210 is registered but cannot submit before the export succeeds. .737's normal export succeeded and its canonical Micro210 child has run since06:56:10EST. .735 full104 is healthy; host07:11 current554.226/peak716.328 of813GiB,dying0.


### 2026-11-30 07:52 EST — Sampling-scale arms queued; registered small-output qualification probes

User/coordinator803 requests ratio3e-5 sampling scales, with training roots739/740 registered by804. A is128 prompts×16 samples=2,048 trajectories/update (4×baseline512); B is256×32=8,192 (16×). Both use50 steps, .735's ordinary Adam6.923076923076923e-6, staleness3, pool731/seed20261020/init2100, clip0.5, step0/val25/EMA5 and PP24/runtime867. Prompt minibatch scales with prompt batch; microbatch remains1, preserving one optimizer update per batch. Queue is738→A→B, all held on the fresh≥15% storage guard. No scale is reduced without an explicit decision.

The native sizing guard fills24 pipeline activation slots but aliases one synthetic input. Native ppo_train instead keeps every microbatch's distinct GPU inputs resident before forward/backward; this footprint scales with the prompt×group product. The qualification therefore measures actual full512/2048/8192-input PPO updates and supplements the existing131072/98304 balanced/captured-route guard with distinct full-minibatch-sized resident-input reservations. The reservation includes five FP32 response fields (including TIS), token/position/attention/span tensors and full int16 replay-layer payloads. It is a conservative input-residency capacity test, not a replacement for actual update timing; report its reserved bytes and any OOM separately.

Source `6e120c7371660d02e88fa76d389f72727463d93a` is landed on long-loop; required lint,12 focused CPU tests and the exact probe entrypoint CPU import pass. Main modules are experiments/post_training/long_loop/sampling_scale_probe.py and sampling_scale_probe_worker.py. `sampling_scale_operator.py` in this archive preserves the one-shot Iris submission. Plans use image867,24×4GB200 trainer or20×4GB200 rollout,120CPU/813GiB/2TB per task, INTERACTIVE only,0 retries. Trainer bound6h; rollout4h. Coordinator806 `a5209c75c88e543dc28b9e11a546380f` registers both exact roots and exempts these≤64MiB/no-checkpoint probes from the storage guard. Full training remains held. Native trajectory retention and S3 Ray-log sync are disabled for the probes; local temporary state/spill is allowed. No model/data/checkpoint is written to the Mac.

Trainer starts from the initializer and uses the same retained736step17 input as the PP24 qualification, repeated for controlled footprint/timing; these are not independent generated samples or a quality result. It records first/repeated-shape timing, optimizer-warmed status, CUDA allocated/reserved peaks, sampled node GPU use/host current peaks and finite native update receipts. Optimizer state remains warmed after baseline, so later first-shape timings are not cold optimizer initialization. Full-resident max tests run after timing so a failing capacity case preserves completed measurements. The rollout probe uses the actual production curriculum/order, worker pool, admission policy and collector over the fixed five EP16 engines; each scale collects one complete admitted batch with frozen initializer weights. One-second node sampling is in-region and bounded by the job lifecycle, never a Mac poller.

Frozen config cases and SHA inventory: s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-sampling-scale/cases-1132ab2824a844df46604c579379726ac2d2ae1b4bb9ce5f3dafd0d3922f2729.json; SHA256 1132ab2824a844df46604c579379726ac2d2ae1b4bb9ce5f3dafd0d3922f2729. Probe outputs: s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-sampling-scale/{trainer,rollout}/. Both plans pass native config validation. Small prelaunch failure used a noncalendar baseline label and was fixed before any attempt; baseline config now uses immutable calendar2026.11.30.0. No probe submission has yet occurred at this entry.


### 2026-11-30 07:58 EST — Final scale-probe admission and all-rank peak preservation

Final runtime is `971da8fad966cd81013ca465693897b1d96feb76`, landed after required lint and12 focused tests. The follow-up persists all96 worker CUDA peaks independently: mesh dispatch returns only primary model/sequence ranks, so its return values alone cannot establish worst-stage memory. Batch-expansion host peaks are included; native-update versus input-preparation time are separate. The rollout report explicitly labels its one-admitted-batch scope, not a full steady-state prefetch census; configured prefetch capacity is2,048/8,192/32,768 trajectories at baseline/A/B. No qualification is claimed before the GPU results, and a completed probe can report passed=false for a capacity failure.

Strict native dry composition passes scale2 SHA `b7dabc2509b2ed4f821aa3de10214bde1eb09218bae1b521ec0884ca104349fa` and scale4 SHA `d660444ece9a07ce5b3347d7fa61ae86ed7542160349b39417dd1b13ad2ea266`, each96policy+80rollout GPUs. The exact probe module also imports under the native CPU environment. One local admission attempt lacked the named WANDB credential; it was corrected by resolving the existing campaign credential sources before rerunning; no job had been submitted.

The operator now performs a fresh conservative all-snapshot protection registry and maintained Daytona purge before the actual rollout probe, retaining every current snapshot. This affects no training/checkpoint state. Final plans are re-frozen against971 before the approved one-shot submissions. Source/config/registration are published before compute. Training738/739/740 remain held on the storage guard and scale739/740 also await their measured qualification verdicts.


### 2026-11-30 08:02 EST — Frozen probe-plan binding; native45 export completed

A pre-submission scale-probe check caught a binding defect: materialized_config generates an attempt ID, so re-rendering during submit changes the YAML hash. The operator now reuses the exact published source/config cases from its plan and checks their SHA256 before submission; no attempt file or Iris job existed when this failed. The immutable plan is preserved rather than silently uploading a different config during submit. Final runtime remains971da8fad9.

Mix028's original native45 policy-only export SUCCEEDED as07:59; the registered canonical Micro210 plan is now frozen to policy s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign/v2-mix-028/2026.11.28.726/exports/global_step_45/policy and `.marinskyrl-model-manifest.json` SHA256 `9b04b71f088ddd094ffbd9f1cd3bc3c3ffa6206d7dc923997c2be565d1e5a9c1`. Sourcea734, canonical coordinator construction/graph role, full frozen Micro210 and pinned tokenizer/profile, JUDGE alias included. Exact root `/benfeuer/mochi-mix028-early-micro210-45-20261130` was registered by coordinator747 and is ready for its one-shot submission; evaluation is at45, original run stopped49/50 on host OOM. No734 resume/proof is revived.


### 2026-11-30 08:07 EST — Old-pool decision, control dropped, authorized storage basis

Coordinator817 `a2cba09c58363a16381db9b85e233604` supersedes the proposed POLARIS re-pin/new-control family. **Keep the original731 pool for738/739/740; do not re-pin; drop unsubmitted741 and its registration.** The data-fixes lane reports that these LR runs used a lenient plain-text POLARIS runtime path, so the retained release's #12386 format gate cannot be assumed to have caused their errors. No new pool or re-pin job was launched. The queued arms remain in the old-pool study; PP24/image867 and evaluation-protocol differences remain stated comparison caveats. Original738 val25/EMA1/noanchor is preserved; A/B use735 step0/val25/EMA5.

The same user-reviewed ruling accepts the verified15.616TiB deletion basis during billing-accounting lag and orders738 submitted now, ahead of qualification-dependent739;740 follows when a training slot frees. The operator's explicit storage-authorization argument is restricted to817, rechecks the exact300 deleted keys remain absent and exact17,170,079,915,821-byte plan sum, records the raw collector value separately and requires credited headroom≥15%. It records the accepted credit as an administrative/deletion basis, not a fresh physical-capacity measurement. If the collector later remains below15% after accounting catches up, report it. This is an explicit authorized operational exception, not a silent guard removal.

Trainer-only sampling probe accepted08:02:05.953731EST on971; all24 tasks running with0 failures at08:05. It remains valid as a grader-independent retained-shape measurement. Rollout probe is still unattempted and now proceeds on the original pool under806 approval. Mix028 native45 export is sealed; its registered canonical Micro210 manifest binding is preserved above. No734 recovery/proof is revived; no741 submission.


### 2026-11-30 08:18 EST — Old-pool launches accepted; scale qualification pending

All three queued arms retain the original731 pool, with no POLARIS re-pin. Proposed741 was dropped before any submission. The reported lenient plain-text POLARIS runtime means the strict #12386 format gate cannot be presumed active. Runtime/layout and validation-protocol caveats remain; no new fixed-pool comparison family was created.

| Accepted root | Accepted EST | Frozen source | State at initial inspection |
|---|---|---|---|
| /benfeuer/mochi-lr-1e-4-ratio-stale1-2026.11.30.738 | 08:08:15.858939 | bfedcba875cc75301ecfa3a6dfae2e11018c483c | root/preflight running; no full step yet observed |
| /benfeuer/mochi-sampling-scale-trainer-20261130 | 08:02:05.953731 | 971da8fad966cd81013ca465693897b1d96feb76 | all24 tasks running,0 failures |
| /benfeuer/mochi-sampling-scale-rollout-20261130 | 08:09:12.740519 | 971da8fad966cd81013ca465693897b1d96feb76 | all20 tasks running,0 failures |
| /benfeuer/mochi-mix028-early-micro210-45-20261130 | 08:10:43.334407 | a73434a70cd94a8ee26a198e457af9fc90d335b9 | canonical coordinator accepted after export sealed |

The738 submission independently proceeded ahead of sizing. Its guard receipt records raw collector72.444316TiB/14.488863% at07:15:56 and user817's separately accepted deletion-credit basis88.060413TiB/17.612083%; the credited value is not a fresh physical-capacity reading. All300 keys were rechecked absent before submission. Keep the raw sample and explicit authorization, and flag a later below15% sample after accounting catches up. No protected checkpoint was removed to reach a target. The738 recipe remains50steps, old731pool, staleness1, val25/EMA1/no step0, qualified PP24/image867; no EMA alignment was silently applied.

A739128x16=2048 and B740256x32=8192 remain queued pending actual trainer/rollout timing and memory verdicts. Both recipe/native gates pass; no GPU qualification verdict has landed. Probes are INTERACTIVE, bounded, no checkpoint outputs. Full micro_buffer residency and all96 trainer rank peaks are measured. The rollout result covers one admitted batch and explicitly does not qualify full steady-state prefetch at2048/8192/32768 trajectories. Actual larger-scale qualification may fail; never silently reduce the scale. Probe source and final plan hashes are preserved in their submission receipts.

L3r735 reached full110 at08:08:51 EST; reward101–110 mean0.5114008928475446, latest0.4557565487132353, mismatchKL0.0015910480519298886, length-stop0.005859375. Best validation remains75. Task0 at08:14 current544.439/peak716.328/limit813GiB, anon216.969/shmem298.471GiB, dying memory cgroups0 (total dying2), below750alert. Low737 export50 succeeded and its canonical Micro210 child runs since06:56:10; no standalone duplicate. Mix028 evaluation reads sealed original45 policy manifest SHA9b04b71f088ddd094ffbd9f1cd3bc3c3ffa6206d7dc923997c2be565d1e5a9c1; record evaluated45, run stopped49/50 on host OOM. No734 resume or proof is revived. Existing paired-collapse CSV contains151 completed records (32+16+103); earlier153 was a count typo.


### 2026-11-30 08:20 EST — Rollout probe startup defect, no capacity verdict

The rollout probe failed after2m15s before engine creation or any collected rollout. Its preserved failure.json identifies BasePPOExp.validate_checkpoint_vocabulary rejecting /tmp/trainer-profile-model-metadata: the trainer-only metadata directory lacks a tokenizer, while the model-only2100 export requires the production binding to the explicitly pinned policy tokenizer. This is a probe defect, not missing sentencepiece evidence or a scale-capacity result. The trainer probe remains running(all24tasks at08:19). The failed root's single attempt is spent; no duplicate submission. A fix will use maintained per-node model/tokenizer staging and binding, retaining remote streamed weights and unchanged original pool. Proposed replacement /benfeuer/mochi-sampling-scale-rollout-r2-20261130 keeps80GB200 INTERACTIVE<=4h; register/ACK the exact new name before submitting. Training738 remains independent;739/740 stay qualification-held.


### 2026-11-30 08:27 EST — Rollout probe binding fixed; R2 registered

Fix9f552e49a196ab0c5d3a319c4d107f21146eeba3 landed on long-loop via loop-push, required lint and3 focused regressions pass; exact native CPU entrypoint import also passes. The rollout driver uses maintained prepare_policy_model/prepare_policy_tokenizer/bind_policy_tokenizer_metadata on every allocated Ray node, then uses their bound checkpoint/tokenizer paths for every scale. Remote weight streaming is preserved. The regression creates a real model-only export and tokenizer, validates their vocabulary, and checks the source export is unchanged and weights are not staged. It does not relax the failed check. Running trainer probe and .738 are unchanged.

Coordinator819 ACK0e5ff81819bb43f60b9fe127e0273c29 registers /benfeuer/mochi-sampling-scale-rollout-r2-20261130 with the original80GB200 INTERACTIVE<=4h/813GiB/64MiB report bounds. Its new one-shot operator is archived here, with distinct attempt directory/output prefix; CPU frozen plan passes on9f552e49a1. No duplicate R1. IndexPR98 had already merged ataa15; updates pushed to its old branch did not land, so a fresh index-only PR100 preserves the new launch status.


### 2026-11-30 08:31 EST — R2 accepted; canonical Nemotron contract checked from code

The registered replacement `/benfeuer/mochi-sampling-scale-rollout-r2-20261130` accepted `2026-11-30T08:28:24.290283-05:00`, exact landed source `9f552e49a196ab0c5d3a319c4d107f21146eeba3`. Its frozen case inventory and one-shot attempt/receipt are preserved in regional sampling-scale submission records; output prefix is lr-step-results/20261130-sampling-scale/rollout-r2. No duplicate R1 and no training .739/.740 submission before measured qualification. Fresh index-only PR https://github.com/marin-community/marin-logbooks/pull/100 is OPEN atd8ed40a60a, with agent-generated/agentic-lint labels, clean advisory, renderer/diff checks and validateCI passed; no review requests/merge. PR98 had merged before its later pushes. Coordinator owns terminal/hourly wakes; no local polling or automation installed.

Code/config-only Nemotron-RL-Agentic-Terminal-Pivot-v1 check (including frozen runtime cbadf313fc): `source_routes=nonagentic` only labels consumed quota populations, not execution harnesses. Converter text_request rejects advertised tools; blend_task creates TEXT/PlainText with empty actor requirements, verifier-only resources, no Harbor tag, no explicit completion_protocol. The task loader chooses default shellbox, or assistant_prefix if the input ends with an unfinished assistant; control715's task_spec limit is128 turns. With no actor machine/tools, ShellHarness._call_tools returns done after the first generated reply, and a plain-text reply also ends immediately. The next-action string is graded; its JSON commands are not executed. Harbor/installed agents require the separate Harbor-tagged path. The original conversation prefix is preserved in request.context, so many trace messages or task_complete/pending JSON can be input history rather than new model turns. Code/config alone cannot attribute a46-turn trace to an execution regression; serialized lowered task and generated-step boundaries would distinguish it. No diagnostic/analysis job was run for that question.


### 2026-11-30 08:35 EST — Second rollout binding gap fixed; R3 registration requested

R2 passed checkpoint-tokenizer validation, then failed before engines/rollouts when SourceTaskDataset received structured DictConfig source locators rather than resolved local filenames (os.path.splitext TypeError). The standard training driver resolves those inputs before BasePPOExp; the custom rollout probe had skipped that step. Preserved failure: s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/lr-step-results/20261130-sampling-scale/rollout-r2/failure.json. No capacity verdict, and standard .738 is unaffected.

Fix72444551ca2672aca762ab2323b68736ef7de626 landed via loop-push with required lint/Pyrefly and4 focused tests. It calls the maintained native resolve_rl_train_data_with_sources(kind=parquet) and apply_task_local_values. The regression loads real staged train/validation parquet through the actual native reader; exact native CPU environment also composes the real probe source into6train/1val path strings. No pool/task changes. Proposed /benfeuer/mochi-sampling-scale-rollout-r3-20261130 retains80GB200 INTERACTIVE<=4h/813GiB/64MiB report/no checkpoint bounds, distinct output/attempt directory. Registration requested; no R3 submission until ACK. Trainer971 has written its first timing entry, with no failure or qualification receipt. .739/.740 remain queued pending measured qualification, .738 already submitted; no741/734 revival. The previous R2 initial-running observation is superseded by its preserved failure.


### 2026-11-30 08:38 EST — Rollout R3 accepted; baseline trainer timing available

Coordinator830 ACKccf86887d3a183d8c308f614955d583b registered the replacement. `/benfeuer/mochi-sampling-scale-rollout-r3-20261130` accepted `2026-11-30T08:36:54.668078-05:00`, source `72444551ca2672aca762ab2323b68736ef7de626`. Published ACK-bound operator e66c36e339 preceded submission. Distinct R3 attempt/output; R1/R2 are terminal and never retried. No checkpoint/pool/runtime changes to738 or trainer971. Sampling training739/740 remains queued pending both measured qualification reports.

The trainer report now contains baseline512-trajectory PPO updates: first1242.912245117128s (optimizer not previously warmed), repeated277.3939270330593s (warmed), input expansion0.10821286961436272s. ResourceSampler's maximum across24 nodes was271.393798828125GiB for first and329.9237060546875GiB for repeated update. These are sampled per-node host peaks during the cases, not a cgroup hard-limit claim or a GPU worst-rank verdict. All-rank GPU peaks remain in per-worker records; no scale2/4/legal-max sizing qualification receipt has landed. No slowdown ratio against PP16 is claimed. Regional timing source: lr-step-results/20261130-sampling-scale/trainer/timings.json. Coordinator owns subsequent terminal/hourly wakes; no local poller.


### 2026-11-30 10:11 EST — Shape741 reserved; failed qualification and staleness run recorded

The shaped arm owner landed7cccefdd875ae112f224113d351fccac31b227a0 with12 author tests/native recipe gates. Coordinator ACKd0ad479dd591edc7266eb7dce3d6357a registers /benfeuer/mochi-lr-3e-5-ratio-shape1-2026.11.30.741. The earlier fixed-POLARIS741 control was dropped without submission; this is a new shaped-arm use of that free sequence. Old731 pool,3e-5/6.923076923076923e-6 ratio,50steps, step0/val25/EMA5, staleness3, qualified PP24/image867/813GiB; exact extra changes are all-fail-positive-advantage clamp and outcome-gated loop(max_period512,tail4096,penalty1)/nontermination(penalty1), jointly capped-1. Queue738→739→740→shape1, cap3training, fresh>=15%storage; no shape submission or queue promotion. The14:02:55UTC collector sample17.4% is historical, must refresh at launch.

Fresh10:06 inventory found .738 failed after two full updates, task0 exit137,1h43m runtime. Full2 at09:42:34.895 EST, train rewards1=.6057042568765049,2=.46974359221059114; mismatchKL .0005047552101862252/.000546987348786665; length-stop0/.00390625. This is insufficient evidence for collapse. Last preserved cgroup report654.97/813GiB,peak734.57GiB; a host kill is suspected but OOMKilled has not been independently confirmed. Expected native checkpoint root is absent, so no full-state checkpoint is available to resume. No retry or new738 root is submitted. Typed tracker now says failed/full2 rather than starting0.

Trainer qualifier failed with CUDA OOM in backward recompute:5.73GiB requested,4.34GiB free of184.30GiB, process179.95GiB/PyTorch150.14GiB. Only baseline512 updates completed (cold1242.912245s/warm277.393927s); the next sequential case was the first2048-trajectory scale2 update. Therefore A is unqualified and B was not reached;512 is the largest measured fitting batch, not an authorization to reduce either arm. No legal-max/full-minibatch receipt exists. A bounded/streamed resident-input implementation is the proposed next memory fix, pending coordinator direction; no extra GPU probe launched.

RolloutR3 passed tokenizer and dataset binding, then failed creating vLLM engines: RunAI boto3 ListObjectsV2 returned PathStyleRequestNotAllowed. The diagnostic Ray bootstrap omitted the production pre-Ray virtual-hosted S3 pin. A minimal fix reuses the maintained native pin on every task before Ray starts. An exact native CPU child-boto3 check verified virtual addressing without a network request. Proposed rollout-r4 keeps80GB200 INTERACTIVE<=4h/813GiB/64MiB/no checkpoints and requires new registration; no blind retry.

.735 continues at full122@10:02:17.568 EST; reward113–122=.5740355876854057,latest=.5454295375683439,KL=.0017072191847002929,length-stop=.068359375. Task0 at10:08 current608.370789/peak716.328491/limit813GiB,anon283.815491/shmem298.471436,dying memory cgroups0(total dying2). Below750alert, cumulative peak unchanged from08:14. Best75 unchanged. Only735 currently has a running training child;737 and mix028 are evaluation work. No other-owner jobs or persistent automation changed.


### 2026-11-30 10:14 EST — Maintained S3 bootstrap fix landed; replacement registration pending

Fix32a57b2fe6b6059d7fda3854e2e21188e90b969f landed on long-loop after the shape741 recipe. Diagnostic run_ray_probe_task now calls the existing production _pin_boto3_s3_addressing_style on every node before Ray bootstrap, so RunAI child processes inherit the CoreWeave virtual-host config. Exact native CPU child-boto3 gate confirmed addressing_style=virtual without network. Required lint/Pyrefly and4 focused tests pass. First loop-push attempt aborted because the shared local editable environment loaded an older rolloutengine from mochi-memory-recovery; setting current checkout lib/*/src before the dependency site-packages resolved the environment mismatch. No skipped check or GPU retry.

Proposed /benfeuer/mochi-sampling-scale-rollout-r4-20261130 retains80GB200 INTERACTIVE08a<=4h/813GiB/64MiB reports/no checkpoints and distinct attempt/output prefix. Operator is archived with PENDING ACK and refuses submission until coordinator registration. New CPU plan is being frozen on32a57b2fe6; no attempt/submission yet. No shape or scale training launch, no738 restart. Coordinator has the scale2 CUDA verdict,738full2/no native checkpoint, and the proposal to stream/bound micro_buffer before requalifying A/B; queue promotion or a retry needs their next ruling. Latest concise issue updates: marin#12103 comment7282618403 and logbooks#91 comment7282619093.


### 2026-11-30 10:20 EST — Approved R4, advanced shape741 and fresh stale1 restart742 accepted

Coordinator857 explicitly registered R4 and advanced shape1 ahead of blocked scale739/740. Coordinator861 registered742 as a fresh initializer restart of738, with identical config, no resume or resume-clock extension. The three accepted roots are:

| Root | Accepted EST | Frozen source |
|---|---|---|
| /benfeuer/mochi-sampling-scale-rollout-r4-20261130 | 2026-11-30T10:16:00.439123-05:00 | 32a57b2fe6b6059d7fda3854e2e21188e90b969f |
| /benfeuer/mochi-lr-3e-5-ratio-shape1-2026.11.30.741 | 2026-11-30T10:17:37.972698-05:00 | 32a57b2fe6b6059d7fda3854e2e21188e90b969f |
| /benfeuer/mochi-lr-1e-4-ratio-stale1-2026.11.30.742 | 2026-11-30T10:19:34.963801-05:00 | bfedcba875cc75301ecfa3a6dfae2e11018c483c |

Shape741 native source32a57 is a descendant of the owner recipe7cccefdd; all approved loop/nontermination/clamp fields, old pool, step0/val25/EMA5 and qualified176GPU layout pass native gates. .742 uses the EXACT original bfed source. Comparing the full compiled SkyRL dictionaries against738 yielded only13 versioned data-identity, run-name/attempt and output/checkpoint/trajectory-path differences; optimizer, seed, hyperparameters, model/data URIs, runtime and resource geometry are unchanged. It is a new50-step run, not a continuation of the two earlier updates. .738's failed/full2 row remains;742 has its own r2 tracker row.

Before each training submission, cw08a-free.sh returned87.1TiB/500=17.4%, observed14:02:55UTC; sample age remained below the90-minute guard. Each operator also rechecked raw quota>=15% and freshness immediately before its attempt. No deletion-credit exception was used. Both training native gates passed96policy+80rollout GPUs/image867/813GiB. The R4 diagnostic keeps80GB200 INTERACTIVE<=4h/813GiB/no checkpoints/64MiB reporting. Initial R4 all20tasks and shape root are running; full training steps are not yet observed. Cap reservations are735+741+742=3;739/740 remain blocked, not downsized.

Micro-buffer streaming is delegated to OpenCode owner ses_dd2fa5191ffem9pFgpSmT33UiS on benfeuer/mochi-microbuffer-streaming; the coordinator dispatched the10-line spec and the campaign sent exact measured failures/acceptance directly. That lane lands source and numerical/lifetime tests; campaign owns the next fresh registered INTERACTIVE trainer qualification. No duplicate implementation or probe is started. One-shot operators/ACKs were published before compute in43b794670b. Small native/submission receipts are in-region; no model/dataset was downloaded to the Mac, and no persistent polling was installed.
### 2026-11-30 10:41 EST — math_tir validation boot probe: all nine rows boot on the qualified task image

marin#12489 verification is complete. The nine Ultra-Blends math_tir rows that never booted in the LR-study validation pool (September task-image pin lacked skopeo/bwrap/umoci; every episode died at `TaskMachineError(FileNotFoundError: skopeo)`) now boot end-to-end on the qualified November task image `867a7158fbfa…`. Probe `math_tir_boot_probe.py` at `6ddef29a8b` reads the pinned validation pool parquet in-region (sha256 `cc5645c399e950a73688303899ff5c6cf10b01b8dec271c514b1d80427ade043`), verifies each row's literal `task_spec` bytes against its recorded `task_sha256` (the pool's own `retained_task` admission form), and boots each stored `TaskRolloutSpec`'s LOCAL machine through the campaign's exact factory construction (disk_root `/var/lib/shellbox-disk-pool`, GHCR pull credential, cgroup pool default) and the engine's `_prepare_machine` path, then runs a smoke command inside each sandbox.

`/benfeuer/mochi-val-math-tir-bootprobe-r4-20261130-cpu` (coordinator-registered, watchdog id `mochi-val-math-tir-bootprobe-r4`) succeeded in 20m17s on a GB200 ARM worker (`aarch64`, kernel `6.17.13-155-gdec5393c-coreweave-arm64`, Python 3.12.16; toolchain `bwrap` 0.12.0 / `skopeo` 1.18.0 / `umoci` 0.4.7+ds-4+b10). All 9/9 rows `state=succeeded`, `smoke_exit_code=0`, `smoke_reason=exited`, no errors; per-row prepare 342–422s (first-boot image pull dominates), total 358–438s. The arm64 manifest of the math_tir task image `fdf1637…` was exercised for the first time — production rollout workers are GB200 and every prior pull died at missing skopeo before reaching it. Three earlier attempts (R1 stale CW credential file, R2 one mistyped pin digit, R3 wrong hash form in the row tamper check) were submitter-side, fully diagnosed, and fixed before resubmission; the local dry-run of every pre-boot gate preceded R4 per the coordinator's directive. No training, no GPU compute, no model, no grading, no checkpoint writes.

[Durable proof](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-08a%2Fmarin%2Fusers%2Fbenfeuer%2Fmochi-rl-data-campaign%2Fmath-tir-boot-probe%2F20261130%2Fbootprobe-r4-outputs.tar.zst), `s3://marin-us-east-08a/marin/users/benfeuer/mochi-rl-data-campaign/math-tir-boot-probe/20261130/bootprobe-r4-outputs.tar.zst`, SHA256 `af03350e78024cdffd3bacfe85b6e2264b43efaf670b515217c66fc617eb5c7d` (1382 bytes). Task-output archive: `s3://marin-us-east-08a/tmp/ttl=7d/iris/task-outputs/benfeuer/mochi-val-math-tir-bootprobe-r4-20261130-cpu/0/ad487b86790ba491/outputs.tar.zst`.
