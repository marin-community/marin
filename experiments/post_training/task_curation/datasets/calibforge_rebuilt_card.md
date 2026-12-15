---
license: other
pretty_name: CalibForge V1 rebuilt (TaskCompendium)
tags:
- agentic
- reinforcement-learning
- taskcompendium
- calibforge
task_categories:
- text-generation
language:
- en
---

# CalibForge V1, rebuilt for a bounded snapshot budget

TaskCompendium-format rebuild of the CalibForge V1 cohort, published so the RL data
Atlas points at a converted artifact rather than at the deprecated native release.

> **Private pending release.** This repository is private. It is used for training and
> auditability within Marin and is not a public dataset release; do not cite it as one.

> **Research artifact.** These tasks are training data for reinforcement learning on
> software agents. They are not a benchmark, they carry no leaderboard, and their
> graders are the original tasks' own verifiers, not a reviewed specification. Scores
> produced from them are not comparable across sources or over time.

## Provenance

| Field | Value |
| --- | --- |
| Upstream source | CalibForge V1, `smartie-continuation-20261016/calibforge` |
| Upstream revision | `6a6429ccba098e11ea9f6297a70cb43a34670c0f` |
| Decontamination | curated exclusion list from #10832 (115 tasks) |
| Rebuild code | `experiments/post_training/task_curation/calibforge_rebuild.py` |
| Format | TaskCompendium task specs (one row per task) |

The upstream cohort names its own prebuilt registry image in every task's `task.toml`,
so a run provisions 2,205 snapshots. This rebuild lowers each task onto a fixed,
digest-pinned base set and stages its fixtures through the task resources and
`environment_requirements.setup_commands` that the rollout runner executes.

Every task's own instruction, fixture bytes, file modes and verifier are preserved. The
rebuild changes the environment and the staging mechanism, not the task.

## Cohort

| Outcome | Count |
| --- | --- |
| Rebuilt and admitted | 1,299 |
| Deferred | 732 |
| Excluded by the decontamination list | 115 |
| Excluded because its own setup fails | 1 |
| Excluded because its verifier fails or grades correct work at zero | 57 |
| Excluded because its untouched workspace already grades 1.0 | 1 |

**Twelve** distinct snapshot identities: one shared offline bake per digest-pinned
base, four uvx warm-batch images for the ubuntu base (its 62 warm tool environments
would exceed the provider's snapshot cap in a single image), and one dedicated image
for the tb2 task whose graded interpreter needs torch. Every task on a base runs that
base's single image build, which unions the grade-time needs of the base's graders;
each uvx task rides the warm-batch image holding its tool environments (see
Qualification).

### Deferred tasks, by reason

| Reason | Count |
| --- | --- |
| Unsupported `RUN` step | 609 |
| Multi-stage pipeline | 49 |
| Environment variables the lowering cannot express | 18 |
| Grade-time downloads no offline bake can serve | 18 |
| Machine shape larger than 2 CPU / 4 GiB / 10 GiB | 17 |
| Dynamic `COPY` source | 8 |
| Unsupported `COPY` flags | 6 |
| Grade-time pins that conflict on the shared interpreter | 3 |
| Heredoc | 2 |
| Unsupported instruction | 1 |
| Missing source file | 1 |

Within the unsupported `RUN` steps: `python3` invocations 218, verifier-interpreter
references 76, `uv` 40, `gcc` 32, `useradd` 24, `cd` 23, `chown` 22, `python` 18,
`make` 18, `bash` 17, and others. A step the lowering cannot express defers the task
instead of approximating it, because running a task in an environment other than the
one it specifies is not admissible. The grade-time-download deferrals name the exact
download (`requires_offline_bake_support:…`): an offline bake can pre-run only
downloads it can parse, and a grader whose verifier fetches something unparsed would
silently reach the network at grade time.

### Excluded tasks

| Task | Reason |
| --- | --- |
| `contrastive_solver/software-engineering_20260507_093408_007` | `setup_failure: segfault during pip install, reproducible at 1 worker` |
| `contrastive_solver/mathematics_20260507_170244_001` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `contrastive_solver/model-training_20260604_144210_001` | `verifier_failure: tests crash at collection, no module named torch` |
| `contrastive_solver/software-engineering_20260603_181444_011` | `verifier_failure: tests crash at collection, no module named table_format` |
| `contrastive_solver/system-administration_20260420_020307_002` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `contrastive_solver/system-administration_20260606_172554_003` | `verifier_failure: verifier base ships no Python interpreter for pytest` |
| `contrastive_solver/system-administration_20260610_111702_001` | `verifier_failure: verifier base ships no Python interpreter for pytest` |
| `contrastive_solver/software-engineering_20260509_154924_024` | `verifier_failure: the archive verifier runs past its own declared 600 s timeout` |
| `multi_solver/software-engineering_20260416_020953_023` | `verifier_failure: the archive verifier runs past its own declared 600 s timeout` |
| `contrastive_solver/system-administration_20260604_194036_001` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `contrastive_solver/data-processing_20260503_182123_004` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `contrastive_solver/security_20260510_062946_005` | `verifier_failure: a source-text regex matches the docstring and requires the variable names expected_sig and signature_header, which the prompt does not state` |
| `contrastive_solver/system-administration_20260604_003113_009` | `verifier_failure: the test fails on the /lib/ substring of ldd output, so only a statically linked binary passes and the prompt does not ask for one` |
| `multi_solver/software-engineering_20260413_174325_011` | `verifier_failure: the test requires the cursor at (0, 0) on alternate-buffer entry, which the prompt does not state` |
| `contrastive_solver/software-engineering_20260606_172554_011` | `verifier_failure: the prompt says to reject unsafe archive members but the test requires extract() to raise` |
| `contrastive_solver/debugging_20260604_193056_003` | `verifier_failure: the reference vector (b'\x81\x02', -256) contradicts the task's own zigzag varint, which decodes 81 02 to -129, so passing requires a hard-coded special case` |
| `contrastive_solver/data-science_20260606_153537_006` | `verifier_failure: the test reads total revenue from column 1 while the prompt fixes no column order, so the specified platform,total_orders,total_revenue layout scores 0` |
| `contrastive_solver/software-engineering_20260508_161717_003` | `verifier_failure: the tests require that a resource returns to the pool after a user exception, a rule the prompt does not state` |
| `multi_solver/file-operations_20260414_211453_004` | `verifier_failure: the test requires dropping a fix when its GPRMC sentence is malformed while the GPGGA sentence at the same time is valid, a rule the prompt does not give` |
| `contrastive_solver/system-administration_20260611_210349_004` | `verifier_failure: borderline, the test requires ServerSoftware=RetroMuseum/1.0 on one caps.txt line while the prompt gives no caps.txt format and the model split the pair across the two stock keys` |
| `multi_solver/software-engineering_20260416_020953_009` | `pre_solved: the untouched workspace already grades 1.0` |
| `contrastive_solver/software-engineering_20260508_045920_021` | `verifier_failure: the prompt says applying ! to a number raises TypeError, but the tests use numbers as truth values, so the stated rule fails 8 of the arithmetic cases` |
| `contrastive_solver/software-engineering_20260604_193356_013` | `verifier_failure: the prompt names the system grep -E as the correctness reference (grep -c with no match exits 1), but the test demands exit 0` |
| `multi_solver/data-processing_20260416_184513_001` | `verifier_failure: the test sorts timestamps as text, so the chronologically correct order scores 0` |
| `contrastive_solver/scientific-computing_20260424_090344_005` | `verifier_failure: the test wants more than 50 output time points and a point near t = 100, while the prompt asks only for t = 0 to 500 with under 2,500 function evaluations` |
| `contrastive_solver/software-engineering_20260604_003113_003` | `verifier_failure: the prompt names the system timeout as the reference, but the test demands returncode 138 for SIGUSR1 while a faithful timeout re-raises the signal (the reference program scores -10 under subprocess); the tb2 base also ships no gcc or make, which the instruction requires` |
| `contrastive_solver/system-administration_20260604_002443_005` | `verifier_failure: the instruction requires configuring SSSD but the recipe installs only slapd ldap-utils openssl, the base ships no sssd, and the offline policy denies the apt install the solve needs; the audited rollout graded 1 only through the Daytona gateway proxy` |
| `multi_solver/software-engineering_20260418_190236_012` | `verifier_failure: the test greps server.py for 'time.sleep(' (docstring lines included), so the correct asyncio.to_thread fix scores 0 and the prompt never states the source-text rule` |
| `contrastive_solver/data-science_20260606_172606_005` | `verifier_failure: borderline, the golden has 6927.11 for the exact 13 × 2804.50 × 0.19 = 6927.115 (binary-float formatting) while decimal half-up, the natural reading of the README's "2 decimal places", gives 6927.12; the rounding mode is unstated` |
| `contrastive_solver/software-engineering_20260605_015435_006` | `verifier_failure: the instruction says to install gcc/make first, but the tb2 base ships neither (reproduced offline) and the recipe stages no toolchain, so the stated solve needs network; only a hand-written stand-in binary graded 1` |
| `contrastive_solver/software-engineering_20260510_005520_016` | `verifier_failure: the recipe deletes /usr/lib/x86_64-linux-gnu/libz.a after installing zlib1g-dev, so the static zlib the BUILD_STATIC link needs must be rebuilt from sources the recipe does not stage; only a hand-written zlib graded 1` |
| `contrastive_solver/software-engineering_20260617_104707_018` | `verifier_failure: building the C extension needs gcc and setuptools, and the tb2 base ships neither (reproduced offline), so the stated python3 setup.py build_ext solve needs network` |
| `contrastive_solver/security_20260613_152233_005` | `verifier_failure: the prompt defines /app/findings.txt as the decrypted contents of all messages you were able to recover, but the test requires the secure admin_portal key's could-not-decrypt note in that same file in the key: message format; where the secure-key note goes is unstated, and the correct-work rollout wrote it to analysis_summary.txt` |
| `contrastive_solver/software-engineering_20260604_004411_001` | `verifier_failure: the instruction requires building the URL parser with Ragel, and the tb2 base ships no ragel, gcc or make (reproduced offline), so the stated solve needs network; the passing rollout hand-wrote an x86-64 ELF writer` |
| `multi_solver/software-engineering_20260413_174325_020` | `verifier_failure: the instruction requires bcrypt password hashing, and the python:3.13-slim base ships no flask, bcrypt or jwt (reproduced offline) with the network denied, so the stated solve needs network; the passing rollout reimplemented bcrypt via ctypes` |
| `contrastive_solver/software-engineering_20260610_112157_020` | `verifier_failure: the grader's dependency venv on the published release ships no pip or setuptools, so the test's [sys.executable, -m, pip, install, .] cannot pass; the venv fix rides the next rebuild, and the task returns when a rebuild re-qualifies it` |
| `multi_solver/data-processing_20260414_211532_004` | `verifier_failure: the test asserts errors.json reports 26 total lines while the staged events.jsonl fixture has 25, so the correct count fails and only a miscounting program passes` |
| `contrastive_solver/software-engineering_20260606_153537_011` | `verifier_failure: the test requires the supervisor's reported state in lowercase ('running', 'starting') while the prompt's get_status spec defines no state values` |
| `contrastive_solver/system-administration_20260612_191200_001` | `verifier_failure: the test curls https://example.com and asserts the fetched page content at grade time, which the offline grading policy denies, and the prompt never mentions example.com` |
| `multi_solver/data-science_20260604_002443_003` | `verifier_failure: the task's setup installs python3-numpy for the agent, but the rebuilt tb2 machine's agent python3 is the bare managed CPython 3.13, which cannot see distro apt packages; excluded until the grader-interpreter rebuild retargets the agent interpreter and re-qualifies the row` |
| `contrastive_solver/scientific-computing_20260604_002443_004` | `verifier_failure: the task's setup installs python3-rdkit for the agent, but the rebuilt tb2 machine's agent python3 is the bare managed CPython 3.13, which cannot see distro apt packages; excluded until the grader-interpreter rebuild retargets the agent interpreter and re-qualifies the row` |
| `multi_solver/software-engineering_20260416_172928_007` | `verifier_failure: the grader's hidden tests run venv pip install -e /app/dataproc-lib and pip install build at grade time, which need the network the offline policy denies, and unzip, which the image does not ship; the correct fix graded 0 across all 13 hidden tests` |
| `contrastive_solver/software-engineering_20260617_210354_014` | `verifier_failure: the test asserts 'On branch main' while the prompt never names the branch and git init in the image yields master` |
| `contrastive_solver/software-engineering_20260610_111702_022` | `verifier_failure: the manifest path and schema are hidden from the prompt, so the correct backup layout fails (3 entries vs 7 expected, KeyError on large.bin)` |
| `contrastive_solver/software-engineering_20260611_205750_011` | `verifier_failure: the test rejects the correct exit 2 for a missing Buildfile by asserting 'No such file' not in stderr` |
| `contrastive_solver/data-science_20260604_002443_008` | `verifier_failure: the prompt says to train a classification model with no model type, and the test compares the metrics to a hidden reference (pr_auc mismatch)` |
| `contrastive_solver/file-operations_20260508_045800_004` | `verifier_failure: the duplicate check rounds coordinates and flags a correct interpolated point as a duplicate consecutive point` |
| `contrastive_solver/scientific-computing_20260613_152233_007` | `verifier_failure: 96 q-vectors are equally closest to q = 2.0 with S from 0.2355 to 1.2303 and the test demands S approximately 0.80 without any tie-break rule` |
| `contrastive_solver/software-engineering_20260606_172606_018` | `verifier_failure: the prompt's log format shows [TIMESTAMP] [SEVERITY] MESSAGE while the test requires bracketless entries` |
| `contrastive_solver/software-engineering_20260607_104421_012` | `verifier_failure: the test requires that # or ; starts a comment only after whitespace, a rule the prompt does not state` |
| `contrastive_solver/security_20260617_104707_007` | `verifier_failure: the test requires path and traversal on the same attack-vector line while the correct report wrote Directory Traversal` |
| `contrastive_solver/software-engineering_20260604_003814_005` | `verifier_failure: the grader reads the interpreter's output with text=True and crashes on the expected 0xff output byte (UnicodeDecodeError) before any assertion` |
| `multi_solver/system-administration_20260417_112147_007` | `verifier_failure: the test comment says the backend could be on 8000 or 8080 and the app config says 8080, but the test demands port 8000` |
| `contrastive_solver/software-engineering_20260604_194036_005` | `verifier_failure: the duplicate-key rule is hidden behind 'see tests', which the agent cannot see, so the correct deletion leaves 5 records where 6 are expected` |
| `contrastive_solver/system-administration_20260601_053159_003` | `verifier_failure: the prompt says one line per alert while the test requires the whole webhook body to carry an alerts key` |
| `contrastive_solver/system-administration_20260509_205636_002` | `verifier_failure: the test demands the backup secrets at /etc/rsyncd.secrets while the fixture config and setup use /etc/rsync.secrets and the prompt names no path` |
| `contrastive_solver/software-engineering_20260615_143301_024` | `verifier_failure: the test comment states a header-overhead layout rule the prompt and the buddy_alloc.h header do not state, so the correct 8 x 64-byte pool layout fails` |
| `multi_solver/debugging_20260416_184513_001` | `verifier_failure: the task makes TA-Lib work with numpy 2.2.0, but the image ships no TA-Lib and the pip install needs the index, so no offline solution exists without reimplementing talib` |
| `contrastive_solver/data-science_20260604_193056_008` | `verifier_failure: the prompt's numpy, pandas, shapely and pyproj are visible only to the distro python the setup installs, while the rebuilt tb2 machine's agent python3 is the bare managed CPython 3.13; excluded until the grader-interpreter rebuild retargets the agent interpreter and re-qualifies the row` |

Rows 12 through 20 come from a GLM-5.3 rollout audit of the previous release, rows 22
through 25 from a 30-row audit of this release, and rows 26 through 59 from the round-13
through round-23 audits that followed (each confirmed against the archived verifier,
the
task's own instruction, or an offline repro of the pinned base image; the git-ownership,
venv-preference and ELF-linker findings are kept for insufficient evidence of
impossibility, the two HAProxy-from-source tasks stay in because neither could be
tied specifically to the audited row, the venv-pip row and the two interpreter-mismatch
rows return at the next rebuilds — see the release README for
why the evidence was insufficient): correct work graded 0 because of a
requirement the task text never states, one reference vector that contradicts the
task's own protocol, one test whose truth-value rule contradicts the prompt's
stated error handling, one test that grades through the network the offline policy
denies, one grader path the prompt does not name, and solves that need the network the offline policy denies. A
spec must fully describe the graded behavior, so these rows leave the cohort.

## Qualification

The cohort ships no oracle solutions, so execution is qualified without one:

- **Payload preservation** — every file the native recipe copies appears in the
  rebuilt setup payload with identical bytes and mode.
- **Setup execution** — each task's own recipe runs at start time: the rebuilt task
  keeps the recipe's own apt and pip installs in its `setup_commands`, exactly as the
  native task ran them (with network), and stages its fixtures through the task
  resources. The shared bake serves only grade-time needs, so one task's recipe pins
  can never poison another task's interpreter.
- **Offline grading** — each base's image build executes every grade-time download
  its graders declare: the apt packages, the astral uv bootstrap, the pip packages of
  the system interpreter, and the warmed uvx tool environments (an in-region
  validation showed a warmed uvx environment reruns its exact command with machine
  network denied, and that a cold one fails). Bases whose graders warm more tool
  environments than one image can carry split them into warm-batch images; a base
  with more warm environments than the shared bake may carry chains them into one
  `RUN` per batch image, and each uvx task's spec carries its batch's build. The five
  tb2 tasks whose tests need packages beyond the verifier base get dedicated venvs in
  the same image; their graders point at the venv's python. Grade-time `uvx`
  invocations are rewritten to `uvx --offline`: uv revalidates stale PyPI index
  responses (their freshness TTL is minutes), so an online uv would reach the network
  during grading even with a warm cache — measured in-region: 7 of 10 sampled uvx
  tasks graded offline before the rewrite, and every later machine failed. Grading
  runs with machine network denied, matching the Stage 6 controls, and fails closed
  when a grader still needs the network.
- **Verifier liveness** — `verify_empty_submissions` provisions each sampled task's
  `AgentMachine`, stages its resources, runs `setup_commands`, and grades the untouched
  machine in place via `grade_empty_in_agent_machine`, requiring exit code 0, reward
  below 1.0, and a positive CTRF executed-test count, with machine network denied.
  The offline run samples every snapshot identity that can grade offline: 37 tasks
  across the six images whose tasks need no start-time network (the other images ride
  only tasks whose recipe installs dependencies in its start-time setup, which needs
  the rollout's network; their graders share the same offline rewrite, so their
  offline property is verified by construction and by the sampled tasks on sibling
  images). This release only removes audited defect rows from 2026.12.14.1 — no
  environment or staging change — so that qualification evidence carries over to the
  remaining rows, and the twelve snapshot identities are unchanged.
- **Grader isolation** — on the tb2 verifier base the machine PATH drops
  `/opt/verifier/bin` and each task's setup makes the verifier tree read-only behind a
  private copy of the verifier environment (the task's dependency venv when it has
  one) that the agent's python3 resolves to, so the agent's PATH-driven installs and
  `ensurepip` mutate the copy, not the interpreter the grader runs. This closes the
  accidental vector the rollouts observed; an agent running as root can still reach
  the grader's interpreter, and a private grader interpreter (also on the Debian and
  python bases, where the grader runs on the shared system python) is queued for the
  next rebuild. An in-region probe confirmed the tb2 base ships no
  system Python and resolves `python3` into the verifier's interpreter tree, which is
  why the isolation copies it.

## License

The upstream CalibForge V1 tasks carry their own license and terms; this rebuild
inherits them and adds no new grant. Consult the upstream release at the pinned
revision before redistribution or commercial use. The rebuild code is Apache-2.0, as
with the rest of this repository.

## Contents

`tasks.parquet` holds one row per admitted task: `task_spec` (the TaskCompendium spec
the rollout consumes) and `task_sha256`. Each spec carries the instruction as its
context, the fixtures as `all` resources, and `environment_requirements.docker_build`:
the image the task rides — its base's shared offline bake, or the warm-batch image
holding its uvx tool environments — whose Dockerfile executes that image's grade-time
downloads, plus `environment_requirements.setup_commands` that stage the fixtures.

Graders run in place in the agent's machine (`placement=AgentMachine()`,
`answer_type=WORKSPACE_STATE`, `importer_revision="6"`) so system-state deliverables
outside the working directory remain visible to the verifier. Each task's archived
`test.sh` is staged as `/tests/test.source.sh`, byte-identical except where the
lowering rewrites it: the grader's interpreter path points at its dependency venv,
and every `uvx` invocation is pinned to the offline cache. The `/tests/test.sh`
wrapper puts the verifier's interpreter back on the grader PATH, preserves exit
status, writes `/logs/verifier/reward.json` with the numeric reward and its CTRF
executed-test total whenever the first line of `/logs/verifier/reward.txt` is a
single number, and emits the trailing 12 KiB of verifier stdout.
