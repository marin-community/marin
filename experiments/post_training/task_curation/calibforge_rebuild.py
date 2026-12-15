# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild CalibForge V1 as a snapshot-safe cohort.

The native cohort bakes per-task data and dependencies into 2,181 distinct
build contexts. The rebuild lowers every decontaminated task onto a small
fixed set of base images, moving the task's files and dependency installs
into a setup script that runs at sandbox start — so a whole cohort needs a
handful of snapshots instead of one per task. Tasks whose archived verifier
downloads anything at grade time (curl/uv bootstraps, pip installs, uvx tool
environments) instead bake those downloads into their image build — one
shared build per base for the uvx graders — because qualification and the
Stage 6 controls deny machine network at grade time, and grading must work
offline. Anything the fixed bases cannot serve is deferred with an explicit
reason, never silently altered.

On the tb2 verifier base the rebuild also shields the grader from the agent's
accidental installs: the machine PATH drops /opt/verifier/bin and the setup
script makes the verifier tree read-only behind a private copy of the managed
interpreter that the agent's python3 resolves to. This closes the PATH-driven
vector the rollouts observed; an agent running as root can still change the
grader's interpreter.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import re
import shlex
import tarfile
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq
import tomlkit
from harbor_config.models.task.config import EnvironmentConfig
from shellbox.image import DockerBuildContext, InlineFile, TaskResource
from shellbox.machine import CommandSemantics
from taskcompendium.importers.harbor.package import PACKAGE_REWARD
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from tomlkit.items import Table

from experiments.post_training.task_curation.calibforge_fixtures import (
    FIXTURE_ARCHIVE,
    SETUP_ROOT,
    SETUP_SCRIPT,
    SETUP_SCRIPT_PREAMBLE,
    SHELL_METACHARACTERS,
    copy_commands,
    copy_target,
    fixture_generator,
    setup_script_name,
    teardown_commands,
)
from experiments.post_training.task_curation.environment import dockerfile_lines
from experiments.post_training.task_curation.environment_fidelity import (
    DEFAULT_WORKDIR,
    ENVIRONMENT_DOCKERFILE,
    ENVIRONMENT_PREFIX,
    PINNED_BASES,
    dynamic_copy_error,
)
from experiments.post_training.task_curation.lowered_envelope import (
    LOWERED_TASK_SPEC_COLUMN,
    LoweredSpec,
    MachineShape,
)
from experiments.post_training.task_curation.task_tars import iter_task_payloads, open_task_tar

REBUILT = "rebuilt_pending_oracle_and_admission"
DEFERRED = "deferred"
EXCLUDED_DECONTAMINATION = "excluded_decontamination"
EXCLUDED_SETUP_FAILURE = "excluded_setup_failure"
EXCLUDED_VERIFIER_FAILURE = "excluded_verifier_failure"
EXCLUDED_PRE_SOLVED = "excluded_pre_solved"


NORMALIZED_CPUS = 2
NORMALIZED_MEMORY_MB = 4096
NORMALIZED_STORAGE_MB = 10240
"""One machine shape for the rebuilt cohort.

Snapshot identity includes the resource shape, so leaving each task's declared
shape in place multiplies the cohort's snapshots by every distinct size. Tasks
that need more than this shape are deferred rather than silently shrunk."""

UVX_BATCH_WARMS = 24
"""Warm tool environments per batch image; one chained RUN stores the interpreter once."""
SHARED_UVX_WARMS = 24
"""Warm tool environments a shared bake may carry before they split into batch images."""


SETUP_FAILURES = {
    # Exercised through the lowered spec's own setup command in its base image: the
    # package install segfaults reproducibly at one worker, so the task never reaches
    # a workspace a verifier could grade.
    "contrastive_solver/software-engineering_20260507_093408_007": (
        "setup_failure: segfault during pip install, reproducible at 1 worker"
    ),
}
"""Tasks excluded from the cohort because their own setup does not complete."""

VERIFIER_FAILURES = {
    "contrastive_solver/mathematics_20260507_170244_001": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
    "contrastive_solver/model-training_20260604_144210_001": (
        "verifier_failure: tests crash at collection, no module named torch"
    ),
    "contrastive_solver/software-engineering_20260603_181444_011": (
        "verifier_failure: tests crash at collection, no module named table_format"
    ),
    "contrastive_solver/system-administration_20260420_020307_002": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
    "contrastive_solver/system-administration_20260606_172554_003": (
        "verifier_failure: verifier base ships no Python interpreter for pytest"
    ),
    "contrastive_solver/system-administration_20260610_111702_001": (
        "verifier_failure: verifier base ships no Python interpreter for pytest"
    ),
    "contrastive_solver/software-engineering_20260509_154924_024": (
        "verifier_failure: the archive verifier runs past its own declared 600 s timeout"
    ),
    "multi_solver/software-engineering_20260416_020953_023": (
        "verifier_failure: the archive verifier runs past its own declared 600 s timeout"
    ),
    "contrastive_solver/system-administration_20260604_194036_001": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
    "contrastive_solver/data-processing_20260503_182123_004": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
    "contrastive_solver/security_20260510_062946_005": (
        "verifier_failure: a source-text regex matches the docstring and requires the variable "
        "names expected_sig and signature_header, which the prompt does not state"
    ),
    "contrastive_solver/system-administration_20260604_003113_009": (
        "verifier_failure: the test fails on the /lib/ substring of ldd output, so only a "
        "statically linked binary passes and the prompt does not ask for one"
    ),
    "multi_solver/software-engineering_20260413_174325_011": (
        "verifier_failure: the test requires the cursor at (0, 0) on alternate-buffer entry, "
        "which the prompt does not state"
    ),
    "contrastive_solver/software-engineering_20260606_172554_011": (
        "verifier_failure: the prompt says to reject unsafe archive members but the test " "requires extract() to raise"
    ),
    "contrastive_solver/debugging_20260604_193056_003": (
        "verifier_failure: the reference vector (b'\\x81\\x02', -256) contradicts the task's own "
        "zigzag varint, which decodes 81 02 to -129, so passing requires a hard-coded special case"
    ),
    "contrastive_solver/data-science_20260606_153537_006": (
        "verifier_failure: the test reads total revenue from column 1 while the prompt fixes no "
        "column order, so the specified platform,total_orders,total_revenue layout scores 0"
    ),
    "contrastive_solver/software-engineering_20260508_161717_003": (
        "verifier_failure: the tests require that a resource returns to the pool after a user "
        "exception, a rule the prompt does not state"
    ),
    "multi_solver/file-operations_20260414_211453_004": (
        "verifier_failure: the test requires dropping a fix when its GPRMC sentence is malformed "
        "while the GPGGA sentence at the same time is valid, a rule the prompt does not give"
    ),
    "contrastive_solver/system-administration_20260611_210349_004": (
        "verifier_failure: borderline, the test requires ServerSoftware=RetroMuseum/1.0 on one "
        "caps.txt line while the prompt gives no caps.txt format and the model split the pair "
        "across the two stock keys"
    ),
    "contrastive_solver/software-engineering_20260508_045920_021": (
        "verifier_failure: the prompt says applying ! to a number raises TypeError, but the tests "
        'use numbers as truth values (evaluate("!5") == 0.0, evaluate("5 && 3") == 1.0), so the '
        "stated rule fails 8 of the arithmetic cases"
    ),
    "contrastive_solver/software-engineering_20260604_193356_013": (
        "verifier_failure: the prompt names the system grep -E as the correctness reference, and "
        "grep -c with no match exits 1, but test_count_flag_no_matches demands exit 0"
    ),
    "multi_solver/data-processing_20260416_184513_001": (
        "verifier_failure: the test sorts timestamps as text ('2025-01-15T10:23:17Z' != "
        "'2025-01-15T10:23:17.111Z'), so the chronologically correct order scores 0"
    ),
    "contrastive_solver/scientific-computing_20260424_090344_005": (
        "verifier_failure: the test wants more than 50 output time points and a point near "
        "t = 100, while the prompt asks only for t = 0 to 500 with under 2,500 function evaluations"
    ),
    "contrastive_solver/software-engineering_20260604_003113_003": (
        "verifier_failure: the prompt says to emulate the standard timeout and names it as the "
        "reference, but test_command_killed_by_signal_exit_status demands returncode 138 for "
        "SIGUSR1 while a faithful timeout re-raises the signal (the reference program scores -10 "
        "under subprocess); the tb2 base also ships no gcc or make, which the instruction requires "
        "(rollout audit round 13)"
    ),
    "contrastive_solver/system-administration_20260604_002443_005": (
        "verifier_failure: the instruction requires configuring SSSD but the recipe installs only "
        "slapd ldap-utils openssl, the base ships no sssd, and the offline policy denies the apt "
        "install the solve needs; the audited rollout graded 1 only through the Daytona gateway "
        "proxy (rollout audit round 13, proxy repro on #13361)"
    ),
    "multi_solver/software-engineering_20260418_190236_012": (
        "verifier_failure: test_no_blocking_code_in_async_context greps server.py for 'time.sleep(' "
        "(docstring lines included), so the correct asyncio.to_thread fix scores 0 and the prompt "
        "never states the source-text rule (rollout audit round 15)"
    ),
    "contrastive_solver/data-science_20260606_172606_005": (
        "verifier_failure: borderline, test_match_golden compares CSV strings and the golden has "
        "6927.11 for the exact 13 * 2804.50 * 0.19 = 6927.115 (binary-float formatting), while "
        "decimal half-up, the natural reading of the README's '2 decimal places', gives 6927.12; "
        "the rounding mode is unstated (rollout audit round 15)"
    ),
    "contrastive_solver/software-engineering_20260605_015435_006": (
        "verifier_failure: the instruction says to install gcc/make first, but the tb2 base ships "
        "neither (reproduced offline) and the recipe stages no toolchain, so the stated solve needs "
        "network; only a hand-written stand-in binary graded 1 (rollout audit round 15)"
    ),
    "contrastive_solver/software-engineering_20260510_005520_016": (
        "verifier_failure: the recipe deletes /usr/lib/x86_64-linux-gnu/libz.a after installing "
        "zlib1g-dev, so the static zlib the BUILD_STATIC link needs must be rebuilt from sources "
        "the recipe does not stage; only a hand-written zlib graded 1 (rollout audit round 15)"
    ),
    "contrastive_solver/software-engineering_20260617_104707_018": (
        "verifier_failure: building the C extension needs gcc and setuptools, and the tb2 base "
        "ships neither (reproduced offline), so the stated python3 setup.py build_ext solve needs "
        "network (rollout audit round 15)"
    ),
    "contrastive_solver/security_20260613_152233_005": (
        "verifier_failure: the prompt defines /app/findings.txt as the decrypted contents of all "
        "messages you were able to recover, but test_admin_portal_not_decrypted requires the "
        "secure admin_portal key's could-not-decrypt note in that same file in the key: message "
        "format; where the secure-key note goes is unstated, and the correct-work rollout wrote "
        "it to analysis_summary.txt (rollout audit round 17)"
    ),
    "contrastive_solver/software-engineering_20260604_004411_001": (
        "verifier_failure: the instruction requires building the URL parser with Ragel, and the "
        "tb2 base ships no ragel, gcc or make (reproduced offline), so the stated solve needs "
        "network; the passing rollout hand-wrote an x86-64 ELF writer (rollout audit round 17)"
    ),
    "multi_solver/software-engineering_20260413_174325_020": (
        "verifier_failure: the instruction requires bcrypt password hashing, and the "
        "python:3.13-slim base ships no flask, bcrypt or jwt (reproduced offline) with the "
        "network denied, so the stated solve needs network; the passing rollout reimplemented "
        "bcrypt via ctypes (rollout audit round 17)"
    ),
    "contrastive_solver/software-engineering_20260610_112157_020": (
        "verifier_failure: the grader's dependency venv on the published release ships no pip or "
        "setuptools, so the test's [sys.executable, -m, pip, install, .] cannot pass; the venv "
        "fix (seeded pip, pinned setuptools and wheel, a no-build-isolation pip.conf) rides the "
        "next rebuild, and the task returns when a rebuild re-qualifies it (rollout audit round 17)"
    ),
    "multi_solver/data-processing_20260414_211532_004": (
        "verifier_failure: the test asserts errors.json reports 26 total lines while the staged "
        "events.jsonl fixture has 25, so the correct count fails and only a miscounting program "
        "passes (rollout audit round 19)"
    ),
    "contrastive_solver/software-engineering_20260606_153537_011": (
        "verifier_failure: the test requires the supervisor's reported state in lowercase "
        "('running', 'starting') while the prompt's get_status spec defines no state values "
        "(rollout audit round 19)"
    ),
    "contrastive_solver/system-administration_20260612_191200_001": (
        "verifier_failure: the test curls https://example.com and asserts the fetched page "
        "content at grade time, which the offline grading policy denies, and the prompt never "
        "mentions example.com (rollout audit round 19)"
    ),
    "contrastive_solver/data-science_20260604_002443_003": (
        "verifier_failure: the task's setup installs python3-numpy for the agent, but the rebuilt "
        "tb2 machine's agent python3 is the bare managed CPython 3.13, which cannot see distro "
        "apt packages ('No module named numpy' in the audited rollout); excluded until the "
        "grader-interpreter rebuild retargets the agent interpreter and re-qualifies the row "
        "(rollout audit round 19)"
    ),
    "contrastive_solver/scientific-computing_20260604_002443_004": (
        "verifier_failure: the task's setup installs python3-rdkit for the agent, but the rebuilt "
        "tb2 machine's agent python3 is the bare managed CPython 3.13, which cannot see distro "
        "apt packages ('No module named rdkit' in the audited rollout); excluded until the "
        "grader-interpreter rebuild retargets the agent interpreter and re-qualifies the row "
        "(rollout audit round 19)"
    ),
    "multi_solver/software-engineering_20260416_172928_007": (
        "verifier_failure: the grader's hidden tests run venv pip install -e /app/dataproc-lib and "
        "pip install build at grade time, which need the network the offline policy denies (Errno "
        "101 fetching /simple/setuptools/), and unzip, which the image does not ship; the correct "
        "fix graded 0 across all 13 hidden tests (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/software-engineering_20260617_210354_014": (
        "verifier_failure: the test asserts 'On branch main' while the prompt never names the "
        "branch and git init in the image yields master (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/software-engineering_20260610_111702_022": (
        "verifier_failure: the manifest path and schema are hidden from the prompt, so the correct "
        "backup layout fails (3 entries vs 7 expected, KeyError on large.bin) (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/software-engineering_20260611_205750_011": (
        "verifier_failure: the test rejects the correct exit 2 for a missing Buildfile by asserting "
        "'No such file' not in stderr (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/data-science_20260604_002443_008": (
        "verifier_failure: the prompt says to train a classification model with no model type, and "
        "the test compares the metrics to a hidden reference (pr_auc mismatch) (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/file-operations_20260508_045800_004": (
        "verifier_failure: the duplicate check rounds coordinates and flags a correct interpolated "
        "point as a duplicate consecutive point (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/scientific-computing_20260613_152233_007": (
        "verifier_failure: 96 q-vectors are equally closest to q = 2.0 with S from 0.2355 to 1.2303 "
        "and the test demands S approximately 0.80 without any tie-break rule (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/software-engineering_20260606_172606_018": (
        "verifier_failure: the prompt's log format shows [TIMESTAMP] [SEVERITY] MESSAGE while the "
        "test requires bracketless entries (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/software-engineering_20260607_104421_012": (
        "verifier_failure: the test requires that # or ; starts a comment only after whitespace, a "
        "rule the prompt does not state (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/security_20260617_104707_007": (
        "verifier_failure: the test requires path and traversal on the same attack-vector line "
        "while the correct report wrote Directory Traversal (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/software-engineering_20260604_003814_005": (
        "verifier_failure: the grader reads the interpreter's output with text=True and crashes on "
        "the expected 0xff output byte (UnicodeDecodeError) before any assertion (rollout audits rounds 21-22)"
    ),
    "multi_solver/system-administration_20260417_112147_007": (
        "verifier_failure: the test comment says the backend could be on 8000 or 8080 and the app "
        "config says 8080, but the test demands port 8000 (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/software-engineering_20260604_194036_005": (
        "verifier_failure: the duplicate-key rule is hidden behind 'see tests', which the agent "
        "cannot see, so the correct deletion leaves 5 records where 6 are expected (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/system-administration_20260601_053159_003": (
        "verifier_failure: the prompt says one line per alert while the test requires the whole "
        "webhook body to carry an alerts key (rollout audits rounds 21-22)"
    ),
    "contrastive_solver/system-administration_20260509_205636_002": (
        "verifier_failure: the test demands the backup secrets at /etc/rsyncd.secrets while the "
        "fixture config and setup use /etc/rsync.secrets and the prompt names no path (rollout audit round 23)"
    ),
    "contrastive_solver/software-engineering_20260615_143301_024": (
        "verifier_failure: the test comment states a header-overhead layout rule the prompt and "
        "the buddy_alloc.h header do not state, so the correct 8 x 64-byte pool layout fails (rollout audit round 23)"
    ),
    "multi_solver/debugging_20260416_184513_001": (
        "verifier_failure: the task makes TA-Lib work with numpy 2.2.0, but the image ships no "
        "TA-Lib and the pip install needs the index, so no offline solution exists without "
        "reimplementing talib (rollout audit round 23)"
    ),
    "contrastive_solver/data-science_20260604_193056_008": (
        "verifier_failure: the prompt's numpy, pandas, shapely and pyproj are visible only to the "
        "distro python the setup installs, while the rebuilt tb2 machine's agent python3 is the "
        "bare managed CPython 3.13 ('No module named' in the audited rollout); excluded until the "
        "grader-interpreter rebuild retargets the agent interpreter and re-qualifies the row "
        "(rollout audit round 23)"
    ),
}
"""Tasks excluded because their verifier fails to produce a CTRF execution receipt
within budget, or grades correct work at zero."""

PRE_SOLVED = {
    "multi_solver/software-engineering_20260416_020953_009": "pre_solved: the untouched workspace already grades 1.0",
}
"""Tasks excluded because their own fixtures satisfy their verifier."""

REPAIR_IMPORTER_REVISION = "6"
EXECUTABLE_MODE = "0755"
TB2_VERIFIER_PYTHON = "/opt/verifier/bin/python"
TB2_BASE = "aweaiteam/calibforge:tb2-verifier-base-v1@"
VERIFIER_TREE = "/opt/verifier"
MANAGED_PYTHON_ROOT = "/opt/uv/python"
AGENT_PYTHON_ROOT = "/opt/agent-python"
AGENT_PATH = "/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin"
"""The shell PATH for tb2 tasks with /opt/verifier/bin removed, so the agent's python3,
pip and uv resolve outside the verifier tree."""
TEST_WRAPPER_PATH = "test.sh"
TEST_SOURCE_PATH = "test.source.sh"
UVX_OFFLINE = re.compile(rb"\buvx\b")
"""Grade-time ``uvx`` resolves from the baked cache only. uv revalidates stale
PyPI index entries (their freshness TTL is minutes), so an online uvx would
reach the network during grading even with a warm cache."""


def offline_uvx(script: bytes) -> bytes:
    """The grader script with every uvx invocation pinned to the offline cache."""
    return UVX_OFFLINE.sub(b"uvx --offline", script)


VERIFIER_LOG_DIR = "/logs/verifier"
VERIFIER_RECEIPT_PATH = f"{VERIFIER_LOG_DIR}/reward.json"
VERIFIER_REWARD_PATH = f"{VERIFIER_LOG_DIR}/reward.txt"
VERIFIER_CTRF_PATH = f"{VERIFIER_LOG_DIR}/ctrf.json"
VERIFIER_STDOUT_LOG = f"{VERIFIER_LOG_DIR}/test-stdout.txt"
VERIFIER_STDOUT_TAIL_BYTES = 12288
UV_INSTALL_COMMAND = "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh"
"""The astral uv bootstrap the archived graders run; it must also run at build time."""


def isolation_setup(venv_prefix: str | None) -> tuple[str, ...]:
    """Setup lines shielding the verifier tree from the agent on the tb2 base.

    The agent's python3 is retargeted at a private copy of the verifier environment —
    the task's dependency venv when it has one, the verifier venv otherwise — so pip
    installs and ensurepip mutate the copy, never the interpreter or venv the grader
    runs. chmod binds for non-root processes; the PATH change plus the copy close the
    accidental PATH-driven vector the rollouts observed.
    """
    select = ()
    if venv_prefix is not None:
        select = (f"if [ -d {venv_prefix} ]; then", f"  copy_source={venv_prefix}", "fi")
    return (
        "# Shield the verifier tree and give the agent's python its own venv copy.",
        f"if [ -d {VERIFIER_TREE} ] && [ -L /usr/local/bin/python3 ]; then",
        f"  copy_source={VERIFIER_TREE}",
        *select,
        f'  cp -a "$copy_source" {AGENT_PYTHON_ROOT}',
        "  for link in /usr/local/bin/python /usr/local/bin/python3 /usr/local/bin/python3.13; do",
        '    if [ -L "$link" ]; then',
        f'      ln -sf {AGENT_PYTHON_ROOT}/bin/python3 "$link"',
        "    fi",
        "  done",
        # The base ships a verifier smoke helper beside the agent's tools; the agent
        # has no use for it.
        "  rm -f /usr/local/bin/tb2-verifier-smoke",
        f"  chmod -R a-w {VERIFIER_TREE} {VERIFIER_DEPS_ROOT} {MANAGED_PYTHON_ROOT}",
        "fi",
    )


_BAKE_NUMPY = "numpy==2.2.6"

_BAKE_PINS = MappingProxyType(
    {
        "duckdb": "duckdb==1.2.1",
        "joblib": "joblib==1.4.2",
        "numpy": _BAKE_NUMPY,
        "pandas": "pandas==2.2.3",
        "pyarrow": "pyarrow==19.0.1",
        "pybind11": "pybind11==2.13.6",
        "pytest": "pytest==8.4.1",
        "pytest-json-ctrf": "pytest-json-ctrf==0.3.5",
        "scikit-learn": "scikit-learn==1.6.1",
        "pyyaml": "pyyaml==6.0.2",
    }
)
"""Pins the bake applies to unpinned pip packages it installs at build time.

apt packages stay unpinned: the digest-pinned base fixes their repository state."""


VERIFIER_DEP_DOCKERFILE = "Dockerfile"
"""The build-context path where a verifier-dependency bake declares its recipe."""


def bake_recipe_dockerfile(base_ref: str, installs: tuple[str, ...]) -> str:
    """The task image build recipe: its pinned base and offline-bake install commands.

    HOME is pinned so the uv bootstrap and warm caches land at the same absolute
    paths the grade-time rerun reads (the build's default HOME is not /root).
    """
    return f"FROM {base_ref}\nENV HOME=/root\n" + "".join(f"RUN {install}\n" for install in installs)


@dataclass(frozen=True)
class GradeTimeNeeds:
    """What one archived verifier downloads at grade time, parsed from its ``test.sh``."""

    apt_packages: frozenset[str] = frozenset()
    installs_uv: bool = False
    pip_commands: tuple[str, ...] = ()
    uvx_specs: tuple[str, ...] = ()
    """The argument lists of the verifier's ``uvx`` invocations, command word excluded."""
    imported_packages: frozenset[str] = frozenset()
    """Packages the graders' test files import that the bake knows how to pin."""
    inferred_packages: frozenset[str] = frozenset()
    """Packages the graders' flags imply (the CTRF plugin behind ``--ctrf``) that no
    parsed install carries."""
    targets_verifier_python: bool = False
    """The grader resolves the tb2 verifier interpreter (its script mentions /opt/verifier)."""


_IMPORT_PACKAGES = MappingProxyType(
    {
        "duckdb": "duckdb",
        "joblib": "joblib",
        "numpy": "numpy",
        "pandas": "pandas",
        "pyarrow": "pyarrow",
        "pytest": "pytest",
        "pytest_json_ctrf": "pytest-json-ctrf",
        "pyyaml": "pyyaml",
        "sklearn": "scikit-learn",
        "yaml": "pyyaml",
    }
)
"""Test-file imports the bake can pin. ``torch`` stays out: its grade-time wheel needs
the CPU index substitution that only a declared install carries, so an undeclared torch
import fails closed instead of guessing. An import outside this map that no grade-time
install declares stays unbaked: the grader fails closed and the qualification sample
surfaces it."""


def _imported_packages(test_files: Mapping[str, bytes]) -> frozenset[str]:
    """The pinned packages the graders' test files import."""
    imported: set[str] = set()
    for _, content in sorted(test_files.items()):
        for line in content.decode(errors="replace").splitlines():
            match = re.match(r"\s*(?:import|from)\s+([A-Za-z_][A-Za-z_0-9]*)", line)
            if match is None:
                continue
            name = _IMPORT_PACKAGES.get(match.group(1))
            if name is not None:
                imported.add(_BAKE_PINS[name])
    return frozenset(imported)


_APT_INSTALL = re.compile(r"apt-get\s+install\s+(.*)$")
_UVX_INVOCATION = r'(?:"?\$\{?CF_UVX_BIN\}?"?|(?:\$HOME/\.local/bin/)?uvx)'
_UVX_STATEMENT = re.compile(rf"^{_UVX_INVOCATION}\s+(.*)$", re.S)
_PIP_INSTALL = re.compile(r"(?:python3? -m pip|uv pip|pip3?) install\b")
_UNKNOWN_NETWORK = re.compile(r"\b(wget|git clone|npm install|cargo install|go install|gem install)\b")
_TOOL_GUARD = re.compile(r"command -v |\[\[ -z ")
_ASSIGNMENT = re.compile(r'^readonly\s+([A-Za-z_][A-Za-z_0-9]*)="([^"]*)"\s*$')


def _unguarded_lines(text: str) -> Iterator[str]:
    """The logical lines outside guarded tool-availability blocks.

    A block guarded by ``command -v`` or an empty-variable test downloads its tool only
    when the tool is missing; the offline bake installs the tool, so the guarded
    downloads never run and the parser skips them.
    """
    pending = ""
    depth = 0
    skipping = False
    for line in text.splitlines():
        stripped = line.strip()
        logical = pending + line
        pending = ""
        if logical.rstrip().endswith("\\") and depth == 0 and not skipping:
            pending = logical.rstrip()[:-1] + " "
            continue
        if skipping:
            if stripped.startswith("if "):
                depth += 1
            elif stripped == "fi":
                depth -= 1
                if depth == 0:
                    skipping = False
            continue
        if depth == 0 and stripped.startswith("if ") and _TOOL_GUARD.search(stripped):
            if len(re.findall(r"\bfi\b", stripped)) >= len(re.findall(r"\bif\b|\belif\b", stripped)):
                # A self-contained one-line guard: skip it and keep parsing after it.
                continue
            skipping = True
            depth = 1
            continue
        yield logical


def _uvx_spec(statement: str, assignments: Mapping[str, str]) -> str:
    """The argument list of one uvx invocation, with readonly assignments resolved.

    The command word must be pytest; anything else has no generic offline warm.
    """
    match = _UVX_STATEMENT.match(statement.strip())
    assert match is not None
    tokens = [
        assignments.get(token.removeprefix("${").removesuffix("}"), token) for token in shlex.split(match.group(1))
    ]
    spec: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("-"):
            break
        spec.append(token)
        index += 1
        if index < len(tokens) and not tokens[index].startswith("-"):
            spec.append(tokens[index])
            index += 1
    if index >= len(tokens) or tokens[index] != "pytest":
        command = tokens[index] if index < len(tokens) else "<none>"
        raise DeferredRebuild("requires_offline_bake_support:uvx:" + shlex.quote(command))
    return " ".join(spec)


def grade_time_needs(test_sh: str) -> GradeTimeNeeds:
    """Parse one archived verifier's grade-time downloads out of its ``test.sh``.

    Recognizes the cohort's graders: apt installs, the astral uv bootstrap (including
    guarded and retried forms), pip installs into the system interpreter, and ``uvx``
    pytest runs. A download the lowering cannot express defers the task instead of
    approximating it.
    """
    apt: set[str] = set()
    pip: list[str] = []
    uvx: list[str] = []
    installs_uv = False
    assignments: dict[str, str] = {}
    for line in _unguarded_lines(test_sh):
        statement = line.strip()
        if not statement or statement.startswith("#"):
            continue
        assignment = _ASSIGNMENT.match(statement)
        if assignment is not None:
            assignments[assignment.group(1)] = assignment.group(2)
            continue
        if _UNKNOWN_NETWORK.search(statement):
            raise DeferredRebuild("requires_offline_bake_support:" + statement[:60])
        if re.search(r"\bapt(?:-get)?\b", statement):
            apt |= _apt_install_packages(statement)
            if _APT_INSTALL_FORM.search(statement) and not _APT_INSTALL.search(statement):
                # apt-get -y install / apt install: an install the segment parser does
                # not recognize would silently bake nothing.
                raise DeferredRebuild("requires_offline_bake_support:" + statement[:60])
        elif "astral.sh/uv" in statement and "| sh" in statement:
            installs_uv = True
        elif re.match(rf"^{_UVX_INVOCATION}\b", statement):
            uvx.append(_uvx_spec(statement, assignments))
        elif _PIP_INSTALL.search(statement):
            pip.append(statement)
        elif re.search(r"\bcurl\b|\bwget\b", statement):
            raise DeferredRebuild("requires_offline_bake_support:" + statement[:60])
    declares_ctrf = any(
        "pytest-json-ctrf" in command or "pytest_json_ctrf" in command or "-w pytest-json-ctrf" in command
        for command in (*pip, *uvx)
    )
    inferred: frozenset[str] = frozenset()
    if "--ctrf" in test_sh and not uvx and not declares_ctrf:
        # A grader passing --ctrf runs pytest with the CTRF plugin in the interpreter
        # its script reaches; without a uvx/uv-provided environment that is the
        # base's interpreter, so the bake must carry the plugin.
        inferred = frozenset({_BAKE_PINS["pytest-json-ctrf"]})
    return GradeTimeNeeds(
        frozenset(apt), installs_uv, tuple(pip), tuple(uvx), frozenset(), inferred, "/opt/verifier" in test_sh
    )


_PIP_VALUE_FLAGS = MappingProxyType(
    {"--index-url": True, "--extra-index-url": True, "--python": True, "-i": True, "-e": True}
)
"""pip install flags that consume the next token as their value."""


def pip_packages(command: str) -> tuple[str, ...]:
    """The package requirements of one pip install command, version-pinned where known.

    Installers, interpreter tokens, flags and shell redirections drop out. An
    unpinned package the bake has no pin for defers: a build-time install of an
    unknown floating version is not reproducible.
    """
    segment = re.split(r"\s*(?:\|\||&&|;|#)\s*", command, maxsplit=1)[0]
    packages: list[str] = []
    collecting = False
    tokens = segment.split()
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token == "install":
            collecting = True
            continue
        if not collecting:
            continue
        if re.match(r"^\d*>", token) or token in {">", "<"}:
            break
        if token.startswith("-"):
            if _PIP_VALUE_FLAGS.get(token):
                index += 1
            continue
        pinned = token if "==" in token else _BAKE_PINS.get(token)
        if pinned is None:
            raise DeferredRebuild("requires_pinned_verifier_package:" + token)
        if pinned not in packages:
            packages.append(pinned)
    return tuple(packages)


_APT_TRANSIENT_FLAGS = frozenset({"-qq", "-y"})
"""apt flags that carry no package and drop out of the bake's merged install."""

_APT_INSTALL_FORM = re.compile(r"\bapt(?:-get)?\s+(?:-\S+\s+)*install\b")
"""The apt install forms the parser recognizes; anything else defers."""

_APT_PACKAGE = re.compile(r"[a-z0-9][a-z0-9+.-]*(=[^ ]+)?$")
"""The Debian package-name grammar, with an optional ``=version`` pin."""

_APT_REDIRECT = re.compile(r"(?:^|\s)\d*&?[<>]\S*|(?:^|\s)&[<>]\S*")
"""Shell redirections inside an apt install segment."""


def _apt_install_packages(statement: str) -> set[str]:
    """The packages one apt-get install segment names.

    Redirects and the transient flags drop out. Any other token outside the Debian
    package-name grammar (an apt option such as ``-o``, a stray shell fragment) defers:
    baking it verbatim would break the shared image build for the whole base.
    """
    match = _APT_INSTALL.search(statement)
    if match is None:
        return set()
    segment = re.split(r"\s*(?:\|\||&&|;|#)", match.group(1), maxsplit=1)[0]
    segment = _APT_REDIRECT.sub(" ", segment)
    packages: set[str] = set()
    for token in segment.split():
        if token in _APT_TRANSIENT_FLAGS:
            continue
        if _APT_PACKAGE.fullmatch(token) is None:
            raise DeferredRebuild("requires_offline_bake_support:apt:" + shlex.quote(token))
        packages.add(token)
    return packages


_TB2_TORCH_CPU = "https://download.pytorch.org/whl/cpu"
"""The torch CPU wheel index: the PyPI linux wheel carries the CUDA stack, which
cannot fit the provider's 5 GB snapshot cap."""


VERIFIER_VENV_PACKAGES = (_BAKE_PINS["pytest"], _BAKE_PINS["pytest-json-ctrf"])
"""The package set the tb2 verifier venv itself provides; a grader needing nothing
beyond it grades in that venv instead of a redundant dependency venv."""

_VENV_SEED_PACKAGES = ("setuptools==84.2.1", "wheel==0.48.0")
"""Build tooling every dependency venv carries beyond ``uv venv --seed``'s pip: a grader's
own ``pip install .`` builds in isolation by default, so the venv's pip.conf disables
isolation and these pins serve the build offline."""


def _tb2_package_pins(packages: Iterable[str]) -> tuple[str, ...]:
    """The tb2 venv's package pins: the grader's pytest set plus torch on the CPU wheel."""
    resolved = set(VERIFIER_VENV_PACKAGES)
    for package in packages:
        match = re.fullmatch(r"torch==([0-9][0-9.]*)", package)
        resolved.add(f"torch=={match.group(1)}+cpu" if match else package)
    return tuple(sorted(resolved))


def _tb2_install(packages: tuple[str, ...], *, python: str) -> str:
    """One tb2 verifier-interpreter pip install; torch CPU wheels ride their own index."""
    extra = f" --extra-index-url {_TB2_TORCH_CPU}" if any(package.endswith("+cpu") for package in packages) else ""
    return f"uv pip install --python {python}{extra} {' '.join(packages)}"


def _system_pip_install(base_ref: str, packages: tuple[str, ...]) -> str:
    """One system-interpreter pip install for a registry base's pinned package set.

    --ignore-installed: the base's apt packages (pluggy, pytest) carry no pip
    RECORD on some distros, so pip's uninstall step would fail the shared build.
    """
    installer = "pip3" if re.search(r"(ubuntu|debian)", base_ref) or base_ref.startswith(TB2_BASE) else "pip"
    return f"{installer} install --no-cache-dir --break-system-packages --ignore-installed {' '.join(packages)}"


VERIFIER_DEPS_ROOT = "/opt/verifier-deps"
"""The image directory holding dependency venvs for tasks whose tests need packages
beyond the verifier base's own."""


@dataclass(frozen=True)
class VerifierVenv:
    """One dependency venv the base bake creates inside the shared image."""

    name: str
    packages: tuple[str, ...]

    @property
    def prefix(self) -> str:
        return f"{VERIFIER_DEPS_ROOT}/{self.name}"

    @property
    def python(self) -> str:
        return f"{self.prefix}/bin/python"

    @property
    def install(self) -> str:
        """The build-time venv creation: pip seeded, a pip.conf that keeps the grader's own
        ``pip install .`` offline (no PEP 517 build isolation, so the seeded setuptools serves
        the build), then build tooling and the grader's package pins."""
        return (
            f"uv venv {self.prefix} --seed"
            f" && printf '[install]\\nno-build-isolation = true\\n' > {self.prefix}/pip.conf"
            f" && {_tb2_install((*_VENV_SEED_PACKAGES, *self.packages), python=self.python)}"
        )


DEDICATED_IMAGE_PACKAGES = frozenset({"torch"})
"""Packages too heavy for a shared base image: tasks whose graded venv carries one
get a dedicated image (one per package set) instead of riding the shared bake."""


def _venv_name(packages: tuple[str, ...]) -> str:
    return "deps-" + hashlib.sha256(" ".join(packages).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class BaseBake:
    """One base's shared offline bake: every task on the base runs this same image build."""

    commands: tuple[str, ...]
    task_venvs: Mapping[str, VerifierVenv]
    """Per-task dependency venvs (tb2 only); equal package sets share one venv."""
    dedicated: Mapping[str, VerifierVenv] = MappingProxyType({})
    """Per-task graded venvs that need their own image beside the shared bake."""
    uvx_batches: Mapping[tuple[str, ...], tuple[str, ...]] = MappingProxyType({})
    """Warm batch → its image's install commands (base prefix plus one chained warm RUN)."""
    task_batches: Mapping[str, tuple[str, ...]] = MappingProxyType({})
    """Task id → the warm batch image it rides (absent when it rides the shared bake)."""


@dataclass(frozen=True)
class VerifierBakeInput:
    """One task's contribution to its base's shared offline bake."""

    task_id: str
    base_ref: str
    needs: GradeTimeNeeds
    setup_uses_network: bool = False
    """The recipe kept its start-time dependency installs; they need network at setup."""
    uvx_warm_batch: tuple[str, ...] = ()
    """The task's uvx warm commands; the bake batches them into small images."""


def _grades_in_own_venv(task: VerifierBakeInput) -> bool:
    """Whether the task's grader runs in its own dependency venv, not the shared interpreter."""
    return (
        task.base_ref.startswith(TB2_BASE)
        and task.needs.targets_verifier_python
        and bool(task.needs.pip_commands or task.needs.imported_packages or task.needs.inferred_packages)
    )


def _grader_package_pins(task: VerifierBakeInput) -> dict[str, str]:
    """The pinned packages one task's grader needs, keyed by package name."""
    grade_pins = (
        *task.needs.imported_packages,
        *task.needs.inferred_packages,
        *(p for command in task.needs.pip_commands for p in pip_packages(command)),
    )
    return {package.partition("==")[0]: package for package in grade_pins}


def _task_grade_pins(task: VerifierBakeInput) -> dict[str, str]:
    """The pinned interpreter requirements one task adds to its base's shared bake.

    Empty when the task grades in its own dependency venv: its pins never touch the
    shared interpreter.
    """
    if _grades_in_own_venv(task):
        return {}
    return _grader_package_pins(task)


@dataclass
class _BaseNeeds:
    """What one base's shared bake must provide, collected across its tasks.

    ``interpreter_packages`` are the grade-time pin needs of the base's graders.
    """

    apt: set[str] = field(default_factory=set)
    uvx_tasks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """Task id → the task's uvx warm commands, for routing to a batch image."""
    uvx_apt: dict[str, set[str]] = field(default_factory=dict)
    """Task id → the task's grade-time apt needs, carried onto its batch image."""
    interpreter_packages: dict[str, str] = field(default_factory=dict)
    system_packages: dict[str, str] = field(default_factory=dict)
    """Grade-time pins for tb2 graders that resolve the base's distro python."""
    venvs: dict[tuple[str, ...], list[str]] = field(default_factory=dict)
    dedicated: dict[str, VerifierVenv] = field(default_factory=dict)
    """Per-task graded venvs that need their own image beside the shared bake."""
    needs_uv: bool = False


def _collect_base_needs(tasks: Iterable[VerifierBakeInput]) -> dict[str, _BaseNeeds]:
    """Union every task's grade-time downloads and interpreter pins per base.

    Raises on interpreter pins that conflict on one base, so a conflicting union is
    never built; the rebuild's first pass defers each conflicting task before this
    runs.
    """
    needs: dict[str, _BaseNeeds] = {}
    for task in tasks:
        base = needs.setdefault(task.base_ref, _BaseNeeds())
        base.apt |= task.needs.apt_packages
        if task.needs.installs_uv or task.needs.uvx_specs:
            base.needs_uv = True
        if task.uvx_warm_batch:
            base.uvx_tasks[task.task_id] = task.uvx_warm_batch
            base.uvx_apt[task.task_id] = set(task.needs.apt_packages)
        if _grades_in_own_venv(task):
            # One venv per package set, with one pin per package name. The venv is the
            # graded interpreter, so it carries only grade-time pins (the grader's
            # declared installs, test imports and flag-inferred packages, plus the
            # pytest set). Recipe agent pins stay out: a py3.13-incompatible agent pin
            # would poison the shared build for every task on the base, and the agent
            # can install its own packages at rollout time.
            named = _grader_package_pins(task)
            # Packages the verifier venv itself carries add nothing: a grader whose
            # need is already served grades in that venv, its script unmodified.
            for package in VERIFIER_VENV_PACKAGES:
                if named.get(package.partition("==")[0]) == package:
                    del named[package.partition("==")[0]]
            if not named:
                continue
            packages = _tb2_package_pins(named.values())
            if any(package.partition("==")[0] in DEDICATED_IMAGE_PACKAGES for package in packages):
                base.dedicated[task.task_id] = VerifierVenv(name=_venv_name(packages), packages=packages)
            else:
                base.venvs.setdefault(tuple(sorted(set(packages))), []).append(task.task_id)
            continue
        pins = (
            base.system_packages
            if (task.base_ref.startswith(TB2_BASE) and not task.needs.targets_verifier_python)
            else base.interpreter_packages
        )
        for name, package in _task_grade_pins(task).items():
            known = pins.get(name)
            if known is not None and known != package:
                raise DeferredRebuild("requires_conflict_free_verifier_packages:" + name)
            pins[name] = package
    return needs


def _apt_install_command(packages: Iterable[str]) -> str:
    """One apt-get update plus install RUN for the merged package set, curl included."""
    merged = sorted(set(packages) | {"curl", "ca-certificates"})
    return (
        "DEBIAN_FRONTEND=noninteractive apt-get update && "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends " + " ".join(merged)
    )


def _render_base_bake(base_ref: str, base: _BaseNeeds) -> BaseBake:
    """One base's BaseBake: its Dockerfile RUN commands and per-task venv assignments."""
    commands: list[str] = []
    apt = set(base.apt)
    tb2_system = base_ref.startswith(TB2_BASE) and bool(base.system_packages)
    if tb2_system:
        # The tb2 base ships no distro python; graders that resolve /usr/bin/python3
        # need it (with pip) installed by the bake.
        apt |= {"python3", "python3-pip"}
    if base.interpreter_packages and not re.search(r"python:", base_ref) and not base_ref.startswith(TB2_BASE):
        apt.add("python3-pip")
    if apt or base.needs_uv:
        commands.append(_apt_install_command(apt))
    if base.needs_uv:
        commands.append(UV_INSTALL_COMMAND)
    warms = sorted({warm for batch in base.uvx_tasks.values() for warm in batch})
    uvx_batches, task_batches = _uvx_batch_images(base, batching=len(warms) > SHARED_UVX_WARMS)
    if warms and not uvx_batches:
        # One chained RUN: hardlinks keep the interpreter stored once per image.
        commands.append(" && ".join(warms))
    if tb2_system:
        commands.append(_system_pip_install(base_ref, tuple(sorted(base.system_packages.values()))))
    if base.interpreter_packages:
        packages = tuple(sorted(base.interpreter_packages.values()))
        if base_ref.startswith(TB2_BASE):
            commands.append(_tb2_install(packages, python=TB2_VERIFIER_PYTHON))
        else:
            commands.append(_system_pip_install(base_ref, packages))
    task_venvs: dict[str, VerifierVenv] = {}
    for packages, task_ids in sorted(base.venvs.items()):
        venv = VerifierVenv(name=_venv_name(packages), packages=packages)
        commands.append(venv.install)
        task_venvs.update({task_id: venv for task_id in task_ids})
    return BaseBake(
        commands=tuple(commands),
        task_venvs=MappingProxyType(task_venvs),
        dedicated=MappingProxyType(base.dedicated),
        uvx_batches=MappingProxyType(uvx_batches),
        task_batches=MappingProxyType(task_batches),
    )


def _uvx_batch_images(
    base: _BaseNeeds, *, batching: bool
) -> tuple[dict[tuple[str, ...], tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """The base's warm batch images and each task's route onto one.

    Warm tool environments live in one image per batch: a chained single RUN keeps
    the interpreter stored once, and the batches keep every image beside the
    provider's snapshot cap. A warm that needs the torch index rides alone, and
    each batch carries only the grade-time apt its riders declare.
    """
    if not batching:
        return {}, {}
    batches: list[tuple[str, ...]] = []
    heavy = sorted({batch for batch in set(base.uvx_tasks.values()) if any("torch" in warm for warm in batch)})
    light = sorted(set(base.uvx_tasks.values()) - set(heavy))
    batches.extend(heavy)
    grouped: list[tuple[str, ...]] = []
    count = 0
    for batch in light:
        if grouped and count + len(batch) > UVX_BATCH_WARMS:
            batches.append(tuple(warm for group in grouped for warm in group))
            grouped, count = [], 0
        grouped.append(batch)
        count += len(batch)
    if grouped:
        batches.append(tuple(warm for group in grouped for warm in group))
    images: dict[tuple[str, ...], tuple[str, ...]] = {}
    for batch in batches:
        riders = [task_id for task_id, warm_batch in base.uvx_tasks.items() if set(warm_batch) <= set(batch)]
        apt: set[str] = set()
        for task_id in riders:
            apt |= base.uvx_apt.get(task_id, set())
        images[batch] = (_apt_install_command(apt), UV_INSTALL_COMMAND, " && ".join(sorted(batch)))
    routes = {
        task_id: next(batch for batch in images if set(warm_batch) <= set(batch))
        for task_id, warm_batch in base.uvx_tasks.items()
    }
    return images, routes


def cohort_offline_bakes(tasks: Iterable[VerifierBakeInput]) -> dict[str, BaseBake]:
    """One offline bake per base, shared by every task on that base.

    Each base's build unions the grade-time needs of all its tasks: the apt packages,
    the uv bootstrap, every uvx tool environment (warmed at build time so the
    grade-time rerun hits the cache offline), and the interpreter's pip packages. A
    base with more warm environments than the shared bake may carry splits them into
    batch images; each uvx task rides the batch holding its warm set. Tasks whose
    tests need packages beyond the interpreter's (the tb2 dependency tasks) get a
    dedicated venv in the shared image (a torch-carrying venv gets its own image
    beside it); the grader points at that venv's python and the isolation setup
    copies it for the agent, so no task's environment conflicts with another's.
    """
    return {base_ref: _render_base_bake(base_ref, base) for base_ref, base in _collect_base_needs(tasks).items()}


def agent_machine_test_wrapper(workdir: str) -> str:
    """Wrapper script that runs ``test.source.sh`` in-place and writes ``reward.json`` when ``reward.txt`` is numeric."""
    quoted_workdir = shlex.quote(workdir)
    return (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        f"mkdir -p {quoted_workdir} {VERIFIER_LOG_DIR}\n"
        f"cd {quoted_workdir} || exit 1\n"
        # The agent's PATH excludes /opt/verifier/bin; the verifier's interpreter stays reachable here.
        f'export PATH="{VERIFIER_TREE}/bin:$PATH"\n'
        f'bash "$(dirname "$0")/{TEST_SOURCE_PATH}" > {VERIFIER_STDOUT_LOG} 2>&1\n'
        "status=$?\n"
        f"reward=$(head -n 1 {VERIFIER_REWARD_PATH} 2>/dev/null || true)\n"
        "receipt=1\n"
        'case "$reward" in\n'
        "  ''|*[[:space:]]*) receipt=0 ;;\n"
        "  *) printf '%s\\n' \"$reward\" | grep -Eq '^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$'"
        " || receipt=0 ;;\n"
        "esac\n"
        'if [ "$receipt" -eq 1 ]; then\n'
        "  total=$(sed -n 's/.*\"tests\": *\\([0-9][0-9]*\\).*/\\1/p'"
        f" {VERIFIER_CTRF_PATH} 2>/dev/null | head -n 1)\n"
        '  case "$total" in\n'
        "    ''|*[!0-9]*) total=0; report=0 ;;\n"
        "    *) report=1 ;;\n"
        "  esac\n"
        '  printf \'{"reward": %s, "total": %s, "report": %s}\\n\' "$reward" "$total" "$report"'
        f" > {VERIFIER_RECEIPT_PATH}\n"
        "fi\n"
        f"tail -c {VERIFIER_STDOUT_TAIL_BYTES} {VERIFIER_STDOUT_LOG} 2>/dev/null\n"
        'exit "$status"\n'
    )


_META_COMMANDS = {"from", "cmd", "entrypoint", "label", "expose", "stopsignal", "healthcheck"}
_INNOCUOUS_RUN = {"mkdir", "chmod", "touch", "ln", "rm"}


class DeferredRebuild(ValueError):
    """A native recipe needs a contract the fixed bases do not serve."""


@dataclass(frozen=True)
class Instruction:
    """One parsed Dockerfile instruction."""

    command: str
    args: list[str]
    flags: list[str]
    json_form: bool
    raw: str = ""
    """The unsplit remainder after the command word, as written in the Dockerfile."""


@dataclass(frozen=True)
class RebuiltTask:
    """A lowered task plus the evidence admission needs."""

    task_binary: bytes
    base_ref: str
    workdir: str
    payload_sha256: str
    setup_sha256: str
    dependency_commands: tuple[str, ...] = ()


def parse_instructions(dockerfile: str) -> list[Instruction]:
    """Parse Dockerfile instructions for the setup compiler.

    Handles line continuations, comments, JSON-form RUN arrays and heredoc
    detection. Heredocs defer; compilation decides which instructions are supported.
    """
    instructions: list[Instruction] = []
    try:
        lines = dockerfile_lines(dockerfile)
    except ValueError as error:
        raise DeferredRebuild("requires_continuation_terminator") from error
    for line in lines:
        if "<<" in line:
            raise DeferredRebuild("requires_heredoc_support")
        words = line.split(None, 1)
        if not words:
            continue
        command = words[0].lower()
        raw_args = words[1] if len(words) > 1 else ""
        json_form = False
        # Dockerfile instruction flags lead the line; anything after content begins
        # (e.g. apt-get's --no-install-recommends) is a shell argument, not a flag.
        flags = []
        while raw_args.startswith("--"):
            flag = raw_args.split(None, 1)[0]
            flags.append(flag)
            raw_args = raw_args[len(flag) :].lstrip()
        if command == "run" and raw_args.lstrip().startswith("["):
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError as error:
                raise DeferredRebuild("requires_run_json_support") from error
            json_form = True
            args = [str(item) for item in parsed]
        else:
            try:
                parts = shlex.split(raw_args, comments=True, posix=True)
            except ValueError as error:
                raise DeferredRebuild("requires_balanced_quotation") from error
            if not parts:
                continue
            args = parts
        instructions.append(Instruction(command=command, args=args, flags=flags, json_form=json_form, raw=raw_args))
    return instructions


def _dependency_run(arguments: list[str]) -> bool:
    """True for package installs and index refreshes the setup script may run at start."""
    if arguments[0] in {"apt-get", "apt"}:
        return "install" in arguments or "update" in arguments
    if arguments[0] in {"pip", "pip3"}:
        return len(arguments) > 1 and arguments[1] == "install"
    if arguments[0] == "python3" and len(arguments) > 3:
        return arguments[1:3] == ["-m", "pip"] and "install" in arguments[3:]
    return False


def _has_shell_metacharacters(arguments: list[str]) -> bool:
    return any(character in argument for argument in arguments for character in SHELL_METACHARACTERS)


@dataclass(frozen=True)
class CompiledRecipe:
    base_ref: str
    workdir: str
    setup_script: str
    payload: bytes
    dependency_commands: tuple[str, ...] = ()


def _pack_tar(files: dict[str, bytes], modes: dict[str, int]) -> bytes:
    """Pack sorted files with native integer modes and zero gzip modification time.

    The default gzip compression level preserves payload digests across rebuilds.
    """
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name in sorted(files):
            content = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = modes.get(name, 0o644)
            archive.addfile(info, io.BytesIO(content))
    return gzip.compress(payload.getvalue(), mtime=0)


def _single_from(instructions: list[Instruction]) -> Instruction:
    """The recipe's one FROM instruction; zero or several defer."""
    froms = [item for item in instructions if item.command == "from"]
    if len(froms) != 1:
        raise DeferredRebuild("requires_multistage_support")
    return froms[0]


def compile_recipe(
    instructions: list[Instruction],
    files: dict[str, bytes],
    modes: dict[str, int],
    *,
    isolation: tuple[str, ...] = (),
) -> CompiledRecipe:
    """Compile a native recipe into a base, workdir, setup script and fixture archive.

    Dependency installs run verbatim in the start-time setup, copies come from the
    fixture payload, and ENV assignments persist in the setup script. Task execution
    supersedes container startup directives and metadata. Unsupported build steps
    defer with the reason admission records. A verifier-isolated task ends its setup
    by shielding the verifier tree and retargeting the agent's python at a private
    copy.
    """
    base_ref = _resolved_base(_single_from(instructions))
    workdir, steps = _recipe_body(instructions, files)
    steps.commands.extend(isolation)
    steps.commands.extend(teardown_commands())
    if steps.env_exports:
        steps.commands[2:2] = steps.env_exports
    return CompiledRecipe(
        base_ref,
        workdir,
        "\n".join(steps.commands) + "\n",
        _pack_tar(steps.resources, modes),
        tuple(steps.dependency_commands),
    )


def _resolved_base(from_instruction: Instruction) -> str:
    """The pinned base reference a native recipe's single FROM line maps onto."""
    if len(from_instruction.args) != 1:
        raise DeferredRebuild("requires_multistage_support")
    original_from = from_instruction.args[0]
    base_key, _, original_digest = original_from.partition("@")
    if base_key not in PINNED_BASES:
        raise DeferredRebuild("requires_unmapped_base:" + original_from)
    # The mapped base already carries a digest; a digest-pinned original keeps its own.
    return f"{base_key}@{original_digest}" if original_digest else PINNED_BASES[base_key]


@dataclass
class _RecipeSteps:
    """Setup commands, exports and staged files accumulated while lowering a recipe."""

    commands: list[str] = field(default_factory=list)
    dependency_commands: list[str] = field(default_factory=list)
    env_exports: list[str] = field(default_factory=list)
    resources: dict[str, bytes] = field(default_factory=dict)
    copied_files: set[str] = field(default_factory=set)


def _recipe_body(instructions: list[Instruction], files: dict[str, bytes]) -> tuple[str, _RecipeSteps]:
    """Lower the recipe's steps, returning the final workdir and accumulated steps."""
    steps = _RecipeSteps(commands=list(SETUP_SCRIPT_PREAMBLE))
    workdir = "/"
    for item in instructions:
        if item.command in _META_COMMANDS:
            continue
        if item.command == "env":
            _extend_env_exports(item, steps)
        elif item.command == "arg":
            raise DeferredRebuild("requires_arg_support")
        elif item.command == "workdir":
            workdir = _enter_workdir(item, workdir, steps)
        elif item.command == "run":
            for segment in _run_commands(item, workdir, steps.copied_files):
                if segment.is_dependency:
                    steps.dependency_commands.append(segment.setup)
                steps.commands.append(segment.setup)
        elif item.command == "copy":
            _stage_copy(item, workdir, files, steps)
        else:
            raise DeferredRebuild("requires_instruction_support:" + item.command)
    return workdir, steps


def _extend_env_exports(item: Instruction, steps: _RecipeSteps) -> None:
    if item.json_form or item.flags:
        raise DeferredRebuild("requires_env_flags_support")
    if not item.args or any("=" not in argument for argument in item.args) or _has_shell_metacharacters(item.args):
        raise DeferredRebuild("requires_env_support")
    steps.env_exports.extend("export " + shlex.quote(argument) for argument in item.args)


def _enter_workdir(item: Instruction, workdir: str, steps: _RecipeSteps) -> str:
    value = item.args[0]
    if "$" in value or ".." in PurePosixPath(value).parts:
        raise DeferredRebuild("requires_dynamic_workdir_support")
    workdir = str(PurePosixPath(workdir) / value)
    steps.commands.append("mkdir -p " + shlex.quote(workdir))
    return workdir


@dataclass(frozen=True)
class RunSegment:
    """One RUN segment's start-time setup command."""

    is_dependency: bool
    """Whether the segment installs packages; it feeds the setup_uses_network evidence."""
    setup: str


def _run_commands(item: Instruction, workdir: str, copied_files: set[str]) -> list[RunSegment]:
    """The start-time setup commands one RUN's segments become, or a deferral when one
    cannot be expressed.
    """
    if item.flags:
        raise DeferredRebuild("requires_run_flags_support")
    if item.json_form:
        segments = [item.args]
    else:
        segments: list[list[str]] = [[]]
        for token in item.raw.split():
            if token in {"&&", ";"}:
                segments.append([])
            elif token in {"|", "<", ">", "&"}:
                raise DeferredRebuild("requires_pipeline_support")
            else:
                segments[-1].append(token)
    lowered: list[RunSegment] = []
    for raw_segment in segments:
        if not raw_segment:
            raise DeferredRebuild("requires_empty_run")
        inline_env = ""
        while raw_segment and re.match(r"^[A-Za-z_][A-Za-z_0-9]*=", raw_segment[0]):
            inline_env += raw_segment[0] + " "
            raw_segment = raw_segment[1:]
        arguments = raw_segment
        if _dependency_run(arguments) or arguments[0] in _INNOCUOUS_RUN or fixture_generator(arguments, copied_files):
            if "`" in " ".join(raw_segment):
                raise DeferredRebuild("requires_command_substitution_support")
            prefix = inline_env
            if arguments[0] in {"apt-get", "apt"} and "DEBIAN_FRONTEND" not in inline_env:
                prefix = "DEBIAN_FRONTEND=noninteractive " + prefix
            # Emit the segment verbatim: globs and variables keep their shell
            # semantics at sandbox start (the recipe is the task's own content).
            command = f"{prefix}{' '.join(raw_segment)}"
            lowered.append(RunSegment(is_dependency=_dependency_run(arguments), setup=command))
            continue
        raise DeferredRebuild("requires_unsupported_run:" + arguments[0])
    return [
        RunSegment(
            is_dependency=segment.is_dependency,
            setup=f"(cd {shlex.quote(workdir)} && {segment.setup})",
        )
        for segment in lowered
    ]


def _stage_copy(item: Instruction, workdir: str, files: dict[str, bytes], steps: _RecipeSteps) -> None:
    """Stage one COPY's sources into the fixture payload and emit its copy commands.

    The rebuild must faithfully reproduce every COPY the recipe makes: sources
    come from the tar's bytes, the destination resolves against the recipe's
    active workdir, and every staged file lands in the fixture archive the
    setup script unpacks. A COPY that cannot be expressed defers.
    """
    if item.flags:
        raise DeferredRebuild("requires_copy_flags_support")
    *sources, destination = item.args
    for source_name in sources:
        dynamic = dynamic_copy_error(destination, source_name)
        if dynamic is not None:
            raise DeferredRebuild(dynamic)
    target, directory_target = copy_target(workdir, destination, len(sources))
    for source_name in sources:
        prefix = source_name.rstrip("/") + "/"
        matches = [name for name in files if name == source_name or name.startswith(prefix)]
        if not matches:
            raise DeferredRebuild("missing_source:" + source_name)
        is_directory = any(name != source_name and name.startswith(prefix) for name in matches)
        if is_directory:
            directory_source = source_name.rstrip("/")
            for name in matches:
                # Every file under a directory source must reach the setup payload;
                # the script copies the staged directory, not the build context.
                steps.resources[name] = files[name]
                steps.copied_files.add(str(PurePosixPath(target) / name[len(prefix) :]))
            steps.commands.extend(
                copy_commands('"$stage"/' + shlex.quote(directory_source), target, into_directory=True)
            )
            continue
        name = matches[0]
        steps.resources[name] = files[name]
        file_target = str(PurePosixPath(target) / PurePosixPath(name).name) if directory_target else target
        steps.copied_files.add(file_target)
        steps.commands.extend(copy_commands('"$stage"/' + shlex.quote(name), file_target, into_directory=False))


def rebuild_task(
    task_binary: bytes,
    *,
    isolate_verifier: bool = False,
    venv: VerifierVenv | None = None,
) -> RebuiltTask:
    """Lower one native task tar onto the fixed base set.

    The recipe's dependency installs stay in the start-time setup. A verifier-isolated
    task (tb2 base) ends its setup by shielding the verifier tree and retargeting the
    agent's python at a private copy of ``venv``.
    """
    if venv is not None and not isolate_verifier:
        raise ValueError("a dependency venv only exists on verifier-isolated tasks")
    with open_task_tar(task_binary) as archive:
        files: dict[str, bytes] = {}
        modes: dict[str, int] = {}
        environment_modes: dict[str, int] = {}
        for member in archive.getmembers():
            if member.isdir() or member.issym():
                if member.issym():
                    raise DeferredRebuild("requires_symlink_support")
                continue
            files[member.name] = archive.extractfile(member).read()
            modes[member.name] = member.mode
            if member.name.startswith(ENVIRONMENT_PREFIX):
                environment_modes[member.name[len(ENVIRONMENT_PREFIX) :]] = member.mode
    dockerfile = files.pop(ENVIRONMENT_DOCKERFILE, None)
    if dockerfile is None:
        raise DeferredRebuild("missing_environment_dockerfile")
    instructions = parse_instructions(dockerfile.decode(errors="replace"))
    context_files = {
        name[len(ENVIRONMENT_PREFIX) :]: content
        for name, content in files.items()
        if name.startswith(ENVIRONMENT_PREFIX)
    }
    recipe = compile_recipe(
        instructions,
        context_files,
        environment_modes,
        isolation=isolation_setup(venv.prefix if venv is not None else None) if isolate_verifier else (),
    )
    base_ref, workdir = recipe.base_ref, recipe.workdir
    setup_script, payload = recipe.setup_script, recipe.payload
    output_files = {name: content for name, content in files.items() if not name.startswith(ENVIRONMENT_PREFIX)}
    output_files["task.toml"] = _rewrite_task_toml(files.get("task.toml"), base_ref, workdir)
    output_files[ENVIRONMENT_DOCKERFILE] = f"FROM {base_ref}\nWORKDIR {workdir}\n".encode()
    output_files[f"setup_files/{FIXTURE_ARCHIVE}"] = payload
    output_files[f"setup_files/{SETUP_SCRIPT}"] = setup_script.encode()
    return RebuiltTask(
        task_binary=_pack_tar(output_files, modes),
        base_ref=base_ref,
        workdir=workdir,
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        setup_sha256=hashlib.sha256(setup_script.encode()).hexdigest(),
        dependency_commands=recipe.dependency_commands,
    )


def _rewrite_task_toml(original: bytes | None, base_ref: str, workdir: str) -> bytes:
    """Rewrite task.toml onto the fixed base with a setup-at-start hook.

    The machine shape is normalized so the cohort's snapshots collapse to one
    per base image; a task that declares more than the normalized shape defers.
    """
    if original is None:
        raise DeferredRebuild("missing_task_toml")
    config = tomllib.loads(original.decode(errors="replace"))
    environment = config.get("environment")
    if not isinstance(environment, dict):
        raise DeferredRebuild("missing_environment_section")
    if "setup" in environment:
        raise DeferredRebuild("existing_setup_hook")
    declared = EnvironmentConfig(**environment)
    if declared.gpus or declared.tpu:
        raise DeferredRebuild("requires_accelerator_machine")
    if (declared.cpus or 0) > NORMALIZED_CPUS:
        raise DeferredRebuild("requires_larger_machine_shape")
    if (declared.memory_mb or 0) > NORMALIZED_MEMORY_MB:
        raise DeferredRebuild("requires_larger_machine_shape")
    if (declared.storage_mb or 0) > NORMALIZED_STORAGE_MB:
        raise DeferredRebuild("requires_larger_machine_shape")
    document = tomlkit.parse(original.decode(errors="replace"))
    table = document["environment"]
    assert isinstance(table, Table)
    table["docker_image"] = base_ref
    table["workdir"] = workdir
    table["cpus"] = NORMALIZED_CPUS
    table["memory"] = f"{NORMALIZED_MEMORY_MB // 1024}G"
    table["storage"] = f"{NORMALIZED_STORAGE_MB // 1024}G"
    table["setup"] = {"command": f"sh {SETUP_ROOT}/{SETUP_SCRIPT}"}
    return tomlkit.dumps(document).encode()


LOWERED_RUNTIME = MachineShape(cpus=NORMALIZED_CPUS, memory_mb=NORMALIZED_MEMORY_MB, storage_mb=NORMALIZED_STORAGE_MB)
"""The machine shape every lowered task declares."""

DEFAULT_VERIFIER_TIMEOUT = 600.0
"""The grader timeout when the archive's task.toml declares no verifier timeout."""


def _native_verifier_timeout(document: dict) -> float:
    """The archive's own verifier timeout, or the lowering's default when it declares none."""
    declared = (document.get("verifier") or {}).get("timeout_sec")
    if declared is None:
        return DEFAULT_VERIFIER_TIMEOUT
    if not isinstance(declared, (int, float)) or isinstance(declared, bool):
        raise DeferredRebuild("requires_numeric_verifier_timeout")
    return float(declared)


def lowered_task_spec(
    task_id: str,
    task_binary: bytes,
    *,
    offline_bake: tuple[str, ...] = (),
    verifier_venv: VerifierVenv | None = None,
    isolate_verifier: bool = False,
) -> LoweredSpec:
    """Lower a rebuilt task into the rollout envelope preserving its workspace, setup and verifier.

    The task is a workspace task graded in-place in the agent's machine (``AgentMachine``):
    the agent works through the harness shell tool, its answer is the machine's final
    state (including files and running services outside the working directory), and the
    staged verifier runs behind a wrapper that preserves exit status, records the CTRF
    executed-test receipt, and emits the trailing verifier stdout.

    ``offline_bake`` is the task's image build: it executes every grade-time download
    of the base's graders (the astral uv bootstrap and its uvx warmups, the apt and
    pip installs) on the pinned base, so grading works under the controls' denied
    network policy. The recipe's own dependency installs stay in the start-time
    setup, which runs before the network is cut.

    ``verifier_venv`` is the task's dependency venv in the shared image when its tests
    need packages beyond the verifier base's own: the grader's interpreter path points
    at that venv, and a verifier-isolated task's setup copies it for the agent.
    """
    with open_task_tar(task_binary) as archive:
        files = {member.name: archive.extractfile(member).read() for member in archive.getmembers() if member.isfile()}
    document = tomllib.loads(files["task.toml"].decode())
    environment = document["environment"]
    base_ref = environment["docker_image"]
    workdir = environment.get("workdir") or DEFAULT_WORKDIR
    if workdir == "/":
        raise DeferredRebuild("requires_explicit_output_workspace")
    setup_script = setup_script_name((environment.get("setup") or {}).get("command", ""))
    verifier_timeout = _native_verifier_timeout(document)

    def resource(path: str, content: bytes, mode: str | None = None) -> TaskResource:
        payload = base64.b64encode(content).decode()
        return TaskResource(path=path, source=InlineFile(content_base64=payload), mode=mode)

    def script_mode(content: bytes) -> str | None:
        return EXECUTABLE_MODE if content.startswith(b"#!") else None

    venv_python = verifier_venv.python if verifier_venv is not None else None
    environment_variables = {"PATH": AGENT_PATH} if isolate_verifier else {}
    common = {
        "capabilities": ("shell", "filesystem"),
        "command_semantics": CommandSemantics.LINUX_PROCESS,
        "environment_variables": environment_variables,
        "working_directory": workdir,
        "setup_commands": (f"sh {SETUP_ROOT}/{setup_script}",),
    }
    if offline_bake:
        requirements = EnvironmentRequirements(
            docker_build=DockerBuildContext(
                files=(
                    resource(
                        VERIFIER_DEP_DOCKERFILE,
                        bake_recipe_dockerfile(base_ref, offline_bake).encode(),
                    ),
                )
            ),
            **common,
        )
    else:
        requirements = EnvironmentRequirements(docker_image=base_ref, **common)

    # Verifier resources stage under /tests, so strip the archive's tests/ prefix and
    # stage the original test.sh as test.source.sh behind the in-place receipt wrapper.
    # A task with a dependency venv points its grader's interpreter at that venv.
    verifier: list[TaskResource] = []
    for path in sorted(files):
        if not path.startswith("tests/"):
            continue
        staged = path.removeprefix("tests/")
        if staged == TEST_WRAPPER_PATH:
            content = files[path]
            if venv_python is not None:
                content = content.replace(TB2_VERIFIER_PYTHON.encode(), venv_python.encode())
            content = offline_uvx(content)
            verifier.append(resource(TEST_SOURCE_PATH, content, script_mode(content)))
        else:
            verifier.append(resource(staged, files[path]))
    verifier.append(resource(TEST_WRAPPER_PATH, agent_machine_test_wrapper(workdir).encode(), EXECUTABLE_MODE))
    setup = tuple(
        resource(path, files[path], script_mode(files[path]))
        for path in sorted(files)
        if path.startswith("setup_files/")
    )
    spec = TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content=files["instruction.md"].decode()),)),
        environment_requirements=requirements,
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd=workdir,
            placement=AgentMachine(),
            answer_path=None,
            timeout=verifier_timeout,
            reward=PACKAGE_REWARD,
        ),
        source=Source(
            dataset="smartie-calibforge-rebuilt", revision="1", row=task_id, importer_revision=REPAIR_IMPORTER_REVISION
        ),
        resources=ResourceGroups(verifier=tuple(verifier), all=setup),
    )
    return LoweredSpec(spec, LOWERED_RUNTIME, LOWERED_RUNTIME)


@dataclass(frozen=True)
class TaskEvidence:
    """One cohort task's rebuild outcome, as the evidence manifest records it."""

    task_id: str
    status: str
    source_archive_sha256: str | None = None
    reason: str | None = None
    base_ref: str | None = None
    workdir: str | None = None
    payload_sha256: str | None = None
    setup_sha256: str | None = None
    archive_sha256: str | None = None
    setup_uses_network: bool = False
    """The recipe kept start-time dependency installs; setup runs before the network is cut."""

    def to_dict(self) -> dict:
        """The manifest row: only the fields this task's status carries."""
        if self.status in (EXCLUDED_DECONTAMINATION, EXCLUDED_PRE_SOLVED):
            return {"task_id": self.task_id, "status": self.status}
        if self.status in (EXCLUDED_SETUP_FAILURE, EXCLUDED_VERIFIER_FAILURE, DEFERRED):
            return {"task_id": self.task_id, "status": self.status, "reason": self.reason}
        return {
            "task_id": self.task_id,
            "status": self.status,
            "source_archive_sha256": self.source_archive_sha256,
            "base_ref": self.base_ref,
            "workdir": self.workdir,
            "payload_sha256": self.payload_sha256,
            "setup_sha256": self.setup_sha256,
            "archive_sha256": self.archive_sha256,
            "setup_uses_network": self.setup_uses_network,
        }


@dataclass(frozen=True)
class _RebuildOutcome:
    """One rebuild run's staged tasks, lowered specs, evidence rows and base refs."""

    records: list[dict]
    lowered: list[dict]
    evidence: list[TaskEvidence]
    base_refs: list[str]


def _task_offline_needs(task_binary: bytes) -> tuple[str, GradeTimeNeeds]:
    """A native task's pinned base and its archived verifier's grade-time downloads."""
    with open_task_tar(task_binary) as archive:
        files = {member.name: archive.extractfile(member).read() for member in archive.getmembers() if member.isfile()}
    instructions = parse_instructions(files[ENVIRONMENT_DOCKERFILE].decode(errors="replace"))
    base_ref = _resolved_base(_single_from(instructions))
    if f"tests/{TEST_WRAPPER_PATH}" not in files:
        raise DeferredRebuild("missing_verifier_script")
    test_sh = files[f"tests/{TEST_WRAPPER_PATH}"]
    decoded = test_sh.decode(errors="replace")
    needs = grade_time_needs(decoded)
    test_files = {name: content for name, content in files.items() if name.startswith("tests/") and name.endswith(".py")}
    imported = _imported_packages(test_files)
    if needs.uvx_specs:
        # The graders' pytest runs in a uvx tool environment; its own package list
        # governs what the tests can import.
        imported = frozenset()
    else:
        declared = {p for command in needs.pip_commands for p in pip_packages(command)}
        declared |= needs.inferred_packages
        declared_names = {package.partition("==")[0] for package in declared}
        imported = frozenset(package for package in imported if package.partition("==")[0] not in declared_names)
    return base_ref, GradeTimeNeeds(
        needs.apt_packages,
        needs.installs_uv,
        needs.pip_commands,
        needs.uvx_specs,
        imported,
        needs.inferred_packages,
        needs.targets_verifier_python,
    )


def _exclusion_status(path: str, excluded: set[str]) -> TaskEvidence | None:
    """The exclusion evidence for one task id, or None when the task may rebuild."""
    if path in excluded:
        return TaskEvidence(task_id=path, status=EXCLUDED_DECONTAMINATION)
    if path in SETUP_FAILURES:
        return TaskEvidence(task_id=path, status=EXCLUDED_SETUP_FAILURE, reason=SETUP_FAILURES[path])
    if path in VERIFIER_FAILURES:
        return TaskEvidence(task_id=path, status=EXCLUDED_VERIFIER_FAILURE, reason=VERIFIER_FAILURES[path])
    if path in PRE_SOLVED:
        return TaskEvidence(task_id=path, status=EXCLUDED_PRE_SOLVED, reason=PRE_SOLVED[path])
    return None


def _offline_bake_commands(bake: BaseBake | None, path: str) -> tuple[str, ...]:
    """The image build commands one task's lowered spec carries.

    A task with a dedicated graded venv gets that venv's install, a task routed onto a
    uvx warm-batch image gets the batch's build, and every other task its base's
    shared bake.
    """
    if bake is None:
        return ()
    dedicated = bake.dedicated.get(path)
    if dedicated is not None:
        return (UV_INSTALL_COMMAND, dedicated.install)
    batch_key = bake.task_batches.get(path)
    if batch_key is not None:
        return bake.uvx_batches[batch_key]
    return bake.commands


def _first_pass_bake_inputs(
    cohort: Path, excluded: set[str]
) -> tuple[dict[str, VerifierBakeInput | DeferredRebuild], dict[str, BaseBake]]:
    """Every candidate task's bake input and its base's shared offline bake.

    A task that defers here records its reason; the second pass never rebuilds it. A
    task whose interpreter pins conflict with a pin already collected for its base
    defers here too, so one conflict cannot abort the whole cohort.
    """
    first_pass: dict[str, VerifierBakeInput | DeferredRebuild] = {}
    seen_pins: dict[tuple[str, str], str] = {}
    for path, raw in iter_task_payloads(cohort):
        if _exclusion_status(path, excluded) is not None:
            continue
        try:
            base_ref, needs = _task_offline_needs(raw)
            for command in needs.pip_commands:
                pip_packages(command)
            recipe = rebuild_task(raw)
            # The bake serves only grade-time needs; the recipe's own dependency runs
            # stay in the start-time setup. Folding every recipe's apt union and agent
            # pins into shared images blew the provider's 5 GB snapshot cap and broke
            # builds on interpreter-incompatible agent pins.
            uvx_binary = "uvx" if base_ref.startswith(TB2_BASE) else '"$HOME/.local/bin/uvx"'
            candidate = VerifierBakeInput(
                task_id=path,
                base_ref=base_ref,
                needs=needs,
                setup_uses_network=bool(recipe.dependency_commands),
                uvx_warm_batch=tuple(sorted(f"{uvx_binary} {spec} pytest --version" for spec in needs.uvx_specs)),
            )
        except DeferredRebuild as error:
            first_pass[path] = error
            continue
        task_pins = _task_grade_pins(candidate)
        conflict = next((name for name, pin in task_pins.items() if seen_pins.get((base_ref, name), pin) != pin), None)
        if conflict is not None:
            first_pass[path] = DeferredRebuild("requires_conflict_free_verifier_packages:" + conflict)
            continue
        seen_pins.update({(base_ref, name): pin for name, pin in task_pins.items()})
        first_pass[path] = candidate
    bakes = cohort_offline_bakes(task for task in first_pass.values() if isinstance(task, VerifierBakeInput))
    return first_pass, bakes


def _rebuild_cohort(cohort: Path, excluded: set[str]) -> _RebuildOutcome:
    """Rebuild each unexcluded task, staging its payload and lowered spec."""
    records: list[dict] = []
    lowered: list[dict] = []
    evidence: list[TaskEvidence] = []
    base_refs: list[str] = []
    first_pass, bakes = _first_pass_bake_inputs(cohort, excluded)

    for path, raw in iter_task_payloads(cohort):
        exclusion = _exclusion_status(path, excluded)
        if exclusion is not None:
            evidence.append(exclusion)
            continue
        source_sha256 = hashlib.sha256(raw).hexdigest()
        first = first_pass[path]
        if isinstance(first, DeferredRebuild):
            evidence.append(TaskEvidence(task_id=path, status=DEFERRED, reason=str(first)))
            continue
        base_ref = first.base_ref
        bake = bakes.get(base_ref)
        dedicated = bake.dedicated.get(path) if bake is not None else None
        venv = dedicated if dedicated is not None else (bake.task_venvs.get(path) if bake is not None else None)
        isolate = base_ref.startswith(TB2_BASE)
        try:
            rebuilt = rebuild_task(raw, isolate_verifier=isolate, venv=venv)
            spec = lowered_task_spec(
                path,
                rebuilt.task_binary,
                offline_bake=_offline_bake_commands(bake, path),
                verifier_venv=venv,
                isolate_verifier=isolate,
            )
        except DeferredRebuild as error:
            evidence.append(TaskEvidence(task_id=path, status=DEFERRED, reason=str(error)))
            continue
        base_refs.append(rebuilt.base_ref)
        evidence.append(
            TaskEvidence(
                task_id=path,
                status=REBUILT,
                source_archive_sha256=source_sha256,
                base_ref=rebuilt.base_ref,
                workdir=rebuilt.workdir,
                payload_sha256=rebuilt.payload_sha256,
                setup_sha256=rebuilt.setup_sha256,
                archive_sha256=hashlib.sha256(rebuilt.task_binary).hexdigest(),
                setup_uses_network=first.setup_uses_network,
            )
        )
        records.append({"path": path, "source": path, "task_binary": rebuilt.task_binary})
        lowered.append({"path": path, LOWERED_TASK_SPEC_COLUMN: json.dumps(spec.envelope())})
    return _RebuildOutcome(records, lowered, evidence, base_refs)


def _evidence_manifest(
    cohort: Path, excluded: Path, records: list[dict], evidence: list[TaskEvidence], base_refs: list[str]
) -> dict:
    """The admission-facing summary of one rebuild run."""
    return {
        "cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        "excluded_sha256": hashlib.sha256(excluded.read_bytes()).hexdigest(),
        "cohort_count": len(evidence),
        "excluded_count": sum(1 for row in evidence if row.status == EXCLUDED_DECONTAMINATION),
        "setup_failure_count": sum(1 for row in evidence if row.status == EXCLUDED_SETUP_FAILURE),
        "verifier_failure_count": sum(1 for row in evidence if row.status == EXCLUDED_VERIFIER_FAILURE),
        "pre_solved_count": sum(1 for row in evidence if row.status == EXCLUDED_PRE_SOLVED),
        "rebuilt_count": len(records),
        "deferred_count": sum(1 for row in evidence if row.status == DEFERRED),
        # The Atlas counter measures the snapshot identities from these refs; the
        # rebuild itself stays free of the Harbor measurement environment.
        "snapshot_identity_count": None,
        "base_refs": sorted(set(base_refs)),
        "digest_pinned": True,
        # The cohort ships no oracle solutions; these record the outcome of
        # no_oracle_qualification over the lowered specs. Rebuild alone knows neither.
        "admission": "not_run",
        "oracle_validation": "skipped",
        "tasks": [row.to_dict() for row in evidence],
    }


def main() -> None:
    """Rebuild a native cohort parquet: staged tasks + evidence manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="native cohort parquet (path, task_binary)")
    parser.add_argument("--excluded", type=Path, required=True, help="decontamination exclusion list (json array)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    excluded = set(json.loads(args.excluded.read_text()))
    outcome = _rebuild_cohort(args.cohort, excluded)
    schema = pa.schema([("path", pa.string()), ("source", pa.string()), ("task_binary", pa.binary())])
    pq.write_table(pa.Table.from_pylist(outcome.records, schema=schema), args.output / "pending-tasks.parquet")
    lowered_schema = pa.schema([("path", pa.string()), (LOWERED_TASK_SPEC_COLUMN, pa.string())])
    pq.write_table(pa.Table.from_pylist(outcome.lowered, schema=lowered_schema), args.output / "lowered-tasks.parquet")
    manifest = _evidence_manifest(args.cohort, args.excluded, outcome.records, outcome.evidence, outcome.base_refs)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "tasks"}))


if __name__ == "__main__":
    main()
