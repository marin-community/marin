# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fill the grader's dependency caches while setup still has the network.

Setup installs dependencies as root, but the shared-source grader runs the test
command as its own user with ``HOME=/home/taskcompendium-grade``. Go modules
and toolchains, Maven, Gradle, Cargo and NuGet packages, corepack's package
managers and Hardhat's compilers are cached under that home, so a grader whose
network is blocked starts with an empty cache and fails before any test runs.
Setup therefore runs the task's own test command once, as the grader with the
grader's home, in a throwaway copy of the workspace.
"""

import json
import re
import shlex
import zlib
from dataclasses import dataclass

from experiments.post_training.task_curation.datasets.swe_rebench_v2.checkout import TESTBED, _unwrap_bash_c

GRADER_HOME = "/home/taskcompendium-grade"
SOURCE_INPUT = "setup_files/taskcompendium-source-input.zlib"
# The shared-source bootstrap begins here. The warm-up runs just before it, after
# the task's dependencies are installed and before the workspace is snapshotted.
BOOTSTRAP = 'control_python=""\n'
# The native test.sh exports the task's test environment just before reading the test command.
TEST_COMMAND = re.compile(
    r"(?P<test_env>(?:^export [A-Za-z_][A-Za-z0-9_]*=[^\n]*\n)*)"
    r"^IFS= read -r -d '' HARBOR_TEST_CMD <<'HARBOR_TEST_CMD_EOF'\n(?P<command>.*?)\nHARBOR_TEST_CMD_EOF\n",
    re.DOTALL | re.MULTILINE,
)
DELIMITER = "GRADER_WARMUP_TEST_CMD_EOF"
# Keeps setup within the controls' 600 s setup limit. Dependencies download
# before tests start, so a warm-up cut short still fills the caches.
WARMUP_TIMEOUT = 300
# Without a committed Cargo.lock, Cargo re-resolves against the crates.io index on every run.
# Offline mode resolves from the index and crates the warm-up cached in the image's CARGO_HOME.
CARGO_OFFLINE = (
    'if [ -n "${CARGO_HOME:-}" ] && [ ! -e "$CARGO_HOME/config.toml" ]; then\n'
    "printf '[net]\\noffline = true\\n' > \"$CARGO_HOME/config.toml\"\n"
    "fi\n"
)
# The warm-up writes the shared Cargo cache as the grader; the agent must still read and extend it.
CARGO_SHARED = 'if [ -n "${CARGO_HOME:-}" ] && [ -d "$CARGO_HOME" ]; then chmod -R a+rwX "$CARGO_HOME" || true; fi\n'
# Test tools leave files in the shared temp directories, which the agent could not replace.
SHARED_TEMP_DIRS = "/tmp /var/tmp"


@dataclass(frozen=True)
class GraderTest:
    test_env: str
    command: str
    grader_uid: int


def native_grader_test(source_input: bytes) -> GraderTest:
    """Return the native test environment, test command and grader uid from a package's bootstrap input."""
    payload = json.loads(zlib.decompress(source_input))
    script = bytes.fromhex(payload["tests"]["test.sh"]).decode()
    matches = list(TEST_COMMAND.finditer(script))
    if len(matches) != 1:
        raise ValueError("Expected exactly one HARBOR_TEST_CMD in the native test script")
    test_env, command = matches[0]["test_env"], matches[0]["command"]
    if DELIMITER in command:
        raise ValueError("The native test command contains the warm-up heredoc delimiter")
    return GraderTest(test_env, command, payload["contract"]["grader_uid"])


def warmup_script(test: GraderTest) -> str:
    """Run the test command as the grader in a copy of the workspace, then discard the copy."""
    inner = shlex.quote(f'timeout -k 10 {WARMUP_TIMEOUT} bash -lc "$GRADER_WARMUP_TEST_CMD"')
    return (
        "grader_warmup=$(mktemp -d /tmp/grader-warmup.XXXXXX)\n"
        f'cp -a {TESTBED}/. "$grader_warmup" || true\n'
        f'chown -R {test.grader_uid}:{test.grader_uid} "$grader_warmup" || true\n'
        f"IFS= read -r -d '' GRADER_WARMUP_TEST_CMD <<'{DELIMITER}' || true\n"
        f"{test.command}\n"
        f"{DELIMITER}\n"
        "export GRADER_WARMUP_TEST_CMD=\"${GRADER_WARMUP_TEST_CMD%$'\\n'}\"\n"
        f'(\ncd "$grader_warmup" || exit\n{test.test_env}'
        f"setpriv --reuid={test.grader_uid} --regid={test.grader_uid} --clear-groups "
        f"env HOME={GRADER_HOME} bash -lc {inner}\n) >/dev/null 2>&1 || true\n"
        f"pkill -KILL -u {test.grader_uid} || true\n"
        'rm -rf "$grader_warmup"\n'
        f"find {SHARED_TEMP_DIRS} -xdev -mindepth 1 -maxdepth 1 -user {test.grader_uid} -exec rm -rf {{}} + || true\n"
        f"{CARGO_OFFLINE}"
        f"{CARGO_SHARED}"
        "unset GRADER_WARMUP_TEST_CMD\n"
    )


def warmed_bash_setup(command: str, test: GraderTest) -> str:
    """Insert the grader warm-up before the shared-source bootstrap of a ``bash -c`` setup."""
    script = _unwrap_bash_c(command)
    if script is None:
        raise ValueError("Expected the release's explicit bash -c setup")
    if DELIMITER in script:
        return command
    if script.count(BOOTSTRAP) != 1:
        raise ValueError("Expected exactly one shared-source bootstrap in the setup")
    return shlex.join(["bash", "-c", script.replace(BOOTSTRAP, warmup_script(test) + BOOTSTRAP)])
