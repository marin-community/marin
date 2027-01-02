# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for removing OpenSWE-OSS resolver writes from native Dockerfiles."""

import base64
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from experiments.post_training.task_curation.datasets.openswe_oss import repair_release

# Every distinct /etc/resolv.conf-writing RUN pattern in the 36,715-row cohort.
RESOLV_PATTERNS = {
    "ait-core-overwrite-with-curl": (
        'RUN echo "nameserver 8.8.8.8" > /etc/resolv.conf && \\\n'
        "    bash -lc 'curl -s -I https://mirrors.cloud.aliyuncs.com 2>&1 | head -1 || "
        'echo "Network check completed"\'\n',
        "RUN bash -lc 'curl -s -I https://mirrors.cloud.aliyuncs.com 2>&1 | head -1 || "
        'echo "Network check completed"\'\n',
    ),
    "geocat-overwrite-and-append": (
        'RUN echo "Retrying DNS configuration" && \\\n'
        '    echo "nameserver 8.8.8.8" > /etc/resolv.conf && \\\n'
        '    echo "nameserver 8.8.4.4" >> /etc/resolv.conf\n',
        "",
    ),
    "rovr-overwrite-with-apt-mirror-rewrite": (
        "RUN echo 'nameserver 8.8.8.8' > /etc/resolv.conf && \\\n"
        "    if [ -f /etc/apt/sources.list ]; then \\\n"
        "        sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list; \\\n"
        "    fi && \\\n"
        "    if [ -f /etc/apt/sources.list.d/debian.sources ]; then \\\n"
        "        sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources; \\\n"
        "    fi\n",
        "RUN if [ -f /etc/apt/sources.list ]; then sed -i 's/deb.debian.org/mirrors.aliyun.com/g' "
        "/etc/apt/sources.list; fi && \\\n"
        "    if [ -f /etc/apt/sources.list.d/debian.sources ]; then "
        "sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources; fi\n",
    ),
    "tuf-append-twice": (
        'RUN echo "nameserver 8.8.8.8" >> /etc/resolv.conf && \\\n'
        '    echo "nameserver 8.8.4.4" >> /etc/resolv.conf\n',
        "",
    ),
    "sinol-overwrite-then-append": (
        'RUN echo "nameserver 8.8.8.8" > /etc/resolv.conf && \\\n' '    echo "nameserver 8.8.4.4" >> /etc/resolv.conf\n',
        "",
    ),
    "binderbot-single-append": (
        'RUN echo "nameserver 8.8.8.8" >> /etc/resolv.conf\n',
        "",
    ),
    "poetry-single-quotes": (
        "RUN echo 'nameserver 8.8.8.8' >> /etc/resolv.conf && \\\n"
        "    echo 'nameserver 1.1.1.1' >> /etc/resolv.conf\n",
        "",
    ),
    "skypilot-overwrite-with-apt-install": (
        'RUN echo "nameserver 8.8.8.8" > /etc/resolv.conf && \\\n'
        '    echo "nameserver 1.1.1.1" >> /etc/resolv.conf && \\\n'
        "    apt-get update && \\\n"
        "    apt-get install -qq -y \\\n"
        "    g++ \\\n"
        "    gcc \\\n"
        "    make \\\n"
        "    curl \\\n"
        "    git \\\n"
        "    wget \\\n"
        "    libssl-dev \\\n"
        "    libffi-dev \\\n"
        "    python3-dev \\\n"
        "    build-essential \\\n"
        "    openssh-client \\\n"
        "    ca-certificates \\\n"
        "    net-tools \\\n"
        "    dnsutils \\\n"
        "    iputils-ping \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n",
        "RUN apt-get update && \\\n"
        "    apt-get install -qq -y g++ gcc make curl git wget libssl-dev libffi-dev python3-dev "
        "build-essential openssh-client ca-certificates net-tools dnsutils iputils-ping && \\\n"
        "    rm -rf /var/lib/apt/lists/*\n",
    ),
}

PREAMBLE = (
    "FROM openswe-python-3.12\n"
    'COPY --from=atlas-openswe-repository ["/context/repo", "/testbed"]\n'
    "WORKDIR /testbed/\n"
)
REPOSITORY_PREAMBLE = PREAMBLE.replace(
    'COPY --from=atlas-openswe-repository ["/context/repo", "/testbed"]\n', "COPY repo /testbed\n"
)
POSTAMBLE = "RUN bash -lc 'pip install -e .'\n"


def _native_text(pattern: str, *, repository_copy: bool = False) -> str:
    preamble = REPOSITORY_PREAMBLE if repository_copy else PREAMBLE
    return preamble + pattern + POSTAMBLE


def _resource(path: str, content: bytes) -> dict:
    return {"path": path, "source": {"kind": "inline_file", "content_base64": base64.b64encode(content).decode()}}


def _row(native_pattern: str | None) -> dict:
    native_env = _native_text(native_pattern or "")
    native_repo = _native_text(native_pattern or "", repository_copy=True)
    native_hash = hashlib.sha256(native_repo.encode()).hexdigest()
    environment_dockerfile = (
        "FROM atlas-openswe-native-environment\n"
        f'LABEL atlas.openswe.config="openswe_oss" atlas.openswe.native-dockerfile="{native_hash}"\n'
        "WORKDIR /testbed\n"
    )
    task_toml = (
        'version = "1.0"\n\n'
        "[metadata]\n"
        'tasktrove_source = "GAIR__OpenSWE__openswe_oss"\n'
        f'native_dockerfile_sha256 = "{native_hash}"\n'
    )
    repository_dockerfile = (
        "FROM alpine/git:2.49.1\n"
        "WORKDIR /context\n"
        "RUN git init -q repo && git -C repo fetch --no-write-fetch-head --no-recurse-submodules "
        "https://example.test/project.git abc:refs/heads/base && git -C repo checkout -q --detach abc\n"
        "COPY native.Dockerfile /context/Dockerfile\n"
    )
    resources = [
        _resource("environment/Dockerfile", environment_dockerfile.encode()),
        _resource("environment/native/Dockerfile", native_env.encode()),
        _resource("environment/repository/Dockerfile", repository_dockerfile.encode()),
        _resource("environment/repository/native.Dockerfile", native_repo.encode()),
        _resource("environment/grader/keep.txt", b"untouched\n"),
        _resource("task.toml", task_toml.encode()),
    ]
    task = {
        "id": "openswe-oss-repair-fixture",
        "context": {"events": [{"type": "message", "role": "user", "content": "Fix it."}]},
        "source": {"dataset": "fixture", "revision": "1", "row": "0", "importer_revision": "1"},
        "answer_type": "workspace_state",
        "answer_format": {"kind": "plain_text"},
        "environment_requirements": {"setup_commands": ["true"]},
        "resources": {"verifier": resources},
        "grader": {"kind": "none", "reason": "native harness"},
        "tags": ["harbor"],
    }
    encoded = json.dumps(task, ensure_ascii=False)
    return {"path": "fixture", "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def _resources(row: dict) -> dict[str, bytes]:
    task = json.loads(row["task_spec"])
    return {
        resource["path"]: base64.b64decode(resource["source"]["content_base64"], validate=True)
        for resource in task["resources"]["verifier"]
    }


@pytest.mark.parametrize("name", sorted(RESOLV_PATTERNS))
def test_each_resolv_write_pattern_is_removed_without_touching_other_instructions(name: str):
    pattern, expected = RESOLV_PATTERNS[name]
    row = _row(pattern)
    original = _resources(row)
    repaired = repair_release.repair_row(row)
    assert repaired is not row
    new = _resources(repaired)
    assert new["environment/native/Dockerfile"].decode() == PREAMBLE + expected + POSTAMBLE
    assert new["environment/repository/native.Dockerfile"].decode() == REPOSITORY_PREAMBLE + expected + POSTAMBLE
    assert "/etc/resolv.conf" not in new["environment/native/Dockerfile"].decode()
    assert "/etc/resolv.conf" not in new["environment/repository/native.Dockerfile"].decode()
    assert new["environment/repository/Dockerfile"] == original["environment/repository/Dockerfile"]
    assert new["environment/grader/keep.txt"] == original["environment/grader/keep.txt"]
    new_hash = hashlib.sha256(new["environment/repository/native.Dockerfile"]).hexdigest()
    assert new_hash in new["task.toml"].decode()
    assert new_hash in new["environment/Dockerfile"].decode()
    assert hashlib.sha256(repaired["task_spec"].encode()).hexdigest() == repaired["task_sha256"]


def test_mirror_rewrite_is_preserved_when_resolver_write_shares_its_run():
    pattern, _ = RESOLV_PATTERNS["rovr-overwrite-with-apt-mirror-rewrite"]
    repaired = repair_release.repair_row(_row(pattern))
    text = _resources(repaired)["environment/native/Dockerfile"].decode()
    assert "sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list" in text
    assert "sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources" in text


def test_dns_only_run_drops_its_comment_banner_but_mixed_run_keeps_its_banner():
    dns_only = "# Configure DNS to help with network issues\n" + RESOLV_PATTERNS["poetry-single-quotes"][0]
    repaired = repair_release.repair_native_dockerfile(PREAMBLE + dns_only + POSTAMBLE)[0]
    assert "Configure DNS" not in repaired
    assert "/etc/resolv.conf" not in repaired
    mixed = "# Fix DNS and APT sources list\n" + RESOLV_PATTERNS["rovr-overwrite-with-apt-mirror-rewrite"][0]
    repaired_mixed = repair_release.repair_native_dockerfile(PREAMBLE + mixed + POSTAMBLE)[0]
    assert "# Fix DNS and APT sources list\n" in repaired_mixed
    assert "mirrors.aliyun.com" in repaired_mixed


def test_unaffected_row_is_byte_identical():
    row = _row(None)
    assert repair_release.repair_row(row) is row


def test_repair_release_refuses_unpinned_input_and_overwrite(tmp_path, monkeypatch):
    source = tmp_path / "source.parquet"
    rows = [_row(RESOLV_PATTERNS["binderbot-single-append"][0]), _row(None)]
    pq.write_table(pa.Table.from_pylist(rows), source)
    monkeypatch.setattr(repair_release, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    destination = tmp_path / "release.parquet"
    summary = repair_release.repair_release(source, destination, batch_size=1)
    assert summary == repair_release.RepairSummary(rows=2, changed_rows=1, removed_resolv_writes=1)
    repaired_rows = pq.read_table(destination).to_pylist()
    assert [row["path"] for row in repaired_rows] == ["fixture", "fixture"]
    assert repaired_rows[1] == rows[1]
    with pytest.raises(FileExistsError):
        repair_release.repair_release(source, destination)
    monkeypatch.setattr(repair_release, "SOURCE_SHA256", "0" * 64)
    with pytest.raises(ValueError):
        repair_release.repair_release(source, tmp_path / "refused.parquet")
