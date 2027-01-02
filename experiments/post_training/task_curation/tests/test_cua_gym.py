# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CUA-Gym office-family conversion behavior."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from taskcompendium.models import AgentMachine, ScriptGrader, Source
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import cua_gym
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

TASK_ID = "004581cf-4541-5419-8147-4ebb5965935a"


def _bundle(
    *,
    task_id: str = TASK_ID,
    app_type: str = "libreoffice_calc",
    instruction: str = "Apply a custom validation to cell E2.",
    config: list[dict] | None = None,
    reward: str = "def verify_task(file_path):\n    return 0.0\n",
    setup_bytes: bytes = b"from openpyxl import Workbook\nWorkbook().save('/home/user/out.xlsx')\n",
    setup_name: str = "initial_setup.py",
    download_url: str = "./initial_setup.py",
    download_path: str = "/home/user/initial_setup.py",
):
    if config is None:
        config = [
            {"type": "download", "parameters": {"files": [{"url": download_url, "path": download_path}]}},
            {"type": "execute", "parameters": {"command": f"python3 {download_path}"}},
        ]
    task = {
        "id": task_id,
        "app_type": app_type,
        "instruction": instruction,
        "config": config,
        "evaluator": {"type": "python", "url": "./reward.py"},
    }
    setup_member = f"{task_id}/{setup_name}"
    members = {
        "task.json": json.dumps(task).encode(),
        "reward.py": reward.encode(),
        setup_name: setup_bytes,
    }
    row = RawRow(
        id=task_id,
        source=Source(dataset=cua_gym.REPO, revision=cua_gym.REVISION, row=task_id, importer_revision="test"),
        data={
            "id": task_id,
            "instruction": instruction,
            "app_type": app_type,
            "setup_kind": "py" if setup_name.endswith(".py") else "asset",
            "archive_path": cua_gym.ARCHIVE_PATH,
            "archive_member": task_id,
            "task_json_member": f"{task_id}/task.json",
            "reward_member": f"{task_id}/reward.py",
            "setup_file_members": [setup_member],
        },
    )
    return row, {task_id: members}


def _convert(**kwargs):
    row, files = _bundle(**kwargs)
    return cua_gym.convert_row_with_files(row, files)


def test_declaration_is_licensed_rlvr_cua_source_with_one_desktop_snapshot():
    source = all_sources()[cua_gym.SOURCE_ID]
    assert source.info.id == "xlangai:CUA-Gym"
    assert source.declaration.type == "RLVR"
    assert source.declaration.status == "Available"
    assert source.declaration.daytona_safety == "safe"
    assert source.info.daytona_snapshot_count == 1
    assert source.name in runnable_sources()
    source.require_license()
    assert source.config.dataset.revision == cua_gym.REVISION
    assert source.config.source.files == (cua_gym.TASKS_PARQUET, cua_gym.ARCHIVE_PATH)


def test_calc_task_stages_bundle_and_uses_pinned_desktop_image():
    task = _convert()
    assert task.id == f"xlangai_cua_gym:{TASK_ID}"
    environment = task.environment_requirements
    assert environment.docker_image.startswith("cr.hf.co/open-athena/cua-desktop-office@sha256:")
    assert environment.docker_build is None
    assert environment.network.value == "deny"
    assert (environment.cpus, environment.memory_mb, environment.storage_mb) == (2, 4096, 10240)
    assert environment.working_directory == "/home/user"
    assert environment.setup_commands[0] == "/usr/local/bin/cua-desktop-session start"
    assert environment.setup_commands[1] == f"bash /setup_files/{TASK_ID}/setup.sh"
    provider = environment.tool_providers["desktop"]
    assert provider.action_interface == "desktop-v1"
    assert provider.initial_state == {"display": ":0", "width": 1024, "height": 768}
    assert [tool.name for tool in task.interaction_tools] == ["screenshot", "click", "key", "type_text"]
    assert isinstance(task.grader, ScriptGrader) and isinstance(task.grader.placement, AgentMachine)
    assert task.grader.argv == ("python3", "/tests/cua_grade.py")
    assert task.answer_type.value == "workspace_state"
    worker = {resource.path: base64.b64decode(resource.source.content_base64) for resource in task.resources.worker}
    assert f"setup_files/{TASK_ID}/initial_setup.py" in worker
    setup_script = worker[f"setup_files/{TASK_ID}/setup.sh"].decode()
    assert "SETTINGS = {" in setup_script
    assert "null" not in setup_script
    assert "cua-desktop-session" not in setup_script
    assert "cp /setup_files/" in setup_script
    assert "python3 - <<'CUA_SETUP_CAPTURE'" in setup_script
    assert "/tmp/cua-ready.json" in setup_script
    verifier = {resource.path: base64.b64decode(resource.source.content_base64) for resource in task.resources.verifier}
    assert set(verifier) == {"reward.py", "cua_grade.py", "meta.json"}
    meta = json.loads(verifier["meta.json"])
    assert meta["mode"] == "verify_task" and meta["arg_name"] == "file_path" and meta["arg_kind"] == "file"
    assert meta["all_suffixes"] == sorted(cua_gym.DOCUMENT_SUFFIXES)


def test_writer_asset_bundle_lowers_open_and_sleep_with_standalone_reward():
    config = [
        {
            "type": "download",
            "parameters": {"files": [{"url": "./report.docx", "path": "/home/user/report.docx"}]},
        },
        {"type": "open", "parameters": {"path": "/home/user/report.docx"}},
        {"type": "sleep", "parameters": {"seconds": 2}},
    ]
    task = _convert(
        app_type="libreoffice_writer",
        config=config,
        reward="print('REWARD: 0')\n",
        setup_bytes=b"template",
        setup_name="report.docx",
        download_url="./report.docx",
        download_path="/home/user/report.docx",
    )
    worker = {resource.path: base64.b64decode(resource.source.content_base64) for resource in task.resources.worker}
    setup = worker[f"setup_files/{TASK_ID}/setup.sh"].decode()
    assert "cua-launch --name open --wait 1 open /home/user/report.docx" in setup
    assert "sleep 2" in setup
    meta = json.loads(
        base64.b64decode(
            next(resource for resource in task.resources.verifier if resource.path == "meta.json").source.content_base64
        )
    )
    assert meta["mode"] == "main"


def test_non_office_family_is_outside_phase_without_guessing():
    result = _convert(app_type="vscode")
    assert isinstance(result, ImportRejection)
    assert result.reason == "app_family_outside_office_scope"


def test_setup_with_missing_module_is_rejected():
    result = _convert(setup_bytes=b"import seaborn\n")
    assert isinstance(result, ImportRejection)
    assert result.reason == "unsupported_setup_dependencies"


def test_setup_with_unavailable_binary_is_rejected():
    result = _convert(setup_bytes=b"import subprocess\nsubprocess.run(['code', '--install-extension', 'x'])\n")
    assert isinstance(result, ImportRejection)
    assert result.reason == "unsupported_setup_binary"


def test_reward_with_multiple_required_arguments_is_rejected():
    result = _convert(reward="def verify_task(file_path, target):\n    return 0.0\n")
    assert isinstance(result, ImportRejection)
    assert result.reason == "unsupported_reward_signature"


def test_missing_archive_member_is_rejected():
    row, files = _bundle()
    del files[TASK_ID]["reward.py"]
    result = cua_gym.convert_row_with_files(row, files)
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_archive_member"


def test_network_download_is_rejected():
    row, files = _bundle(
        config=[
            {
                "type": "download",
                "parameters": {"files": [{"url": "https://example.com/setup.py", "path": "/home/user/setup.py"}]},
            },
            {"type": "execute", "parameters": {"command": "python3 /home/user/setup.py"}},
        ]
    )
    result = cua_gym.convert_row_with_files(row, files)
    assert isinstance(result, ImportRejection)
    assert result.reason == "network_setup"


def test_unbounded_while_true_is_rejected_but_bounded_loop_is_allowed():
    unbounded = _convert(setup_bytes=b"while True:\n    pass\n")
    assert isinstance(unbounded, ImportRejection)
    assert unbounded.reason == "unsupported_setup_interaction"
    bounded = _convert(setup_bytes=b"while True:\n    break\n")
    assert not isinstance(bounded, ImportRejection)


def test_grader_workspace_snapshot_detects_changes_and_ignores_cua_scratch(tmp_path):
    source = cua_gym.CUA_GRADE_SCRIPT
    start = source.index("def _workspace_snapshot(meta):")
    end = source.index("\ndef _coerce_reply", start)
    home = tmp_path / "home"
    scratch = tmp_path / "tmp"
    home.mkdir()
    scratch.mkdir()
    book = home / "book.xlsx"
    book.write_bytes(b"initial")
    (scratch / "cua-probe.png").write_bytes(b"ignore")
    (home / "notes.log").write_bytes(b"ignore")
    code = source[start:end].replace('("/home/user", "/tmp")', f"({str(home)!r}, {str(scratch)!r})")
    namespace = {"os": os, "Path": Path}
    exec(code, namespace)
    snapshot = namespace["_workspace_snapshot"]
    meta = {"preferred_suffixes": [".xlsx"], "all_suffixes": [".xlsx"]}
    ready = snapshot(meta)
    assert set(ready) == {str(book)}
    assert snapshot(meta) == ready
    (home / "answer.xlsx").write_bytes(b"new")
    assert snapshot(meta) != ready
