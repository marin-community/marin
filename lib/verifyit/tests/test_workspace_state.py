# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from verifyit.grade import Status, run


def write_contract(tmp_path: Path, assertions: list[dict]) -> tuple[Path, Path]:
    work = tmp_path / "work"
    work.mkdir()
    tests = tmp_path / "tests"
    tests.mkdir()
    spec = tests / "verifier.toml"
    spec.write_text('mode = "workspace_state"\n')
    (tests / "workspace-state.json").write_text(json.dumps(assertions))
    return spec, work


def test_workspace_state_checks_content_tree_and_permissions(tmp_path):
    spec, root = write_contract(
        tmp_path,
        [
            {"path": "results", "kind": "directory", "entries": ["result.json"]},
            {
                "path": "results/result.json",
                "kind": "file",
                "reference": "reference.json",
                "format": "json",
                "mode": 0o640,
            },
            {"path": "scratch", "kind": "absent"},
        ],
    )
    (spec.parent / "reference.json").write_text('{"status": "done", "count": 3}')
    results = root / "results"
    results.mkdir()
    result = results / "result.json"
    result.write_text('{"count":3,"status":"done"}')
    result.chmod(0o640)
    assert run(spec, root).reward == 1

    result.chmod(0o644)
    wrong_permissions = run(spec, root)
    assert wrong_permissions.reward == 0
    assert wrong_permissions.detail["checks"] == [
        {"name": "results", "passed": True, "weight": 1},
        {"name": "results/result.json", "passed": False, "weight": 1},
        {"name": "scratch", "passed": True, "weight": 1},
    ]
    result.chmod(0o640)
    (results / "extra").touch()
    assert run(spec, root).reward == 0
    (results / "extra").unlink()
    result.write_text('{"count":3.0,"status":"done"}')
    assert run(spec, root).reward == 0


def test_workspace_state_distinguishes_bad_contract_from_link_output(tmp_path):
    spec, root = write_contract(tmp_path, [{"path": "link/result", "kind": "file", "reference": "expected"}])
    (spec.parent / "expected").write_text("result")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "result").write_text("result")
    (root / "link").symlink_to(outside, target_is_directory=True)
    verdict = run(spec, root)
    assert (verdict.status, verdict.reward) == (Status.SCORED, 0)

    (spec.parent / "workspace-state.json").write_text('[{"path":"../outside/result","kind":"file"}]')
    assert run(spec, root).status is Status.INVALID_TASK
