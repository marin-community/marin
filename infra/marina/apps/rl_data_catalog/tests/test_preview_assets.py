# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from infra.marina.apps.rl_data_catalog import release_check
from infra.marina.apps.rl_data_catalog.build_assets import CONSUMER_EVIDENCE, STATUS_EXTRAS
from infra.marina.apps.rl_data_catalog.prepare_preview import APP_SOURCE, prepare_preview


@pytest.mark.timeout(180)
def test_preview_build_and_verification_preserve_checkout_and_refuse_changed_generated_assets(
    tmp_path: Path, local_status_assets
) -> None:
    checkout = release_check.ROOT
    tracked = release_check.git("ls-files", str(APP_SOURCE)).splitlines()
    original = {path: (checkout / path).read_bytes() for path in tracked}
    inventory = tmp_path / "inventory.json"
    inventory.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "kind": "full_population_oracle_inventory",
                "sources": 0,
                "retained_tasks": 0,
                "rows": [],
            }
        )
    )
    counts = tmp_path / "counts.json"
    counts.write_text('{"version":1,"sources":[]}')
    package = tmp_path / "preview"
    prepare_preview(checkout, package, inventory, counts)
    head = release_check.git("rev-parse", "HEAD")
    release_check.check_package(package, head, counts.read_bytes(), inventory.read_bytes())
    for relative in (STATUS_EXTRAS, CONSUMER_EVIDENCE):
        path = package / relative
        raw = path.read_bytes()
        path.write_bytes(raw + b"\nchanged")
        with pytest.raises(ValueError, match="Package source differs"):
            release_check.check_package(package, head, counts.read_bytes(), inventory.read_bytes())
        path.write_bytes(raw)
    assert {path: (checkout / path).read_bytes() for path in tracked} == original
