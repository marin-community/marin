# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise receipt reconciliation and overlapping pilot coverage."""

from fractions import Fraction

import pytest

from experiments.datakit.scripts.hero_row_locations.coverage import build_coverage
from experiments.datakit.scripts.hero_row_locations.nemotron_v21.uuid_index import sha256, stable_json


def test_coverage_counts_sealed_sources_once(tmp_path):
    def write(name, raw):
        path = tmp_path / name
        path.write_bytes(raw)
        return {"uri": str(path), "sha256": sha256(raw), "bytes": len(raw)}

    summary = {
        "target_cluster": 7,
        "complete_cluster": True,
        "selected_occurrences": 21,
        "quality_counts": {"2": 21},
        "sources": {
            "x": {"selected_occurrences": 19, "quality_counts": {"2": 19}},
            "stack-v3": {"selected_occurrences": 2, "quality_counts": {"2": 2}},
        },
    }
    seal = {
        "schema": "hero-cluster-selection-seal-v1",
        "cluster_id": 7,
        "complete_frozen_selection": True,
        "selected_sources": 2,
        "selected_occurrences": 21,
        "quality_counts": {"2": 21},
        "verified_locator_occurrences": 2,
        "objects": {
            "selection-summary.json": write("summary.json", stable_json(summary)),
            "source-coverage.csv": write(
                "coverage.csv", b"source,selected_occurrences,verified_located_occurrences\nx,19,1\nstack-v3,2,1\n"
            ),
        },
    }
    selection = write("selection.json", stable_json(seal))
    del selection["bytes"]
    receipt = {
        "schema": "hero-nemotron-code-audited-row-locations-v1",
        "cluster": 7,
        "source": "x",
        "complete_source_locators": True,
        "complete_cluster": False,
        "selection_seal": selection,
        "provider_files": 4,
        "selected_occurrences": 19,
        "quality_counts": {"2": 19},
        "counts": {"selected_main_occurrences": 19, "alternate_physical_witnesses": 3},
    }
    pin = write("x.json", stable_json(receipt))
    coverage = build_coverage(selection, [pin], Fraction(95, 100))
    assert coverage["verified_occurrences"] == 20
    assert coverage["remaining_by_source"] == {"stack-v3": 1}
    assert coverage["target_occurrences"] == 20
    assert coverage["target_reached"]
    with pytest.raises(ValueError, match="repeated source receipt"):
        build_coverage(selection, [pin, pin], Fraction(95, 100))
    wrong_selection = write("wrong.json", stable_json({**receipt, "selection_seal": {"uri": "another-selection"}}))
    with pytest.raises(ValueError, match="does not reconcile"):
        build_coverage(selection, [wrong_selection], Fraction(95, 100))

    stack = {
        **receipt,
        "source": "stack-v3",
        "schema": "hero-stack-v3-audited-row-locations-v1",
        "complete_source_locators": False,
        "selected_occurrences": 2,
        "quality_counts": {"2": 2},
        "verified_occurrences": 1,
        "verified_quality_counts": {"2": 1},
        "counts": {"selected_main_occurrences": 2},
    }
    stack["verification_audit"] = write(
        "stack-audit.json",
        stable_json({**stack, "schema": "hero-stack-v3-row-location-audit-v1", "audited": True}),
    )
    partial = write("stack.json", stable_json(stack))
    assert build_coverage(selection, [pin, partial], Fraction(1))["verified_occurrences"] == 20
    inflated = write("stack-inflated.json", stable_json({**stack, "verified_occurrences": 2}))
    with pytest.raises(ValueError, match="Stack replacement audit"):
        build_coverage(selection, [pin, inflated], Fraction(1))
