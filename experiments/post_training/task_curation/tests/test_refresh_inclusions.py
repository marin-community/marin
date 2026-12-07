# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Only an explicit inclusion ruling can require a source in the next refresh."""

import pytest

from experiments.post_training.task_curation.release_stages.refresh_inclusions import (
    InclusionObligation,
    InclusionState,
    SourceRefreshRule,
    require_refresh_inclusions,
)


def test_waiver_expiry_does_not_manufacture_an_inclusion_obligation():
    expiry_only = SourceRefreshRule(source_id="Fixture:expired", waiver_expiry="preview_refresh_strict_audit_passes")
    required = SourceRefreshRule(
        source_id="Fixture:required",
        inclusion_obligation=InclusionObligation(ruling="Explicit user requirement"),
        waiver_expiry="preview_refresh_strict_audit_passes",
    )
    with pytest.raises(ValueError, match="Fixture:required"):
        require_refresh_inclusions((), (), (expiry_only, required))
    checks = require_refresh_inclusions((required.source_id,), (), (expiry_only, required))
    assert [(row.source_id, row.state) for row in checks] == [(required.source_id, InclusionState.INCLUDED)]
    fulfilled = require_refresh_inclusions((), (required.source_id,), (required,))
    assert fulfilled[0].state is InclusionState.FULFILLED
