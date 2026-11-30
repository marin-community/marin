# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from taskforge.proposal import TaskProposal
from taskforge.test_support import sample_proposal


@pytest.fixture
def proposal() -> TaskProposal:
    return sample_proposal()
