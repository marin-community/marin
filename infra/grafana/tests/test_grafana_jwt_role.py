# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jmespath
import pytest
from grafana_jwt_role import role_attribute_path


def _role(expression: str, claims: dict[str, object]) -> str:
    return jmespath.search(expression, claims)


def test_listed_emails_get_editor_and_all_other_users_get_viewer():
    expression = role_attribute_path(" ops@openathena.ai, oncall@openathena.ai ,")

    assert _role(expression, {"email": "ops@openathena.ai"}) == "Editor"
    assert _role(expression, {"email": "oncall@openathena.ai"}) == "Editor"
    assert _role(expression, {"email": "reader@openathena.ai"}) == "Viewer"
    assert _role(expression, {"sub": "no-email-claim"}) == "Viewer"


def test_empty_list_gives_viewer_to_all_users():
    assert _role(role_attribute_path(""), {"email": "ops@openathena.ai"}) == "Viewer"


@pytest.mark.parametrize("entry", ["x@openathena.ai'], email) || 'Admin", "Ops@openathena.ai", "ops"])
def test_entry_that_is_not_a_lowercase_email_is_rejected(entry):
    with pytest.raises(ValueError, match="entry 1"):
        role_attribute_path(f"ops@openathena.ai,{entry}")
