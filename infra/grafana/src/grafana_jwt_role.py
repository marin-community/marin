# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grafana JWT role mapping from the operator email list.

Grafana evaluates `auth.jwt.role_attribute_path` (JMESPath) against the
Cloudflare Access JWT claims at each login. The entrypoint prints this
expression into `GF_AUTH_JWT_ROLE_ATTRIBUTE_PATH` before Grafana starts.
"""

import os
import re

EDITOR_EMAILS_ENV = "GRAFANA_EDITOR_EMAILS"
# Lowercase only, and no quote characters, so that no entry can change the expression.
EMAIL_PATTERN = re.compile(r"[a-z0-9._%+-]+@[a-z0-9-]+(\.[a-z0-9-]+)+")
VIEWER_ONLY = "'Viewer'"


def role_attribute_path(editor_emails: str) -> str:
    """Return a JMESPath that gives Editor to each listed `email` claim and Viewer to all other users.

    Args:
        editor_emails: Comma-separated lowercase email addresses. Empty gives Viewer to all users.
    """
    emails = [entry.strip() for entry in editor_emails.split(",") if entry.strip()]
    for index, email in enumerate(emails):
        if not EMAIL_PATTERN.fullmatch(email):
            raise ValueError(f"{EDITOR_EMAILS_ENV} entry {index} is not a lowercase email address")
    if not emails:
        return VIEWER_ONLY
    listed = ", ".join(f"'{email}'" for email in emails)
    return f"contains([{listed}], email) && 'Editor' || 'Viewer'"


if __name__ == "__main__":
    print(role_attribute_path(os.environ.get(EDITOR_EMAILS_ENV, "")))
