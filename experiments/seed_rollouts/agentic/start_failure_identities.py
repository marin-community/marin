# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split machine-start failures by their recorded identity, so the largest class is named."""

import json
from collections import Counter

from evalrecords.rollout_attempts import ATTEMPTS_TABLE, AttemptPhase
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ARCHIVES = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/archives"
MAX_ARCHIVES = 300


def main() -> None:
    configure_coreweave_s3()
    identities: Counter = Counter()
    messages: Counter = Counter()
    total = 0
    for entry in [item for item in StoragePath(ARCHIVES).ls() if item.isdir()][:MAX_ARCHIVES]:
        try:
            reader = ReadView(str(entry))
            rows = list(reader.iter_rows(ATTEMPTS_TABLE))
        except Exception:
            continue
        for row in rows:
            if row["phase"] != AttemptPhase.FINISHED or row.get("outcome") != "infra_error":
                continue
            if not row.get("result_blob"):
                continue
            try:
                payload = json.loads(reader.read_blob(row["result_blob"]) or b"{}")
            except Exception:
                continue
            failure = payload.get("failure") or {}
            if failure.get("operation") != "start":
                continue
            total += 1
            identities[
                (
                    failure.get("exception_type"),
                    failure.get("cause_type"),
                    failure.get("provider_status_code"),
                    failure.get("retry_disposition"),
                    failure.get("category"),
                )
            ] += 1
            detail = failure.get("diagnostics") or {}
            messages[str(detail.get("sandbox_state") or detail.get("provider_operation") or "")[:40]] += 1
    print(
        json.dumps(
            {
                "start_failures": total,
                "identities": [{"key": list(key), "count": count} for key, count in identities.most_common(8)],
                "diagnostic_tags": messages.most_common(5),
            },
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
