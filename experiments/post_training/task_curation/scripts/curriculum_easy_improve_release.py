# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build the curriculum-easy improve candidate release for #12695.

The #105 control audit (comment 7410691106) flagged 17 tasks whose hidden tests or
environment cannot grade any correct submission, and the #12843 drops never bound
through the ruled document, so nothing enforced them. The 2026-12-04 control pass then
measured 6 further grader defects: tasks whose tests hard-fail pytest collection when
the deliverable is absent, so the grader cannot reward the noop control (the #12449
import-attribution family; coordinator ruling, message c37ae47a). This script loads
the served v1 release and the run-consumed v2 release by pinned revision, verifies
both pins' row hashes, writes the candidate ``tasks.parquet`` — the v2 release's own
bytes minus the 17 audit rows and the 6 control-verified rows — plus its
``improvement-lineage.json``, uploads the 48-row exclusion census (the receipt the
ruled document cites: the 17 audit rows, the 6 control-verified grader defects, and
the 25 prior f3/env drops #12843 promised) under the Atlas improve prefix, and
creates the private candidate release repo.

Run with ``HF_TOKEN`` present:

    uv run --project . python \
        experiments/post_training/task_curation/scripts/curriculum_easy_improve_release.py \
        [--output-root /tmp/curriculum-easy-improve] [--upload]

Both pins are read by pinned revision — never a floating local snapshot — so a later
re-publish of either repo cannot silently change the improvement's content.
"""

import argparse
import hashlib
import json
import os

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

SERVED_REPO = "open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-retained-20261116-v1"
SERVED_REVISION = "7a71017f7c78bfc7938a42e28709467fa0b08908"
V2_REPO = "open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-retained-20261202-v2"
V2_REVISION = "f61abc3d9ce9ef53f4eaeda9e9cd4399e877a2cc"
CANDIDATE_REPO = "open-athena/task-trove-dcagent-exp-rpt-curriculum-easy-4940c584-improved-20261204-v1"
EVIDENCE_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/improve/curriculum-easy"

AUDIT_COMMENT = "https://github.com/marin-community/marin/issues/12695#issuecomment-7410691106"
TRACE_PACKAGE = "s3://marin-us-east-02a/marin/users/benfeuer/run105-traces/pair9-control/2026-12-04/"

# The 17 audit-flagged tasks (#12695 comment 7410691106): census id, task id, typed reason
# and the finding the audit measured at the v2 pin. Every content-changing repair would
# edit the hidden tests embedded in the task spec's verifier resources, changing task
# identity, so the audit rows drop instead of repairing.
AUDIT_DROPS: tuple[tuple[str, str, str, str], ...] = (
    (
        "curriculum-easy-0015",
        "tasktrove-curriculum_easy-b2ed063c3ccaac82fb0839f030955fb235ced4e827975836b82aa41855781183",
        "task/instruction-test-drift",
        "prompt names /app/app.py; hidden tests import app.app (uid 1573)",
    ),
    (
        "curriculum-easy-0060",
        "tasktrove-curriculum_easy-cb49393d1fc756960c44b33be61cc9320b62a784d10d267d885c5110ef6f7f20",
        "environment/incompatible-venv",
        "fastapi/starlette incompatible with the shared grader venv (uid 1488)",
    ),
    (
        "curriculum-easy-0076",
        "tasktrove-curriculum_easy-0925c3dd09b1be3fbc7cd2e51c6694bbbf5af8a2e499590a68286923ae21ddf6",
        "task/missing-fixtures",
        "hidden tests require fixture directories the task never creates (uid 1326)",
    ),
    (
        "curriculum-easy-0089",
        "tasktrove-curriculum_easy-85155cbad7761261088f243fce28bc72aed94e9c95992025f6778634ed3cb550",
        "task/unsatisfiable-tests",
        "all tests skip on any submission (uid 1471)",
    ),
    (
        "curriculum-easy-0124",
        "tasktrove-curriculum_easy-b85a1c6ac701b9b0aff3aef5ab52d241fb4a473ec9cad8ca3dbf51d9b3c5f3f8",
        "task/unsatisfiable-tests",
        "all tests skip on any submission (uid 1666)",
    ),
    (
        "curriculum-easy-0152",
        "tasktrove-curriculum_easy-dcf15b1f04abdd09eb5d4a1bc81e97b099208e078c632f0a96454f31ee4a2370",
        "task/unsatisfiable-tests",
        "all tests skip on any submission (uid 1303)",
    ),
    (
        "curriculum-easy-0217",
        "tasktrove-curriculum_easy-749daec399bf111be1b2cec433ab3e66e18bbaf2ff7232085244666b8b07f59b",
        "task/unsatisfiable-tests",
        "bencode round-trip test asserts the wrong round-trip order (uid 1595)",
    ),
    (
        "curriculum-easy-0231",
        "tasktrove-curriculum_easy-4590ef2358faa76bd53d60aec607eec55d7316ea534e1ef0cd513b9afef94c5b",
        "environment/collection-failure",
        "django collection fails ImproperlyConfigured without a settings module (uid 1535)",
    ),
    (
        "curriculum-easy-0334",
        "tasktrove-curriculum_easy-c218f4aa16e57cbecab449ccd945233d3ac53186fa5248d8884523a7ff57fd76",
        "task/instruction-test-drift",
        "prompt specifies a Redis client class the hidden tests never import (uid 1489)",
    ),
    (
        "curriculum-easy-0363",
        "tasktrove-curriculum_easy-45493e1c480d87586cf985315ae8739ef13fdefef2cc746a340c15e8c2f03478",
        "task/missing-fixtures",
        "hidden tests require fixture directories the task never creates (uid 1685)",
    ),
    (
        "curriculum-easy-0428",
        "tasktrove-curriculum_easy-f1727e01d6d5a70f68615300df7495cc2037665d3ee38e2ba5721df130f3f0ae",
        "task/deliverable-test-drift",
        "hidden tests import solution while the prompt names another deliverable (uid 1680)",
    ),
    (
        "curriculum-easy-0469",
        "tasktrove-curriculum_easy-5e030af33c006632a836bf859983ba34163d2365995205bff8a5341fcaa9f35c",
        "environment/missing-dependency",
        "instruction-promised gensim import missing from the grader environment (uid 1408)",
    ),
    (
        "curriculum-easy-0497",
        "tasktrove-curriculum_easy-01a1bbb73c90341555eba667cae5b675af10730c0d844c5319aefe470a3d4d3f",
        "task/unsatisfiable-tests",
        "seeded RNG in tests cannot match a re-seeded submission (uid 1546)",
    ),
    (
        "curriculum-easy-0503",
        "tasktrove-curriculum_easy-7b7754fb0cd37c9de5b51e69782041554e2e08a20ca99662ba704a22986d2473",
        "environment/missing-dependency",
        "instruction-promised seaborn import missing from the grader environment (uid 1340)",
    ),
    (
        "curriculum-easy-0511",
        "tasktrove-curriculum_easy-a590eb4effc60c35f87b2c8bde3cb811241377a52194d2d85a1e88cbf6f8dcbd",
        "task/unsatisfiable-tests",
        "pytest collects no tests (uid 1684)",
    ),
    (
        "curriculum-easy-0512",
        "tasktrove-curriculum_easy-a60160d6ba1eb4d0ae85f7d1bafb39ea0b33e661b0b19c264242aab0bb8cbeb9",
        "task/deliverable-test-drift",
        "hidden tests import solution while the prompt names another deliverable (uid 1523)",
    ),
    (
        "curriculum-easy-0513",
        "tasktrove-curriculum_easy-53210141457c0ea64649f347dbaf948ca509b845e5710cdec2b567c51dc28226",
        "task/deliverable-test-drift",
        "hidden tests import solution while the prompt names another deliverable (uid 1382)",
    ),
)

# The 6 control-verified grader defects (coordinator ruling 2026-12-04, message
# c37ae47a): the tasks' hidden tests hard-fail pytest collection when the deliverable
# is absent — bespoke import dances that re-raise their own ImportError after trying
# several module paths, or spec_from_file_location on a missing file at module scope
# (the #12449 import-attribution family) — so the grader cannot produce a reward on
# the noop (empty-submission) control, and every backend-oracle retry reproduces the
# same INFRA_ERROR. Measured in the improve prepare's sealed backend-oracle control
# pass (463 sampled rows, 457 all-pass, both attempts failing on exactly these 6).
# Repair would edit the hidden tests, changing task identity, so the rows drop.
CONTROL_DROPS: tuple[tuple[str, str, str, str], ...] = (
    (
        "curriculum-easy-0021",
        "tasktrove-curriculum_easy-0c4616a058cd8947f5fc96bc670268e1e153fc7d9da6fae15e73d9bdc4d1a7e7",
        "grader/noop-collection-defect",
        "tests re-raise ImportError (Could not locate Server, App, Allocator) at collection "
        "when the deliverable is absent",
    ),
    (
        "curriculum-easy-0221",
        "tasktrove-curriculum_easy-233e0c0ca335ad08aa091596e69229bf3f0238e3128964ae1338ca84ee5cc16d",
        "grader/noop-collection-defect",
        "tests demand the solution import at collection (Ensure 'solution' or the package path is available)",
    ),
    (
        "curriculum-easy-0293",
        "tasktrove-curriculum_easy-3eba389e314637e66053ad526f0023bd35124ea215c7934990d136615a5408bd",
        "grader/noop-collection-defect",
        "tests raise Could not load the solution module at collection when the deliverable is absent",
    ),
    (
        "curriculum-easy-0254",
        "tasktrove-curriculum_easy-604b7c9c60019a6bf5e5e0948c8fa74476ca743d5c76ca82af0749bba3c2dfa6",
        "grader/noop-collection-defect",
        "pytest exits 3 at collection on an empty submission (mainloop: caught unexpected SystemExit)",
    ),
    (
        "curriculum-easy-0417",
        "tasktrove-curriculum_easy-9fca091a6c28c95316bdc85ee542534a3089abe31292e51d3001fce8023c00f9",
        "grader/noop-collection-defect",
        "tests spec_from_file_location /app/autolamella.py at module scope; collection fails when it is absent",
    ),
    (
        "curriculum-easy-0079",
        "tasktrove-curriculum_easy-be8806ba213614cba8d1543dd06b1b53d51e1fdd795b63700655b8f4e4240313",
        "grader/noop-collection-defect",
        "tests raise Solver module not found in known paths at collection when the deliverable is absent",
    ),
)

# The 25 prior drops #12843 promised but never recorded: 22 rows from the v2 lane's f3
# census (a bare module-level ``import solution`` while the instruction names another
# deliverable) and 3 environment-build refusals. The v2 release already omits them; the
# candidate carries that omission, and this census records it so the ruled document can
# bind all 42 drops against the served pin.
PRIOR_DROPS: tuple[tuple[str, str, str, str], ...] = (
    (
        "curriculum-easy-0041",
        "tasktrove-curriculum_easy-6ec9ef9e2629d7c74ac3f6c8a353dbb12d8d9d592ed9b225fce9fc766caa0c24",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0065",
        "tasktrove-curriculum_easy-9730ea8a5d72cdb795bb062a25f626cda4eca5c399065102a2123db380de9414",
        "environment/build-blocked",
        "py2-only dependencies cannot install in the pinned grader environment",
    ),
    (
        "curriculum-easy-0084",
        "tasktrove-curriculum_easy-00bf63a512b6333caf373ed40fd4e0809e2c2e47b68e3326dae31d1f963c79fb",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0111",
        "tasktrove-curriculum_easy-02ba41a8ce8a9532e9411a3bf85233e39149a49c7bc4152dfe52fbdf20637345",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0151",
        "tasktrove-curriculum_easy-cb0200d0d3c26c702ebd9dca47cb06bc57eb6cf6b1b5d617af0bc49f945aa79e",
        "environment/build-blocked",
        "spacy/medspacy chain rejected by the env build",
    ),
    (
        "curriculum-easy-0208",
        "tasktrove-curriculum_easy-e6534fddaecdce4a571063f87c90a94230684d0e692209b3f62ecb03ac819998",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0238",
        "tasktrove-curriculum_easy-0494f28a8edd73f5736c7ce385e0ff24ab0e106ec81db742d3f19b575efa70c6",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0259",
        "tasktrove-curriculum_easy-c47a3bbf4e48d47f59018bcd611f96bbfb2ead8d9f79f35a074bfd6c02065972",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0276",
        "tasktrove-curriculum_easy-55c14d5b441d272695f0b5fb7ba9ae00165850cca49f2443bdba610a706f4cf5",
        "environment/build-blocked",
        "rasterio + rio-cogeo chain rejected by the env build",
    ),
    (
        "curriculum-easy-0298",
        "tasktrove-curriculum_easy-bcefaf6e09807ee22ed46dc4d29579ec9ceab86fe1f0ee22144c6c6697b47ce0",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0316",
        "tasktrove-curriculum_easy-1bbcd721d934aaae71dce633057a4e14c7002bfa6ac834b6bf9a3775eca23d12",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0329",
        "tasktrove-curriculum_easy-441aa3b41fa3fa279f137ea28c63b689932e675797f7aa7aa67decdc8b2dad19",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0332",
        "tasktrove-curriculum_easy-e05d2b9a6acb86c7f8b8bd1c2e3847af8a8b46b10f40e4651cbc0b5cd6b60006",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0333",
        "tasktrove-curriculum_easy-956111c63ce1e7e0c64ffa9b43f8feddef2d570b3ac3b0f69302f6f60665a8c4",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0339",
        "tasktrove-curriculum_easy-0886527bed299d000d30ccd2aa2149f537937e3948fd946bedf988b71d7dc59d",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0352",
        "tasktrove-curriculum_easy-674897b619a69d6c8f2ea05d4294ec30865077628ec2d2d7218eb3f8d6866c52",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0353",
        "tasktrove-curriculum_easy-6f1d1deef160fbc48f8ca4003675c05ee82a7331041fada91e4dbebd918ffa71",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0399",
        "tasktrove-curriculum_easy-33770ab648eec6ff64bcc65059b5ca4d561b5a3d012348f028a04d38d0083318",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0427",
        "tasktrove-curriculum_easy-be0d2eefdc64d50291d11ee8f7cae9246e86c6f1fea8e1ff8eb789cb8d589a5a",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0449",
        "tasktrove-curriculum_easy-b6c8eee4000e14b4d37de1ed249100b5159869dce88d1dffde089226c4214a5a",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0476",
        "tasktrove-curriculum_easy-d51c97715a5479f9b6297a9c98494572d0f9a7866a6d9fe88077eb4d2fbf5820",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0491",
        "tasktrove-curriculum_easy-0462daf54f370dbde7e353ff0f83e4b976b9874b0c5c5623ea8d4a68ebd45147",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0496",
        "tasktrove-curriculum_easy-a4f247d11db55d5218ee7be56c53ff2122480034622bde45a5c7190361dae19a",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0500",
        "tasktrove-curriculum_easy-3b6b81b346e6d0e7109c85bfc1cabd5cc67621fbdff5d3943119a8bd33b2e919",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
    (
        "curriculum-easy-0507",
        "tasktrove-curriculum_easy-4d61909ec0cbf5a09c9c40547e0eaa81e777c3830b9349a0fa7b91408c1a2001",
        "task/hard-solution-import",
        "hard solution import; instruction names another deliverable",
    ),
)

RULED_SOURCE_ID = "TaskTrove:DCAgent__exp_rpt_curriculum-easy"
RULED_COUNT = len(AUDIT_DROPS) + len(PRIOR_DROPS) + len(CONTROL_DROPS)
CANDIDATE_COUNT = 457


def verify_row_hashes(frame: pd.DataFrame, label: str) -> None:
    """Every row's spec still matches its recorded content hash."""
    for row in frame.itertuples():
        digest = hashlib.sha256(row.task_spec.encode()).hexdigest()
        if digest != row.task_sha256:
            raise SystemExit(f"{label} row {row.id} differs from its recorded content hash")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="/tmp/curriculum-easy-improve", help="Local scratch for the build")
    parser.add_argument("--upload", action="store_true", help="Create the candidate repo and upload evidence")
    args = parser.parse_args()

    api = HfApi()
    served_path = hf_hub_download(SERVED_REPO, "tasks.parquet", repo_type="dataset", revision=SERVED_REVISION)
    v2_path = hf_hub_download(V2_REPO, "tasks.parquet", repo_type="dataset", revision=V2_REVISION)
    served = pd.read_parquet(served_path)
    v2 = pd.read_parquet(v2_path)
    if len(served) != 505:
        raise SystemExit(f"the served pin carries {len(served)} rows, expected 505")
    if len(v2) != 480:
        raise SystemExit(f"the v2 pin carries {len(v2)} rows, expected 480")

    audit_ids = {task_id for _, task_id, _, _ in AUDIT_DROPS}
    prior_ids = {task_id for _, task_id, _, _ in PRIOR_DROPS}
    control_ids = {task_id for _, task_id, _, _ in CONTROL_DROPS}
    if audit_ids & prior_ids or audit_ids & control_ids or prior_ids & control_ids:
        raise SystemExit("the audit, control and prior drop lists overlap")

    # The candidate is the v2 release's own bytes minus the 17 audit rows and the 6
    # control-verified grader defects.
    missing_audit = (audit_ids | control_ids) - set(v2["id"])
    if missing_audit:
        raise SystemExit(f"the v2 pin lacks {len(missing_audit)} of the 23 pinned audit/control rows")
    candidate = v2[~v2["id"].isin(audit_ids | control_ids)].reset_index(drop=True)
    if len(candidate) != CANDIDATE_COUNT:
        raise SystemExit(f"the candidate carries {len(candidate)} rows, expected {CANDIDATE_COUNT}")

    verify_row_hashes(served, "served")
    verify_row_hashes(candidate, "candidate")

    # The candidate must be exactly the served population minus the 48 ruled rows: the v2
    # pin already omitted the 25 prior f3/env drops, and this mint drops the 17 audit rows
    # plus the 6 control-verified grader defects.
    served_ids = set(served["id"])
    candidate_ids = set(candidate["id"])
    if not candidate_ids <= served_ids:
        raise SystemExit("the candidate carries a row the served release lacks")
    missing = served_ids - candidate_ids
    if missing != audit_ids | prior_ids | control_ids:
        raise SystemExit(
            f"the candidate drops {len(missing)} served rows that are not exactly the 48 pinned drops "
            f"(unpinned: {sorted(missing - audit_ids - prior_ids - control_ids)})"
        )

    served_locators = {task_id: f"tasks.parquet:{index}" for index, task_id in enumerate(served["id"])}
    served_shas = dict(zip(served["id"], served["task_sha256"], strict=True))
    v2_shas = dict(zip(v2["id"], v2["task_sha256"], strict=True))

    def census_rows(drops: tuple[tuple[str, str, str, str], ...], *, sha_by_id: dict[str, str]) -> list[dict]:
        return [
            {
                "census_id": census_id,
                "task_id": task_id,
                "locator": served_locators[task_id],
                "task_sha256": sha_by_id[task_id],
                "reason": reason,
                "detail": detail,
            }
            for census_id, task_id, reason, detail in sorted(drops)
        ]

    audit_census = census_rows(AUDIT_DROPS, sha_by_id=v2_shas)
    control_census = census_rows(CONTROL_DROPS, sha_by_id=v2_shas)
    prior_census = census_rows(PRIOR_DROPS, sha_by_id=served_shas)

    root = os.path.join(args.output_root, "release")
    os.makedirs(root, exist_ok=True)
    candidate_path = os.path.join(root, "tasks.parquet")
    candidate.to_parquet(candidate_path)

    counts = {
        "served": 505,
        "v2": 480,
        "audit_dropped": len(audit_ids),
        "control_dropped": len(control_ids),
        "candidate": len(candidate),
    }
    lineage = {
        "parent": {"repo": SERVED_REPO, "revision": SERVED_REVISION},
        "content": {"repo": V2_REPO, "revision": V2_REVISION},
        "ruling": (
            "Coordinator ruling 2026-12-04 (#12695, curriculum-easy repair lane): the #105 "
            "control audit's 17 ungradeable tasks and the 6 control-verified grader defects "
            "whose tests hard-fail pytest collection when the deliverable is absent (the "
            "#12449 import-attribution family; the grader cannot produce a reward on the noop "
            "control) drop from the qualification, and every surviving row carries the v2 "
            "environment (multi-arch image dfb2079a, lock cad0c4de) the run consumed. The 25 "
            "prior f3/env drops (#12843) bind through the ruled document, so the candidate is "
            "the v2 release's own bytes minus the 17 audit rows and the 6 control-verified "
            "rows: 457 of the served pin's 505."
        ),
        "receipts": [],
        "counts": counts,
        "excluded": audit_census,
    }
    lineage_path = os.path.join(root, "improvement-lineage.json")
    with open(lineage_path, "w") as stream:
        json.dump(lineage, stream, indent=1)
    print(json.dumps({"counts": counts, "ruled": RULED_COUNT}, indent=1))

    if not args.upload:
        print(f"built {candidate_path} and {lineage_path}; pass --upload to publish")
        return

    evidence = {
        "source_id": RULED_SOURCE_ID,
        "audit_comment": AUDIT_COMMENT,
        "trace_package": TRACE_PACKAGE,
        "ruling": lineage["ruling"],
        "counts": {**counts, "ruled_total": RULED_COUNT},
        "excluded_audit": audit_census,
        "excluded_control": control_census,
        "excluded_prior": prior_census,
    }
    configure_coreweave_s3()
    census_uri = f"{EVIDENCE_PREFIX}/exclusion-census-v2/exclusions.json"
    StoragePath(census_uri).mkdirs(exist_ok=True)
    StoragePath(census_uri).write_text(json.dumps(evidence, indent=1))
    census_sha256 = hashlib.sha256(StoragePath(census_uri).read_bytes()).hexdigest()

    lineage["receipts"] = [{"uri": census_uri, "sha256": census_sha256}]
    with open(lineage_path, "w") as stream:
        json.dump(lineage, stream, indent=1)

    api.create_repo(CANDIDATE_REPO, repo_type="dataset", private=True, exist_ok=True)
    # The 463-row mint (revision e3851473) is superseded: this 457-row mint rewrites
    # the same private candidate repo, and its revision becomes the improve pin.
    api.upload_file(
        path_or_fileobj=candidate_path, path_in_repo="tasks.parquet", repo_id=CANDIDATE_REPO, repo_type="dataset"
    )
    api.upload_file(
        path_or_fileobj=lineage_path,
        path_in_repo="improvement-lineage.json",
        repo_id=CANDIDATE_REPO,
        repo_type="dataset",
    )
    print("candidate revision:", api.repo_info(CANDIDATE_REPO, repo_type="dataset").sha)


if __name__ == "__main__":
    main()
