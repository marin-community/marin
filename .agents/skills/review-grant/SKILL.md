---
name: review-grant
description: Privately verify the identities, roles and resources in a specified GCP IAM grant PR with a second person. Stop before approval, merge or application.
---

# Review a GCP grant

Read [access requests](../../../infra/pulumi/README.md#access-requests).
The GCP deployment path is unavailable. Review the proposed declaration only.
Do not approve, merge, run Pulumi or report that access is live.

## Verify the change

Confirm that `origin` is `marin-community/marin`. Fetch `origin/main` and
work from a clean, trusted checkout of that commit. Set `pr` to the requested
PR number.

```bash
gh pr view "$pr" --repo marin-community/marin \
  --json title,body,author,baseRefName,headRefOid,files
git fetch origin "refs/pull/$pr/head"
head=$(git rev-parse FETCH_HEAD)
```

Require a PR targeting `main` and a fetched SHA matching `headRefOid`.
Inspect the full change with `git diff "origin/main...$head"`.
Limit this workflow to changes in `infra/pulumi/src/iac/gcp/iam_data.yaml`
and grant declarations in the modules listed by
[iam_targets.py](../../../infra/pulumi/src/iac/gcp/iam_targets.py).
Route changes to executable logic, other resources or the review tools to
`review-pr`. Never execute code from the proposed branch.

## Confirm access privately

An authorized reviewer other than the author runs the trusted helper in a
private terminal with KMS decryption access. Its output contains personal
identities. Keep it out of shared logs, commits and GitHub.

```bash
git diff "origin/main...$head" -- infra/pulumi/src/iac/gcp \
  | uv run --package marin-iac --extra deploy \
      python infra/pulumi/iam_principal.py decrypt --diff
```

Map each added or removed identity to its resource, role and conditions in
the diff. The helper only sees changed principal lines. For a role or
condition change affecting unchanged references, use `decrypt <ciphertext>`
on the corresponding registry entries in the same private terminal. Check
plain members too. A role-authoritative binding can revoke access for omitted
members. Flag broad grants, unexpected revocations and unverifiable membership.

Ask the second person to explicitly confirm each change in private. Recheck
the PR head before recording the result. A changed head requires a fresh
review. Report any unresolved concerns and hand off to the resource owner
for a verified deployment procedure. Confirmation covers the proposal only.
