---
name: add-grant
description: Prepare a fully specified GCP IAM or Cloud Run IAP declaration for review. Use the control-plane guide for Iris or Marina sign-in.
---

# Prepare a GCP grant

Check [access requests](../../../infra/pulumi/README.md#access-requests)
before editing. If the user needs live GCP access, explain the missing
deployment path and refer them to the resource owner. Prepare a declaration
only when the request includes that work. Never preview or apply a grant here.

## Establish the scope

Identify the principal, resource, capability, justification and duration.
Ask for missing details privately. Select the narrowest role that grants the
requested capability. For temporary access, record the expiry or removal plan.

For an assigned issue, read it with
`gh issue view <n> --repo marin-community/marin --json title,body,comments`.
If details are missing, request them without exposing the identity and stop.
Keep personal identifiers out of Git, PR text and public comments.

## Edit the declaration

Shared project, bucket, secret, KMS, repository and service-account grants live
in [iam_data.yaml](../../../infra/pulumi/src/iac/gcp/iam_data.yaml). For a
deploy-target grant, follow [iam_targets.py](../../../infra/pulumi/src/iac/gcp/iam_targets.py)
to the target's `iam_grants()` declaration. Confirm the request concerns the
specific GCP resource before editing a legacy service declaration.

For people, reuse the KMS-encrypted principal registry. The helper needs
`roles/cloudkms.cryptoKeyEncrypterDecrypter` on the marin-iac key.
For project roles, run the following in a private session. Repeat
`--project-role` for each requested role.

```bash
uv run --package marin-iac --extra deploy \
  python infra/pulumi/iam_principal.py grant "$email" --project-role "$role"
```

For other human grants, look up or register the opaque ID first.

```bash
uv run --package marin-iac --extra deploy \
  python infra/pulumi/iam_principal.py register "$email"
```

Use `principal: human-NNN` in YAML or `principals["human-NNN"]` in Python.
Use plain member strings for service accounts, groups and domains. Check
the complete member set for each role-authoritative binding. Omitting an
existing member can revoke access.

## Hand off for review

Inspect the diff for unintended grants, removals and plaintext identities.
When publishing, follow `manage-pr` and add `--draft` to `gh pr create`.
Describe the resource, role and reason. Flag the missing deployment path
and request independent `review-grant` verification. Link the draft from
the assigned issue.

```bash
gh pr edit <n> --repo marin-community/marin \
  --add-assignee yonromai,ravwojdyla,rjpower
```
