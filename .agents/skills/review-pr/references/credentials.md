# Review credentials and effective access

For each affected path, trace the least trusted input to the identity that
acts on it, the data it can reach, and who can read the result. Repeat for
the failure path. Follow existing helpers, workflows, and infrastructure
policy beyond the diff. Changing one end of an existing path can expose the
other. Use source, policy, and redacted test evidence only.

## What leaves the workspace?

- Reconstruct the workspace **at packaging time**. Include files created by
  login steps, checkout helpers, and earlier jobs. Compare the actual build
  context and ignore rules with every `COPY`, `ADD`, archive, cache, and
  artifact upload. Git tracking alone does not describe these inputs.
- Require a narrow allowlist for build and upload inputs. Keep credentials
  outside the context. Use temporary secret mounts only for trusted steps.
  Check intermediate layers, build arguments, history, exported caches, and
  logs. Removing a file in a later layer leaves earlier copies in scope.
- Check who can pull, publish, and replace each artifact. Keep internal
  registries private, including on internal networks. Separate read and
  publish identities. Verify secret scanning covers each artifact before
  publication, including every platform and layer. Check what happens if
  the scanner fails. Require explicit intent and scope for public releases.

## Where do secrets persist?

- Follow a submission through serialization, retries, and recovery. Inspect
  what enters job environment maps, controller state, bundles, checkpoints,
  logs, and backups. Look for bulk environment capture and configuration
  dumps even when no secret appears in the diff.
- Carry scoped references through these paths. Resolve values only for the
  intended workload at use time. Check authorization for each reference,
  expiry, cleanup, and denial when lookup fails. Reject fallbacks to a
  shared identity or a static key. A masked display does not protect a raw
  value already written to storage.
- Check who can read or restore each copy. Separate authentication and job
  records from ordinary artifacts. Check encryption, retention, and access
  to historical versions, replicas, exports, and snapshots. Treat releases
  of private user data as seriously as credential disclosure.

## Which code gets which identity?

- Compare forks, same-repository branches, PRs, previews, bot pushes, and
  protected releases. Include reusable workflows, local actions, build
  hooks, and artifacts consumed by later jobs. A trusted event or writer
  does not make the selected code trusted.
- Keep untrusted code away from deployment credentials, production runners,
  and cloud token issuance. Check the actual identity provider policy as
  well as workflow permissions. Verify the issuer, audience, repository,
  protected ref or gated environment, and approved workflow revision.
  Check that an unprotected branch cannot select the same identity by
  changing its workflow. Require evidence of denial as well as success.
- Inspect Pulumi stack values and outputs for plaintext secrets, unintended
  declassification, and changes to OpenBao access. Check effective bucket
  ACLs, NetworkPolicy egress, and ingress routes and allowlists including
  Traefik defaults.
- Check new endpoints, relays, and registry access from outside and inside
  the network. Verify authentication on each route, including direct access
  that bypasses a gateway. Check which destinations can receive private
  data and whether the workload can exceed its cost or transfer limits.
- Start with minimal read permissions. Separate build, publication, deploy,
  and runtime identities. Check which service account an actor can select,
  attach, or impersonate and what a deployed workload can obtain through
  metadata services or mounted tokens. Trace effective access across
  projects, repositories, namespaces, and clusters.
- Treat agents, tasks, and graders as untrusted workloads. Check whether
  they can access controller secrets, other jobs, host mounts, or unrestricted
  egress. Include indirect access through workload creation, pod exec,
  debug sessions, SSH key changes, disk copies, or database credentials.
  A denial on the direct secret API covers only that route.
- Check effective grants after inheritance and defaults. Require a dedicated
  identity scoped to the workload and resources it needs. Flag unnecessary
  wildcard, administrator, and account-wide grants. Prefer short-lived
  workload identity. For durable credentials require a named owner,
  justification, narrow scope, expiry, rotation, and revocation on retirement.
  Check that removal revokes access as well as deleting configuration.
  Reject new static service account keys, personal tokens shared with
  automation, and broad classic tokens. Check that privileged human access
  requires multi-factor authentication and stays separate from daily work.

## Can a later run trust the data and the audit trail?

- Compare writers and readers of reusable bundles, compiled caches, images,
  and checkpoints. A less trusted writer must not control code later loaded
  by a privileged consumer. Verify the expected digest or signature against
  an independently protected source before use. Check that failure prevents
  execution and that untrusted entries can be isolated on recovery.
- For changed sensitive access, check whether audit records identify the
  initiating and delegated identities, resource, operation, time, and result.
  Include data reads and writes, token issuance, and privileged sessions.
  Check that the actor cannot erase the independent audit copy. Verify
  retention and actionable alerts for unusual reads, credential or access
  changes, and audit deletion. Include use of dormant keys and deletion of
  workflow runs. Keep secret values out of audit records.

## Decide from evidence

For each material change, cite the control or the gap and its consequence.
A credential copied into an exported layer, a reusable secret serialized
into ordinary job state, or untrusted code granted deployment authority is
**BLOCKED**. No proof of subsequent use is required. A demonstrated loss
of a required audit control also blocks. Missing evidence about who can
read an artifact or assume a role is **INCOMPLETE**. State what redacted
policy or negative test would resolve it. Do not infer safety from silence
in logs or infer a disclosure solely from a broad-looking permission.

Useful primary references include [Docker build contexts](https://docs.docker.com/build/concepts/context/)
and [secret mounts](https://docs.docker.com/build/building/secrets/),
[GitHub OIDC claims](https://docs.github.com/en/actions/reference/security/oidc),
[Kubernetes RBAC](https://kubernetes.io/docs/concepts/security/rbac-good-practices/),
[service account permissions](https://cloud.google.com/iam/docs/best-practices-service-accounts),
and [data access logging](https://cloud.google.com/logging/docs/audit/configure-data-access).
