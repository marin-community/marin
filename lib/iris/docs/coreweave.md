# Iris on CoreWeave

Iris runs CoreWeave jobs directly as Kubernetes Pods. The controller does not
start Iris worker daemons on CoreWeave. This page describes the current
architecture and configuration boundary.

Use the [cloud GPU tutorial](../../../docs/tutorials/cloud-gpu.md) to run a job,
the [federation reference](federation.md) to understand cross-cluster routing,
and the [Iris operations guide](../OPS.md) for live diagnosis and approved
operational changes.

## Quickstart

The `marin` federation config lists three CoreWeave research peers:

| Iris cluster | Accelerator | GPUs per node |
| --- | --- | ---: |
| `cw-rno2a` | H100 | 8 |
| `cw-us-east-02a` | H100 | 8 |
| `cw-us-east-08a` | GB200 | 4 |

The table identifies configured hardware, not live free capacity. The canonical
inventory is [`lib/iris/config/marin.yaml`](../config/marin.yaml); each peer's
hardware and Kubernetes settings live in `lib/iris/config/<cluster>.yaml`.

Use the `use-iris` skill for a short development session and the [cloud GPU
tutorial](../../../docs/tutorials/cloud-gpu.md) for a normal Iris job. These
commands give a read-only view of a candidate cluster:

```bash
CLUSTER=cw-rno2a

uv run iris --cluster="$CLUSTER" cluster status
uv run iris --cluster="$CLUSTER" rpc controller list-backends
uv run iris --cluster="$CLUSTER" cluster dashboard
```

`list-backends` reports accelerator groups, nodes, and current availability.
CoreWeave has no Iris worker daemon, so the worker count in `cluster status` is
not a capacity signal. `cluster dashboard` holds a port-forward open until
Ctrl+C.

Controller lifecycle commands and direct Kubernetes writes change a shared
cluster. Use the `use-iris` skill and obtain explicit approval before running
them.

## Connecting

Operator-side Kubernetes access uses the kubeconfig and context in the selected
cluster file. Current research configs use `~/.kube/coreweave-iris` and pin a
context, so do not switch the file's current context.

For first-time access, follow CoreWeave's [token and kubeconfig
guide](https://docs.coreweave.com/security/authn-authz/manage-api-access-tokens)
for each required CKS cluster. Merge the downloaded cluster, user, and context
entries into `~/.kube/coreweave-iris`; preserve existing entries and set the
file mode to `600`.

If `cluster status` or `cluster dashboard` says the context does not exist,
compare the configured values with the file Iris is actually reading:

```bash
CLUSTER=cw-rno2a

printf 'KUBECONFIG=%s\n' "${KUBECONFIG:-<unset>}"
rg -n 'kubeconfig_path|kube_context|namespace' "lib/iris/config/${CLUSTER}.yaml"
kubectl --kubeconfig ~/.kube/coreweave-iris config get-contexts -o name

env -u KUBECONFIG uv run iris --cluster="$CLUSTER" cluster status
```

An exported `KUBECONFIG` selects the file, while the cluster config still pins
the context. Unset a stale override instead of copying contexts between files.
Iris commands that target CoreWeave use a Kubernetes port-forward and loopback
trust; they do not need `iris login`.

For a live access incident, continue in [CoreWeave GPU
Operations](../OPS.md#coreweave-gpu-operations). It separates the port-forward,
controller Service, Traefik ingress, and public LoadBalancer layers.

## Architecture

The control path is:

1. The Iris controller runs as a Kubernetes Deployment in the cluster.
2. `K8sTaskProvider` applies one Pod for each task attempt and reconciles Pod
   state back into Iris.
3. Kueue admits every task Pod. It gang-admits coscheduled jobs and applies the
   configured topology constraints.
4. Kubernetes places Pods on CoreWeave NodePools. CoreWeave, not Iris, manages
   node provisioning.

There is no Iris worker daemon, synthetic worker row, or Iris-managed slice on
this path. An Iris node-agent DaemonSet publishes same-node host and GPU
measurements to `telemetry_v1`. The cluster view retains Kubernetes readiness,
allocatable capacity, scheduling, and Pod state; hardware history remains in
`telemetry_v1`. `K8sTaskProvider.schedule()` and `autoscale()` are no-ops.
Capacity and task state come from Kubernetes nodes, Pods, and Kueue workloads.

GPU Pods request `nvidia.com/gpu`. For privileged GPU tasks, Iris reads the
NVIDIA device plugin's allocation and uses `nvidia-smi` to set
`CUDA_VISIBLE_DEVICES` in PCI bus order before setup and the task command run.
Startup fails if Iris cannot match the allocation to the requested number of
GPUs. Privileged processes retain host device access even with this CUDA mask.

On clusters with `host_network: true`, GPU Pods also request `rdma/ib` and use
`ClusterFirstWithHostNet`. H100 nodes on
`cw-us-east-02a` and `cw-rno2a` and GB200 nodes on `cw-us-east-08a` also carry a
front-end Ethernet NIC whose RoCE functions (`mlx5_0`–`mlx5_8`) a pod sees beside
the InfiniBand rails (`ibp0`–`ibp7` on H100, `ibp0`–`ibp3` on GB200) when it runs
under the privileged container profile. NCCL then
merges the RoCE functions into virtual NICs and routes channels over them, and
those transfers fail with `IBV_WC_RETRY_EXC_ERR(12)`, so these clusters' `task_env`
sets `NCCL_IB_HCA=ibp`. Check a new cluster's `NET/IB : Using` line under
`NCCL_DEBUG=INFO` before reusing that setting: a value that matches no device
makes NCCL fall back to TCP. Coscheduled jobs add
Kueue topology annotations derived from
`kubernetes_provider.kueue.topologies`, or from the CoreWeave defaults when the
map is empty.

Task logs are shipped from the node's container log file to Finelog by a
sidecar. Process inspection and profiling run against the task container with
`kubectl exec`; they do not call a worker service.

### Federation ingress, authentication, and DNS

The public controller hostname is only a federation route. DNS points it at the
CoreWeave Traefik LoadBalancer, cert-manager issues its TLS certificate, and the
`iris-federation-ipallowlist` middleware admits only the configured federation
parent egress addresses. The controller then applies a second gate:

- in-cluster private addresses and loopback are trusted by `auth.trusted_cidrs`;
- off-cluster requests must carry a bearer token;
- federation tokens are verified with the public keys in
  `auth.federation_peers`.

The allowlist and controller authentication are independent. Do not weaken one
because the other is working. Pulumi owns Traefik, cert-manager, the Middleware,
and Cloudflare DNS; the cluster config supplies their inputs. See the [network
manifest builders](../src/iris/cluster/platforms/k8s/network_manifests.py), the
[Pulumi Traefik component](../../../infra/pulumi/src/iac/coreweave/traefik.py),
and the [federation reference](federation.md) for the handoff protocol.

#### Intra-cluster controller TLS

Clusters with `controller.coreweave.tls` configured encrypt in-cluster
controller RPCs and bundle downloads using short-lived OpenBao PKI certificates:

- **Controller listener**: The controller serves HTTPS on its Service port
  (`10000`) from `secret_name` (default `iris-controller-tls`), reloads rotated
  certificates automatically, and serves kubelet `/health` probes over `HTTPS`.
- **Operator port-forwarding**: When `loopback_http_port` is non-zero (default
  `10080`), the controller also binds plaintext HTTP strictly on
  `127.0.0.1:<loopback_http_port>` for `kubectl port-forward`, so operator CLI
  commands do not need the internal CA installed locally.
- **Task and sidecar trust**: Task containers (excluding isolated sandboxes),
  `stage-workdir` init containers, and `log-shipper` sidecars mount only the
  public `ca.crt` key from `ca_secret_name` (default `iris-internal-ca`, mode
  `0444`) at `/etc/iris/ca/ca.crt` and set `IRIS_TLS_CA_FILE`. `SSL_CERT_FILE`
  stays unset so public HTTPS endpoints keep the default system root store.
- **Federation backend**: `TraefikAddon` provisions a Traefik `ServersTransport`
  (`iris-controller-tls`) verifying the controller Service against
  `ca_secret_name`.

Enabling TLS on an existing HTTP cluster is a **flag-day cutover**: in-flight
task Pods created before cutover still point at `http://` without a CA mount and
will fail controller RPCs once port `10000` switches to HTTPS. Schedule a
maintenance window (or drain running tasks) and apply in order:

1. Apply `infra/openbao-config` (`pulumi up`) to register the server PKI role
   (`pki_int/roles/iris-controller`), policy, and K8s/JWT auth role.
2. Apply `infra/control-plane` (`pulumi up`) to create the namespace-scoped
   `Issuer` (`iris/openbao-iris-controller`), `Certificate`
   (`iris/iris-controller-tls`), and VSO `VaultStaticSecret`
   (`iris/iris-internal-ca`). Wait until `Certificate` is `Ready=True`.
3. Apply `infra/pulumi` (`pulumi up`) to create `ServersTransport/iris/iris-controller-tls`.
4. Build/publish the controller image, set `controller.coreweave.tls` and
   `kubernetes_provider.controller_address: https://...`, and run
   `iris --cluster=<cluster> cluster controller restart`. `verify_prerequisites()`
   checks that both Secrets and the `ServersTransport` exist before restarting.

### GPU topology and Kueue safety

H100 gangs use preferred InfiniBand leaf-group colocation. GB200 and GB300
NVL72 gangs use stricter rack-aware placement:

- an 18-node rack has 16 nodes guaranteed schedulable at once;
- up to 16 replicas bind to one NVLink domain;
- larger gangs require one node-saturating Pod with all four GPUs per tray, then
  split evenly over the fewest racks with 10 to 16 replicas per rack slice.
  Valid examples include 20, 24, 32, and 48 replicas.

Applications can request unequal local groups through the SDK:

```python
from iris.cluster.types import CoschedulingConfig

CoschedulingConfig(group_by="nvlink.domain", group_sizes=(8, 16))
```

For a 24-task job, tasks 0–7 share one NVLink domain and tasks 8–23 share
one NVLink domain. With one four-GPU task per host, these groups occupy
eight and sixteen hosts. Kueue admits both groups as one workload. The groups may
share a domain if they fit. Iris still retries and cancels the whole job.
Each task keeps its global ordinal. Group sizes must be positive and sum to
the task count. Explicit groups require the Kubernetes backend, a required
topology level, and at most ten groups. `nvlink.domain` is a required level;
preferred and sliced levels cannot be used with explicit groups. Each NVLink
group is limited to 16 tasks. Omitting `group_sizes` keeps the existing rules above.

The task status API exposes the assigned Node's topology labels in
`attempt.topology`, including `ds.coreweave.com/nvlink.domain` for NVLink
placement. The mapping is empty until Iris observes the assignment. It is
recorded per attempt and retained after the Pod is deleted. These values
describe scheduler placement; they do not measure physical connectivity.

Invalid multi-rack shapes fail before submission rather than silently losing
the one-slice-per-rack guarantee. The canonical arithmetic is in
[`coreweave_topology.py`](../src/iris/cluster/platforms/k8s/coreweave_topology.py).

Kueue's admission webhooks must remain scoped to the Iris task namespace. An
unscoped fail-closed webhook can block CNI and system Pods and deadlock node
delivery before Kueue itself starts. Pulumi pins the chart and applies the
namespace scope in
[`KueueAddon`](../../../infra/pulumi/src/iac/coreweave/kueue.py); do not replace
that release with an ad hoc cluster-wide install.

Pulumi pins `cks-kueue` 1.5.0, which contains Kueue 0.18.3. Iris explicitly
enables `TASRecomputeAssignmentWithinSchedulingCycle`, added in Kueue 0.18.2,
so a workload's hostname assignment is recomputed when an earlier admission in
the same scheduling cycle consumes that domain.

When upgrading Kueue, check that unequal groups remain separate PodSets and
that each PodSet's Pod indices start at zero. Iris uses preset role-hash
annotations to keep those groups separate.

#### TAS preemption and CPU spillover

Iris Pods use topology-aware flavors. The shared `cw-tas` ResourceFlavor's
`iris.kueue=true` selector covers every Iris-managed NodePool. Accelerator-free
Pods request unconstrained TAS, so Kueue records their per-node CPU reservations
in the same flavor as GPU gangs. The ClusterQueue's binding GPU and RDMA quotas
are derived from the configured maximum GPU node count and per-node device
count; CPU, memory, disk, and Pods retain non-binding sentinels. Accelerator
quota pressure activates `preemption.withinClusterQueue: LowerPriority`, and TAS
then checks whether removing lower-priority candidates creates a compatible
topology before admitting the waiting Workload.

Each Iris band has three Kueue admission tiers. The controller reconciles the
fifteen `WorkloadPriorityClass` objects at startup.

| Iris band | Ordinary CPU | Standalone accelerator | Co-scheduled group |
| --- | ---: | ---: | ---: |
| scavenger | 0 | 1 | 2 |
| batch | 5 | 6 | 7 |
| interactive | 10 | 11 | 12 |
| production | 1000 | 1000 | 1000 |
| system | 10000 | 10000 | 10000 |

Scavenger, batch, and interactive workloads are ordered CPU < accelerator <
co-scheduled group within their band. Kueue can reclaim same-band CPU reservations for one
accelerator Pod, or both lower tiers for a co-scheduled GPU group. SYSTEM and
PRODUCTION workloads share one Kueue priority within their respective bands, so
request shape cannot cause same-band preemption. A higher band still outranks
every tier in the band below it. Pod `priorityClassName` remains the ordinary
Iris band, so this ordering affects Kueue admission and preemption but does not
change kube-scheduler priority within an admitted workload.

For example, a `batch` CPU coordinator uses tier `5`, its separately admitted
accelerator child uses tier `6`, and a co-scheduled CPU/GPU group uses tier `7`.
Choose the Iris band for operational importance; Iris derives the tier from the
request shape.

The lowest scavenger Workload priority is `0`. CoreWeave node-health-check Pods
use Kubernetes priority `-1`, bypass Kueue, and carry Kueue's unconstrained-topology
annotation so they do not consume TAS capacity. Iris scavenger Pods use priority
`0` and batch Pods use priority `5`, both with `PreemptLowerPriority`. Kueue can therefore admit Iris work against that
capacity, after which kube-scheduler preempts only the lower-priority health-check
Pods needed for placement. Iris does not delete verification Pods directly.

```mermaid
flowchart TD
    request[RunTaskRequest] --> protected{System or production band?}
    protected -- Yes --> fixed[Use the band's fixed priority]
    protected -- No --> gang
    gang -- Yes --> native[Use band plus 2<br/>co-scheduled tier]
    gang -- No --> accelerator{Accelerator requested?}
    accelerator -- Yes --> gpu[Use band plus 1<br/>accelerator tier]
    accelerator -- No --> cpu[Use native Iris band<br/>CPU tier]
    fixed --> queue[Kueue LocalQueue and shared ClusterQueue]
    native --> queue[Kueue LocalQueue and shared ClusterQueue]
    gpu --> queue
    cpu --> queue
    queue --> quota{Accelerator quota available?}
    quota -- No --> preempt[withinClusterQueue: LowerPriority<br/>select compatible victims]
    preempt --> fit{Quota and TAS fit after victims?}
    quota -- Yes --> fit
    fit -- Yes --> admit[Admit workload and release scheduling gate]
    fit -- No --> wait[Remain SchedulingGated]
    admit --> schedule[Kubernetes schedules Pods]
```

Accelerator-free jobs prefer the physical CPU pool through the `iris-cpu`
ResourceFlavor and may spill onto accelerator nodes through `cw-tas`. Iris does
not expose a CPU-only placement constraint. GPU and RDMA resource requests
exclude CPU nodes without an additional selector.

Kueue requires every topology label key to exist on a Node; an empty value is
valid in Kueue v0.18.3. CoreWeave supplies physical fabric, superpod, leafgroup
and NVLink-domain labels on accelerator Nodes. Its node metadata controller
owns the `backend.coreweave.cloud/*` labels and can overwrite synthetic values.
Do not repair CPU placement by patching those provider-owned labels.

`provisioning.coreweave.kueue.cpu_scale_group` selects the physical CPU pool for
the `iris-cpu` ResourceFlavor: `cpu-erapids` on `cw-us-east-08a`, `cpu-genoa` on
`cw-us-east-02a` and `cpu-turin` on `cw-rno2a`. That flavor uses the existing
Iris scale-group selector and a separate `iris-cpu-hostname` Topology containing
only `kubernetes.io/hostname`. Its GPU and RDMA quotas are zero. It is first in
`iris-cq`'s resource group, so CPU-only work uses the physical CPU pool;
requests that do not fit can still use `cw-tas`. All resources of a PodSet stay
in one resource group and use one flavor. GPU and RDMA work retains the shared
flavor and its binding quotas. CPU pool declarations on these clusters no
longer set synthetic physical-topology labels.

The CPU flavor is TAS and selects only the CPU pool. CPU spillover onto GPU
Nodes stays in `cw-tas` so GPU TAS fit can reclaim it
([#7916](https://github.com/marin-community/marin/issues/7916)). Both topologies
end at hostname. Kueue v0.18.3's default-enabled `TASHandleOverlappingFlavors`
accounts for any Node temporarily selected by both flavors; keep that gate
enabled during rollout.

See [CPU topology admission](../OPS.md#cpu-topology-admission) for the staged
per-cluster apply procedure. No controller deployment is required for this
Kueue admission change.

Iris `region` constraints match the backend's advertised region. They do not
become a Node selector: CoreWeave's `US-EAST-08A` backend has Nodes labelled
`topology.kubernetes.io/region=US-EAST-08`. A required region mismatch is
rejected before Pod creation; preferred regions do not restrict placement.
Task pods receive `IRIS_WORKER_REGION` from the backend's single advertised
region. This value overrides user and cluster environment values. Backends with
no region or multiple advertised regions remove supplied values and leave it
unset because they cannot attest one physical region. Consumers that require
worker-region attestation must dispatch through a controller that maps the
backend's advertised region into task pods.
Child jobs inherit the parent's region by default, as worker-backed tasks
already do. An explicit region or the ANY marker overrides this default.

An NVLink-domain exclusion (`nvlink.domain` with a required NE constraint)
becomes a required node-affinity `NotIn` on `ds.coreweave.com/nvlink.domain`.
Kubernetes compares that value byte-exactly against Node labels, and CoreWeave
writes them uppercase (`DH1-136-US-EAST-08A` on `cw-us-east-08a`): supply the
spelling shown by `kubectl get nodes -L ds.coreweave.com/nvlink.domain`. Iris
keeps that spelling on the wire; constraint matching inside Iris remains
case-insensitive.

TAS admission pins each Pod to a hostname from Kueue's capacity snapshot. The
same-cycle recomputation gate prevents two newly admitted Workloads from keeping
the same hostname when only one has capacity. If capacity becomes unavailable
after admission for another reason, kube-scheduler reports an affinity plus
resource failure and Iris returns the attempt to `PENDING` for fresh admission.

## Resource ownership

| Resource | Owner |
| --- | --- |
| CKS cluster, operator kubeconfig, and sandbox RuntimeClasses | CoreWeave and the cluster operator |
| Namespace, RBAC, NodePools, Kueue operator, ClusterQueue, ResourceFlavor, ingress, and DNS | `infra/pulumi` |
| Pod and Workload priority classes, Kueue LocalQueue, controller ConfigMap, Deployment, Service, PDB, state volume, and Secrets | `K8sControllerProvider` |
| Task Pods and their lifecycle | `K8sTaskProvider` |
| Node scheduling and provisioning | Kubernetes and CoreWeave |

`K8sControllerProvider.verify_prerequisites()` checks selected controller
prerequisites, including the configured sandbox RuntimeClass. It does not create
or repair them. Read the
[Pulumi guide](../../../infra/pulumi/README.md) before changing that substrate;
a destructive NodePool plan can deprovision reserved hardware.

## Configuration

`lib/iris/src/iris/cluster/config.py` defines the schema. The checked-in cluster
files are the source of truth for deployed values.

### Platform and controller

| Field | Meaning |
| --- | --- |
| `platform.label_prefix` | Prefix for managed labels and NodePool names. |
| `platform.coreweave.region` | CoreWeave region for this CKS cluster. |
| `platform.coreweave.namespace` | Namespace used by the controller lifecycle; defaults to `iris`. |
| `platform.coreweave.kubeconfig_path` | Operator-side kubeconfig. Current clusters use `~/.kube/coreweave-iris`. |
| `platform.coreweave.kube_context` | Context bound to every operator-side Kubernetes call. Do not rely on the kubeconfig's current context. |
| `platform.coreweave.object_storage_endpoint` | S3 endpoint seen by Pods inside CoreWeave. |
| `platform.coreweave.external_object_storage_endpoint` | Endpoint for the same store when Iris runs outside CoreWeave. It falls back to the internal endpoint when empty. |
| `controller.coreweave.port` | Controller RPC port; defaults to `10000`. |
| `controller.coreweave.service_name` | In-cluster Service name; defaults to `iris-controller-svc`. |
| `controller.coreweave.scale_group` | CPU scale group that hosts the controller. This is required. |
| `controller.coreweave.ingress_class` | Ingress class used by the external federation route. |

The operator kubeconfig path and context are removed before the cluster config
is written to the in-cluster ConfigMap. The controller and task provider use
their Kubernetes service account inside the cluster.

### Kubernetes task provider

| Field | Meaning |
| --- | --- |
| `kubernetes_provider.namespace` | Namespace for task Pods and the LocalQueue. |
| `kubernetes_provider.service_account` | Optional service account assigned to task Pods. |
| `kubernetes_provider.host_network` | Enables host networking and RDMA requests for GPU Pods. |
| `kubernetes_provider.cache_dir` | Node-local cache root. CoreWeave configs use `/mnt/local/iris-cache`. |
| `kubernetes_provider.cache_max_age` | Maximum time since the last file write or recorded access before the node-agent reclaims a top-level cache entry. Omit it to disable reclamation. |
| `kubernetes_provider.controller_address` | In-cluster controller address injected into task Pods. |
| `kubernetes_provider.kueue.cluster_queue` | Pulumi-owned ClusterQueue to which Iris binds its LocalQueue. This is required. |
| `kubernetes_provider.kueue.topologies` | Optional `group_by` to CoreWeave node-label mappings. |
| `kubernetes_provider.sandbox_runtime_class` | RuntimeClass for SANDBOX pods; defaults to `gvisor`. See [Sandbox runtime](#sandbox-runtime). |

An empty `kubernetes_provider.kubeconfig` means in-cluster authentication. That
is the normal CoreWeave controller configuration.

### Scale groups and NodePools

Each CoreWeave scale group becomes one NodePool:

| Field | Effect |
| --- | --- |
| `resources.device_variant` and `resources.device_count` | Accelerator identity and per-node count advertised to Iris. |
| `resources.cpu`, `resources.ram`, and `resources.disk` | Per-node capacity recorded in the scale-group config. |
| `buffer_slices` | Minimum node count for node-based pools. |
| `max_slices` | Maximum node count for node-based pools. |
| `slice_template.num_vms` | Multiplier applied to the node counts. Current CoreWeave groups use one VM per slice. |
| `slice_template.coreweave.instance_type` | CoreWeave node SKU. |

CoreWeave Console display names do not always match the Kubernetes
`spec.instanceType`. Use the value accepted by the live NodePool API.

For rack-based NVL72 SKUs, the NodePool uses `targetRacks` instead of the node
autoscaler fields. `max_slices * num_vms` must be divisible by the 18-node rack
size. `infra/pulumi/src/iac/nodepools.py` and
`lib/iris/src/iris/cluster/platforms/k8s/nodepool_manifests.py` contain the
projection rules.

## CoreWeave AI Object Storage access

The research clusters set `MARIN_PREFIX` to CoreWeave object storage. Use it for
durable inputs, outputs, and caches. Use
[`marin_temp_bucket`](../../../docs/tutorials/cloud-gpu.md#keep-data-on-coreweave)
for disposable data with a lifecycle deadline. Do not read or copy GCS data
from CoreWeave without explicit approval because the transfer incurs egress
cost.

The cluster config carries two endpoints for the same S3-compatible store:

| Caller | Config field | Current endpoint |
| --- | --- | --- |
| Task or controller Pod inside CoreWeave | `platform.coreweave.object_storage_endpoint` | `http://cwlota.com` |
| Operator process outside CoreWeave | `platform.coreweave.external_object_storage_endpoint` | `https://cwobject.com` |

Both domains require virtual-hosted bucket addressing. Let Iris, Rigging, or
[`fsutil`](../../../docs/references/fsutil.md) derive it; do not build endpoint
URLs by hand. Create a personal object-storage access key on the
[CoreWeave console Access Keys page](https://console.coreweave.com/object-storage/access-keys)
and export both values before submitting jobs:

```bash
export CW_KEY_ID=<key-id>
export CW_KEY_SECRET=<key-secret>
uv run fsutil buckets
```

The submitting client forwards these keys into the job's file-delivered secret
bundle. Iris configures native AWS credential discovery for the task and mounts
only its storage file into the output uploader. Missing or incomplete keys
reject a normal CoreWeave submission before replacing an existing job.
During deployment, the operator's keys go into `iris-storage-secrets` for the
controller and node health agents alone. Sandboxes receive only explicit secrets.

Task working directories and caches are node-local:

| Container path | Kubernetes volume | Lifetime |
| --- | --- | --- |
| `/app`, `/tmp` | `emptyDir` | Pod |
| `/uv/cache`, `/hf/cache`, `/cargo`, `/cache` | `hostPath` below `kubernetes_provider.cache_dir` | Node |
| `/dev/shm` | memory-backed `emptyDir` | Pod |

Keep `cache_dir` on `/mnt/local`, the node's NVMe storage. The shared Hugging
Face path is `HF_HUB_CACHE`; Iris deliberately leaves `HF_HOME` private because
it may contain the submitter's token. The CoreWeave configs set `cache_max_age`
to seven days. Every five minutes, the node-agent removes top-level entries
outside the uv namespace whose files have not been modified or accessed within
that age. The sweep ignores directory access times because walking a directory
updates them. File access times are best-effort: `noatime`, `O_NOATIME`, and
some memory-mapped reads do not refresh them. The node-agent atomically renames
an expired entry before recursive deletion so another task can refill the
original path. Durable outputs belong in object storage.

Iris installs cached packages into Kubernetes task environments with uv's `copy`
link mode. CoreWeave's task workdirs and shared cache use the same node-local XFS
filesystem, where the copy shares extents with the cache: a 4.3 GB PyTorch
install added 44 MB of used space. Unlike symlink mode, a copied environment stays
usable after its cache entries are removed. Clone mode would behave the same, but
uv 0.10.3 dropped executable bits when it made XFS reflinks, which left wheel
binaries such as `ptxas` unrunnable. Later uv releases have not been rechecked.

If a uv install fails against the shared cache but succeeds with a task-local
cache, Iris records that recovery on the node. Three distinct recoveries within
30 minutes make the node-agent run `uv cache clean` against the shared cache.
uv serializes that operation with installs using its cache lock. The generic
age-based cache reclaimer leaves the uv namespace alone rather than deleting uv
internals directly.

The node-agent emits `uv_cache_recovery_observed` and `uv_cache_cleared`
telemetry events for these transitions. Repair-loop errors increment
`iris_uv_cache_recovery_failures`.

`/cache` is recoverable node-local scratch. The node-agent removes inactive
subdirectories after seven days. Iris stores XLA autotune files in a daily
`/cache/xla-per-fusion-autotune-YYYY-MM-DD` subdirectory; its remote copy uses
the existing 14-day bucket lifecycle.

### Controller state

`storage.local_state_dir` controls controller SQLite storage. When it is empty,
Iris creates a controller state PVC. When set, it mounts that directory from the
node through `hostPath`. `controller.coreweave.hostname` pins the controller to
the host holding that state; the Deployment retains both the scale-group selector
and the hostname selector on subsequent deploys. RNO2A, US-EAST-02A, and US-EAST-08A
configure this pin. Without one, a replacement Pod can land on a different node
and restore from `storage.remote_state_dir`. Changes after the restored checkpoint
can be lost. On the original node, startup reuses a healthy local DB only if its
checkpoint marker matches the selected remote checkpoint (or no remote
checkpoint exists). Startup selects the latest remote checkpoint unless
`--checkpoint-path` supplies an explicit one.

To retain the original node during a manual rollout, update the Kubernetes
Deployment's Pod template with both a `kubernetes.io/hostname` node selector and
the intended image in one patch, keeping the `Recreate` strategy. Adding the
selector alone triggers a rollout, so a combined patch avoids an extra restart.
Also set `controller.coreweave.hostname` in the cluster configuration so
`iris cluster controller restart` preserves the placement on later deploys.

If a pinned node fails, restore its availability or explicitly move the controller
and restore its state before changing the hostname. The pin deliberately prevents
automatic relocation onto a different local disk.

## Credentials Summary

Credentials have separate owners and scopes:

| Location | Scope |
| --- | --- |
| `~/.kube/coreweave-iris` | Operator access to CKS. It is not copied into Pods. |
| Checkout-local `.marin.yaml` or explicit job environment | Nonsecret job configuration. |
| `controller.coreweave.storage_credentials_ref` | Secret Manager version resolved by the deploy operator and projected into the infrastructure storage Secret. |
| `iris-storage-secrets` Secret | Operator object-storage access for the controller and node health agents alone. |
| Per-attempt Secret | Submitted and inherited application secrets, including personal CoreWeave keys. The output uploader mounts only the derived storage file. |
| `iris-controller-secrets` Secret | Controller-only credentials such as the cluster signing key; task Pods do not mount it. |
| `defaults.task_env` | Non-secret cluster defaults written into task Pod environments. |

Production CoreWeave controller deploys use Application Default Credentials to resolve
the configured Secret Manager version. The payload is one JSON object with
`CW_KEY_ID` and `CW_KEY_SECRET`. For a rotation, validate a new pair against the
controller-state, bundle, and node-health paths, store both values in a new
version, and update the pinned version before the next controller rollout.
Development configs can supply the pair through the operator's Rigging secret
files or environment. The West 04a CI workflows supply the pair through their
environment.

The Iris CLI loads `.marin.yaml` only when run from that checkout. SDK
submissions and commands from another directory must pass checkout-local values
explicitly; the SDK forwards exported CoreWeave credentials. The deploy path
rejects literal secrets before writing
`iris-cluster-config`: references remain in the ConfigMap, while resolved values
go through the two Secrets above. See [secret delivery](secrets.md) for consumers,
rotation, and explicit credential threading.

Do not dump Pod environments or use `kubectl describe pod` on a task Pod; literal
job environment values can appear in the output. Inspect named keys and
scheduling fields instead, without printing Secret values.

## Troubleshooting

### Dashboard lists and capacity

Worker and task lists are paginated. Use all pages or the corresponding paginated API
when counting workers or tasks. The dashboard command blocks while its port-forward is
active; stopping the command closes the tunnel.

Configured or registered accelerator inventory is distinct from free capacity. A healthy
controller and a large advertised GB200 inventory do not establish that a requested
topology can be admitted now. Confirm current slices, Kueue Workloads, and Pending Pods
with the read-only checks below.

Start with Iris's retained task view. It already joins Pod, scheduler, and Kueue
state and remains available after Kubernetes garbage collection:

```bash
CLUSTER=cw-rno2a
TASK=/<user>/<job>/0

uv run iris --cluster="$CLUSTER" task describe "$TASK"
uv run iris --cluster="$CLUSTER" task events "$TASK"
uv run iris --cluster="$CLUSTER" rpc controller list-backends
```

`task events` records `ImagePullBackOff` and `CrashLoopBackOff` warnings. Pair it
with `iris job logs /<user>/<job>` for task output. An `Evicted` task can
indicate ephemeral-storage pressure. Raise the task's `disk` request only when
its `/app`, `/tmp`, or writable container layer is full; escalate node
`DiskPressure` instead of editing the Pod or NodePool.

For a Pending task, use these read-only Kubernetes checks when the Iris message
is not enough. Read the kubeconfig, context, and namespace from the cluster
config rather than copying the example values:

```bash
KUBECONFIG=~/.kube/coreweave-iris
CONTEXT=<platform.coreweave.kube_context>
NAMESPACE=<kubernetes_provider.namespace>

kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" get nodepool -o wide
kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n "$NAMESPACE" \
  get pods,workloads.kueue.x-k8s.io -o wide
kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n "$NAMESPACE" \
  get workload <workload-name> \
  -o jsonpath='{range .status.conditions[*]}{.type}{"\t"}{.status}{"\t"}{.reason}{"\t"}{.message}{"\n"}{end}'
```

`SchedulingGated` means Kueue has not admitted the Workload.
`QuotaReserved=False` explains quota or topology-fit failures. A NodePool with
`Valid=False` has a rejected configuration; a target/current mismatch usually
means nodes are still provisioning or unhealthy. Do not work around either by
editing the live objects. Pulumi owns NodePools and cluster-scoped Kueue
resources.

For actor-level Kubernetes API history after ordinary Events expire, use the
Kubernetes Audit Logs dashboard in CoreWeave Observe. `iris task events` is the
Iris-side record of backend observations and controller decisions; it is not an
API audit log.

For context errors, return to [Connecting](#connecting). For public federation
timeouts, controller restarts, kernel-deadlock recovery, or other live faults,
use [CoreWeave GPU Operations](../OPS.md#coreweave-gpu-operations). Kubernetes
`apply`, `delete`, `scale`, `drain`, `cordon`, and `uncordon` require explicit
operator approval.

## Onboarding and source routing

For a new CoreWeave cluster, follow the ownership boundary in order:

1. Obtain the CKS cluster, operator kubeconfig, object-storage bucket, and access
   keys. CKS and object storage are not Pulumi-managed today.
2. Add `lib/iris/config/<cluster>.yaml` from live cluster facts and the schema in
   [`config.py`](../src/iris/cluster/config.py). Do not copy fleet sizes from a
   document.
3. Provision the controller signing key with `iris cluster init-keys` and
   reference its private half from `auth.signing_key`. Add each parent
   controller's public key under `auth.federation_peers` so the CoreWeave
   controller can verify handoffs. Signing keys stay out of Pulumi state. See
   [federation credentials](federation.md#credentials-do-not-travel).
4. Follow the [Pulumi guide](../../../infra/pulumi/README.md) to create or adopt
   RBAC, NodePools, Kueue, Traefik, TLS, and DNS. Stop on any NodePool replacement
   or deletion in the preview.
5. If the cluster names a Finelog config, follow the [Finelog operations
   guide](../../finelog/OPS.md#onboarding-a-cluster-onto-the-forwarding-hub) for
   its separate forwarding key and deploy that service before the Iris
   controller.
6. Register the peer in the parent federation config and deploy the controller
   through the `use-iris` skill.
7. Verify `cluster status`, `list-backends`, the public federation route, and one
   representative topology-aware smoke before sending normal jobs.

Use this page for CoreWeave architecture and config, the [federation
reference](federation.md) for cross-cluster job semantics, the [Pulumi
guide](../../../infra/pulumi/README.md) for infrastructure, and
[`OPS.md`](../OPS.md) for live diagnosis.

### Sandbox runtime

SANDBOX pods use the RuntimeClass named by `kubernetes_provider.sandbox_runtime_class`;
CoreWeave owns these classes and their handlers. Every CoreWeave cluster uses the
`gvisor` class, which CoreWeave has deprecated;
[#11343](https://github.com/marin-community/marin/issues/11343) tracks its replacement.

## Source map

- [`backends/k8s/tasks.py`](../src/iris/cluster/backends/k8s/tasks.py) — task Pod
  manifests, Kueue status, profiling, and cleanup.
- [`platforms/k8s/controller.py`](../src/iris/cluster/platforms/k8s/controller.py)
  — controller resources, prerequisite checks, and Secret projection.
- [`platforms/k8s/service.py`](../src/iris/cluster/platforms/k8s/service.py) —
  context-bound Kubernetes calls and port-forwarding.
- [`platforms/k8s/coreweave_topology.py`](../src/iris/cluster/platforms/k8s/coreweave_topology.py)
  — topology labels and NVL72 rack rules.
- [`platforms/k8s/nodepool_manifests.py`](../src/iris/cluster/platforms/k8s/nodepool_manifests.py)
  — NodePool manifests shared by Iris and Pulumi.
- [`composer.py`](../src/iris/cluster/composer.py) — config-to-backend wiring.
- [`infra/pulumi/src/iac/coreweave/cluster.py`](../../../infra/pulumi/src/iac/coreweave/cluster.py)
  — Pulumi ownership of CoreWeave prerequisites.

### Node health

The production `cw-rno2a`, `cw-us-east-02a`, and `cw-us-east-08a` clusters
probe the shared `marin-us-east-02a` bucket. Each uses a separate scratch
prefix under the bucket's one-day lifecycle rule. The `cw-us-west-04a` CI
cluster does not enable the check.

```yaml
kubernetes_provider:
  node_health:
    storage:
      scratch: s3://marin-us-east-02a/tmp/ttl=1d/iris-node-health/CLUSTER
      interval: 60
      timeout: 15
      failure_threshold: 3
      minimum_healthy_nodes: 2
    max_cordoned_nodes: 1
```

The node agent uses operator storage credentials and the endpoint to write, read,
and delete a 23-byte object at `<scratch>/<node UID>/<boot ID>`. It needs all
three permissions. Job-specific environment overrides are outside this check.
Use a dedicated prefix with lifecycle expiry; a node that never recovers can
leave its object behind. The 15-second subprocess deadline bounds DNS and SDK
retries. Configuration errors reset the failure streak. Deployment derives
`environment_revision` from the task Secret revision and task literals, rolls
agents when they change, and fences reports from older credentials. Do not set
that field by hand.

The controller cordons after three failed probes only when a fresh majority of
nodes, at least `minimum_healthy_nodes`, succeeded on the same target after the
failure began. Missing or stale reports count against the majority. Set
`max_cordoned_nodes: 0` for observation only. Results and cordon evidence stay
in the `iris.marin.community/storage-health` and
`iris.marin.community/storage-health-cordon` node annotations even if Finelog
is unavailable. The shared service account needs `patch` on Nodes. Cordoning
does not evict running tasks, and the node-agent
DaemonSet continues probing cordoned nodes.

A fresh successful probe for the current node and target, started after its
Iris cordon, uncordons the node and releases its budget annotation. Reboots and
credential rotation do not prevent recovery. Operator cordons without that
annotation remain. A manual uncordon alone keeps the budget reserved. If the
probe cannot confirm recovery, first verify the node is healthy, then release
it manually:

```bash
kubectl uncordon NODE
kubectl annotate node NODE iris.marin.community/storage-health-cordon-
```

To keep a repaired node cordoned for maintenance, remove the Iris annotation
while the node is still unschedulable. Inspect reports with
`kubectl get node NODE -o json`. Do not release the budget during an unresolved
shared storage outage.

## Runtime storage

The Iris node-agent DaemonSet configures runsc logging during startup on every
CoreWeave node, including replacements. Its `runtime-storage` init container
mounts the host's `/etc/containerd` and `/mnt/local`, then redirects `log_path`
and `runsc_config.debug-log` in `runsc.toml` to
`/mnt/local/iris-runtime/runsc`. The telemetry container does not mount the host
runtime configuration. No privileged container, runtime restart, or manual
per-node command is needed.

Setup preserves the provider's NVIDIA runtime and other options, saves the
original configuration beside the log directory, and replaces the config
atomically. It refuses placement on the same filesystem as the host config
directory, so a missing NVMe mount cannot silently put logs back on root.
Nodes without a runsc config, or whose config comments out both log settings
so shims log through containerd, skip this step. Configuration failures leave the
init container failed for Kubernetes to retry; inspect its logs before changing
the provider configuration.

New shims pick up the destination; existing shims keep their previous paths.
The step runs again when the node-agent Pod starts, including after node
reprovisioning. Deploy the updated DaemonSet to enable it. This does not remove
historical logs or impose retention on the NVMe directory.

Task `/tmp`, workdirs, and outputs use private Kubernetes `emptyDir` volumes.
CoreWeave puts kubelet/containerd storage on NVMe, including for SANDBOX
pods. Shared caches use the configured NVMe `cache_dir`;
sandbox tasks never receive those shared caches.

For `NodeRuntimeFilesystemAlmostFull` or runtime ENOSPC, check bytes and inodes
on host `/`, `/tmp`, and `/mnt/local`; Ready and DiskPressure alone are
insufficient. When exec cannot start, run diagnostics as a node-debug Pod's
main process:

```bash
kubectl --kubeconfig <kubeconfig> --context <context> -n <namespace> \
  debug node/<node> --image=busybox:1.37 --profile=sysadmin --attach=false -- \
  sh -c 'df -h /host /host/tmp /host/mnt/local; df -i /host /host/tmp; du -x -h -d 2 /host/var/log | sort -h | tail -20'
kubectl --kubeconfig <kubeconfig> --context <context> -n <namespace> logs <debug-pod>
```

Before authorized cleanup, compare runsc log directory IDs with `crictl pods`,
`crictl ps -a`, running processes, and open files. Preserve active and recent
logs; do not remove the whole runtime log tree. Delete the diagnostic Pod
afterward. Keep measurements and recovery evidence in Echo.

## Operational runbooks

### Access and read-only status

CoreWeave configs pin a Kubernetes context, so no `kubectl config use-context`
step is needed. The configured kubeconfig path is used unless `KUBECONFIG` is
set in the operator shell.

```bash
CLUSTER=cw-rno2a

uv run iris cluster list
uv run iris --cluster="$CLUSTER" cluster status                 # controller and port-forward
uv run iris --cluster="$CLUSTER" rpc controller list-backends  # accelerators, nodes, and availability
uv run iris --cluster="$CLUSTER" cluster dashboard              # blocks until Ctrl+C
```

CoreWeave has no Iris worker daemon or Iris autoscaler. Use `list-backends`, not
the worker count in `cluster status`, for the Kubernetes resource view.

For a pending task, inspect Kueue admission and NodePool provisioning without
rendering Pod environment values:

```bash
CW_KUBECONFIG=~/.kube/coreweave-iris
CW_CONTEXT=<platform.coreweave.kube_context>
CW_NAMESPACE=<kubernetes_provider.namespace>

kubectl --kubeconfig "$CW_KUBECONFIG" --context "$CW_CONTEXT" -n "$CW_NAMESPACE" \
  get pods -l iris.task_id \
  -o custom-columns='POD:.metadata.name,PHASE:.status.phase,SCHEDULING:.status.conditions[?(@.type=="PodScheduled")].reason,NODE:.spec.nodeName'
kubectl --kubeconfig "$CW_KUBECONFIG" --context "$CW_CONTEXT" -n "$CW_NAMESPACE" \
  get workloads.kueue.x-k8s.io \
  -o custom-columns='WORKLOAD:.metadata.name,QUOTA:.status.conditions[?(@.type=="QuotaReserved")].status,ADMITTED:.status.conditions[?(@.type=="Admitted")].status,REASON:.status.conditions[?(@.type=="QuotaReserved")].reason'
kubectl --kubeconfig "$CW_KUBECONFIG" --context "$CW_CONTEXT" \
  get nodepools.compute.coreweave.com \
  -o custom-columns='POOL:.metadata.name,CURRENT:.status.currentNodes,QUEUED:.status.queuedNodes,IN_PROGRESS:.status.inProgressNodes,CONDITION:.status.conditions[*].type,STATUS:.status.conditions[*].status,REASON:.status.conditions[*].reason'
```

`SchedulingGated` means Kueue still holds the Pod. `QuotaReserved=True` means
the Workload has reserved quota; check `Admitted` if the Pod remains gated.
NodePool conditions show provisioning failures or delays. These projections
omit Pod environment values; do not use `kubectl describe pod` on task Pods.

If Iris reports that the configured context does not exist, compare the shell
override and the canonical CoreWeave kubeconfig before changing either config:

```bash
printf 'KUBECONFIG=%s\n' "${KUBECONFIG:-<unset>}"
rg -n 'kubeconfig_path|kube_context|namespace' "lib/iris/config/${CLUSTER}.yaml"
kubectl --kubeconfig ~/.kube/coreweave-iris config get-contexts -o name

env -u KUBECONFIG uv run iris --cluster="$CLUSTER" cluster status
```

`cluster status`, `list-backends`, `task describe`, `task events`, logs, and
plain Kubernetes `get` calls are read-only. `kubectl describe pod` does not
mutate the cluster, but it can print literal environment values; avoid it on
task Pods. Starting, stopping, or restarting a cluster or controller changes
shared infrastructure. Run those commands only with explicit user approval;
use the `use-iris` skill for controller rollouts. Direct Kubernetes changes
such as `apply`, `delete`,
`scale`, `drain`, `cordon`, and `uncordon` also require explicit approval.

### Public LoadBalancer reachability

Federation reaches a CoreWeave controller through the public Traefik
LoadBalancer. A direct `iris --cluster=<name> cluster status` uses a Kubernetes
port-forward, so it can succeed while the federation route is unreachable.

Test each layer separately:

```bash
KUBECONFIG=~/.kube/coreweave-iris
CONTEXT=<platform.coreweave.kube_context>
NAMESPACE=<platform.coreweave.namespace>
HOST=<provisioning.coreweave.federation_dns.hostname>

# Controller and ingress objects.
kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n "$NAMESPACE" \
  get pods,svc,ingress,certificate -o wide
kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n traefik \
  get pods,svc,endpointslice -o wide

# Controller Service and Traefik route from inside the cluster.
kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n "$NAMESPACE" \
  exec deploy/iris-controller -- sh -c \
  'curl -sS -o /dev/null -w "controller=%{http_code}\n" http://iris-controller-svc:10000/health'
kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n "$NAMESPACE" \
  exec deploy/iris-controller -- sh -c \
  "curl -ksS -o /dev/null -w 'ingress=%{http_code}\n' https://$HOST/health"

# The same public route from outside CoreWeave.
curl -vk --connect-timeout 5 --max-time 10 "https://$HOST/health"
```

Interpret the result at the first failing layer:

- Controller `200` and ingress `403` mean the backend, Traefik route, and
  `ipAllowList` middleware are active. `403` is expected when the test source
  is not allowlisted.
- An external `403` proves the public route works. If the federation parent is
  also rejected, compare its observed egress IP with the live
  `iris-federation-ipallowlist` Middleware.
- An external `503` reaches Traefik but not a healthy backend. Inspect the
  Traefik EndpointSlice and controller Service.
- A public VIP that answers inside the cluster but times out from multiple
  external networks points to LoadBalancer route propagation. Check Cilium's
  managed BGP session before escalating:

```bash
TRAEFIK_NODE=$(kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" \
  -n traefik get pod -l app.kubernetes.io/name=traefik \
  -o jsonpath='{.items[0].spec.nodeName}')
CILIUM_POD=$(kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" \
  -n cw-cilium-system get pod --field-selector "spec.nodeName=$TRAEFIK_NODE" \
  -o jsonpath='{.items[0].metadata.name}')
PEER=$(kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" \
  get ciliumbgpclusterconfig cilium-bgp \
  -o jsonpath='{.spec.bgpInstances[0].peers[0].peerAddress}')

kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n cw-cilium-system \
  exec "$CILIUM_POD" -c cilium -- cilium-dbg bgp peers
kubectl --kubeconfig "$KUBECONFIG" --context "$CONTEXT" -n cw-cilium-system \
  exec "$CILIUM_POD" -c cilium -- \
  cilium-dbg bgp routes advertised ipv4 unicast peer "$PEER"
```

An established BGP session that advertises the public VIP, combined with an
external TCP timeout, requires a CoreWeave route-export escalation. Restarting
Iris or Traefik does not repair that layer.

### CoreWeave kernel deadlock pending reboot

`CoreWeaveNodeKernelDeadlock` means CoreWeave reported the structured node
condition `KernelDeadlock=True`. The node lifecycle controller normally cordons
the node and moves it toward `production-reboot`; tenant pods can block that
transition even while `Ready=True`.

Read the canonical kubeconfig and context from the cluster config, then inspect
the condition and blockers:

```bash
kubectl --kubeconfig <kubeconfig> --context <context> get node <node> \
  -o jsonpath='{range .status.conditions[*]}{.type}{"\t"}{.status}{"\t"}{.reason}{"\t"}{.message}{"\n"}{end}'
kubectl --kubeconfig <kubeconfig> --context <context> get pods --all-namespaces \
  --field-selector spec.nodeName=<node> -o wide
kubectl --kubeconfig <kubeconfig> --context <context> get pdb --all-namespaces
```

Do not uncordon a node that CoreWeave cordoned. If `PendingPhaseState` names
`production-reboot` and `CWActive` lists tenant Deployments, get operator
approval before changing workloads. Record each owner's original replica count
and pod template, then choose an action by workload semantics:

| Blocker | Reboot-unblocking action |
| --- | --- |
| Stateless or leader-elected Deployment | Add one replica, wait for it to become Ready on a healthy node, then delete only the pod bound to the deadlocked node. The current cert-manager and Kueue controllers are in this class. |
| Singleton controller with persistent state or no concurrency protection | Do not overlap replicas. Confirm that its state is durable, accept the control-plane outage, and scale it to zero. The Iris controller uses a `Recreate` strategy and a PVC, so it belongs here. |
| Availability service with a PodDisruptionBudget or hard placement constraints | First provide compatible capacity. If that is unavailable, use an operator-approved temporary placement change and wait for a Ready replacement. Scale to zero only with explicit approval for the resulting outage and after confirming that recovery does not depend on the service. Traefik belongs here. |
| Running Iris task pod | Let Iris retry the task: obtain the canonical attempt ID from `IRIS_TASK_ID`, stop the parent job or mark the attempt preempted, then delete the exact pod normally so Iris can retry it. Node-local task images and caches are disposable. |
| Completed or failed Iris task pod | Delete the exact pod normally. It does not need replacement capacity. |
| StatefulSet, local-volume workload, unmanaged pod, or unknown owner | Stop and escalate. Do not infer that another replica is safe. |

A PodDisruptionBudget states the desired availability but does not prove that
replicas may run concurrently. Scaling an owner to zero also bypasses the
eviction protection that operators often expect from a PodDisruptionBudget, so
treat it as an explicit outage decision. Change one owner at a time and confirm
that `CWActive` drops the blocker before continuing. Do not delete provider
DaemonSets or use `kubectl drain --force`.

Iris coordinator task PDBs follow the job's priority band. SYSTEM and
PRODUCTION use `minAvailable: 1` and intentionally block voluntary eviction.
INTERACTIVE and BATCH use `maxUnavailable: 1`; CoreWeave may evict those pods
during a drain, and Iris records the disruption as `PREEMPTED` and retries it
within the job's preemption budget. For a SYSTEM or PRODUCTION blocker, follow
the running-task procedure in the table above. Do not weaken its live PDB to
recover a node without the job owner's approval.

If a replacement remains Pending because no healthy node satisfies its required
node affinity or pod anti-affinity, stop before deleting the original pod.
Provision compatible capacity when possible. Record and restore any temporary
placement change after the reboot. Use the `use-iris` skill for the exact Iris
task retry sequence or when a bound pod does not terminate.

CoreWeave should continue the pending reboot without a separate Iris restart.
Before restoring workloads, verify that the provider operation completed, the
node boot ID changed, `KernelDeadlock=False`, `Ready=True`, CoreWeave returned
the node lifecycle state to `production`, and both the cordon and any
`node.coreweave.cloud/reserved` taint are gone. Restore singleton controllers
and original replica counts first, wait for them to become Ready, then remove
temporary capacity or placement changes.

### Default task egress

On the CoreWeave spokes, eligible new root jobs default to
`EGRESS_POLICY_ALLOWLIST`. Each spoke adds its CoreWeave Object Storage
endpoints, including the node-local LOTA cache. See
[container profiles](container-profiles.md#egress-policy) for the base
allowlist, job overrides, and exceptions.

The CoreWeave `infra/pulumi` stacks manage the controller's permission to
create and patch Cilium policies. Iris installs the namespace policy at
controller deploy and creates job-specific policies as needed. Before
deploying, verify that Cilium enforces policy on task nodes and that the LOTA
selector matches the running cache pods. For an in-place ConfigMap update,
preserve the other live settings and install the namespace policy before
rolling the controller. Verify package installs, LOTA reads and writes, and
Finelog delivery from a new job. Use a controlled external endpoint to verify
that unlisted DNS names and destination IPs are blocked.

### Rolling back the egress allowlist

The allowlist is described in [container profiles](container-profiles.md). Rolling it back
changes controller config; pods already running keep their Cilium policies
until they exit or an operator deletes the policies. `iris cluster stop` does
not delete them.

1. To stop new root jobs defaulting to `ALLOWLIST`, set
   `defaults.egress_allowlist.default: false` and restart the controller.
   Running `ALLOWLIST` jobs keep the policy, and so do their retries and the
   child jobs they launch, which inherit it.
2. To stop enforcing the allowlist for every pod started from now on, also
   remove `kubernetes_provider.cilium` and restart the controller. New and
   stored `ALLOWLIST` jobs then start their pods on the cluster network.
3. To open the network of pods already running under the allowlist, delete the
   per-pod policies first and the namespace policy second. In the other order,
   a pod with its own rules reaches only those rules, losing the controller and
   cluster DNS, until its policy is deleted. A pod that no policy selects is
   unrestricted.

```bash
KUBECTL="kubectl --kubeconfig $HOME/.kube/coreweave-iris --context <context> -n <namespace>"
$KUBECTL get ciliumnetworkpolicies -o name | grep -- '-egress$' | xargs -r $KUBECTL delete
$KUBECTL delete ciliumnetworkpolicy iris-egress-allowlist
```

`iris cluster start` recreates `iris-egress-allowlist` while
`kubernetes_provider.cilium` is set.
