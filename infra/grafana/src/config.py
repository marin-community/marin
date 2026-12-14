# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bridge configuration: the clusters served and the runtime settings.

One bridge serves every cluster in CLUSTERS. Grafana provisions one datasource
per entry and addresses it by name in the URL path.
"""

import dataclasses
import os

# Port finelog listens on, set in lib/finelog/config/{marin,marin-dev}.yaml.
FINELOG_PORT = 10001

# Port the Iris controller's HTTP/RPC surface listens on.
CONTROLLER_PORT = 10000

# Loopback port the bridge listens on; the provisioned datasource URLs
# (provisioning/datasources/finelog.yaml) use it.
BRIDGE_PORT = 8081

# A main-hub log query at or above this latency is unhealthy.
FINELOG_SLOW_THRESHOLD_MS = 5_000

# GitHub REST/GraphQL API base; the ferry/build/nightly panels and App auth build
# their URLs from it.
GITHUB_API_BASE = "https://api.github.com"
# The GitHub repository the ferry and build panels read.
GITHUB_REPO = "marin-community/marin"
# GitHub rejects any REST/GraphQL request without a User-Agent (403 "Request
# forbidden by administrative rules"); the REST client and the App-auth flow both
# stamp this one.
GITHUB_USER_AGENT = "marin-grafana-bridge"

OPERATOR_BEHAVIOR_LABEL = "operator_behavior"
DEFAULT_OPERATOR_BEHAVIOR = "default"
HERO_OPERATOR_BEHAVIOR = "hero"
STORAGE_OPERATOR_BEHAVIOR = "storage"


@dataclasses.dataclass(frozen=True)
class GithubAppCredentials:
    """The "Marin Ops Agent" App client id (the token JWT's issuer) and private key."""

    client_id: str
    private_key: str  # PEM


@dataclasses.dataclass(frozen=True)
class CloudflareAccessCredentials:
    """Cloudflare Zero Trust Access service-token headers for Iris Hub."""

    client_id: str
    client_secret: str


@dataclasses.dataclass(frozen=True)
class StaticFinelogAuth:
    """Static bearer token for Finelog Hub."""

    token: str


@dataclasses.dataclass(frozen=True)
class Ed25519FinelogAuth:
    """Ed25519 private key (PKCS#8 PEM) for minting short-lived Finelog Hub JWTs."""

    private_key_pem: str
    issuer: str = "grafana"


type FinelogAuth = StaticFinelogAuth | Ed25519FinelogAuth


# Ferry runs fetched per tier; commits scanned for the build panel.
FERRY_RUN_LIMIT = 14
BUILD_HISTORY = 100


@dataclasses.dataclass(frozen=True)
class ClusterTarget:
    """A cluster the bridge can query.

    When ``finelog_url`` or ``iris_url`` is set, the bridge connects directly to
    that HTTP(S) base URL instead of resolving a GCE VM internal IP. Otherwise
    ``instance_filter`` selects the finelog VM and ``controller_filter`` selects
    the Iris controller VM via GCE discovery.
    """

    name: str
    project: str
    zone: str
    instance_filter: str
    controller_filter: str
    finelog_url: str | None = None
    iris_url: str | None = None


CLUSTERS: tuple[ClusterTarget, ...] = (
    ClusterTarget(
        name="marin",
        project="hai-gcp-models",
        zone="us-central1-a",
        instance_filter="name = finelog-marin",
        controller_filter="labels.iris-marin-controller=true AND status=RUNNING",
    ),
    ClusterTarget(
        name="marin-dev",
        project="hai-gcp-models",
        zone="us-central1-a",
        instance_filter="name = finelog-marin-dev",
        controller_filter="labels.iris-marin-dev-controller=true AND status=RUNNING",
    ),
)


@dataclasses.dataclass(frozen=True)
class K8sClusterTarget:
    """A CoreWeave cluster whose k8s API server the bridge polls read-only."""

    name: str  # iris cluster name, e.g. "cw-us-east-08a"
    api_server: str  # public CKS API server URL


# All requests authenticate with the single org-wide CW read-role token from the
# CW_READ_TOKEN env var (Secret Manager: marin-grafana-cw-read-token).
K8S_CLUSTERS: tuple[K8sClusterTarget, ...] = (
    K8sClusterTarget("cw-us-east-02a", "https://208261-34513e48.k8s.us-east-02a.coreweave.com"),
    K8sClusterTarget("cw-us-east-08a", "https://208261-d2cd61ed.k8s.us-east-08a.coreweave.com"),
    K8sClusterTarget("cw-rno2a", "https://208261-6670debc.k8s.rno2a.coreweave.com"),
)


@dataclasses.dataclass(frozen=True)
class WatchedComponent:
    """A control-plane Deployment the k8s source reports on and alerts over."""

    namespace: str
    deployment: str

    @property
    def key(self) -> str:
        return f"{self.namespace}/{self.deployment}"


WATCHED_COMPONENTS: tuple[WatchedComponent, ...] = (
    WatchedComponent("kueue-system", "kueue-controller-manager"),
    WatchedComponent("iris", "iris-controller"),
    WatchedComponent("traefik", "traefik"),
    WatchedComponent("cert-manager", "cert-manager"),
)


@dataclasses.dataclass(frozen=True)
class WatchedWebhook:
    """An admission-webhook Service whose ready-endpoint count the bridge watches."""

    namespace: str
    service: str

    @property
    def key(self) -> str:
        return f"{self.namespace}/{self.service}"


WATCHED_WEBHOOKS: tuple[WatchedWebhook, ...] = (WatchedWebhook("kueue-system", "kueue-webhook-service"),)

# Namespaces the pod-level scans (crashloops, pending) skip, by prefix. CoreWeave's
# per-node daemons dominate the pod count on large clusters (thousands of pods,
# ~20KB of JSON each) and are CoreWeave's to operate; the namespaces we own hold
# on the order of a hundred pods.
PROVIDER_NAMESPACE_PREFIXES: tuple[str, ...] = ("cw-", "kube-")


@dataclasses.dataclass(frozen=True)
class FerryTier:
    """One workflow file backing a ferry card. label captions a multi-tier strip."""

    label: str | None
    file: str


@dataclasses.dataclass(frozen=True)
class FerryGroup:
    """One ferry card, grouping one or more tiers."""

    name: str
    tiers: tuple[FerryTier, ...]


# The ferry cards the dashboard renders, mirroring the canary/CW/datakit workflows.
FERRY_GROUPS: tuple[FerryGroup, ...] = (
    FerryGroup("Canary ferry", (FerryTier(None, "marin-canary-ferry.yaml"),)),
    FerryGroup("CW ferry", (FerryTier(None, "marin-canary-ferry-coreweave.yaml"),)),
    FerryGroup("Hero canary", (FerryTier(None, "marin-canary-hero-gb200.yaml"),)),
    FerryGroup(
        "Datakit ferry",
        (
            FerryTier("tier1", "marin-canary-datakit-tier1.yaml"),
            FerryTier("tier2", "marin-canary-datakit-tier2.yaml"),
            FerryTier("tier3", "marin-canary-datakit-tier3.yaml"),
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class SlackAlertConfig:
    """Where the bridge announces critical alerts.

    A bot token rather than an incoming webhook because only `chat.postMessage`
    returns the message timestamp, and that timestamp is the thread Loom routes
    to the triage session.
    """

    bot_token: str
    # A Slack channel id (`C…`), not a `#name`: Loom validates the id it is given.
    channel: str


@dataclasses.dataclass(frozen=True)
class LoomAlertConfig:
    """The identity-federated Loom destination for critical alerts, and the Slack
    channel every alert is announced in."""

    url: str
    profile: str
    repository: str
    http_timeout: float
    slack: SlackAlertConfig


@dataclasses.dataclass(frozen=True)
class BridgeConfig:
    """Resolved bridge settings."""

    # Maximum rows a query may return before the bridge rejects it with a 400.
    max_rows: int
    # finelog result cache TTL, seconds.
    cache_ttl: float
    query_timeout_ms: int
    # Cache TTLs for the live Iris, GitHub, and k8s endpoints, seconds.
    iris_cache_ttl: float
    github_cache_ttl: float
    k8s_cache_ttl: float
    # HTTP timeout for the controller RPC, GitHub, and k8s API calls, seconds.
    http_timeout: float
    # "Marin Ops Agent" GitHub App credentials, or None when unconfigured (the
    # GitHub panels then run unauthenticated and the build panel shows no data).
    github_app_credentials: GithubAppCredentials | None
    # CW read-role bearer token for the k8s API servers. None does not fail the boot
    # (that would take Grafana down with it); the k8s routes serve auth error rows
    # and unreachable=1 alert rows instead.
    cw_read_token: str | None
    # None keeps the webhook route disabled outside the production deployment.
    loom_alerts: LoomAlertConfig | None
    # Cluster targets after overlaying any <CLUSTER>_FINELOG_URL / <CLUSTER>_IRIS_URL env vars.
    clusters: tuple[ClusterTarget, ...]
    # Cloudflare Access service-token credentials for URL-addressed Iris targets.
    cf_access_credentials: CloudflareAccessCredentials | None
    # Optional bearer auth (static token or Ed25519 signing key) for URL-addressed Finelog targets.
    finelog_auth: FinelogAuth | None

    @staticmethod
    def from_environment() -> "BridgeConfig":
        """Read settings from the container environment."""
        http_timeout = float(os.environ.get("GRAFANA_BRIDGE_HTTP_TIMEOUT", "10"))
        loom_url = os.environ.get("LOOM_ALERT_URL")
        loom_alerts = None
        if loom_url:
            profile = os.environ.get("LOOM_ALERT_PROFILE")
            repository = os.environ.get("LOOM_ALERT_REPOSITORY")
            if not profile or not repository:
                raise ValueError("LOOM_ALERT_PROFILE and LOOM_ALERT_REPOSITORY are required when LOOM_ALERT_URL is set")
            # The bridge is the only thing that announces critical alerts now that
            # Grafana's own Slack receiver is gone, so a missing token would take
            # alerting down silently. Fail the boot instead.
            # Both are stripped: a secret payload created from a shell pipeline
            # usually carries a trailing newline, and it would otherwise reach an
            # Authorization header and a request body verbatim.
            bot_token = (os.environ.get("SLACK_ALERTS_BOT_TOKEN") or "").strip()
            channel = (os.environ.get("SLACK_ALERTS_CHANNEL") or "").strip()
            if not bot_token or not channel:
                raise ValueError(
                    "SLACK_ALERTS_BOT_TOKEN and SLACK_ALERTS_CHANNEL are required when LOOM_ALERT_URL is set"
                )
            loom_alerts = LoomAlertConfig(
                url=loom_url.rstrip("/"),
                profile=profile,
                repository=repository,
                http_timeout=http_timeout,
                slack=SlackAlertConfig(bot_token=bot_token, channel=channel),
            )
        return BridgeConfig(
            max_rows=int(os.environ.get("GRAFANA_BRIDGE_MAX_ROWS", "200000")),
            cache_ttl=float(os.environ.get("GRAFANA_BRIDGE_CACHE_TTL", "20")),
            # Keep the 20s Finelog deadline every other consumer shares: the RL
            # board's entry paths open over at most one hour, whose engine
            # queries measured 10.8-12.5s, and a longer limit would also delay
            # every other dashboard and relay consumer.
            query_timeout_ms=int(os.environ.get("GRAFANA_BRIDGE_QUERY_TIMEOUT_MS", "20000")),
            iris_cache_ttl=float(os.environ.get("GRAFANA_BRIDGE_IRIS_CACHE_TTL", "15")),
            github_cache_ttl=float(os.environ.get("GRAFANA_BRIDGE_GITHUB_CACHE_TTL", "60")),
            k8s_cache_ttl=float(os.environ.get("GRAFANA_BRIDGE_K8S_CACHE_TTL", "30")),
            http_timeout=http_timeout,
            github_app_credentials=_github_app_credentials(),
            cw_read_token=(os.environ.get("CW_READ_TOKEN") or "").strip() or None,
            loom_alerts=loom_alerts,
            clusters=clusters_from_environment(),
            cf_access_credentials=_cloudflare_access_credentials(),
            finelog_auth=_finelog_auth(),
        )


# The finelog federation hub's cluster: it sees the whole fleet and serves the fleet-wide routes.
FINELOG_HUB_CLUSTER = "marin"


def _http_url_env(name: str) -> str | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    if not raw.startswith(("http://", "https://")):
        raise ValueError(f"{name} must start with http:// or https://, got {raw!r}")
    return raw.rstrip("/")


def clusters_from_environment(base: tuple[ClusterTarget, ...] = CLUSTERS) -> tuple[ClusterTarget, ...]:
    """Overlay direct HTTP(S) URL overrides from the environment onto CLUSTERS."""
    resolved: list[ClusterTarget] = []
    for cluster in base:
        prefix = cluster.name.upper().replace("-", "_")
        finelog_url = _http_url_env(f"{prefix}_FINELOG_URL")
        iris_url = _http_url_env(f"{prefix}_IRIS_URL")
        if finelog_url is not None or iris_url is not None:
            cluster = dataclasses.replace(
                cluster,
                finelog_url=finelog_url if finelog_url is not None else cluster.finelog_url,
                iris_url=iris_url if iris_url is not None else cluster.iris_url,
            )
        resolved.append(cluster)
    return tuple(resolved)


def _cloudflare_access_credentials() -> CloudflareAccessCredentials | None:
    """Resolve Cloudflare Access service-token credentials; fail fast on a partial set."""
    client_id = (os.environ.get("CF_ACCESS_CLIENT_ID") or "").strip() or None
    client_secret = (os.environ.get("CF_ACCESS_CLIENT_SECRET") or "").strip() or None
    if client_id and client_secret:
        return CloudflareAccessCredentials(client_id, client_secret)
    if client_id or client_secret:
        raise ValueError("Cloudflare Access auth needs CF_ACCESS_CLIENT_ID and CF_ACCESS_CLIENT_SECRET together")
    return None


def _finelog_auth() -> FinelogAuth | None:
    """Resolve optional Finelog Hub bearer auth; fail fast if both modes are set."""
    bearer_token = (os.environ.get("FINELOG_BEARER_TOKEN") or "").strip() or None
    signing_key = (os.environ.get("FINELOG_SIGNING_KEY") or "").strip() or None
    if bearer_token and signing_key:
        raise ValueError("Set at most one of FINELOG_BEARER_TOKEN or FINELOG_SIGNING_KEY")
    if bearer_token:
        return StaticFinelogAuth(bearer_token)
    if signing_key:
        issuer = (os.environ.get("FINELOG_SIGNING_ISSUER") or "").strip() or "grafana"
        return Ed25519FinelogAuth(signing_key, issuer=issuer)
    return None


def _github_app_credentials() -> GithubAppCredentials | None:
    """Resolve GitHub App credentials from the environment; fail fast on a partial set."""
    client_id = os.environ.get("GITHUB_APP_CLIENT_ID") or None
    private_key = os.environ.get("GITHUB_APP_PRIVATE_KEY") or None
    if client_id and private_key:
        return GithubAppCredentials(client_id, private_key)
    if client_id or private_key:
        raise ValueError("GitHub App auth needs GITHUB_APP_CLIENT_ID and GITHUB_APP_PRIVATE_KEY together")
    return None
