# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declarative CoreWeave Kubernetes resources for loom.oa.dev.

Security properties compared to the retired GCE stack (`infra/loom`):
- Zero GCP Secret Manager references, GCE VM metadata, or ambient GCP service accounts.
- Control-plane and per-profile secrets are projected from OpenBao via Vault Secrets
  Operator (VSO) into separate Kubernetes Secrets; control-plane secrets mount only on
  the `loom` server container and never on the `dind` sidecar or session containers.
- Session containers run inside a local DinD sidecar backed by ephemeral node-local
  storage (never reusing `loom-hyperdisk`) with per-session isolated home directories.
- The Loom pod runs on the tainted control-plane NodePool with
  `automountServiceAccountToken: false` and a defense-in-depth NetworkPolicy blocking
  the Kubernetes API server and the `iris` task/worker namespace.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import pulumi
import pulumi_cloudflare as cloudflare
import pulumi_command as command
import pulumi_docker_build as docker_build
import pulumi_github as github
import pulumi_kubernetes as k8s

ROOT = Path(__file__).resolve().parent
SHARED_LOOM_ROOT = (ROOT.parent / "loom").resolve()

REPOSITORY_OWNER = "marin-community"
REPOSITORY_NAME = "loom"
REPOSITORY_BRANCH = "main"
REPOSITORY_URL = f"https://github.com/{REPOSITORY_OWNER}/{REPOSITORY_NAME}.git"
DEFAULT_IMAGE_REPOSITORY = "ghcr.io/marin-community/loom"
DIND_IMAGE = "docker:27.5.1-dind"

LOOM_PORT = 7878
LOOM_APP_LABEL = "loom"
LOOM_DEPLOYMENT_NAME = "loom"
LOOM_SERVICE_NAME = "loom"
LOOM_SERVER_SA_NAME = "loom-server"
LOOM_CONTROL_PLANE_ROLE = "loom-control-plane"
LOOM_STATE_PVC_NAME = "loom-state"
LOOM_TLS_SECRET_NAME = "loom-tls"
LOOM_DEPLOYMENT_CONFIGMAP_NAME = "loom-deployment-manifest"
DIND_CONFIGMAP_NAME = "loom-dind-config"
CONTROL_PLANE_SECRET_NAME = "loom-control-plane-secrets"
CONTROL_PLANE_VAULT_PATH_PREFIX = "loom/control-plane"
CONTROL_PLANE_VAULT_PATH = f"{CONTROL_PLANE_VAULT_PATH_PREFIX}/env"
CONTROL_PLANE_SECRET_LEAF = re.compile(r"^[a-z0-9-]+$")
PROFILE_VAULT_PATH_PREFIX = "loom/profiles"

CONTROL_PLANE_NODE_LABEL = "marin.oa.dev/control-plane"
CONTROL_PLANE_TAINT_KEY = "marin.oa.dev/control-plane"
NODE_ARCH = "amd64"

DIND_SOCKET_DIR = "/var/run/dind"
DIND_SOCKET_PATH = f"{DIND_SOCKET_DIR}/docker.sock"
LOOM_STATE_MOUNT_PATH = "/var/lib/loom"
CONTROL_PLANE_SECRETS_MOUNT_PATH = "/run/loom/control-plane-secrets"
PROFILE_SECRETS_ROOT = "/run/rigging/secrets"
DEPLOYMENT_MANIFEST_MOUNT_PATH = "/etc/loom/deployment"
DEFAULT_DIND_STORAGE_LIMIT = "200Gi"

VSO_API_VERSION = "secrets.hashicorp.com/v1beta1"
TRAEFIK_API_VERSION = "traefik.io/v1alpha1"
FORWARDED_HEADERS_MIDDLEWARE_NAME = "loom-forwarded-headers"
BLOCK_METRICS_MIDDLEWARE_NAME = "loom-block-metrics"

PRIVATE_EGRESS_EXCLUSIONS = (
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "169.254.0.0/16",
    "100.64.0.0/10",
)

GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
OAUTH_CLIENT_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MCP_ACCESS_NONE = "none"
MCP_ACCESS_ALL = "all"
MCP_ACCESS_GROUPS = "groups"
MCP_ACCESS_MODES = frozenset({MCP_ACCESS_NONE, MCP_ACCESS_ALL, MCP_ACCESS_GROUPS})
BUILTIN_MCP_GROUPS = frozenset(
    {
        "artifact",
        "channel",
        "context",
        "github",
        "issue",
        "messaging",
        "permissions",
        "session",
        "watch",
    }
)
REMOTE_MCP_SEGMENT = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
REMOTE_MCP_HEADER_NAME = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
ENV_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
RESERVED_LOOM_ENV_NAMES = frozenset({"RUST_BACKTRACE", "DOCKER_HOST", "RIGGING_SECRETS_DIR"})
REMOTE_MCP_AUTH_NONE = "none"
REMOTE_MCP_AUTH_ENVIRONMENT = "environment"
REMOTE_MCP_AUTH_CF_ACCESS_SERVICE_TOKEN = "cf_access_service_token"
BUILTIN_WATCH_PROFILE = "watch"
FILE_SECRET_REF = re.compile(r"^file:/run/rigging/secrets/(?P<bundle>[a-z0-9-]+)/(?P<key>[A-Za-z_][A-Za-z0-9_]*)$")
PROFILE_BUNDLE_NAME = re.compile(r"^[a-z0-9-]+$")


def _validate_control_plane_vault_path(vault_path: str) -> str:
    """Validate a KV-v2 path under `loom/control-plane/<leaf>` and return the leaf segment."""
    if "hai-gcp-models" in vault_path or vault_path.startswith(("projects/", "gcp-secret://")):
        raise ValueError(
            f"control-plane secret path {vault_path!r} must not reference GCP Secret Manager; "
            f"use {CONTROL_PLANE_VAULT_PATH_PREFIX}/<leaf>"
        )
    prefix = f"{CONTROL_PLANE_VAULT_PATH_PREFIX}/"
    if not vault_path.startswith(prefix):
        raise ValueError(f"control-plane secret path {vault_path!r} must be under {prefix}")
    leaf = vault_path.removeprefix(prefix)
    if not CONTROL_PLANE_SECRET_LEAF.fullmatch(leaf):
        raise ValueError(f"control-plane secret path {vault_path!r} leaf must match {CONTROL_PLANE_SECRET_LEAF.pattern}")
    return leaf


def control_plane_secret_name(vault_path: str) -> str:
    """Derive the K8s Secret name for a `loom/control-plane/<leaf>` VaultStaticSecret."""
    if vault_path == CONTROL_PLANE_VAULT_PATH:
        return CONTROL_PLANE_SECRET_NAME
    leaf = _validate_control_plane_vault_path(vault_path)
    return f"loom-{leaf}"


def profile_role_name(bundle: str) -> str:
    return f"loom-profile-{bundle}"


def profile_secret_name(bundle: str) -> str:
    return f"loom-profile-{bundle}-secrets"


def profile_vault_path(bundle: str) -> str:
    return f"{PROFILE_VAULT_PATH_PREFIX}/{bundle}/env"


def openbao_kv2_api_path(mount: str, path: str) -> str:
    return f"{mount}/data/{path}"


def _positive_int(value: int, name: str) -> int:
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _string_tuple(value: object, field: str, owner: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{owner} {field} must be a list of strings")
    return tuple(value)


def _optional_int(value: object, field: str, owner: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{owner} {field} must be an integer")
    return value


def _instruction_text(inline: object, source: object, owner: str) -> str:
    if inline is not None and source is not None:
        raise ValueError(f"{owner} must use only one of inline instructions or instructionsFile")
    if source is None:
        if inline is None:
            return ""
        if not isinstance(inline, str):
            raise ValueError(f"{owner} instructions must be a string")
        return inline.strip()
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{owner} instruction file must be a relative path")
    path = (ROOT / source).resolve()
    allowed_roots = (ROOT, SHARED_LOOM_ROOT)
    if not any(path.is_relative_to(allowed) for allowed in allowed_roots) or not path.is_file():
        raise ValueError(f"{owner} instruction file must name an existing file under {ROOT} or {SHARED_LOOM_ROOT}")
    return path.read_text().strip()


@dataclass(frozen=True)
class CronWatchSchedule:
    cron: str
    timezone: str

    def manifest(self) -> dict[str, str]:
        return {"cron": self.cron, "timezone": self.timezone}


@dataclass(frozen=True)
class IntervalWatchSchedule:
    every: str

    def manifest(self) -> dict[str, str]:
        return {"every": self.every}


@dataclass(frozen=True)
class AgentWatchTarget:
    profile: str
    repo: str
    prompt: str
    slack_channels: tuple[str, ...]

    @classmethod
    def parse(cls, name: str, value: Mapping[str, object]) -> AgentWatchTarget:
        profile = str(value.get("profile", "")).strip()
        repo = str(value.get("repo", "")).strip()
        if not profile or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise ValueError("agent watches require a profile and owner/name repository")
        inline, source = value.get("prompt"), value.get("promptFile")
        if (inline is None) == (source is None):
            raise ValueError(f"watch {name!r} requires exactly one of prompt or promptFile")
        prompt = _instruction_text(inline, source, f"watch {name!r}")
        if not prompt or len(prompt.encode()) > 65536:
            raise ValueError("watch prompt must be 1..65536 bytes")
        channels = _string_tuple(value.get("slackChannels", []), "slackChannels", f"watch {name!r}")
        if len(channels) > 32 or any(not re.fullmatch(r"[CG][A-Za-z0-9]{1,63}", channel) for channel in channels):
            raise ValueError("slackChannels must contain at most 32 Slack channel IDs")
        return cls(profile, repo, prompt, channels)

    def manifest(self) -> dict[str, object]:
        return {
            "agent": {
                "profile": self.profile,
                "repo": self.repo,
                "prompt": self.prompt,
                "slack_channels": list(self.slack_channels),
            }
        }


@dataclass(frozen=True)
class ScriptWatchTarget:
    program: str
    profile: str
    params: Mapping[str, object]
    scope: Mapping[str, object]
    capabilities: tuple[str, ...]

    @classmethod
    def parse(cls, name: str, value: Mapping[str, object]) -> ScriptWatchTarget:
        if any(field in value for field in ("prompt", "promptFile", "repo", "slackChannels")):
            raise ValueError("script watches use program, params, and scope; agent fields do not apply")
        program = value.get("program")
        if not isinstance(program, str) or not (program.startswith("builtin:") or Path(program).is_absolute()):
            raise ValueError("script program must be builtin:name or an absolute server path")
        params, scope = value.get("params", {}), value.get("scope", {})
        if not isinstance(params, dict) or not isinstance(scope, dict):
            raise ValueError("script params and scope must be objects")
        capabilities = _string_tuple(value.get("capabilities", ["observe"]), "capabilities", f"watch {name!r}")
        if any(
            capability not in {"observe", "mark", "escalate", "nudge", "interrupt", "launch", "judge"}
            for capability in capabilities
        ):
            raise ValueError("script capabilities must be known watch capabilities")
        return cls(program, str(value.get("profile", BUILTIN_WATCH_PROFILE)).strip(), params, scope, capabilities)

    def manifest(self) -> dict[str, object]:
        return {
            "program": self.program,
            "profile": self.profile,
            "params": dict(self.params),
            "scope": dict(self.scope),
            "capabilities": list(self.capabilities),
        }


@dataclass(frozen=True)
class WatchConfig:
    name: str
    trigger: CronWatchSchedule | IntervalWatchSchedule
    target: AgentWatchTarget | ScriptWatchTarget
    enabled: bool
    run_timeout_secs: int | None

    @classmethod
    def parse(cls, name: str, value: Mapping[str, object]) -> WatchConfig:
        if not name.strip():
            raise ValueError("watch requires a name")
        target: AgentWatchTarget | ScriptWatchTarget = (
            ScriptWatchTarget.parse(name, value) if "program" in value else AgentWatchTarget.parse(name, value)
        )
        cron, every = value.get("cron"), value.get("every")
        if (cron is None) == (every is None):
            raise ValueError("watch requires exactly one of cron or every")
        if cron is not None:
            if not isinstance(cron, str) or len(cron.split()) != 5:
                raise ValueError("cron requires five fields")
            timezone = str(value.get("timezone", "UTC"))
            ZoneInfo(timezone)
            trigger: CronWatchSchedule | IntervalWatchSchedule = CronWatchSchedule(cron, timezone)
        else:
            match = re.fullmatch(r"([0-9]+)([smh])", str(every))
            if match is None or not 1 <= int(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]] <= 31622400:
                raise ValueError("every must be positive, use s/m/h, and be at most 366 days")
            trigger = IntervalWatchSchedule(str(every))
        enabled = value.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be boolean")
        timeout = _optional_int(value.get("runTimeoutSeconds"), "runTimeoutSeconds", f"watch {name!r}")
        if timeout is not None and not 1 <= timeout <= 86400:
            raise ValueError("runTimeoutSeconds must be 1..86400 seconds")
        return cls(name.strip(), trigger, target, enabled, timeout)

    def manifest(self) -> dict[str, object]:
        return {
            "name": self.name,
            "trigger": self.trigger.manifest(),
            "enabled": self.enabled,
            **self.target.manifest(),
            **({"run_timeout_secs": self.run_timeout_secs} if self.run_timeout_secs is not None else {}),
        }


@dataclass(frozen=True)
class ProfileLiteralEnvConfig:
    """A non-secret environment value declared inline in stack configuration."""

    name: str
    value: str

    def manifest(self) -> dict[str, str]:
        return {"name": self.name, "value": self.value}


@dataclass(frozen=True)
class ProfileFileSecretConfig:
    """A profile environment value resolved from a VSO-projected secret file."""

    name: str
    secret_ref: str
    bundle: str
    key: str

    def manifest(self) -> dict[str, str]:
        return {"name": self.name, "secret_ref": self.secret_ref}


type ProfileEnvConfig = ProfileLiteralEnvConfig | ProfileFileSecretConfig


def _parse_profile_env(name: str, value: object, profile: str) -> ProfileEnvConfig:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or name.startswith(("LOOM_", "WEAVER_")):
        raise ValueError(f"profile {profile!r} has invalid environment name {name!r}")
    if not isinstance(value, dict) or ("value" in value) == ("secretRef" in value):
        raise ValueError(f"profile {profile!r} env {name!r} must set exactly one of value or secretRef")
    if "value" in value:
        literal = value["value"]
        if not isinstance(literal, str) or not literal.strip():
            raise ValueError(f"profile {profile!r} env {name!r} value must be a non-empty string")
        return ProfileLiteralEnvConfig(name, literal)
    secret_ref = str(value.get("secretRef", "")).strip()
    if "hai-gcp-models" in secret_ref or secret_ref.startswith(("projects/", "gcp-secret://")):
        raise ValueError(
            f"profile {profile!r} env {name!r} must not reference GCP Secret Manager; "
            f"use file:{PROFILE_SECRETS_ROOT}/<profile>/<KEY>"
        )
    match = FILE_SECRET_REF.fullmatch(secret_ref)
    if match is None:
        raise ValueError(
            f"profile {profile!r} env {name!r} secretRef must match file:{PROFILE_SECRETS_ROOT}/<profile>/<KEY>"
        )
    return ProfileFileSecretConfig(name, secret_ref, match.group("bundle"), match.group("key"))


@dataclass(frozen=True)
class OAuthClientConfig:
    """A public OAuth 2.1 client for Loom's remote MCP connector."""

    client_id: str
    name: str
    redirect_uris: tuple[str, ...]

    @classmethod
    def parse(cls, client_id: str, value: Mapping[str, object]) -> OAuthClientConfig:
        if not OAUTH_CLIENT_ID.fullmatch(client_id):
            raise ValueError(f"OAuth client id {client_id!r} must be 1 to 64 letters, digits, '.', '_', or '-'")
        name = str(value.get("name", "")).strip()
        if not name:
            raise ValueError(f"OAuth client {client_id!r} requires name")
        redirect_uris = value.get("redirectUris")
        if not isinstance(redirect_uris, list) or not redirect_uris:
            raise ValueError(f"OAuth client {client_id!r} requires redirectUris")
        for uri in redirect_uris:
            parsed = urlsplit(str(uri))
            secure = parsed.scheme == "https" and parsed.hostname
            loopback = parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS
            if not (secure or loopback) or parsed.fragment:
                raise ValueError(
                    f"OAuth client {client_id!r} redirect URI {uri!r} must use HTTPS, "
                    "or HTTP on a loopback host, without a fragment"
                )
        return cls(client_id=client_id, name=name, redirect_uris=tuple(str(uri) for uri in redirect_uris))

    def manifest(self) -> dict[str, object]:
        return {"client_id": self.client_id, "name": self.name, "redirect_uris": list(self.redirect_uris)}


@dataclass(frozen=True)
class McpAccessConfig:
    mode: str
    groups: tuple[str, ...]

    @classmethod
    def parse(cls, value: object, profile: str) -> McpAccessConfig:
        if not isinstance(value, dict):
            raise ValueError(f"profile {profile!r} mcpAccess must be an object")
        mode = str(value.get("mode", MCP_ACCESS_NONE)).strip()
        groups = _string_tuple(value.get("groups", []), "mcpAccess.groups", f"profile {profile!r}")
        if mode not in MCP_ACCESS_MODES:
            raise ValueError(f"profile {profile!r} mcpAccess.mode must be none, all, or groups")
        if mode != MCP_ACCESS_GROUPS and groups:
            raise ValueError(f"profile {profile!r} mcpAccess.groups requires mode groups")
        if mode == MCP_ACCESS_GROUPS and not groups:
            raise ValueError(f"profile {profile!r} mcpAccess mode groups requires at least one group")
        return cls(mode, groups)

    def manifest(self) -> dict[str, object]:
        return {"mode": self.mode, "groups": list(self.groups)}


@dataclass(frozen=True)
class ProfileConfig:
    name: str
    agent: str
    description: str
    model: str
    effort: str
    protocol: str
    mode: str
    session_class: str
    strict: bool
    env_clear: bool
    ambient_allowlist: tuple[str, ...]
    idle_archive_secs: int | None
    max_concurrent: int
    turn_budget: int | None
    prelude: str
    instructions: str
    doc_artifact: str
    restricted: bool
    github_repositories: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    mcp_access: McpAccessConfig
    env: tuple[ProfileEnvConfig, ...]

    @classmethod
    def parse(cls, name: str, value: Mapping[str, object]) -> ProfileConfig:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", name):
            raise ValueError(f"invalid profile name {name!r}")
        agent = str(value.get("agent", "")).strip()
        if not agent:
            raise ValueError(f"profile {name!r} requires agent")
        raw_env = value.get("env", {})
        if not isinstance(raw_env, dict):
            raise ValueError(f"profile {name!r} env must be an object")
        env = tuple(_parse_profile_env(str(key), item, name) for key, item in sorted(raw_env.items()))
        return cls(
            name=name,
            agent=agent,
            description=str(value.get("description", "")),
            model=str(value.get("model", "")),
            effort=str(value.get("effort", "")),
            protocol=str(value.get("protocol", "")),
            mode=str(value.get("mode", "auto")),
            session_class=str(value.get("class", "interactive")),
            strict=bool(value.get("strict", False)),
            env_clear=bool(value.get("envClear", False)),
            ambient_allowlist=_string_tuple(value.get("ambientAllowlist", []), "ambientAllowlist", f"profile {name!r}"),
            idle_archive_secs=_optional_int(value.get("idleArchiveSeconds"), "idleArchiveSeconds", f"profile {name!r}"),
            max_concurrent=int(value.get("maxConcurrent", 0)),
            turn_budget=_optional_int(value.get("turnBudget"), "turnBudget", f"profile {name!r}"),
            prelude=str(value.get("prelude", "weaver")),
            instructions=_instruction_text(
                value.get("instructions"), value.get("instructionsFile"), f"profile {name!r}"
            ),
            doc_artifact=str(value.get("docArtifact", "")),
            restricted=bool(value.get("restricted", False)),
            github_repositories=_string_tuple(
                value.get("githubRepositories", []), "githubRepositories", f"profile {name!r}"
            ),
            allowed_tools=_string_tuple(value.get("allowedTools", []), "allowedTools", f"profile {name!r}"),
            mcp_access=McpAccessConfig.parse(value.get("mcpAccess", {}), name),
            env=env,
        )

    def manifest(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "agent_kind": self.agent,
            "model": self.model,
            "effort": self.effort,
            "protocol": self.protocol,
            "mode": self.mode,
            "class": self.session_class,
            "strict": self.strict,
            "env_clear": self.env_clear,
            "ambient_allowlist": list(self.ambient_allowlist),
            "idle_archive_secs": self.idle_archive_secs,
            "max_concurrent": self.max_concurrent,
            "turn_budget": self.turn_budget,
            "prelude": self.prelude,
            "instructions": self.instructions,
            "doc_artifact": self.doc_artifact,
            "restricted": self.restricted,
            "github_repositories": list(self.github_repositories),
            "allowed_tools": list(self.allowed_tools),
            "mcp_access": self.mcp_access.manifest(),
        }


@dataclass(frozen=True)
class GitHubFederationConfig:
    name: str
    repository_id: str
    workflow_ref: str
    profile: str
    service_tag: str
    event_name: str | None
    ref_pattern: str | None

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> GitHubFederationConfig:
        required = {
            field: str(value.get(key, "")).strip()
            for field, key in (
                ("name", "name"),
                ("repository_id", "repositoryId"),
                ("workflow_ref", "workflowRef"),
                ("profile", "profile"),
            )
        }
        if not all(required.values()):
            raise ValueError("githubFederations require name, repositoryId, workflowRef, and profile")
        event = value.get("event")
        ref = value.get("ref")
        return cls(
            **required,
            service_tag=str(value.get("serviceTag", "github-actions")),
            event_name=None if event is None else str(event),
            ref_pattern=None if ref is None else str(ref),
        )

    def manifest(self, audience: str) -> dict[str, object]:
        return {
            "name": self.name,
            "provider": "github",
            "issuer": "https://token.actions.githubusercontent.com",
            "audience": audience,
            "service_tag": self.service_tag,
            "repository_id": self.repository_id,
            "workflow_ref": self.workflow_ref,
            "event_name": self.event_name,
            "ref_pattern": self.ref_pattern,
            "profiles": [self.profile],
        }


def _pull_request_rule_setting(
    pull_request_rules: object,
    profiles: list[ProfileConfig],
    federations: list[GitHubFederationConfig],
) -> tuple[str, str]:
    if not isinstance(pull_request_rules, list):
        raise ValueError("githubPullRequestRules must be a list")
    federations_by_name = {federation.name: federation for federation in federations}
    profile_names = {profile.name for profile in profiles}
    for rule in pull_request_rules:
        if not isinstance(rule, dict):
            raise ValueError("each GitHub pull request rule must be an object")
        name = rule.get("name")
        target = rule.get("target")
        if not isinstance(target, dict) or len(target) != 1:
            raise ValueError(f"rule {name!r} must name one profile or federation")
        if "profile" in target:
            if str(target["profile"]) not in profile_names:
                raise ValueError(f"rule {name!r} names an unknown profile")
            continue
        federation = federations_by_name.get(str(target.get("federation")))
        if (
            federation is None
            or federation.repository_id != str(rule.get("repository_id"))
            or federation.event_name != "pull_request_target"
        ):
            raise ValueError(f"rule {name!r} requires a pull_request_target federation for its repo")
    return "github.pull_request_rules", json.dumps(pull_request_rules, separators=(",", ":"))


def _validate_profile_reference(
    kind: str,
    name: str,
    profile: str,
    seen_names: set[str],
    profile_names: set[str],
) -> None:
    if name in seen_names:
        raise ValueError(f"duplicate {kind} name {name!r}")
    if profile not in profile_names:
        raise ValueError(f"{kind} {name!r} references unknown profile {profile!r}")
    seen_names.add(name)


def _as_bool(value: object, name: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True)
class RemoteMcpNoAuthConfig:
    """Unauthenticated remote MCP server configuration."""

    def manifest(self) -> dict[str, str]:
        return {"type": REMOTE_MCP_AUTH_NONE}


@dataclass(frozen=True)
class RemoteMcpEnvironmentAuthConfig:
    """Single-header remote MCP authentication sourced from one runtime env var."""

    header: str
    environment: str
    prefix: str

    def manifest(self) -> dict[str, str]:
        return {
            "type": REMOTE_MCP_AUTH_ENVIRONMENT,
            "header": self.header,
            "environment": self.environment,
            "prefix": self.prefix,
        }


@dataclass(frozen=True)
class RemoteMcpCfAccessServiceTokenAuthConfig:
    """Cloudflare Access service-token authentication sourced from OpenBao/VSO env vars.

    `vault_path`, when set, binds a dedicated `VaultStaticSecret` under
    `loom/control-plane/<leaf>` and injects `client_id_env` and `client_secret_env`
    into the `loom` server container via Kubernetes `secretKeyRef`. Only the env var
    names (never secret values or OpenBao paths) are emitted into `deployment.json`.
    """

    client_id_env: str
    client_secret_env: str
    vault_path: str | None = None

    def manifest(self) -> dict[str, str]:
        return {
            "type": REMOTE_MCP_AUTH_CF_ACCESS_SERVICE_TOKEN,
            "client_id_env": self.client_id_env,
            "client_secret_env": self.client_secret_env,
        }


type RemoteMcpAuthConfig = (
    RemoteMcpNoAuthConfig | RemoteMcpEnvironmentAuthConfig | RemoteMcpCfAccessServiceTokenAuthConfig
)


def _validate_remote_mcp_env_name(name: str, field: str, identity: str) -> str:
    if not ENV_VAR_NAME.fullmatch(name) or name.startswith(("LOOM_", "WEAVER_")) or name in RESERVED_LOOM_ENV_NAMES:
        raise ValueError(f"remote MCP {identity!r} {field} must be a valid non-reserved environment variable name")
    return name


def _parse_aliased_string(
    mapping: Mapping[str, object],
    camel_key: str,
    snake_key: str,
    *,
    owner: str,
    required: bool,
) -> str | None:
    has_camel = camel_key in mapping and mapping[camel_key] is not None
    has_snake = snake_key in mapping and mapping[snake_key] is not None
    if has_camel and has_snake:
        if mapping[camel_key] != mapping[snake_key]:
            raise ValueError(f"{owner} specifies conflicting {camel_key} and {snake_key}")
    raw_value = mapping[camel_key] if has_camel else (mapping[snake_key] if has_snake else None)
    if raw_value is None:
        if required:
            raise ValueError(f"{owner} requires {camel_key}")
        return None
    if not isinstance(raw_value, str):
        raise ValueError(f"{owner} {camel_key} must be a string")
    stripped = raw_value.strip()
    if not stripped:
        raise ValueError(f"{owner} {camel_key} must be a non-empty string")
    return stripped


def _parse_remote_mcp_auth(value: object, identity: str) -> RemoteMcpAuthConfig:
    if not isinstance(value, dict):
        raise ValueError(f"remote MCP {identity!r} auth must be an object")
    raw_type = value.get("type", REMOTE_MCP_AUTH_NONE)
    if not isinstance(raw_type, str):
        raise ValueError(f"remote MCP {identity!r} auth.type must be a string")
    auth_type = raw_type.strip()
    if auth_type == REMOTE_MCP_AUTH_NONE:
        extra = sorted(set(value) - {"type"})
        if extra:
            raise ValueError(f"remote MCP {identity!r} auth.type 'none' does not accept fields: {', '.join(extra)}")
        return RemoteMcpNoAuthConfig()
    if auth_type == "iap":
        raise ValueError(
            f"remote MCP {identity!r} auth.type 'iap' is not supported on CoreWeave; use 'cf_access_service_token'"
        )
    if auth_type == REMOTE_MCP_AUTH_ENVIRONMENT:
        extra = sorted(set(value) - {"type", "header", "environment", "prefix"})
        if extra:
            raise ValueError(f"remote MCP {identity!r} environment auth has unsupported fields: {', '.join(extra)}")
        raw_header = value.get("header")
        raw_environment = value.get("environment")
        raw_prefix = value.get("prefix", "")
        if not isinstance(raw_header, str) or not isinstance(raw_environment, str) or not isinstance(raw_prefix, str):
            raise ValueError(f"remote MCP {identity!r} environment auth requires string header, environment, and prefix")
        header = raw_header.strip()
        environment = raw_environment.strip()
        if not REMOTE_MCP_HEADER_NAME.fullmatch(header):
            raise ValueError(f"remote MCP {identity!r} environment auth requires a valid header name")
        _validate_remote_mcp_env_name(environment, "auth.environment", identity)
        if len(raw_prefix) > 128 or any(ch in raw_prefix for ch in ("\r", "\n", "\0")):
            raise ValueError(f"remote MCP {identity!r} auth prefix must be a single line of at most 128 bytes")
        return RemoteMcpEnvironmentAuthConfig(header, environment, raw_prefix)
    if auth_type == REMOTE_MCP_AUTH_CF_ACCESS_SERVICE_TOKEN:
        allowed_keys = {
            "type",
            "clientIdEnv",
            "client_id_env",
            "clientSecretEnv",
            "client_secret_env",
            "vaultPath",
            "vault_path",
        }
        extra = sorted(set(value) - allowed_keys)
        if extra:
            raise ValueError(
                f"remote MCP {identity!r} cf_access_service_token auth has unsupported fields: {', '.join(extra)}"
            )
        owner = f"remote MCP {identity!r} cf_access_service_token auth"
        client_id_env = _parse_aliased_string(value, "clientIdEnv", "client_id_env", owner=owner, required=True)
        client_secret_env = _parse_aliased_string(
            value, "clientSecretEnv", "client_secret_env", owner=owner, required=True
        )
        assert client_id_env is not None and client_secret_env is not None
        _validate_remote_mcp_env_name(client_id_env, "auth.clientIdEnv", identity)
        _validate_remote_mcp_env_name(client_secret_env, "auth.clientSecretEnv", identity)
        if client_id_env == client_secret_env:
            raise ValueError(f"{owner} clientIdEnv and clientSecretEnv must name distinct environment variables")
        vault_path = _parse_aliased_string(value, "vaultPath", "vault_path", owner=owner, required=False)
        if vault_path is not None:
            _validate_control_plane_vault_path(vault_path)
        return RemoteMcpCfAccessServiceTokenAuthConfig(client_id_env, client_secret_env, vault_path)
    raise ValueError(f"remote MCP {identity!r} auth.type must be none, environment, or cf_access_service_token")


@dataclass(frozen=True)
class RemoteMcpConfig:
    """Declarative Streamable HTTP remote MCP server registration for Loom."""

    identity: str
    label: str
    description: str
    url: str
    auth: RemoteMcpAuthConfig
    enabled: bool

    @property
    def group(self) -> str:
        return self.identity.removeprefix("/").split("/", 1)[0]

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> RemoteMcpConfig:
        extra = sorted(set(value) - {"identity", "label", "description", "url", "auth", "enabled"})
        if extra:
            raise ValueError(f"remote MCP has unsupported fields: {', '.join(extra)}")
        raw_identity = value.get("identity")
        if not isinstance(raw_identity, str):
            raise ValueError("remote MCP identity must be a string")
        identity = raw_identity.strip()
        parts = identity.removeprefix("/").split("/")
        if not identity.startswith("/") or len(identity) > 160 or len(parts) < 2:
            raise ValueError("remote MCP identity must be /group/name[/name...]")
        if any(part in {".", ".."} or not REMOTE_MCP_SEGMENT.fullmatch(part) for part in parts):
            raise ValueError(f"remote MCP {identity!r} identity segments are invalid")
        if parts[0] in BUILTIN_MCP_GROUPS:
            raise ValueError(f"remote MCP {identity!r} group {parts[0]!r} is reserved by a built-in Loom MCP group")
        raw_label = value.get("label")
        if not isinstance(raw_label, str) or not raw_label.strip() or len(raw_label.strip().encode("utf-8")) > 128:
            raise ValueError(f"remote MCP {identity!r} requires a label of 1 to 128 bytes")
        raw_description = value.get("description", "")
        if not isinstance(raw_description, str) or len(raw_description.strip().encode("utf-8")) > 4096:
            raise ValueError(f"remote MCP {identity!r} description must be a string of at most 4096 bytes")
        raw_url = value.get("url")
        if not isinstance(raw_url, str):
            raise ValueError(f"remote MCP {identity!r} url must be a string")
        url = raw_url.strip()
        parsed_url = urlsplit(url)
        if (
            parsed_url.scheme != "https"
            or not parsed_url.hostname
            or parsed_url.username
            or parsed_url.password
            or parsed_url.fragment
        ):
            raise ValueError(f"remote MCP {identity!r} requires an HTTPS URL without credentials or a fragment")
        enabled = value.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"remote MCP {identity!r} enabled must be a boolean")
        return cls(
            identity=identity,
            label=raw_label.strip(),
            description=raw_description.strip(),
            url=url,
            auth=_parse_remote_mcp_auth(value.get("auth", {}), identity),
            enabled=enabled,
        )

    def manifest(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "label": self.label,
            "description": self.description,
            "url": self.url,
            "auth": self.auth.manifest(),
            "enabled": self.enabled,
        }


@dataclass(frozen=True)
class DeploymentConfig:
    kube_context: str
    namespace: str
    domain: str
    zone_id: str
    dns_target: str
    manage_dns: bool
    ingress_class: str
    cluster_issuer: str
    image_repository: str
    state_disk_gb: int
    vault_connection_ref: str
    vault_auth_mount: str
    vault_mount: str
    profile_secret_bundles: tuple[str, ...]
    build_context: str = REPOSITORY_URL
    pinned_image: str | None = None
    dind_image: str = DIND_IMAGE
    dind_storage_limit: str = DEFAULT_DIND_STORAGE_LIMIT
    storage_class_name: str | None = None
    prune_deployment: bool = False
    reconcile_on_deploy: bool = True
    settings: tuple[tuple[str, str | int | bool], ...] = ()
    profiles: tuple[ProfileConfig, ...] = ()
    github_federations: tuple[GitHubFederationConfig, ...] = ()
    watches: tuple[WatchConfig, ...] = ()
    oauth_clients: tuple[OAuthClientConfig, ...] = ()
    remote_mcps: tuple[RemoteMcpConfig, ...] = ()

    def __post_init__(self) -> None:
        if self.domain != self.domain.strip().rstrip(".") or "://" in self.domain or "/" in self.domain:
            raise ValueError("domain must be a canonical hostname without a scheme, path, or trailing dot")
        if not self.kube_context.strip():
            raise ValueError("kubeContext must be non-empty")
        if not self.namespace.strip():
            raise ValueError("namespace must be non-empty")
        _positive_int(self.state_disk_gb, "stateDiskGb")
        for bundle in self.profile_secret_bundles:
            if not PROFILE_BUNDLE_NAME.fullmatch(bundle):
                raise ValueError(f"invalid profile secret bundle name {bundle!r}")
        if len(set(self.profile_secret_bundles)) != len(self.profile_secret_bundles):
            raise ValueError("profileSecretBundles must not contain duplicates")
        bundle_set = set(self.profile_secret_bundles)
        for profile in self.profiles:
            for environment in profile.env:
                if isinstance(environment, ProfileFileSecretConfig) and environment.bundle not in bundle_set:
                    raise ValueError(
                        f"profile {profile.name!r} env {environment.name!r} references undeclared "
                        f"secret bundle {environment.bundle!r}"
                    )
        profile_names = {profile.name for profile in self.profiles}
        watch_names: set[str] = set()
        for watch in self.watches:
            valid_profiles = (
                profile_names | {BUILTIN_WATCH_PROFILE} if isinstance(watch.target, ScriptWatchTarget) else profile_names
            )
            _validate_profile_reference("watch", watch.name, watch.target.profile, watch_names, valid_profiles)
            if isinstance(watch.target, ScriptWatchTarget) and watch.target.profile == BUILTIN_WATCH_PROFILE:
                continue
            profile = next(profile for profile in self.profiles if profile.name == watch.target.profile)
            if (
                profile.session_class != "automation"
                or not profile.strict
                or not profile.env_clear
                or profile.protocol != "acp"
            ):
                raise ValueError(f"watch {watch.name!r} profile must be automation-safe ACP")
        federation_names: set[str] = set()
        for federation in self.github_federations:
            _validate_profile_reference(
                "GitHub federation", federation.name, federation.profile, federation_names, profile_names
            )
        remote_mcp_identities: set[str] = set()
        reserved_k8s_secrets = {
            CONTROL_PLANE_SECRET_NAME,
            LOOM_TLS_SECRET_NAME,
            *(profile_secret_name(bundle) for bundle in self.profile_secret_bundles),
        }
        remote_mcp_env_sources: dict[str, str] = {}
        for remote in self.remote_mcps:
            if remote.identity in remote_mcp_identities:
                raise ValueError(f"duplicate remote MCP identity {remote.identity!r}")
            remote_mcp_identities.add(remote.identity)
            if isinstance(remote.auth, RemoteMcpCfAccessServiceTokenAuthConfig):
                source_path = remote.auth.vault_path or CONTROL_PLANE_VAULT_PATH
                if source_path != CONTROL_PLANE_VAULT_PATH:
                    secret_name = control_plane_secret_name(source_path)
                    if secret_name in reserved_k8s_secrets:
                        raise ValueError(
                            f"remote MCP {remote.identity!r} vaultPath {source_path!r} collides with "
                            f"reserved Kubernetes Secret {secret_name!r}"
                        )
                for env_name in (remote.auth.client_id_env, remote.auth.client_secret_env):
                    existing = remote_mcp_env_sources.get(env_name)
                    if existing is not None and existing != source_path:
                        raise ValueError(
                            f"remote MCP env {env_name!r} maps to conflicting OpenBao paths "
                            f"{existing!r} and {source_path!r}"
                        )
                    remote_mcp_env_sources[env_name] = source_path
        if self.prune_deployment and not (
            self.settings
            or self.profiles
            or self.github_federations
            or self.watches
            or self.oauth_clients
            or self.remote_mcps
        ):
            raise ValueError("pruneDeployment requires a non-empty runtime policy")

    def remote_mcp_control_plane_vault_paths(self) -> tuple[str, ...]:
        """Dedicated OpenBao KV-v2 paths under `loom/control-plane/` needed by remote MCPs."""
        paths = {
            remote.auth.vault_path
            for remote in self.remote_mcps
            if isinstance(remote.auth, RemoteMcpCfAccessServiceTokenAuthConfig)
            and remote.auth.vault_path is not None
            and remote.auth.vault_path != CONTROL_PLANE_VAULT_PATH
        }
        return tuple(sorted(paths))

    def remote_mcp_secret_env_bindings(self) -> tuple[tuple[str, str], ...]:
        """Sorted `(env_name, k8s_secret_name)` pairs projected onto the `loom` container."""
        bindings: dict[str, str] = {}
        for remote in self.remote_mcps:
            if (
                isinstance(remote.auth, RemoteMcpCfAccessServiceTokenAuthConfig)
                and remote.auth.vault_path is not None
                and remote.auth.vault_path != CONTROL_PLANE_VAULT_PATH
            ):
                secret_name = control_plane_secret_name(remote.auth.vault_path)
                bindings[remote.auth.client_id_env] = secret_name
                bindings[remote.auth.client_secret_env] = secret_name
        return tuple(sorted(bindings.items()))

    @property
    def public_url(self) -> str:
        return f"https://{self.domain}"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> DeploymentConfig:
        source_path = raw.get("buildContext")
        source = REPOSITORY_URL
        if source_path is not None:
            local_source = Path(str(source_path)).expanduser().resolve()
            if not (local_source / "Dockerfile").is_file():
                raise ValueError(f"buildContext does not contain a Dockerfile: {local_source}")
            source = str(local_source)

        raw_settings = raw.get("settings") or {}
        if not isinstance(raw_settings, dict):
            raise ValueError("settings must be an object")
        settings: list[tuple[str, str | int | bool]] = []
        for key, value in sorted(raw_settings.items()):
            if not isinstance(key, str) or not key.strip() or not isinstance(value, (str, int, bool)):
                raise ValueError("settings must map non-empty string keys to string, integer, or boolean values")
            settings.append((key, value))

        raw_profiles = raw.get("profiles") or {}
        if not isinstance(raw_profiles, dict):
            raise ValueError("profiles must be an object")
        profiles = [
            ProfileConfig.parse(str(name), value)
            for name, value in raw_profiles.items()
            if isinstance(value, dict) or _raise_object_error(f"profile {name!r}")
        ]

        raw_federations = raw.get("githubFederations") or []
        if not isinstance(raw_federations, list):
            raise ValueError("githubFederations must be a list")
        github_federations = [
            GitHubFederationConfig.parse(value)
            for value in raw_federations
            if isinstance(value, dict) or _raise_object_error("each GitHub federation")
        ]

        pull_request_rules = raw.get("githubPullRequestRules")
        if pull_request_rules is not None:
            key, value = _pull_request_rule_setting(pull_request_rules, profiles, github_federations)
            if key in raw_settings:
                raise ValueError(f"githubPullRequestRules and settings.{key} both declare pull request rules")
            settings.append((key, value))

        raw_watches = raw.get("watches") or {}
        if not isinstance(raw_watches, dict):
            raise ValueError("watches must be an object")
        watches = [
            WatchConfig.parse(str(name), value)
            for name, value in raw_watches.items()
            if isinstance(value, dict) or _raise_object_error(f"watch {name!r}")
        ]

        raw_oauth_clients = raw.get("oauthClients") or {}
        if not isinstance(raw_oauth_clients, dict):
            raise ValueError("oauthClients must be an object")
        oauth_clients = [
            OAuthClientConfig.parse(str(client_id), value)
            for client_id, value in raw_oauth_clients.items()
            if isinstance(value, dict) or _raise_object_error(f"OAuth client {client_id!r}")
        ]

        raw_remote_mcps = raw.get("remoteMcps")
        if raw_remote_mcps is None:
            raw_remote_mcps = []
        if not isinstance(raw_remote_mcps, list):
            raise ValueError("remoteMcps must be a list")
        remote_mcps = [
            RemoteMcpConfig.parse(value)
            for value in raw_remote_mcps
            if isinstance(value, dict) or _raise_object_error("each remote MCP")
        ]

        raw_bundles = raw.get("profileSecretBundles")
        if raw_bundles is None:
            bundles: tuple[str, ...] = ()
        else:
            bundles = _string_tuple(raw_bundles, "profileSecretBundles", "deployment")

        pinned_image = raw.get("image")
        storage_class = raw.get("storageClassName")
        return cls(
            kube_context=str(raw["kubeContext"]),
            namespace=str(raw["namespace"]),
            domain=str(raw["domain"]),
            zone_id=str(raw["zoneId"]),
            dns_target=str(raw["dnsTarget"]),
            manage_dns=_as_bool(raw.get("manageDns"), "manageDns", default=False),
            ingress_class=str(raw.get("ingressClass", "traefik")),
            cluster_issuer=str(raw.get("clusterIssuer", "letsencrypt-http01-prod")),
            image_repository=str(raw.get("imageRepository", DEFAULT_IMAGE_REPOSITORY)),
            state_disk_gb=int(raw["stateDiskGb"]),
            vault_connection_ref=str(raw["vaultConnectionRef"]),
            vault_auth_mount=str(raw.get("vaultAuthMount", "kubernetes")),
            vault_mount=str(raw.get("vaultMount", "secret")),
            profile_secret_bundles=bundles,
            build_context=source,
            pinned_image=str(pinned_image) if pinned_image is not None else None,
            dind_image=str(raw.get("dindImage", DIND_IMAGE)),
            dind_storage_limit=str(raw.get("dindStorageLimit", DEFAULT_DIND_STORAGE_LIMIT)),
            storage_class_name=str(storage_class) if storage_class is not None else None,
            prune_deployment=_as_bool(raw.get("pruneDeployment"), "pruneDeployment", default=False),
            reconcile_on_deploy=_as_bool(raw.get("reconcileOnDeploy"), "reconcileOnDeploy", default=True),
            settings=tuple(settings),
            profiles=tuple(profiles),
            github_federations=tuple(github_federations),
            watches=tuple(watches),
            oauth_clients=tuple(oauth_clients),
            remote_mcps=tuple(remote_mcps),
        )

    @classmethod
    def from_pulumi(cls) -> DeploymentConfig:
        config = pulumi.Config()
        raw: dict[str, Any] = {
            "kubeContext": config.require("kubeContext"),
            "namespace": config.require("namespace"),
            "domain": config.require("domain"),
            "zoneId": config.require("zoneId"),
            "dnsTarget": config.require("dnsTarget"),
            "manageDns": config.get_bool("manageDns"),
            "ingressClass": config.get("ingressClass") or "traefik",
            "clusterIssuer": config.get("clusterIssuer") or "letsencrypt-http01-prod",
            "imageRepository": config.get("imageRepository") or DEFAULT_IMAGE_REPOSITORY,
            "stateDiskGb": config.require_int("stateDiskGb"),
            "vaultConnectionRef": config.require("vaultConnectionRef"),
            "vaultAuthMount": config.get("vaultAuthMount") or "kubernetes",
            "vaultMount": config.get("vaultMount") or "secret",
            "profileSecretBundles": config.get_object("profileSecretBundles") or [],
            "buildContext": config.get("buildContext"),
            "image": config.get("image"),
            "dindImage": config.get("dindImage") or DIND_IMAGE,
            "dindStorageLimit": config.get("dindStorageLimit") or DEFAULT_DIND_STORAGE_LIMIT,
            "storageClassName": config.get("storageClassName"),
            "pruneDeployment": config.get_bool("pruneDeployment"),
            "reconcileOnDeploy": config.get_bool("reconcileOnDeploy"),
            "settings": config.get_object("settings") or {},
            "profiles": config.get_object("profiles") or {},
            "githubFederations": config.get_object("githubFederations") or [],
            "githubPullRequestRules": config.get_object("githubPullRequestRules"),
            "watches": config.get_object("watches") or {},
            "oauthClients": config.get_object("oauthClients") or {},
            "remoteMcps": config.get_object("remoteMcps"),
        }
        return cls.from_mapping(raw)


def _raise_object_error(label: str) -> bool:
    raise ValueError(f"{label} must be an object")


def deployment_profiles(profiles: tuple[ProfileConfig, ...]) -> list[dict[str, Any]]:
    return [
        {"profile": profile.manifest(), "env": [item.manifest() for item in profile.env]}
        for profile in sorted(profiles, key=lambda item: item.name)
    ]


def deployment_manifest(config: DeploymentConfig) -> str:
    """Render the JSON payload accepted by Loom's `/api/deployment/reconcile` endpoint."""
    return json.dumps(
        {
            "watches": [watch.manifest() for watch in sorted(config.watches, key=lambda watch: watch.name)],
            "settings": dict(config.settings),
            "remote_mcps": [
                remote.manifest() for remote in sorted(config.remote_mcps, key=lambda remote: remote.identity)
            ],
            "profiles": deployment_profiles(config.profiles),
            "federations": [mapping.manifest(config.public_url) for mapping in config.github_federations],
            "oauth_clients": [
                client.manifest() for client in sorted(config.oauth_clients, key=lambda client: client.client_id)
            ],
            "prune": config.prune_deployment,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def dind_daemon_config_json() -> str:
    """Isolated Docker daemon config for the DinD sidecar (no inter-container traffic, no cores)."""
    return (
        json.dumps(
            {
                "data-root": "/var/lib/docker",
                "icc": False,
                "live-restore": False,
                "no-new-privileges": True,
                "userland-proxy": False,
                "log-driver": "json-file",
                "log-opts": {"max-size": "50m", "max-file": "3"},
                "default-ulimits": {
                    "core": {"Name": "core", "Hard": 0, "Soft": 0},
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def reconcile_script() -> str:
    """In-pod script that applies the ConfigMap deployment manifest over Loom's loopback listener."""
    return "\n".join(
        [
            "#!/bin/sh",
            "set -eu",
            f'HEALTH_URL="http://127.0.0.1:{LOOM_PORT}/api/health"',
            f'RECONCILE_URL="http://127.0.0.1:{LOOM_PORT}/api/deployment/reconcile"',
            "i=0",
            "while [ $i -lt 60 ]; do",
            '  if curl -fsS "$HEALTH_URL" >/dev/null 2>&1; then',
            "    break",
            "  fi",
            "  i=$((i + 1))",
            "  sleep 2",
            "done",
            'curl -fsS "$HEALTH_URL" >/dev/null',
            "curl -fsS -H 'Content-Type: application/json' \\",
            f'  --data-binary "@{DEPLOYMENT_MANIFEST_MOUNT_PATH}/deployment.json" \\',
            '  "$RECONCILE_URL" >/dev/null',
            "",
        ]
    )


def vault_auth_manifest(
    config: DeploymentConfig,
    *,
    name: str,
    role: str,
    service_account: str,
) -> dict[str, Any]:
    return {
        "apiVersion": VSO_API_VERSION,
        "kind": "VaultAuth",
        "metadata": {
            "name": name,
            "namespace": config.namespace,
        },
        "spec": {
            "method": "kubernetes",
            "mount": config.vault_auth_mount,
            "vaultConnectionRef": config.vault_connection_ref,
            "kubernetes": {
                "role": role,
                "serviceAccount": service_account,
                "audiences": ["vault"],
            },
        },
    }


def vault_static_secret_manifest(
    config: DeploymentConfig,
    *,
    name: str,
    vault_auth_ref: str,
    vault_path: str,
    destination_secret: str,
) -> dict[str, Any]:
    return {
        "apiVersion": VSO_API_VERSION,
        "kind": "VaultStaticSecret",
        "metadata": {
            "name": name,
            "namespace": config.namespace,
            "annotations": {
                "marin.oa.dev/openbao-api-path": openbao_kv2_api_path(config.vault_mount, vault_path),
            },
        },
        "spec": {
            "vaultAuthRef": vault_auth_ref,
            "mount": config.vault_mount,
            "type": "kv-v2",
            "path": vault_path,
            "refreshAfter": "60s",
            "destination": {
                "name": destination_secret,
                "create": True,
                "type": "Opaque",
            },
        },
    }


def traefik_forwarded_headers_middleware(config: DeploymentConfig) -> dict[str, Any]:
    return {
        "apiVersion": TRAEFIK_API_VERSION,
        "kind": "Middleware",
        "metadata": {
            "name": FORWARDED_HEADERS_MIDDLEWARE_NAME,
            "namespace": config.namespace,
        },
        "spec": {
            "headers": {
                "customRequestHeaders": {
                    "X-Loom-Forwarded": "1",
                }
            }
        },
    }


def traefik_block_metrics_middleware(config: DeploymentConfig) -> dict[str, Any]:
    """Block all external requests to `/metrics` via a loopback-only Traefik ipAllowList."""
    return {
        "apiVersion": TRAEFIK_API_VERSION,
        "kind": "Middleware",
        "metadata": {
            "name": BLOCK_METRICS_MIDDLEWARE_NAME,
            "namespace": config.namespace,
        },
        "spec": {
            "ipAllowList": {
                "sourceRange": ["127.0.0.1/32"],
            }
        },
    }


def network_policy_manifest(config: DeploymentConfig) -> dict[str, Any]:
    """Allow Traefik ingress, CoreDNS, OpenBao:8200, and public HTTPS; block K8s API and `iris`."""
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {
            "name": "loom-isolation",
            "namespace": config.namespace,
        },
        "spec": {
            "podSelector": {
                "matchLabels": {"app": LOOM_APP_LABEL},
            },
            "policyTypes": ["Ingress", "Egress"],
            "ingress": [
                {
                    "from": [
                        {
                            "namespaceSelector": {
                                "matchLabels": {"kubernetes.io/metadata.name": "traefik"},
                            }
                        }
                    ],
                    "ports": [{"protocol": "TCP", "port": LOOM_PORT}],
                }
            ],
            "egress": [
                {
                    "to": [
                        {
                            "namespaceSelector": {
                                "matchLabels": {"kubernetes.io/metadata.name": "kube-system"},
                            }
                        }
                    ],
                    "ports": [
                        {"protocol": "UDP", "port": 53},
                        {"protocol": "TCP", "port": 53},
                    ],
                },
                {
                    "to": [
                        {
                            "namespaceSelector": {
                                "matchLabels": {"kubernetes.io/metadata.name": "openbao"},
                            },
                            "podSelector": {
                                "matchLabels": {"app.kubernetes.io/name": "openbao"},
                            },
                        }
                    ],
                    "ports": [{"protocol": "TCP", "port": 8200}],
                },
                {
                    "to": [
                        {
                            "ipBlock": {
                                "cidr": "0.0.0.0/0",
                                "except": list(PRIVATE_EGRESS_EXCLUSIONS),
                            }
                        }
                    ],
                    "ports": [{"protocol": "TCP", "port": 443}],
                },
            ],
        },
    }


def loom_state_pvc_args(config: DeploymentConfig) -> k8s.core.v1.PersistentVolumeClaimInitArgs:
    """Fresh SQLite state PVC for Loom control-plane metadata only (never session homes)."""
    return k8s.core.v1.PersistentVolumeClaimInitArgs(
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name=LOOM_STATE_PVC_NAME,
            namespace=config.namespace,
            labels={"app": LOOM_APP_LABEL},
        ),
        spec=k8s.core.v1.PersistentVolumeClaimSpecArgs(
            access_modes=["ReadWriteOnce"],
            storage_class_name=config.storage_class_name,
            resources=k8s.core.v1.VolumeResourceRequirementsArgs(requests={"storage": f"{config.state_disk_gb}Gi"}),
        ),
    )


def loom_deployment_args(
    config: DeploymentConfig,
    image_ref: pulumi.Input[str],
    manifest_digest: str,
) -> k8s.apps.v1.DeploymentInitArgs:
    labels = {"app": LOOM_APP_LABEL}
    control_plane_node_selector = {
        CONTROL_PLANE_NODE_LABEL: "true",
        "kubernetes.io/arch": NODE_ARCH,
    }
    control_plane_tolerations = [
        k8s.core.v1.TolerationArgs(
            key=CONTROL_PLANE_TAINT_KEY,
            operator="Equal",
            value="true",
            effect="NoSchedule",
        )
    ]

    volumes: list[k8s.core.v1.VolumeArgs] = [
        k8s.core.v1.VolumeArgs(
            name="loom-state",
            persistent_volume_claim=k8s.core.v1.PersistentVolumeClaimVolumeSourceArgs(claim_name=LOOM_STATE_PVC_NAME),
        ),
        k8s.core.v1.VolumeArgs(
            name="dind-socket",
            empty_dir=k8s.core.v1.EmptyDirVolumeSourceArgs(),
        ),
        k8s.core.v1.VolumeArgs(
            name="dind-storage",
            empty_dir=k8s.core.v1.EmptyDirVolumeSourceArgs(size_limit=config.dind_storage_limit),
        ),
        k8s.core.v1.VolumeArgs(
            name="dind-daemon-config",
            config_map=k8s.core.v1.ConfigMapVolumeSourceArgs(name=DIND_CONFIGMAP_NAME),
        ),
        k8s.core.v1.VolumeArgs(
            name="deployment-manifest",
            config_map=k8s.core.v1.ConfigMapVolumeSourceArgs(name=LOOM_DEPLOYMENT_CONFIGMAP_NAME, default_mode=0o555),
        ),
        k8s.core.v1.VolumeArgs(
            name="control-plane-secrets",
            secret=k8s.core.v1.SecretVolumeSourceArgs(secret_name=CONTROL_PLANE_SECRET_NAME, default_mode=0o400),
        ),
    ]

    loom_mounts: list[k8s.core.v1.VolumeMountArgs] = [
        k8s.core.v1.VolumeMountArgs(name="loom-state", mount_path=LOOM_STATE_MOUNT_PATH),
        k8s.core.v1.VolumeMountArgs(name="dind-socket", mount_path=DIND_SOCKET_DIR),
        k8s.core.v1.VolumeMountArgs(
            name="deployment-manifest",
            mount_path=DEPLOYMENT_MANIFEST_MOUNT_PATH,
            read_only=True,
        ),
        k8s.core.v1.VolumeMountArgs(
            name="control-plane-secrets",
            mount_path=CONTROL_PLANE_SECRETS_MOUNT_PATH,
            read_only=True,
        ),
    ]

    for bundle in config.profile_secret_bundles:
        volume_name = f"profile-secret-{bundle}"
        volumes.append(
            k8s.core.v1.VolumeArgs(
                name=volume_name,
                secret=k8s.core.v1.SecretVolumeSourceArgs(
                    secret_name=profile_secret_name(bundle),
                    default_mode=0o400,
                ),
            )
        )
        loom_mounts.append(
            k8s.core.v1.VolumeMountArgs(
                name=volume_name,
                mount_path=f"{PROFILE_SECRETS_ROOT}/{bundle}",
                read_only=True,
            )
        )

    init_container = k8s.core.v1.ContainerArgs(
        name="loom-init",
        image=image_ref,
        image_pull_policy="IfNotPresent",
        command=[
            "sh",
            "-ceu",
            (
                "loom config set auth.trust_loopback false\n"
                "loom config set auth.cookie_secure true\n"
                'loom config set auth.base_url "https://$LOOM_DOMAIN"\n'
            ),
        ],
        env=[
            k8s.core.v1.EnvVarArgs(name="LOOM_DOMAIN", value=config.domain),
            k8s.core.v1.EnvVarArgs(name="LOOM_DATA_DIR", value=LOOM_STATE_MOUNT_PATH),
        ],
        volume_mounts=[
            k8s.core.v1.VolumeMountArgs(name="loom-state", mount_path=LOOM_STATE_MOUNT_PATH),
        ],
        security_context=k8s.core.v1.SecurityContextArgs(
            allow_privilege_escalation=False,
            capabilities=k8s.core.v1.CapabilitiesArgs(drop=["ALL"]),
        ),
    )

    loom_env: list[k8s.core.v1.EnvVarArgs] = [
        k8s.core.v1.EnvVarArgs(name="RUST_BACKTRACE", value="1"),
        k8s.core.v1.EnvVarArgs(name="LOOM_DOMAIN", value=config.domain),
        k8s.core.v1.EnvVarArgs(name="LOOM_DATA_DIR", value=LOOM_STATE_MOUNT_PATH),
        k8s.core.v1.EnvVarArgs(name="LOOM_RUNNER", value="docker"),
        k8s.core.v1.EnvVarArgs(name="DOCKER_HOST", value=f"unix://{DIND_SOCKET_PATH}"),
        k8s.core.v1.EnvVarArgs(name="LOOM_SESSION_IMAGE", value=image_ref),
        k8s.core.v1.EnvVarArgs(name="LOOM_SESSION_ISOLATED_HOME", value="true"),
        k8s.core.v1.EnvVarArgs(name="LOOM_SESSION_NETWORK", value="loom-sessions"),
        k8s.core.v1.EnvVarArgs(name="LOOM_SESSION_API_URL", value=f"http://127.0.0.1:{LOOM_PORT}"),
        k8s.core.v1.EnvVarArgs(name="LOOM_SESSION_CPU_MILLICORES", value="1500"),
        k8s.core.v1.EnvVarArgs(name="LOOM_SESSION_MEMORY_MAX_GB", value="8"),
        k8s.core.v1.EnvVarArgs(name="LOOM_CONTROL_PLANE_SECRETS_DIR", value=CONTROL_PLANE_SECRETS_MOUNT_PATH),
        k8s.core.v1.EnvVarArgs(name="RIGGING_SECRETS_DIR", value=PROFILE_SECRETS_ROOT),
    ]
    for env_name, secret_name in config.remote_mcp_secret_env_bindings():
        loom_env.append(
            k8s.core.v1.EnvVarArgs(
                name=env_name,
                value_from=k8s.core.v1.EnvVarSourceArgs(
                    secret_key_ref=k8s.core.v1.SecretKeySelectorArgs(
                        name=secret_name,
                        key=env_name,
                    )
                ),
            )
        )

    loom_container = k8s.core.v1.ContainerArgs(
        name="loom",
        image=image_ref,
        image_pull_policy="IfNotPresent",
        command=["loom", "server", "run", "--addr", f"0.0.0.0:{LOOM_PORT}"],
        ports=[k8s.core.v1.ContainerPortArgs(name="http", container_port=LOOM_PORT, protocol="TCP")],
        env=loom_env,
        # Control-plane credentials (GitHub App key, OAuth client secret, webhook secret)
        # are loaded exclusively into the `loom` server container.
        env_from=[
            k8s.core.v1.EnvFromSourceArgs(
                secret_ref=k8s.core.v1.SecretEnvSourceArgs(name=CONTROL_PLANE_SECRET_NAME),
            )
        ],
        volume_mounts=loom_mounts,
        security_context=k8s.core.v1.SecurityContextArgs(
            allow_privilege_escalation=False,
            capabilities=k8s.core.v1.CapabilitiesArgs(drop=["ALL"]),
        ),
        resources=k8s.core.v1.ResourceRequirementsArgs(
            requests={"cpu": "1", "memory": "2Gi"},
            limits={"cpu": "4", "memory": "8Gi"},
        ),
        startup_probe=k8s.core.v1.ProbeArgs(
            http_get=k8s.core.v1.HTTPGetActionArgs(path="/api/health", port=LOOM_PORT),
            period_seconds=5,
            timeout_seconds=5,
            failure_threshold=30,
        ),
        readiness_probe=k8s.core.v1.ProbeArgs(
            http_get=k8s.core.v1.HTTPGetActionArgs(path="/api/ready", port=LOOM_PORT),
            initial_delay_seconds=5,
            period_seconds=10,
            timeout_seconds=5,
            failure_threshold=3,
        ),
        liveness_probe=k8s.core.v1.ProbeArgs(
            http_get=k8s.core.v1.HTTPGetActionArgs(path="/api/health", port=LOOM_PORT),
            initial_delay_seconds=15,
            period_seconds=30,
            timeout_seconds=5,
            failure_threshold=3,
        ),
    )

    # DinD sidecar mounts zero secrets and uses ephemeral node-local storage so no
    # compromised host disk or persistent session credentials survive pod replacement.
    dind_container = k8s.core.v1.ContainerArgs(
        name="dind",
        image=config.dind_image,
        image_pull_policy="IfNotPresent",
        args=[
            f"--host=unix://{DIND_SOCKET_PATH}",
            "--config-file=/etc/docker/daemon.json",
        ],
        env=[
            k8s.core.v1.EnvVarArgs(name="DOCKER_TLS_CERTDIR", value=""),
        ],
        security_context=k8s.core.v1.SecurityContextArgs(privileged=True),
        volume_mounts=[
            k8s.core.v1.VolumeMountArgs(name="dind-socket", mount_path=DIND_SOCKET_DIR),
            k8s.core.v1.VolumeMountArgs(name="dind-storage", mount_path="/var/lib/docker"),
            k8s.core.v1.VolumeMountArgs(
                name="dind-daemon-config",
                mount_path="/etc/docker/daemon.json",
                sub_path="daemon.json",
                read_only=True,
            ),
        ],
        resources=k8s.core.v1.ResourceRequirementsArgs(
            requests={"cpu": "4", "memory": "16Gi", "ephemeral-storage": "50Gi"},
            limits={"cpu": "16", "memory": "48Gi", "ephemeral-storage": config.dind_storage_limit},
        ),
        startup_probe=k8s.core.v1.ProbeArgs(
            exec_=k8s.core.v1.ExecActionArgs(command=["docker", f"--host=unix://{DIND_SOCKET_PATH}", "info"]),
            period_seconds=5,
            timeout_seconds=5,
            failure_threshold=24,
        ),
        readiness_probe=k8s.core.v1.ProbeArgs(
            exec_=k8s.core.v1.ExecActionArgs(command=["docker", f"--host=unix://{DIND_SOCKET_PATH}", "info"]),
            initial_delay_seconds=5,
            period_seconds=15,
            timeout_seconds=5,
            failure_threshold=3,
        ),
    )

    return k8s.apps.v1.DeploymentInitArgs(
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name=LOOM_DEPLOYMENT_NAME,
            namespace=config.namespace,
            labels=labels,
        ),
        spec=k8s.apps.v1.DeploymentSpecArgs(
            replicas=1,
            revision_history_limit=5,
            # SQLite permits a single writer; stop the prior pod before starting its replacement.
            strategy=k8s.apps.v1.DeploymentStrategyArgs(type="Recreate"),
            selector=k8s.meta.v1.LabelSelectorArgs(match_labels=labels),
            template=k8s.core.v1.PodTemplateSpecArgs(
                metadata=k8s.meta.v1.ObjectMetaArgs(
                    labels=labels,
                    annotations={"marin.oa.dev/deployment-manifest-sha256": manifest_digest},
                ),
                spec=k8s.core.v1.PodSpecArgs(
                    service_account_name=LOOM_SERVER_SA_NAME,
                    automount_service_account_token=False,
                    enable_service_links=False,
                    node_selector=control_plane_node_selector,
                    tolerations=control_plane_tolerations,
                    init_containers=[init_container],
                    containers=[loom_container, dind_container],
                    volumes=volumes,
                ),
            ),
        ),
    )


def loom_service_args(config: DeploymentConfig) -> k8s.core.v1.ServiceInitArgs:
    labels = {"app": LOOM_APP_LABEL}
    return k8s.core.v1.ServiceInitArgs(
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name=LOOM_SERVICE_NAME,
            namespace=config.namespace,
            labels=labels,
        ),
        spec=k8s.core.v1.ServiceSpecArgs(
            type="ClusterIP",
            selector=labels,
            ports=[
                k8s.core.v1.ServicePortArgs(
                    name="http",
                    port=LOOM_PORT,
                    target_port=LOOM_PORT,
                    protocol="TCP",
                )
            ],
        ),
    )


def loom_ingress_args(config: DeploymentConfig) -> k8s.networking.v1.IngressInitArgs:
    """Public Traefik Ingress for loom.oa.dev keeping `/mcp`, `/oauth/*`, and `/.well-known/oauth-*` reachable."""
    return k8s.networking.v1.IngressInitArgs(
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name="loom",
            namespace=config.namespace,
            annotations={
                "cert-manager.io/cluster-issuer": config.cluster_issuer,
                "traefik.ingress.kubernetes.io/router.middlewares": (
                    f"{config.namespace}-{FORWARDED_HEADERS_MIDDLEWARE_NAME}@kubernetescrd"
                ),
            },
        ),
        spec=k8s.networking.v1.IngressSpecArgs(
            ingress_class_name=config.ingress_class,
            tls=[
                k8s.networking.v1.IngressTLSArgs(
                    hosts=[config.domain],
                    secret_name=LOOM_TLS_SECRET_NAME,
                )
            ],
            rules=[
                k8s.networking.v1.IngressRuleArgs(
                    host=config.domain,
                    http=k8s.networking.v1.HTTPIngressRuleValueArgs(
                        paths=[
                            k8s.networking.v1.HTTPIngressPathArgs(
                                path="/",
                                path_type="Prefix",
                                backend=k8s.networking.v1.IngressBackendArgs(
                                    service=k8s.networking.v1.IngressServiceBackendArgs(
                                        name=LOOM_SERVICE_NAME,
                                        port=k8s.networking.v1.ServiceBackendPortArgs(number=LOOM_PORT),
                                    )
                                ),
                            )
                        ]
                    ),
                )
            ],
        ),
    )


def loom_block_metrics_ingress_args(config: DeploymentConfig) -> k8s.networking.v1.IngressInitArgs:
    """Longer-prefix Ingress that blocks external access to `/metrics` via Traefik middleware."""
    return k8s.networking.v1.IngressInitArgs(
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name="loom-block-metrics",
            namespace=config.namespace,
            annotations={
                "traefik.ingress.kubernetes.io/router.middlewares": (
                    f"{config.namespace}-{BLOCK_METRICS_MIDDLEWARE_NAME}@kubernetescrd"
                ),
            },
        ),
        spec=k8s.networking.v1.IngressSpecArgs(
            ingress_class_name=config.ingress_class,
            tls=[
                k8s.networking.v1.IngressTLSArgs(
                    hosts=[config.domain],
                    secret_name=LOOM_TLS_SECRET_NAME,
                )
            ],
            rules=[
                k8s.networking.v1.IngressRuleArgs(
                    host=config.domain,
                    http=k8s.networking.v1.HTTPIngressRuleValueArgs(
                        paths=[
                            k8s.networking.v1.HTTPIngressPathArgs(
                                path="/metrics",
                                path_type="Prefix",
                                backend=k8s.networking.v1.IngressBackendArgs(
                                    service=k8s.networking.v1.IngressServiceBackendArgs(
                                        name=LOOM_SERVICE_NAME,
                                        port=k8s.networking.v1.ServiceBackendPortArgs(number=LOOM_PORT),
                                    )
                                ),
                            )
                        ]
                    ),
                )
            ],
        ),
    )


def _git_context_at_revision(revision: str) -> str:
    if not GIT_COMMIT.fullmatch(revision):
        raise ValueError(f"GitHub returned an invalid Loom revision: {revision!r}")
    return f"{REPOSITORY_URL}#{revision}"


def _resolved_build_context(config: DeploymentConfig) -> str:
    if config.build_context != REPOSITORY_URL:
        return config.build_context
    source_provider = github.Provider("loom-source", owner=REPOSITORY_OWNER)
    branch = github.get_branch(
        repository=REPOSITORY_NAME,
        branch=REPOSITORY_BRANCH,
        opts=pulumi.InvokeOptions(provider=source_provider),
    )
    return _git_context_at_revision(branch.sha)


def _validated_image_reference(value: str, image_repository: str) -> str:
    if pulumi.runtime.is_dry_run() and value == f"{image_repository}:latest":
        return cast(str, pulumi.UNKNOWN)
    escaped_repo = re.escape(image_repository)
    if not re.fullmatch(rf"{escaped_repo}(?::[^@]+)?@sha256:[0-9a-f]{{64}}", value):
        raise ValueError(f"Docker did not produce the expected Loom image digest for {image_repository}")
    return value


def _resolve_image(config: DeploymentConfig) -> pulumi.Output[str]:
    if config.pinned_image is not None:
        return pulumi.Output.from_input(_validated_image_reference(config.pinned_image, config.image_repository))
    image_tag = f"{config.image_repository}:latest"
    image = docker_build.Image(
        "loom-release-image",
        context=docker_build.BuildContextArgs(location=_resolved_build_context(config)),
        build_args={"CARGO_PROFILE": "release"},
        labels={"org.opencontainers.image.source": REPOSITORY_URL},
        platforms=[docker_build.Platform.LINUX_AMD64],
        pull=True,
        tags=[image_tag],
        build_on_preview=True,
        push=True,
    )
    return image.ref.apply(lambda value: _validated_image_reference(value, config.image_repository))


@dataclass(frozen=True)
class Infrastructure:
    deployment: k8s.apps.v1.Deployment
    service: k8s.core.v1.Service
    ingress: k8s.networking.v1.Ingress
    metrics_ingress: k8s.networking.v1.Ingress
    network_policy: k8s.networking.v1.NetworkPolicy
    vault_auths: tuple[k8s.apiextensions.CustomResource, ...]
    vault_secrets: tuple[k8s.apiextensions.CustomResource, ...]
    dns_record: cloudflare.DnsRecord | None
    reconcile: command.local.Command | None


def create_infrastructure(config: DeploymentConfig) -> Infrastructure:
    """Create Loom's clean CoreWeave Kubernetes resource graph."""
    provider = k8s.Provider(
        "k8s",
        kubeconfig="",
        context=config.kube_context,
        enable_patch_force=True,
    )
    k8s_opts = pulumi.ResourceOptions(provider=provider)

    server_sa = k8s.core.v1.ServiceAccount(
        "loom-server-sa",
        metadata=k8s.meta.v1.ObjectMetaArgs(name=LOOM_SERVER_SA_NAME, namespace=config.namespace),
        automount_service_account_token=False,
        opts=k8s_opts,
    )

    # Each OpenBao secret scope gets its own dedicated ServiceAccount, VaultAuth, and
    # VaultStaticSecret matching the least-privilege roles declared in `infra/openbao-config/`.
    secret_scopes: list[tuple[str, str, str, str]] = [
        (
            "control-plane",
            LOOM_CONTROL_PLANE_ROLE,
            CONTROL_PLANE_VAULT_PATH,
            CONTROL_PLANE_SECRET_NAME,
        ),
        *[
            (
                f"profile-{bundle}",
                profile_role_name(bundle),
                profile_vault_path(bundle),
                profile_secret_name(bundle),
            )
            for bundle in config.profile_secret_bundles
        ],
    ]
    vault_auths: list[k8s.apiextensions.CustomResource] = []
    vault_secrets: list[k8s.apiextensions.CustomResource] = []
    control_plane_vault_auth: k8s.apiextensions.CustomResource | None = None
    control_plane_auth_name = f"{LOOM_CONTROL_PLANE_ROLE}-auth"
    for scope_key, role_name, vault_path, destination_secret in secret_scopes:
        scope_sa = k8s.core.v1.ServiceAccount(
            f"loom-vso-{scope_key}-sa",
            metadata=k8s.meta.v1.ObjectMetaArgs(name=role_name, namespace=config.namespace),
            automount_service_account_token=False,
            opts=k8s_opts,
        )
        auth_name = f"{role_name}-auth"
        auth_manifest = vault_auth_manifest(
            config,
            name=auth_name,
            role=role_name,
            service_account=role_name,
        )
        vault_auth = k8s.apiextensions.CustomResource(
            f"loom-vault-auth-{scope_key}",
            api_version=auth_manifest["apiVersion"],
            kind=auth_manifest["kind"],
            metadata=auth_manifest["metadata"],
            spec=auth_manifest["spec"],
            opts=pulumi.ResourceOptions(provider=provider, depends_on=[scope_sa]),
        )
        vault_auths.append(vault_auth)
        if scope_key == "control-plane":
            control_plane_vault_auth = vault_auth

        secret_manifest = vault_static_secret_manifest(
            config,
            name=destination_secret,
            vault_auth_ref=auth_name,
            vault_path=vault_path,
            destination_secret=destination_secret,
        )
        vault_secrets.append(
            k8s.apiextensions.CustomResource(
                f"loom-vso-{scope_key}",
                api_version=secret_manifest["apiVersion"],
                kind=secret_manifest["kind"],
                metadata=secret_manifest["metadata"],
                spec=secret_manifest["spec"],
                opts=pulumi.ResourceOptions(provider=provider, depends_on=[vault_auth]),
            )
        )

    assert control_plane_vault_auth is not None
    for remote_vault_path in config.remote_mcp_control_plane_vault_paths():
        leaf = _validate_control_plane_vault_path(remote_vault_path)
        destination_secret = control_plane_secret_name(remote_vault_path)
        secret_manifest = vault_static_secret_manifest(
            config,
            name=destination_secret,
            vault_auth_ref=control_plane_auth_name,
            vault_path=remote_vault_path,
            destination_secret=destination_secret,
        )
        vault_secrets.append(
            k8s.apiextensions.CustomResource(
                f"loom-vso-control-plane-{leaf}",
                api_version=secret_manifest["apiVersion"],
                kind=secret_manifest["kind"],
                metadata=secret_manifest["metadata"],
                spec=secret_manifest["spec"],
                opts=pulumi.ResourceOptions(provider=provider, depends_on=[control_plane_vault_auth]),
            )
        )

    manifest_json = deployment_manifest(config)
    manifest_digest = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()

    deployment_configmap = k8s.core.v1.ConfigMap(
        "loom-deployment-manifest",
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name=LOOM_DEPLOYMENT_CONFIGMAP_NAME,
            namespace=config.namespace,
            labels={"app": LOOM_APP_LABEL},
        ),
        data={
            "deployment.json": manifest_json,
            "reconcile.sh": reconcile_script(),
        },
        opts=k8s_opts,
    )
    dind_configmap = k8s.core.v1.ConfigMap(
        "loom-dind-config",
        metadata=k8s.meta.v1.ObjectMetaArgs(
            name=DIND_CONFIGMAP_NAME,
            namespace=config.namespace,
            labels={"app": LOOM_APP_LABEL},
        ),
        data={"daemon.json": dind_daemon_config_json()},
        opts=k8s_opts,
    )
    state_pvc = k8s.core.v1.PersistentVolumeClaim(
        "loom-state-pvc",
        args=loom_state_pvc_args(config),
        opts=pulumi.ResourceOptions(provider=provider, protect=True, retain_on_delete=True),
    )

    image_ref = _resolve_image(config)
    deployment = k8s.apps.v1.Deployment(
        "loom-deployment",
        args=loom_deployment_args(config, image_ref, manifest_digest),
        opts=pulumi.ResourceOptions(
            provider=provider,
            depends_on=[server_sa, state_pvc, deployment_configmap, dind_configmap, *vault_secrets],
        ),
    )
    service = k8s.core.v1.Service(
        "loom-service",
        args=loom_service_args(config),
        opts=pulumi.ResourceOptions(provider=provider, depends_on=[deployment]),
    )

    forwarded_mw_manifest = traefik_forwarded_headers_middleware(config)
    forwarded_middleware = k8s.apiextensions.CustomResource(
        "loom-forwarded-headers-middleware",
        api_version=forwarded_mw_manifest["apiVersion"],
        kind=forwarded_mw_manifest["kind"],
        metadata=forwarded_mw_manifest["metadata"],
        spec=forwarded_mw_manifest["spec"],
        opts=k8s_opts,
    )
    metrics_mw_manifest = traefik_block_metrics_middleware(config)
    metrics_middleware = k8s.apiextensions.CustomResource(
        "loom-block-metrics-middleware",
        api_version=metrics_mw_manifest["apiVersion"],
        kind=metrics_mw_manifest["kind"],
        metadata=metrics_mw_manifest["metadata"],
        spec=metrics_mw_manifest["spec"],
        opts=k8s_opts,
    )

    ingress = k8s.networking.v1.Ingress(
        "loom-ingress",
        args=loom_ingress_args(config),
        opts=pulumi.ResourceOptions(provider=provider, depends_on=[service, forwarded_middleware]),
    )
    metrics_ingress = k8s.networking.v1.Ingress(
        "loom-block-metrics-ingress",
        args=loom_block_metrics_ingress_args(config),
        opts=pulumi.ResourceOptions(provider=provider, depends_on=[service, metrics_middleware, ingress]),
    )

    netpol_manifest = network_policy_manifest(config)
    network_policy = k8s.networking.v1.NetworkPolicy(
        "loom-isolation-network-policy",
        metadata=netpol_manifest["metadata"],
        spec=netpol_manifest["spec"],
        opts=k8s_opts,
    )

    dns_record: cloudflare.DnsRecord | None = None
    if config.manage_dns:
        dns_record = cloudflare.DnsRecord(
            "loom-dns-cname",
            zone_id=config.zone_id,
            name=config.domain,
            type="CNAME",
            content=config.dns_target,
            ttl=300,
            proxied=False,
            opts=pulumi.ResourceOptions(protect=True, depends_on=[ingress]),
        )

    reconcile_cmd: command.local.Command | None = None
    if config.reconcile_on_deploy:
        reconcile_cmd = command.local.Command(
            "loom-reconcile",
            create="./reconcile.sh",
            update="./reconcile.sh",
            dir=str(ROOT),
            environment={
                "LOOM_KUBE_CONTEXT": config.kube_context,
                "LOOM_NAMESPACE": config.namespace,
                "LOOM_DEPLOYMENT_NAME": LOOM_DEPLOYMENT_NAME,
                "LOOM_CONTAINER_NAME": "loom",
            },
            triggers=[deployment.id, manifest_digest],
            opts=pulumi.ResourceOptions(depends_on=[deployment]),
        )

    pulumi.export("url", f"{config.public_url}/")
    pulumi.export("namespace", config.namespace)
    pulumi.export("kubeContext", config.kube_context)
    pulumi.export("image", image_ref)
    pulumi.export("manifestDigest", manifest_digest)
    pulumi.export("profileNames", sorted(profile.name for profile in config.profiles))
    pulumi.export(
        "githubFederationProfiles",
        {federation.name: federation.profile for federation in config.github_federations},
    )

    return Infrastructure(
        deployment=deployment,
        service=service,
        ingress=ingress,
        metrics_ingress=metrics_ingress,
        network_policy=network_policy,
        vault_auths=tuple(vault_auths),
        vault_secrets=tuple(vault_secrets),
        dns_record=dns_record,
        reconcile=reconcile_cmd,
    )
