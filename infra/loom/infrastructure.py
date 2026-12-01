# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Declarative resources and release placement for loom.oa.dev."""

from __future__ import annotations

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
import pulumi_gcp as gcp
import pulumi_github as github
from iac.gcp.firewall import FirewallPort, GcpFirewallRuleArgs, create_firewall_rule

ROOT = Path(__file__).resolve().parent
REPOSITORY_OWNER = "marin-community"
REPOSITORY_NAME = "loom"
REPOSITORY_BRANCH = "main"
REPOSITORY_URL = f"https://github.com/{REPOSITORY_OWNER}/{REPOSITORY_NAME}.git"
ARTIFACT_REPOSITORY_ID = "loom"
ARTIFACT_IMAGE_NAME = "loom"
DOTENV_SECRET_ID = "LOOM_DOTENV"
LOOM_PORT = 7878
DOCKER_ROOT = "/var/lib/docker"
BOOT_DISK_DEVICE = "/dev/disk/by-id/google-persistent-disk-0"
WEB_FIREWALL_TAG = "loom-web"
SSH_FIREWALL_TAG = "loom-ssh"
FIREWALL_PRIORITY = 1000
GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
STARTUP_SCRIPT = (ROOT / "startup-script.sh").read_text()
DOCKER_DAEMON_CONFIG = (
    json.dumps(
        {
            "data-root": DOCKER_ROOT,
            "default-ulimits": {
                "core": {
                    "Name": "core",
                    "Hard": 0,
                    "Soft": 0,
                }
            },
        },
        indent=2,
    )
    + "\n"
)
SESSION_SLICE_FILE = ROOT / "runtime/loom-sessions.slice"
RUNTIME_VALUES = (
    ("LOOM_SESSION_SLICE", SESSION_SLICE_FILE.name),
    ("LOOM_BOOT_DISK_DEVICE", BOOT_DISK_DEVICE),
    ("LOOM_SESSION_READ_IOPS", "400"),
    ("LOOM_SESSION_WRITE_IOPS", "250"),
    ("LOOM_SLICE_READ_IOPS", "1500"),
    ("LOOM_SLICE_WRITE_IOPS", "700"),
)


def _render_runtime_file(path: Path) -> str:
    content = path.read_text()
    for key, value in RUNTIME_VALUES:
        content = content.replace("${" + key + "}", value)
    return content


RUNTIME_COMPOSE = _render_runtime_file(ROOT / "runtime/docker-compose.yml")
RUNTIME_CADDYFILE = (ROOT / "runtime/Caddyfile").read_text()
RUNTIME_SESSION_SLICE = _render_runtime_file(SESSION_SLICE_FILE)
RUNTIME_SESSION_IO_CHECK = _render_runtime_file(ROOT / "runtime/check-session-io.sh")
MCP_ACCESS_NONE = "none"
MCP_ACCESS_ALL = "all"
MCP_ACCESS_GROUPS = "groups"
MCP_ACCESS_MODES = frozenset({MCP_ACCESS_NONE, MCP_ACCESS_ALL, MCP_ACCESS_GROUPS})
REMOTE_MCP_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
OAUTH_CLIENT_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
REMOTE_MCP_AUTH_NONE = "none"
REMOTE_MCP_AUTH_ENVIRONMENT = "environment"
REMOTE_MCP_AUTH_IAP = "iap"
BUILTIN_WATCH_PROFILE = "watch"


def _positive_config_int(value: int, name: str) -> int:
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _artifact_image_path(project: str, region: str) -> str:
    return f"{region}-docker.pkg.dev/{project}/{ARTIFACT_REPOSITORY_ID}/{ARTIFACT_IMAGE_NAME}"


def _release_image_tag(project: str, region: str) -> str:
    return f"{_artifact_image_path(project, region)}:latest"


def _validated_image_reference(value: str, project: str, region: str) -> str:
    # pull=True makes docker-build rebuild the image on every update. A preview that
    # skips that build reports the bare tag; the digest exists only after `up` pushes.
    if pulumi.runtime.is_dry_run() and value == _release_image_tag(project, region):
        return cast(str, pulumi.UNKNOWN)
    image_path = re.escape(_artifact_image_path(project, region))
    if not re.fullmatch(rf"{image_path}(?::[^@]+)?@sha256:[0-9a-f]{{64}}", value):
        raise ValueError("Docker did not produce the expected Loom image digest")
    return value


def _git_context_at_revision(revision: str) -> str:
    if not GIT_COMMIT.fullmatch(revision):
        raise ValueError(f"GitHub returned an invalid Loom revision: {revision!r}")
    return f"{REPOSITORY_URL}#{revision}"


SECRET_REF = re.compile(r"^projects/[a-z0-9-]+/secrets/[A-Za-z0-9_-]+/versions/(?:latest|[0-9]+)$")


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


def _watch_target(name: str, value: Mapping[str, object]) -> AgentWatchTarget | ScriptWatchTarget:
    if "program" in value:
        return ScriptWatchTarget.parse(name, value)
    return AgentWatchTarget.parse(name, value)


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
        target = _watch_target(name, value)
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
        if timeout is not None and (isinstance(timeout, bool) or not 1 <= timeout <= 86400):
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
class WorkloadIdentityConfig:
    name: str
    profile: str
    service_tag: str
    service_account_id: str
    create_service_account: bool

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> WorkloadIdentityConfig:
        name = str(value.get("name", "")).strip()
        profile = str(value.get("profile", "")).strip()
        service_tag = str(value.get("serviceTag", name)).strip()
        account_id = str(value.get("serviceAccountId", f"loom-{name}")).strip()
        create_account = value.get("createServiceAccount", True)
        if not isinstance(create_account, bool):
            raise ValueError(f"createServiceAccount for workload {name!r} must be a boolean")
        if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", account_id):
            raise ValueError(f"invalid serviceAccountId for workload {name!r}")
        if not name or not profile or not service_tag:
            raise ValueError("workloads require name, profile, and serviceTag")
        if not re.fullmatch(r"[a-z](?:[a-z0-9-]{0,62}[a-z0-9])?", name):
            raise ValueError(f"invalid workload name {name!r}")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", service_tag):
            raise ValueError(f"invalid serviceTag for workload {name!r}")
        return cls(name, profile, service_tag, account_id, create_account)


@dataclass(frozen=True)
class ProfileLiteralEnvConfig:
    """A non-secret environment value declared inline in stack configuration."""

    name: str
    value: str

    def manifest(self) -> dict[str, str]:
        return {"name": self.name, "value": self.value}


@dataclass(frozen=True)
class ProfileSecretConfig:
    """An environment value the Loom host reads from Secret Manager at launch."""

    name: str
    secret_ref: str

    def manifest(self) -> dict[str, str]:
        return {"name": self.name, "secret_ref": self.secret_ref}


type ProfileEnvConfig = ProfileLiteralEnvConfig | ProfileSecretConfig


@dataclass(frozen=True)
class RemoteMcpNoAuthConfig:
    def manifest(self) -> dict[str, str]:
        return {"type": REMOTE_MCP_AUTH_NONE}


@dataclass(frozen=True)
class RemoteMcpEnvironmentAuthConfig:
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
class RemoteMcpIapAuthConfig:
    audience: str

    def manifest(self) -> dict[str, str]:
        return {"type": REMOTE_MCP_AUTH_IAP, "audience": self.audience}


type RemoteMcpAuthConfig = RemoteMcpNoAuthConfig | RemoteMcpEnvironmentAuthConfig | RemoteMcpIapAuthConfig


def _parse_remote_mcp_auth(value: object, identity: str) -> RemoteMcpAuthConfig:
    if not isinstance(value, dict):
        raise ValueError(f"remote MCP {identity!r} auth must be an object")
    auth_type = str(value.get("type", REMOTE_MCP_AUTH_NONE)).strip()
    if auth_type == REMOTE_MCP_AUTH_NONE:
        return RemoteMcpNoAuthConfig()
    if auth_type == REMOTE_MCP_AUTH_ENVIRONMENT:
        header = str(value.get("header", "")).strip()
        environment = str(value.get("environment", "")).strip()
        prefix = str(value.get("prefix", ""))
        if not REMOTE_MCP_NAME.fullmatch(header) or not REMOTE_MCP_NAME.fullmatch(environment):
            raise ValueError(f"remote MCP {identity!r} environment auth requires valid header and environment names")
        if "\n" in prefix or "\r" in prefix:
            raise ValueError(f"remote MCP {identity!r} auth prefix must be a single line")
        return RemoteMcpEnvironmentAuthConfig(header, environment, prefix)
    if auth_type == REMOTE_MCP_AUTH_IAP:
        audience = str(value.get("audience", "")).strip()
        if not audience:
            raise ValueError(f"remote MCP {identity!r} IAP auth requires audience")
        return RemoteMcpIapAuthConfig(audience)
    raise ValueError(f"remote MCP {identity!r} auth.type must be none, environment, or iap")


@dataclass(frozen=True)
class RemoteMcpConfig:
    identity: str
    label: str
    description: str
    url: str
    auth: RemoteMcpAuthConfig
    enabled: bool

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> RemoteMcpConfig:
        identity = str(value.get("identity", "")).strip()
        parts = identity.removeprefix("/").split("/")
        if not identity.startswith("/") or len(identity) > 160 or len(parts) < 2:
            raise ValueError("remote MCP identity must be /group/name[/name...]")
        if any(not REMOTE_MCP_NAME.fullmatch(part) for part in parts):
            raise ValueError(f"remote MCP {identity!r} identity segments are invalid")
        label = str(value.get("label", "")).strip()
        if not label:
            raise ValueError(f"remote MCP {identity!r} requires label")
        url = str(value.get("url", "")).strip()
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
            label=label,
            description=str(value.get("description", "")).strip(),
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
class OAuthClientConfig:
    """A public OAuth client of Loom's remote MCP connector.

    People enter `client_id` in claude.ai or Claude Code, so it must stay stable
    across deploys. Clients prove themselves with PKCE; the manifest carries no
    secrets.
    """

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


def _parse_profile_env(name: str, value: object, profile: str) -> ProfileEnvConfig:
    """Parse one profile environment entry, which sets either a literal or a secretRef."""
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
    match = SECRET_REF.fullmatch(secret_ref)
    if not match:
        raise ValueError(f"profile {profile!r} env {name!r} must use a full secretRef")
    return ProfileSecretConfig(name, secret_ref)


def _string_tuple(value: object, field: str, owner: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{owner} {field} must be a list of strings")
    return tuple(value)


def _optional_int(value: object, field: str, owner: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int):
        raise ValueError(f"{owner} {field} must be an integer")
    return value


def _instruction_text(inline: object, source: object, owner: str) -> str:
    if inline is not None and source is not None:
        raise ValueError(f"{owner} must use only one inline instruction or instruction file")
    if source is None:
        if inline is None:
            return ""
        if not isinstance(inline, str):
            raise ValueError(f"{owner} instructions must be a string")
        return inline.strip()
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{owner} instruction file must be a relative path")
    path = (ROOT / source).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"{owner} instruction file must name a file under {ROOT}")
    return path.read_text().strip()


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


def _deployment_profiles(
    profiles: tuple[ProfileConfig, ...],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for profile in sorted(profiles, key=lambda item: item.name):
        result.append({"profile": profile.manifest(), "env": [item.manifest() for item in profile.env]})
    return result


def _google_federation_mapping(
    workload: WorkloadIdentityConfig,
    audience: str,
    email: str,
    subject: str,
) -> dict[str, Any]:
    return {
        "name": workload.name,
        "provider": "google",
        "issuer": "https://accounts.google.com",
        "audience": audience,
        "subject": str(subject),
        "service_account": email,
        "service_tag": workload.service_tag,
        "profiles": [workload.profile],
    }


def _pull_request_rule_setting(
    pull_request_rules: object, profiles: list[ProfileConfig], federations: list[GitHubFederationConfig]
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


@dataclass(frozen=True)
class DeploymentConfig:
    project: str
    region: str
    zone: str
    domain: str
    operator_cidr: str
    dns_zone_id: str
    build_context: str
    network: str
    instance_name: str
    vm_service_account_name: str
    machine_type: str
    boot_disk_name: str
    boot_disk_type: str
    boot_disk_gb: int
    boot_disk_iops: int
    boot_disk_throughput: int
    boot_disk_snapshot: str
    dotenv_secret_version: int
    prune_deployment: bool = False
    settings: tuple[tuple[str, str | int | bool], ...] = ()
    remote_mcps: tuple[RemoteMcpConfig, ...] = ()
    profiles: tuple[ProfileConfig, ...] = ()
    workloads: tuple[WorkloadIdentityConfig, ...] = ()
    github_federations: tuple[GitHubFederationConfig, ...] = ()
    watches: tuple[WatchConfig, ...] = ()
    oauth_clients: tuple[OAuthClientConfig, ...] = ()

    def __post_init__(self) -> None:
        if self.domain != self.domain.strip().rstrip(".") or "://" in self.domain or "/" in self.domain:
            raise ValueError("domain must be a canonical hostname without a scheme, path, or trailing dot")
        for name, value in (
            ("bootDiskGb", self.boot_disk_gb),
            ("bootDiskIops", self.boot_disk_iops),
            ("bootDiskThroughput", self.boot_disk_throughput),
            ("dotenvSecretVersion", self.dotenv_secret_version),
        ):
            _positive_config_int(value, name)
        for profile in self.profiles:
            for environment in profile.env:
                if isinstance(environment, ProfileSecretConfig) and not environment.secret_ref.startswith(
                    f"projects/{self.project}/"
                ):
                    raise ValueError(f"profile {profile.name!r} secretRef must use project {self.project!r}")
        remote_identities: set[str] = set()
        for remote in self.remote_mcps:
            if remote.identity in remote_identities:
                raise ValueError(f"duplicate remote MCP identity {remote.identity!r}")
            remote_identities.add(remote.identity)
        profile_names = {profile.name for profile in self.profiles}
        watch_names: set[str] = set()
        for watch in self.watches:
            profiles = (
                profile_names | {BUILTIN_WATCH_PROFILE} if isinstance(watch.target, ScriptWatchTarget) else profile_names
            )
            _validate_profile_reference("watch", watch.name, watch.target.profile, watch_names, profiles)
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
        workload_names: set[str] = set()
        for workload in self.workloads:
            _validate_profile_reference("workload", workload.name, workload.profile, workload_names, profile_names)
        federation_names: set[str] = set()
        for federation in self.github_federations:
            _validate_profile_reference(
                "GitHub federation", federation.name, federation.profile, federation_names, profile_names
            )
        if self.prune_deployment and not (
            self.settings
            or self.remote_mcps
            or self.profiles
            or self.workloads
            or self.github_federations
            or self.watches
            or self.oauth_clients
        ):
            raise ValueError("pruneDeployment requires a non-empty runtime policy")

    @property
    def public_url(self) -> str:
        return f"https://{self.domain}"

    @classmethod
    def from_pulumi(cls) -> DeploymentConfig:
        config = pulumi.Config()
        gcp_config = pulumi.Config("gcp")
        project = gcp_config.require("project")
        source_path = config.get("buildContext")
        source = REPOSITORY_URL
        if source_path is not None:
            local_source = Path(source_path).expanduser().resolve()
            if not (local_source / "Dockerfile").is_file():
                raise ValueError(f"buildContext does not contain a Dockerfile: {local_source}")
            source = str(local_source)
        region = config.require("region")
        raw_watches = config.get_object("watches") or {}
        if not isinstance(raw_watches, dict):
            raise ValueError("watches must be an object")
        watches = []
        for name, value in raw_watches.items():
            if not isinstance(value, dict):
                raise ValueError(f"watch {name!r} must be an object")
            watches.append(WatchConfig.parse(str(name), value))
        raw_profiles = config.get_object("profiles") or {}
        if not isinstance(raw_profiles, dict):
            raise ValueError("profiles must be an object")
        raw_settings = config.get_object("settings") or {}
        if not isinstance(raw_settings, dict):
            raise ValueError("settings must be an object")
        settings: list[tuple[str, str | int | bool]] = []
        for key, value in sorted(raw_settings.items()):
            if not isinstance(key, str) or not key.strip() or not isinstance(value, (str, int, bool)):
                raise ValueError("settings must map non-empty string keys to string, integer, or boolean values")
            settings.append((key, value))
        raw_remote_mcps = config.get_object("remoteMcps") or []
        if not isinstance(raw_remote_mcps, list):
            raise ValueError("remoteMcps must be a list")
        raw_workloads = config.get_object("workloads") or []
        if not isinstance(raw_workloads, list):
            raise ValueError("workloads must be a list")
        raw_github_federations = config.get_object("githubFederations") or []
        if not isinstance(raw_github_federations, list):
            raise ValueError("githubFederations must be a list")
        profiles = []
        for name, value in raw_profiles.items():
            if not isinstance(value, dict):
                raise ValueError(f"profile {name!r} must be an object")
            profiles.append(ProfileConfig.parse(str(name), value))
        remote_mcps = []
        for value in raw_remote_mcps:
            if not isinstance(value, dict):
                raise ValueError("each remote MCP must be an object")
            remote_mcps.append(RemoteMcpConfig.parse(value))
        workloads = []
        for value in raw_workloads:
            if not isinstance(value, dict):
                raise ValueError("each workload must be an object")
            workloads.append(WorkloadIdentityConfig.parse(value))
        github_federations = []
        for value in raw_github_federations:
            if not isinstance(value, dict):
                raise ValueError("each GitHub federation must be an object")
            github_federations.append(GitHubFederationConfig.parse(value))
        pull_request_rules = config.get_object("githubPullRequestRules")
        if pull_request_rules is not None:
            key, value = _pull_request_rule_setting(pull_request_rules, profiles, github_federations)
            if key in raw_settings:
                raise ValueError(f"githubPullRequestRules and settings.{key} both declare pull request rules")
            settings.append((key, value))
        raw_oauth_clients = config.get_object("oauthClients") or {}
        if not isinstance(raw_oauth_clients, dict):
            raise ValueError("oauthClients must be an object")
        oauth_clients = []
        for client_id, value in raw_oauth_clients.items():
            if not isinstance(value, dict):
                raise ValueError(f"OAuth client {client_id!r} must be an object")
            oauth_clients.append(OAuthClientConfig.parse(str(client_id), value))
        return cls(
            project=project,
            region=region,
            zone=config.require("zone"),
            domain=config.require("domain"),
            operator_cidr=config.require("operatorCidr"),
            dns_zone_id=config.require("dnsZoneId"),
            build_context=source,
            network=config.require("network"),
            instance_name=config.require("instanceName"),
            vm_service_account_name=config.require("vmServiceAccountName"),
            machine_type=config.require("machineType"),
            boot_disk_name=config.require("bootDiskName"),
            boot_disk_type=config.require("bootDiskType"),
            boot_disk_gb=config.require_int("bootDiskGb"),
            boot_disk_iops=config.require_int("bootDiskIops"),
            boot_disk_throughput=config.require_int("bootDiskThroughput"),
            boot_disk_snapshot=config.require("bootDiskSnapshot"),
            dotenv_secret_version=config.require_int("dotenvSecretVersion"),
            prune_deployment=config.get_bool("pruneDeployment") or False,
            settings=tuple(settings),
            remote_mcps=tuple(remote_mcps),
            profiles=tuple(profiles),
            workloads=tuple(workloads),
            github_federations=tuple(github_federations),
            watches=tuple(watches),
            oauth_clients=tuple(oauth_clients),
        )


@dataclass(frozen=True)
class Infrastructure:
    instance: gcp.compute.Instance
    activation: command.local.Command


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


def _enable_apis(project: str) -> list[gcp.projects.Service]:
    services = (
        "artifactregistry.googleapis.com",
        "compute.googleapis.com",
        # The pm profile reads and edits the goals Google Doc; see scripts/pm/goals_doc.py.
        "docs.googleapis.com",
        "iam.googleapis.com",
        "iamcredentials.googleapis.com",
        "secretmanager.googleapis.com",
        "sts.googleapis.com",
    )
    return [
        gcp.projects.Service(
            f"api-{service.split('.')[0]}",
            project=project,
            service=service,
            disable_on_destroy=False,
        )
        for service in services
    ]


@dataclass(frozen=True)
class NetworkResources:
    web_firewall: gcp.compute.Firewall
    ssh_firewall: gcp.compute.Firewall
    address: gcp.compute.Address
    dns_record: cloudflare.DnsRecord


def _create_network(config: DeploymentConfig, apis: list[gcp.projects.Service]) -> NetworkResources:
    web_firewall = create_firewall_rule(
        "loom-web",
        GcpFirewallRuleArgs(
            project=config.project,
            network=config.network,
            name=f"{config.instance_name}-allow-web",
            priority=FIREWALL_PRIORITY,
            source_ranges=("0.0.0.0/0",),
            target_tags=(WEB_FIREWALL_TAG,),
            # Preserve provider-normalized ordering from the imported firewall so
            # equivalent policy does not produce a permanent diff.
            allows=(
                FirewallPort(protocol="tcp", ports=("443",)),
                FirewallPort(protocol="udp", ports=("443",)),
                FirewallPort(protocol="tcp", ports=("80",)),
            ),
        ),
        opts=pulumi.ResourceOptions(depends_on=apis, protect=True),
    )
    ssh_firewall = create_firewall_rule(
        "loom-ssh",
        GcpFirewallRuleArgs(
            project=config.project,
            network=config.network,
            name=f"{config.instance_name}-allow-ssh",
            priority=FIREWALL_PRIORITY,
            source_ranges=(config.operator_cidr,),
            target_tags=(SSH_FIREWALL_TAG,),
            allows=(FirewallPort(protocol="tcp", ports=("22",)),),
        ),
        opts=pulumi.ResourceOptions(depends_on=apis, protect=True),
    )
    address = gcp.compute.Address(
        "loom-address",
        project=config.project,
        region=config.region,
        name=f"{config.instance_name}-ip",
        opts=pulumi.ResourceOptions(depends_on=apis, protect=True),
    )
    dns_record = cloudflare.DnsRecord(
        "loom-dns-address",
        zone_id=config.dns_zone_id,
        name=config.domain,
        type="A",
        content=address.address,
        ttl=300,
        proxied=False,
        opts=pulumi.ResourceOptions(protect=True),
    )
    return NetworkResources(web_firewall, ssh_firewall, address, dns_record)


def _create_root_disk(config: DeploymentConfig, apis: list[gcp.projects.Service]) -> gcp.compute.Disk:
    return gcp.compute.Disk(
        "loom-primary-root",
        project=config.project,
        zone=config.zone,
        name=config.boot_disk_name,
        snapshot=config.boot_disk_snapshot,
        type=config.boot_disk_type,
        size=config.boot_disk_gb,
        provisioned_iops=config.boot_disk_iops,
        provisioned_throughput=config.boot_disk_throughput,
        opts=pulumi.ResourceOptions(depends_on=apis, protect=True, retain_on_delete=True),
    )


def _adopt_profile_secrets(config: DeploymentConfig, apis: list[gcp.projects.Service]) -> None:
    """Manage each Secret Manager secret that a profile environment references.

    An operator creates the secret and uploads its value before a profile references it, so
    Pulumi imports the existing secret and never holds a version. Removing the last reference
    leaves the secret and its versions in place.
    """
    secret_ids = {
        environment.secret_ref.split("/")[3]
        for profile in config.profiles
        for environment in profile.env
        if isinstance(environment, ProfileSecretConfig)
    }
    for secret_id in sorted(secret_ids):
        # Declare no labels or annotations so operator-set ones, such as a token's expiry, persist.
        gcp.secretmanager.Secret(
            f"loom-profile-secret-{secret_id}",
            project=config.project,
            secret_id=secret_id,
            replication={"auto": {}},
            opts=pulumi.ResourceOptions(
                depends_on=apis,
                import_=f"projects/{config.project}/secrets/{secret_id}",
                retain_on_delete=True,
            ),
        )


@dataclass(frozen=True)
class ImageResources:
    image: docker_build.Image
    reference: pulumi.Output[str]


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


def _create_image(
    config: DeploymentConfig,
    apis: list[gcp.projects.Service],
) -> ImageResources:
    repository = gcp.artifactregistry.Repository(
        "loom-images",
        project=config.project,
        location=config.region,
        repository_id=ARTIFACT_REPOSITORY_ID,
        format="DOCKER",
        description="Loom deployment images",
        opts=pulumi.ResourceOptions(depends_on=apis, protect=True),
    )
    image_tag = _release_image_tag(config.project, config.region)
    image = docker_build.Image(
        "loom-release-image",
        context=docker_build.BuildContextArgs(location=_resolved_build_context(config)),
        build_args={"CARGO_PROFILE": "release"},
        labels={"org.opencontainers.image.source": REPOSITORY_URL},
        platforms=[docker_build.Platform.LINUX_AMD64],
        # Resolve base image tags against the registry so a workstation's stale local
        # base image cannot carry an outdated trust store into the release.
        pull=True,
        tags=[image_tag],
        build_on_preview=True,
        push=True,
        opts=pulumi.ResourceOptions(depends_on=[repository]),
    )
    reference = image.ref.apply(lambda value: _validated_image_reference(value, config.project, config.region))
    return ImageResources(image, reference)


@dataclass(frozen=True)
class RuntimePolicyResources:
    audience: str
    manifest: pulumi.Input[str]
    workload_clients: list[pulumi.Output[dict[str, str]]]


def _workload_service_account(
    config: DeploymentConfig,
    workload: WorkloadIdentityConfig,
    api_options: pulumi.ResourceOptions,
) -> tuple[pulumi.Output[str], pulumi.Output[str]]:
    if workload.create_service_account:
        resource_name = re.sub(r"[^a-z0-9-]", "-", workload.name.lower())
        account = gcp.serviceaccount.Account(
            f"loom-workload-{resource_name}",
            project=config.project,
            account_id=workload.service_account_id,
            display_name=f"Loom workload: {workload.name}",
            opts=api_options,
        )
        return account.email, account.unique_id

    existing = gcp.serviceaccount.get_account_output(
        account_id=workload.service_account_id,
        project=config.project,
    )
    return (
        existing.apply(lambda account: account.email),
        existing.apply(lambda account: account.unique_id),
    )


def _deployment_manifest(
    config: DeploymentConfig,
    profiles: list[dict[str, Any]],
    workload_values: list[dict[str, Any]],
) -> str:
    return json.dumps(
        {
            "watches": [watch.manifest() for watch in sorted(config.watches, key=lambda watch: watch.name)],
            "settings": dict(config.settings),
            "remote_mcps": [remote.manifest() for remote in config.remote_mcps],
            "profiles": profiles,
            "federations": (
                [mapping.manifest(config.public_url) for mapping in config.github_federations] + workload_values
            ),
            "oauth_clients": [
                client.manifest() for client in sorted(config.oauth_clients, key=lambda client: client.client_id)
            ],
            "prune": config.prune_deployment,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _create_runtime_policy(
    config: DeploymentConfig,
    api_options: pulumi.ResourceOptions,
) -> RuntimePolicyResources:
    profiles = _deployment_profiles(config.profiles)
    audience = config.public_url
    workload_mappings: list[pulumi.Output[dict[str, Any]]] = []
    workload_clients: list[pulumi.Output[dict[str, str]]] = []
    for workload in config.workloads:
        email, unique_id = _workload_service_account(config, workload, api_options)
        workload_mappings.append(
            pulumi.Output.all(email, unique_id).apply(
                lambda values, workload=workload: _google_federation_mapping(workload, audience, values[0], values[1])
            )
        )
        workload_clients.append(
            email.apply(
                lambda email, workload=workload: {
                    "name": workload.name,
                    "serviceAccount": email,
                    "loomUrl": audience,
                    "tokenAudience": audience,
                    "profile": workload.profile,
                    "serviceTag": workload.service_tag,
                }
            )
        )
    manifest: pulumi.Input[str]
    if workload_mappings:
        manifest = pulumi.Output.all(*workload_mappings).apply(
            lambda values: _deployment_manifest(config, profiles, list(values))
        )
    else:
        manifest = _deployment_manifest(config, profiles, [])
    return RuntimePolicyResources(audience, manifest, workload_clients)


@dataclass(frozen=True)
class InstanceResources:
    instance: gcp.compute.Instance
    metadata: dict[str, pulumi.Input[str]]


def _create_instance(
    config: DeploymentConfig,
    vm_account: gcp.serviceaccount.Account,
    network: NetworkResources,
    root_disk: gcp.compute.Disk,
    image: ImageResources,
    dotenv_secret: gcp.secretmanager.Secret,
    runtime_policy: RuntimePolicyResources,
) -> InstanceResources:
    metadata: dict[str, pulumi.Input[str]] = {
        "loom-domain": config.domain,
        "loom-image": image.reference,
        "dotenv-secret-version": str(config.dotenv_secret_version),
        "dotenv-secret-id": DOTENV_SECRET_ID,
        "loom-port": str(LOOM_PORT),
        "loom-deployment": runtime_policy.manifest,
        "docker-daemon-config": DOCKER_DAEMON_CONFIG,
        "loom-compose": RUNTIME_COMPOSE,
        "loom-caddyfile": RUNTIME_CADDYFILE,
        "loom-session-slice-name": SESSION_SLICE_FILE.name,
        "loom-session-slice": RUNTIME_SESSION_SLICE,
        "loom-session-io-check": RUNTIME_SESSION_IO_CHECK,
        "startup-script": STARTUP_SCRIPT,
    }
    dependencies: list[pulumi.Resource] = [
        network.web_firewall,
        network.ssh_firewall,
        network.dns_record,
        root_disk,
        dotenv_secret,
    ]
    instance = gcp.compute.Instance(
        "loom",
        project=config.project,
        zone=config.zone,
        name=config.instance_name,
        machine_type=config.machine_type,
        tags=[WEB_FIREWALL_TAG, SSH_FIREWALL_TAG],
        boot_disk={
            "auto_delete": False,
            "interface": "NVME",
            "source": root_disk.id,
        },
        network_interfaces=[
            {
                "network": config.network,
                "nic_type": "GVNIC",
                "access_configs": [{"nat_ip": network.address.address}],
            }
        ],
        metadata=metadata,
        service_account={
            "email": vm_account.email,
            "scopes": ["cloud-platform"],
        },
        reservation_affinity={"type": "NO_RESERVATION"},
        scheduling={
            "automatic_restart": True,
            "on_host_maintenance": "MIGRATE",
            "preemptible": False,
            "provisioning_model": "STANDARD",
        },
        allow_stopping_for_update=False,
        deletion_protection=True,
        opts=pulumi.ResourceOptions(
            depends_on=dependencies,
            delete_before_replace=True,
            protect=True,
            ignore_changes=['metadata["ssh-keys"]', 'metadata["enable-osconfig"]'],
        ),
    )
    return InstanceResources(instance, metadata)


def _create_activation(
    config: DeploymentConfig,
    instance: InstanceResources,
    dns_record: cloudflare.DnsRecord,
) -> command.local.Command:
    return command.local.Command(
        "loom-activate",
        create="./activate.sh",
        update="./activate.sh",
        dir=".",
        environment={
            "LOOM_PROJECT": config.project,
            "LOOM_ZONE": config.zone,
            "LOOM_INSTANCE": config.instance_name,
            "LOOM_DOMAIN": config.domain,
        },
        triggers=[instance.instance.id, pulumi.Output.json_dumps(instance.metadata)],
        opts=pulumi.ResourceOptions(depends_on=[instance.instance, dns_record]),
    )


def _export_outputs(
    config: DeploymentConfig,
    instance: gcp.compute.Instance,
    network: NetworkResources,
    image: ImageResources,
    runtime_policy: RuntimePolicyResources,
) -> None:
    pulumi.export("address", network.address.address)
    pulumi.export("url", f"{config.public_url}/")
    pulumi.export("instanceName", instance.name)
    pulumi.export("zone", config.zone)
    pulumi.export("artifactImage", image.reference)
    pulumi.export("builtImage", image.image.ref)
    pulumi.export("dotenvSecretVersion", config.dotenv_secret_version)
    pulumi.export("tokenAudience", runtime_policy.audience)
    pulumi.export("profileNames", sorted(profile.name for profile in config.profiles))
    pulumi.export(
        "githubFederationProfiles",
        {federation.name: federation.profile for federation in config.github_federations},
    )
    pulumi.export(
        "workloadClients",
        pulumi.Output.all(*runtime_policy.workload_clients) if runtime_policy.workload_clients else [],
    )


def create_infrastructure(config: DeploymentConfig) -> Infrastructure:
    """Create loom's GCP resource graph and export its operator-facing values."""
    apis = _enable_apis(config.project)
    api_options = pulumi.ResourceOptions(depends_on=apis)
    vm_account = gcp.serviceaccount.Account(
        "loom-vm",
        project=config.project,
        account_id=config.vm_service_account_name,
        display_name="loom standalone VM",
        opts=pulumi.ResourceOptions(depends_on=apis, protect=True),
    )
    runtime_policy = _create_runtime_policy(config, api_options)
    image = _create_image(config, apis)
    network = _create_network(config, apis)
    root_disk = _create_root_disk(config, apis)
    dotenv_secret = gcp.secretmanager.Secret(
        "loom-dotenv",
        project=config.project,
        secret_id=DOTENV_SECRET_ID,
        replication={"auto": {}},
        opts=pulumi.ResourceOptions(depends_on=apis, protect=True),
    )
    _adopt_profile_secrets(config, apis)
    instance = _create_instance(
        config,
        vm_account,
        network,
        root_disk,
        image,
        dotenv_secret,
        runtime_policy,
    )
    activation = _create_activation(config, instance, network.dns_record)
    _export_outputs(config, instance.instance, network, image, runtime_policy)
    return Infrastructure(instance.instance, activation)
