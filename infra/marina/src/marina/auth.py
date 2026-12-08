# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Who is calling: one policy for every route, resolved from Cloudflare Access, IAP, or loopback.

Marina adds no permission vocabulary. Signed-in human users receive the ``admin`` role,
while Cloudflare Access service tokens default to the non-admin ``user`` role so
machine/agent callers cannot satisfy admin-only checks (such as Belay's ``/admin`` UI)
unless explicitly elevated. The kernel verifies edge-signed assertions against the
configured Cloudflare Access team/audience (or IAP audience) and falls back to loopback
trust for local development.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

import jwt
from rigging.auth_config import AuthStackConfig, CfAccessAssertionLayer, IapAssertionLayer, LoopbackLayer
from rigging.server_auth import (
    CfAccessAssertionVerifier,
    CfAccessServiceToken,
    IapAssertionVerifier,
    RequestAuthPolicy,
    VerifiedIdentity,
    extract_bearer_token,
    scope_client_address,
    scope_headers,
)
from starlette.requests import Request

ADMIN_ROLE = "admin"
USER_ROLE = "user"


@dataclass(frozen=True)
class CfAccessConfig:
    """Cloudflare Access JWT verification settings for Marina."""

    team_domain: str
    audience: str
    allowed_domains: frozenset[str] = frozenset()
    service_tokens: Mapping[str, CfAccessServiceToken] = field(default_factory=dict)


def parse_cf_access_service_tokens(
    raw: str, env_name: str = "MARINA_CF_ACCESS_SERVICE_TOKENS"
) -> dict[str, CfAccessServiceToken]:
    """Parse service-token mappings from JSON or comma-separated ``common_name=user_id`` pairs.

    JSON format accepts ``{"<client_id>.access": {"user_id": "...", "role": "..."}}`` (with
    ``role`` defaulting to :data:`USER_ROLE`) or ``{"<client_id>.access": "<user_id>"}``.
    """
    text = raw.strip()
    if not text:
        return {}
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{env_name} is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{env_name} JSON must be an object mapping common_name to token metadata")
        tokens: dict[str, CfAccessServiceToken] = {}
        for raw_key, value in parsed.items():
            key = str(raw_key).strip()
            if not key:
                raise ValueError(f"{env_name} contains an empty service-token common_name")
            if isinstance(value, str):
                tokens[key] = CfAccessServiceToken(user_id=value.strip(), role=USER_ROLE)
            elif isinstance(value, dict):
                user_id = value.get("user_id")
                role = value.get("role", USER_ROLE)
                if not isinstance(user_id, str) or not isinstance(role, str):
                    raise ValueError(f"{env_name}[{key!r}] requires string user_id and role")
                tokens[key] = CfAccessServiceToken(user_id=user_id.strip(), role=role.strip())
            else:
                raise ValueError(f"{env_name}[{key!r}] must be a user_id string or an object with user_id/role")
        return tokens

    tokens = {}
    for entry in (item.strip() for item in text.split(",") if item.strip()):
        common_name, sep, user_id = entry.partition("=")
        common_name = common_name.strip()
        user_id = user_id.strip()
        if not sep or not common_name or not user_id:
            raise ValueError(f"{env_name} entry {entry!r} is not common_name=user_id")
        tokens[common_name] = CfAccessServiceToken(user_id=user_id, role=USER_ROLE)
    return tokens


def build_policy(
    iap_audience: str | None = None,
    *,
    cf_access: CfAccessConfig | None = None,
    cf_jwks_client: jwt.PyJWKClient | None = None,
) -> RequestAuthPolicy:
    """The enforcing chain: Cloudflare Access and/or IAP assertions when configured, then loopback."""
    cf_verifier = None
    if cf_access is not None:
        # When allowed_domains is set, only emails in those domains and explicit service_tokens
        # are admitted. Otherwise any CF-Access-verified email gets ADMIN_ROLE while unknown
        # service tokens still fail closed.
        role_resolver = (
            (lambda _principal: None)
            if cf_access.allowed_domains
            else (lambda principal: ADMIN_ROLE if "@" in principal else None)
        )
        cf_verifier = CfAccessAssertionVerifier(
            team_domain=cf_access.team_domain,
            audience=cf_access.audience,
            role_resolver=role_resolver,
            jwks_client=cf_jwks_client,
            allowed_domains=cf_access.allowed_domains,
            service_tokens=cf_access.service_tokens,
            domain_role=ADMIN_ROLE,
        )
    iap_verifier = IapAssertionVerifier(iap_audience, lambda _email: ADMIN_ROLE) if iap_audience else None
    if cf_verifier is not None and iap_verifier is not None:
        return RequestAuthPolicy.from_config(
            AuthStackConfig(layers=(CfAccessAssertionLayer(), IapAssertionLayer(), LoopbackLayer())),
            iap_assertion_verifier=iap_verifier,
            cf_access_assertion_verifier=cf_verifier,
        )
    return RequestAuthPolicy.enforcing(
        iap_assertion_verifier=iap_verifier,
        cf_access_assertion_verifier=cf_verifier,
    )


def identity_for(request: Request, policy: RequestAuthPolicy) -> VerifiedIdentity:
    """Resolve the identity of a request the route middleware already admitted."""
    headers = scope_headers(request.scope)
    return policy.resolve(
        extract_bearer_token(headers),
        client_address=scope_client_address(request.scope),
        headers=headers,
    )
