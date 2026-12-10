# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cloudflare Zero Trust Access applications, service tokens, and cutover DNS.

Protects `iris.oa.dev` (human SSO + service tokens for Grafana, Loom, CI, and Marina),
`grafana.oa.dev` (human SSO), `marina.oa.dev` plus its authenticated vanity/applet hosts
(`echo.oa.dev`, `evaldash.oa.dev`, `applets.marina.oa.dev`, `filer.marina.oa.dev`; human
SSO + service tokens for Loom and CI), and `openbao.oa.dev` (operator-only SSO). Public
unauthenticated Marina applet hosts (`public.applets.marina.oa.dev`, `atlas.oa.dev`) stay
outside Cloudflare Access while receiving proxied DNS records. DNS CNAME records pointing
control-plane hostnames to CoreWeave Traefik are gated behind `enable_dns_cutover`,
`enable_grafana_cutover`, and `enable_marina_cutover` so production DNS flips require an
explicit configuration change.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import pulumi
import pulumi_cloudflare as cloudflare

IRIS_PUBLIC_HOST = "iris.oa.dev"
GRAFANA_PUBLIC_HOST = "grafana.oa.dev"
MARINA_PUBLIC_HOST = "marina.oa.dev"
MARINA_ECHO_HOST = "echo.oa.dev"
MARINA_EVALDASH_HOST = "evaldash.oa.dev"
MARINA_APPLETS_HOST = "applets.marina.oa.dev"
MARINA_FILER_HOST = "filer.marina.oa.dev"
MARINA_PUBLIC_APPLETS_HOST = "public.applets.marina.oa.dev"
MARINA_ATLAS_HOST = "atlas.oa.dev"
MARINA_AUTH_HOSTS: tuple[str, ...] = (
    MARINA_PUBLIC_HOST,
    MARINA_ECHO_HOST,
    MARINA_EVALDASH_HOST,
    MARINA_APPLETS_HOST,
    MARINA_FILER_HOST,
)
MARINA_PUBLIC_ONLY_HOSTS: tuple[str, ...] = (
    MARINA_PUBLIC_APPLETS_HOST,
    MARINA_ATLAS_HOST,
)
OPENBAO_PUBLIC_HOST = "openbao.oa.dev"
OPENBAO_OIDC_WELL_KNOWN_PATHS: tuple[tuple[str, str], ...] = (
    ("openid-config", f"{OPENBAO_PUBLIC_HOST}/v1/identity/oidc/.well-known/openid-configuration"),
    ("jwks", f"{OPENBAO_PUBLIC_HOST}/v1/identity/oidc/.well-known/keys"),
)
FINELOG_PUBLIC_HOST = "finelog.oa.dev"
LOOM_PUBLIC_HOST = "loom.oa.dev"

IRIS_SESSION_DURATION = "8h"
GRAFANA_SESSION_DURATION = "8h"
MARINA_SESSION_DURATION = "8h"
OPENBAO_SESSION_DURATION = "4h"
SERVICE_TOKEN_DURATION = "8760h"

IRIS_SERVICE_TOKENS: tuple[str, ...] = (
    "iris-grafana",
    "iris-loom",
    "iris-ci",
    "iris-marina",
)
MARINA_SERVICE_TOKENS: tuple[str, ...] = (
    "marina-loom",
    "marina-ci",
)


@dataclass(frozen=True)
class DnsCutoverRecordSpec:
    """One control-plane CNAME record created when `enable_dns_cutover` is True."""

    resource_key: str
    hostname: str
    # Proxied (orange-cloud) is required for Cloudflare Zero Trust Access interception.
    proxied: bool


CONTROL_PLANE_DNS_RECORDS: tuple[DnsCutoverRecordSpec, ...] = (
    DnsCutoverRecordSpec("openbao", OPENBAO_PUBLIC_HOST, proxied=True),
    DnsCutoverRecordSpec("iris", IRIS_PUBLIC_HOST, proxied=True),
    DnsCutoverRecordSpec("finelog", FINELOG_PUBLIC_HOST, proxied=False),
    DnsCutoverRecordSpec("loom", LOOM_PUBLIC_HOST, proxied=False),
)
GRAFANA_DNS_RECORD = DnsCutoverRecordSpec("grafana", GRAFANA_PUBLIC_HOST, proxied=True)
MARINA_DNS_RECORDS: tuple[DnsCutoverRecordSpec, ...] = (
    DnsCutoverRecordSpec("marina", MARINA_PUBLIC_HOST, proxied=True),
    DnsCutoverRecordSpec("marina-echo", MARINA_ECHO_HOST, proxied=True),
    DnsCutoverRecordSpec("marina-evaldash", MARINA_EVALDASH_HOST, proxied=True),
    DnsCutoverRecordSpec("marina-applets", MARINA_APPLETS_HOST, proxied=True),
    DnsCutoverRecordSpec("marina-filer", MARINA_FILER_HOST, proxied=True),
    DnsCutoverRecordSpec("marina-public-applets", MARINA_PUBLIC_APPLETS_HOST, proxied=True),
    DnsCutoverRecordSpec("marina-atlas", MARINA_ATLAS_HOST, proxied=True),
)


@dataclass(frozen=True)
class CloudflareAccessArgs:
    """Configuration for Cloudflare Zero Trust Access and optional DNS cutover."""

    zone_id: str
    account_id: str
    traefik_target: str
    iris_allowed_email_domain: str = "openathena.ai"
    iris_allowed_emails: tuple[str, ...] = ()
    openbao_operator_emails: tuple[str, ...] = ()
    enable_dns_cutover: bool = False
    enable_grafana_cutover: bool = False
    enable_marina_cutover: bool = False

    def __post_init__(self) -> None:
        if not self.zone_id:
            raise ValueError("CloudflareAccessArgs.zone_id must be non-empty")
        if not self.account_id:
            raise ValueError("CloudflareAccessArgs.account_id must be non-empty")
        if not self.iris_allowed_email_domain:
            raise ValueError("CloudflareAccessArgs.iris_allowed_email_domain must be non-empty")
        if not self.openbao_operator_emails:
            raise ValueError(
                "CloudflareAccessArgs.openbao_operator_emails must contain at least one explicit operator email"
            )
        if (
            self.enable_dns_cutover or self.enable_grafana_cutover or self.enable_marina_cutover
        ) and not self.traefik_target:
            raise ValueError(
                "CloudflareAccessArgs.traefik_target is required when "
                "enable_dns_cutover, enable_grafana_cutover, or enable_marina_cutover is True"
            )


def build_iris_human_includes(
    *,
    email_domain: str,
    allowed_emails: tuple[str, ...],
) -> list[cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs]:
    """Build Access policy include rules for human SSO to `iris.oa.dev`."""
    includes: list[cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs] = [
        cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs(
            email_domain=cloudflare.ZeroTrustAccessApplicationPolicyIncludeEmailDomainArgs(
                domain=email_domain,
            )
        )
    ]
    for email in allowed_emails:
        includes.append(
            cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs(
                email=cloudflare.ZeroTrustAccessApplicationPolicyIncludeEmailArgs(email=email)
            )
        )
    return includes


def build_openbao_operator_includes(
    operator_emails: tuple[str, ...],
) -> list[cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs]:
    """Build Access policy include rules for operator-only SSO to `openbao.oa.dev`.

    Intentionally never uses an email-domain wildcard; every operator must be
    enumerated explicitly in stack config.
    """
    if not operator_emails:
        raise ValueError("openbao_operator_emails must be non-empty")
    return [
        cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs(
            email=cloudflare.ZeroTrustAccessApplicationPolicyIncludeEmailArgs(email=email)
        )
        for email in operator_emails
    ]


def _service_token_includes(
    tokens: Sequence[cloudflare.ZeroTrustAccessServiceToken],
) -> list[cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs]:
    return [
        cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs(
            service_token=cloudflare.ZeroTrustAccessApplicationPolicyIncludeServiceTokenArgs(
                token_id=token.id,
            )
        )
        for token in tokens
    ]


class CloudflareControlPlaneAccess(pulumi.ComponentResource):
    """Cloudflare Zero Trust Access applications, service tokens, and gated DNS."""

    def __init__(
        self,
        name: str,
        args: CloudflareAccessArgs,
        *,
        opts: pulumi.ResourceOptions | None = None,
    ) -> None:
        super().__init__("marin:control-plane:CloudflareAccess", name, None, opts)

        # Reads CLOUDFLARE_API_TOKEN from the operator environment; never stored in state.
        provider = cloudflare.Provider(
            "cloudflare",
            opts=pulumi.ResourceOptions(parent=self),
        )
        cf_opts = pulumi.ResourceOptions(parent=self, provider=provider)

        self.service_tokens: dict[str, cloudflare.ZeroTrustAccessServiceToken] = {}
        for token_name in (*IRIS_SERVICE_TOKENS, *MARINA_SERVICE_TOKENS):
            self.service_tokens[token_name] = cloudflare.ZeroTrustAccessServiceToken(
                f"service-token-{token_name}",
                account_id=args.account_id,
                name=token_name,
                duration=SERVICE_TOKEN_DURATION,
                opts=cf_opts,
            )

        iris_service_token_includes = _service_token_includes([self.service_tokens[n] for n in IRIS_SERVICE_TOKENS])
        marina_service_token_includes = _service_token_includes([self.service_tokens[n] for n in MARINA_SERVICE_TOKENS])

        self.iris_app = cloudflare.ZeroTrustAccessApplication(
            "access-app-iris",
            account_id=args.account_id,
            name="Iris Control Plane",
            domain=IRIS_PUBLIC_HOST,
            type="self_hosted",
            session_duration=IRIS_SESSION_DURATION,
            http_only_cookie_attribute=True,
            same_site_cookie_attribute="lax",
            enable_binding_cookie=True,
            policies=[
                cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                    name="Iris Human SSO",
                    decision="allow",
                    precedence=1,
                    includes=build_iris_human_includes(
                        email_domain=args.iris_allowed_email_domain,
                        allowed_emails=args.iris_allowed_emails,
                    ),
                ),
                cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                    name="Iris Service Tokens",
                    decision="non_identity",
                    precedence=2,
                    includes=iris_service_token_includes,
                ),
            ],
            opts=cf_opts,
        )

        self.grafana_app = cloudflare.ZeroTrustAccessApplication(
            "access-app-grafana",
            account_id=args.account_id,
            name="Marin Grafana",
            domain=GRAFANA_PUBLIC_HOST,
            type="self_hosted",
            session_duration=GRAFANA_SESSION_DURATION,
            http_only_cookie_attribute=True,
            same_site_cookie_attribute="lax",
            enable_binding_cookie=True,
            policies=[
                cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                    name="Grafana Human SSO",
                    decision="allow",
                    precedence=1,
                    includes=build_iris_human_includes(
                        email_domain=args.iris_allowed_email_domain,
                        allowed_emails=args.iris_allowed_emails,
                    ),
                ),
            ],
            opts=cf_opts,
        )

        # All authenticated Marina hosts share one Access application (and one `aud` claim)
        # so Marina's `CfAccessAssertionVerifier` validates assertions across every vanity/applet
        # host using a single `MARINA_CF_ACCESS_AUDIENCE`. Public unauthenticated applet hosts
        # (`public.applets.marina.oa.dev`, `atlas.oa.dev`) are intentionally excluded.
        self.marina_app = cloudflare.ZeroTrustAccessApplication(
            "access-app-marina",
            account_id=args.account_id,
            name="Marin Marina",
            domain=MARINA_PUBLIC_HOST,
            destinations=[
                cloudflare.ZeroTrustAccessApplicationDestinationArgs(
                    type="public",
                    uri=host,
                )
                for host in MARINA_AUTH_HOSTS
            ],
            type="self_hosted",
            session_duration=MARINA_SESSION_DURATION,
            http_only_cookie_attribute=True,
            same_site_cookie_attribute="lax",
            enable_binding_cookie=True,
            policies=[
                cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                    name="Marina Human SSO",
                    decision="allow",
                    precedence=1,
                    includes=build_iris_human_includes(
                        email_domain=args.iris_allowed_email_domain,
                        allowed_emails=args.iris_allowed_emails,
                    ),
                ),
                cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                    name="Marina Service Tokens",
                    decision="non_identity",
                    precedence=2,
                    includes=marina_service_token_includes,
                ),
            ],
            opts=cf_opts,
        )

        self.openbao_app = cloudflare.ZeroTrustAccessApplication(
            "access-app-openbao",
            account_id=args.account_id,
            name="OpenBao Secrets Control Plane",
            domain=OPENBAO_PUBLIC_HOST,
            type="self_hosted",
            session_duration=OPENBAO_SESSION_DURATION,
            http_only_cookie_attribute=True,
            same_site_cookie_attribute="lax",
            enable_binding_cookie=True,
            policies=[
                cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                    name="OpenBao Operators Only",
                    decision="allow",
                    precedence=1,
                    includes=build_openbao_operator_includes(args.openbao_operator_emails),
                ),
            ],
            opts=cf_opts,
        )

        # CoreWeave WIF fetches OpenBao's OIDC discovery document and JWKS without
        # operator SSO; narrowly bypass Access on those two read-only paths only.
        self.openbao_oidc_bypass_apps: dict[str, cloudflare.ZeroTrustAccessApplication] = {
            key: cloudflare.ZeroTrustAccessApplication(
                f"access-app-openbao-oidc-{key}",
                account_id=args.account_id,
                name=f"OpenBao OIDC Public {key}",
                domain=domain,
                type="self_hosted",
                policies=[
                    cloudflare.ZeroTrustAccessApplicationPolicyArgs(
                        name="Public OIDC Discovery",
                        decision="bypass",
                        precedence=1,
                        includes=[cloudflare.ZeroTrustAccessApplicationPolicyIncludeArgs(everyone={})],
                    ),
                ],
                opts=cf_opts,
            )
            for key, domain in OPENBAO_OIDC_WELL_KNOWN_PATHS
        }

        self.dns_records: dict[str, cloudflare.DnsRecord] = {}
        active_dns_specs: list[DnsCutoverRecordSpec] = []
        if args.enable_dns_cutover:
            active_dns_specs.extend(CONTROL_PLANE_DNS_RECORDS)
        if args.enable_grafana_cutover:
            active_dns_specs.append(GRAFANA_DNS_RECORD)
        if args.enable_marina_cutover:
            active_dns_specs.extend(MARINA_DNS_RECORDS)

        for record_spec in active_dns_specs:
            self.dns_records[record_spec.hostname] = cloudflare.DnsRecord(
                f"dns-cname-{record_spec.resource_key}",
                zone_id=args.zone_id,
                name=record_spec.hostname,
                type="CNAME",
                content=args.traefik_target,
                ttl=1 if record_spec.proxied else 300,
                proxied=record_spec.proxied,
                opts=pulumi.ResourceOptions(parent=self, provider=provider, protect=True),
            )

        self.iris_aud: pulumi.Output[str] = self.iris_app.aud
        self.grafana_aud: pulumi.Output[str] = self.grafana_app.aud
        self.marina_aud: pulumi.Output[str] = self.marina_app.aud
        self.openbao_aud: pulumi.Output[str] = self.openbao_app.aud
        self.service_token_client_ids: dict[str, pulumi.Output[str]] = {
            token_name: token.client_id for token_name, token in self.service_tokens.items()
        }
        # Wrap client secrets as Pulumi secrets so previews and stack outputs redact them.
        self.service_token_client_secrets: dict[str, pulumi.Output[str]] = {
            token_name: pulumi.Output.secret(token.client_secret) for token_name, token in self.service_tokens.items()
        }

        self.register_outputs(
            {
                "irisAccessAud": self.iris_aud,
                "grafanaAccessAud": self.grafana_aud,
                "marinaAccessAud": self.marina_aud,
                "openbaoAccessAud": self.openbao_aud,
                "serviceTokenClientIds": self.service_token_client_ids,
                "serviceTokenClientSecrets": self.service_token_client_secrets,
                "dnsCutoverEnabled": args.enable_dns_cutover,
                "grafanaCutoverEnabled": args.enable_grafana_cutover,
                "marinaCutoverEnabled": args.enable_marina_cutover,
                "dnsRecords": sorted(self.dns_records.keys()),
            }
        )
