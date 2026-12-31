# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Envoy configuration for the proxy between Cloudflare Access and one owner's Loom.

Loom trusts loopback callers as the owner, so this proxy decides who is the owner. It accepts a
request only with a token that Cloudflare Access signed for this owner's application. The signing
keys are public, so the proxy holds no secret.
"""

from typing import Any

ACCESS_TEAM_HOST = "openathena-ai-pages.cloudflareaccess.com"
# `LOOM_PROXY_PORT` in infra/control-plane/substrate.py lets Traefik connect to this port.
PROXY_PORT = 8080

_HTTP_FILTERS = "type.googleapis.com/envoy.extensions.filters.http"


def _cluster(name: str, host: str, port: int) -> dict[str, Any]:
    endpoint = {"address": {"socket_address": {"address": host, "port_value": port}}}
    return {
        "name": name,
        "type": "LOGICAL_DNS",
        # Pods cannot connect over IPv6, and Envoy prefers IPv6 addresses by default.
        "dns_lookup_family": "V4_ONLY",
        "connect_timeout": "5s",
        "load_assignment": {"cluster_name": name, "endpoints": [{"lb_endpoints": [{"endpoint": endpoint}]}]},
    }


def envoy_config(audience: str, loom_port: int) -> dict[str, Any]:
    """Return the Envoy bootstrap for one owner.

    Args:
        audience: AUD tag of the owner's Access application.
        loom_port: Loopback port where Loom listens.
    """
    jwt_filter = {
        "@type": f"{_HTTP_FILTERS}.jwt_authn.v3.JwtAuthentication",
        "providers": {
            "cloudflare_access": {
                "issuer": f"https://{ACCESS_TEAM_HOST}",
                "audiences": [audience],
                "from_headers": [{"name": "Cf-Access-Jwt-Assertion"}],
                "remote_jwks": {
                    "http_uri": {
                        "uri": f"https://{ACCESS_TEAM_HOST}/cdn-cgi/access/certs",
                        "cluster": "access_keys",
                        "timeout": "5s",
                    },
                    "cache_duration": "600s",
                },
            }
        },
        "rules": [{"match": {"prefix": "/"}, "requires": {"provider_name": "cloudflare_access"}}],
    }
    # Every Loom is on oa.dev, so browsers send the owner's Access cookie with requests from other
    # oa.dev pages. This filter rejects a write whose Origin is not this Loom.
    csrf_filter = {
        "@type": f"{_HTTP_FILTERS}.csrf.v3.CsrfPolicy",
        "filter_enabled": {"default_value": {"numerator": 100}},
    }
    router_filter = {"@type": f"{_HTTP_FILTERS}.router.v3.Router"}
    connection_manager = {
        "@type": "type.googleapis.com/envoy.extensions.filters.network.http_connection_manager.v3.HttpConnectionManager",
        "stat_prefix": "loom",
        # Terminals and event streams stay open without traffic.
        "stream_idle_timeout": "0s",
        "upgrade_configs": [{"upgrade_type": "websocket"}],
        "http_filters": [
            {"name": "envoy.filters.http.jwt_authn", "typed_config": jwt_filter},
            {"name": "envoy.filters.http.csrf", "typed_config": csrf_filter},
            {"name": "envoy.filters.http.router", "typed_config": router_filter},
        ],
        "route_config": {
            "virtual_hosts": [
                {
                    "name": "loom",
                    "domains": ["*"],
                    "routes": [{"match": {"prefix": "/"}, "route": {"cluster": "loom", "timeout": "0s"}}],
                }
            ]
        },
    }
    access_keys = {
        **_cluster("access_keys", ACCESS_TEAM_HOST, 443),
        "transport_socket": {
            "name": "envoy.transport_sockets.tls",
            "typed_config": {
                "@type": "type.googleapis.com/envoy.extensions.transport_sockets.tls.v3.UpstreamTlsContext",
                "sni": ACCESS_TEAM_HOST,
                "common_tls_context": {
                    "validation_context": {
                        "trusted_ca": {"filename": "/etc/ssl/certs/ca-certificates.crt"},
                        "match_typed_subject_alt_names": [{"san_type": "DNS", "matcher": {"exact": ACCESS_TEAM_HOST}}],
                    }
                },
            },
        },
    }
    return {
        "static_resources": {
            "listeners": [
                {
                    "name": "http",
                    "address": {"socket_address": {"address": "0.0.0.0", "port_value": PROXY_PORT}},
                    "filter_chains": [
                        {
                            "filters": [
                                {
                                    "name": "envoy.filters.network.http_connection_manager",
                                    "typed_config": connection_manager,
                                }
                            ]
                        }
                    ],
                }
            ],
            "clusters": [_cluster("loom", "127.0.0.1", loom_port), access_keys],
        }
    }
