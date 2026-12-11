# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for CoreWeave federation DNS provisioning."""

from typing import Any

import pulumi
from iac.config import FederationDnsSpec
from iac.coreweave.dns import FederationDns, FederationDnsArgs
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks


class _RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs) -> tuple[str | None, dict[Any, Any]]:
        self.resources.append(args)
        return f"{args.name}-id", dict(args.inputs)

    def call(self, args: MockCallArgs) -> tuple[dict[Any, Any], list[tuple[str, str]] | None]:
        return {}, []


@pulumi.runtime.test
def test_federation_dns_uses_ambient_cloudflare_token_without_storing_api_token_in_state() -> pulumi.Output[None]:
    mocks = _RecordingMocks()
    pulumi.runtime.set_mocks(mocks, preview=False)

    component = FederationDns(
        "dns",
        FederationDnsArgs(
            spec=FederationDnsSpec(
                zone_id="zone-123",
                hostname="cw-us-east-02a.oa.dev",
                target="fed.cw-us-east-02a.coreweave.app",
            )
        ),
    )

    def _assert_resources(_: Any) -> None:
        providers = [r for r in mocks.resources if r.typ == "pulumi:providers:cloudflare"]
        assert len(providers) == 1
        assert "apiToken" not in providers[0].inputs
        assert "api_token" not in providers[0].inputs

        records = [r for r in mocks.resources if r.typ == "cloudflare:index/dnsRecord:DnsRecord"]
        assert len(records) == 1
        assert records[0].inputs["zoneId"] == "zone-123"
        assert records[0].inputs["name"] == "cw-us-east-02a.oa.dev"
        assert records[0].inputs["content"] == "fed.cw-us-east-02a.coreweave.app"
        assert records[0].inputs["type"] == "CNAME"
        assert records[0].inputs["proxied"] is False

    return component.record.id.apply(_assert_resources)
