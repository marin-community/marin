# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `finelog.deploy.config`."""

import json
import textwrap
from pathlib import Path

import pytest
from finelog.deploy.config import (
    CidrAuthLayer,
    Deployment,
    FinelogConfig,
    ForwardingConfig,
    GcpDeployment,
    JwtAuthLayer,
    K8sCacheStorage,
    K8sDeployment,
    K8sIngress,
    K8sToleration,
    _bundled_config_dir,
    auth_policy_json,
    derive_endpoint_uri,
    load_finelog_config,
)


def _write_config(path: Path, body: str) -> None:
    path.write_text(textwrap.dedent(body))


def test_load_config_from_path(tmp_path: Path) -> None:
    cfg_path = tmp_path / "test.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-test
        port: 10001
        image: ghcr.io/test/finelog:latest
        remote_log_dir: gs://bucket/test
        deployment:
          gcp:
            project: my-proj
            zone: us-central1-a
        """,
    )
    cfg = load_finelog_config(str(cfg_path))
    assert cfg.name == "finelog-test"
    assert cfg.port == 10001
    assert cfg.image == "ghcr.io/test/finelog:latest"
    assert cfg.remote_log_dir == "gs://bucket/test"
    assert cfg.deployment.gcp is not None
    assert cfg.deployment.gcp.project == "my-proj"
    assert cfg.deployment.gcp.zone == "us-central1-a"
    assert cfg.deployment.gcp.machine_type == "n2-standard-4"  # default
    assert cfg.deployment.k8s is None


def test_load_config_from_repo_marin() -> None:
    cfg = load_finelog_config("marin")
    assert cfg.name == "finelog-marin"
    assert cfg.port == 10001
    assert cfg.image == "ghcr.io/marin-community/finelog:latest"
    assert cfg.remote_log_dir == "gs://marin-us-central2/finelog/marin"
    assert cfg.deployment.gcp is not None
    assert cfg.deployment.gcp.project == "hai-gcp-models"
    assert cfg.deployment.gcp.zone == "us-central1-a"


def test_load_config_missing_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Point the user-config dir at an empty tmpdir to keep the searched-paths
    # output deterministic and rule out accidental hits.
    monkeypatch.setattr("finelog.deploy.config.USER_CONFIG_DIR", tmp_path / "no-such-dir")
    with pytest.raises(FileNotFoundError) as exc:
        load_finelog_config("definitely-not-a-real-config-name-xyz")
    msg = str(exc.value)
    assert "definitely-not-a-real-config-name-xyz" in msg
    assert "searched" in msg


def test_load_config_neither_deployment_raises(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-bad
        port: 10001
        image: ghcr.io/test/finelog:latest
        deployment: {}
        """,
    )
    with pytest.raises(ValueError, match="exactly one of"):
        load_finelog_config(str(cfg_path))


def test_load_config_both_deployments_raises(tmp_path: Path) -> None:
    cfg_path = tmp_path / "both.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-both
        port: 10001
        image: ghcr.io/test/finelog:latest
        deployment:
          gcp:
            project: p
            zone: z
          k8s:
            namespace: ns
        """,
    )
    with pytest.raises(ValueError, match="exactly one of"):
        load_finelog_config(str(cfg_path))


def test_derive_endpoint_uri_gcp() -> None:
    cfg = FinelogConfig(
        name="finelog-x",
        port=10001,
        image="ghcr.io/x/finelog:latest",
        remote_log_dir="",
        deployment=Deployment(gcp=GcpDeployment(project="proj", zone="us-central1-a")),
    )
    uri, metadata = derive_endpoint_uri(cfg)
    assert uri == "gcp://finelog-x"
    assert metadata == {"project": "proj", "zone": "us-central1-a", "port": "10001"}


def test_derive_endpoint_uri_k8s() -> None:
    cfg = FinelogConfig(
        name="finelog-x",
        port=10001,
        image="ghcr.io/x/finelog:latest",
        remote_log_dir="",
        deployment=Deployment(k8s=K8sDeployment(namespace="iris")),
    )
    uri, metadata = derive_endpoint_uri(cfg)
    assert uri == "k8s://finelog-x.iris"
    assert metadata == {"port": "10001"}


def test_load_config_rejects_pvc_name_with_node_local_storage(tmp_path: Path) -> None:
    cfg_path = tmp_path / "node-local.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-node-local
        port: 10001
        image: ghcr.io/test/finelog:latest
        remote_log_dir: s3://bucket/test
        deployment:
          k8s:
            namespace: iris
            cache_storage: node-local
            storage_gb: 250
            cache_pvc_name: finelog-cache
        """,
    )

    with pytest.raises(ValueError, match="cache_pvc_name cannot be set with node-local cache storage"):
        load_finelog_config(str(cfg_path))


def test_auth_layers_serialize_to_finelog_policy_json(tmp_path: Path) -> None:
    """An ordered cidr+jwt `auth:` list serializes to the exact `FINELOG_AUTH_POLICY`
    JSON the finelog Rust server parses — order preserved, snake_case tags, and the
    per-cluster `public_keys` list (two entries model a rotation overlap)."""
    cfg_path = tmp_path / "authed.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-authed
        port: 10001
        image: ghcr.io/test/finelog:latest
        remote_log_dir: gs://bucket/x
        deployment:
          gcp:
            project: p
            zone: us-central1-a
        auth:
          - type: cidr
            cidrs: [10.0.0.0/8, "::1/128"]
          - type: jwt
            keys:
              - cluster: marin
                public_keys: [ed25519-pub-marin-current, ed25519-pub-marin-previous]
        """,
    )
    cfg = load_finelog_config(str(cfg_path))
    assert json.loads(auth_policy_json(cfg.auth)) == [
        {"type": "cidr", "cidrs": ["10.0.0.0/8", "::1/128"]},
        {
            "type": "jwt",
            "keys": [{"cluster": "marin", "public_keys": ["ed25519-pub-marin-current", "ed25519-pub-marin-previous"]}],
        },
    ]


def test_auth_unknown_layer_type_rejected(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-bad
        port: 10001
        image: ghcr.io/test/finelog:latest
        remote_log_dir: gs://bucket/x
        deployment:
          gcp:
            project: p
            zone: us-central1-a
        auth:
          - type: mtls
        """,
    )
    with pytest.raises(ValueError, match="unknown type 'mtls'"):
        load_finelog_config(str(cfg_path))


# -- forwarding ----------------------------------------------------------------

_FORWARDING_YAML = """
    name: finelog-cw
    port: 10001
    image: ghcr.io/test/finelog:latest
    remote_log_dir: s3://bucket/x
    deployment:
      k8s:
        namespace: iris
    forwarding:
      target: https://finelog.oa.dev
      cluster: cw-rno2a
      signing_key: gcp-secret://projects/p/secrets/s/versions/1
    """


def test_load_config_parses_forwarding(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cw.yaml"
    _write_config(cfg_path, _FORWARDING_YAML)
    forwarding = load_finelog_config(str(cfg_path)).forwarding
    assert forwarding is not None
    assert forwarding.target == "https://finelog.oa.dev"
    assert forwarding.cluster == "cw-rno2a"
    # The reference, not the key: a config file holds no secret material.
    assert forwarding.signing_key == ("gcp-secret://projects/p/secrets/s/versions/1",)


def test_forwarding_env_json_omits_the_signing_key(tmp_path: Path) -> None:
    """`FINELOG_FORWARDING` inlines into a plaintext manifest, so it must carry only the
    hub's address and this sender's cluster — never the credential that reaches it."""
    cfg_path = tmp_path / "cw.yaml"
    _write_config(cfg_path, _FORWARDING_YAML)
    forwarding = load_finelog_config(str(cfg_path)).forwarding
    assert forwarding is not None
    assert json.loads(forwarding.to_env_json()) == {
        "target": "https://finelog.oa.dev",
        "cluster": "cw-rno2a",
    }


def test_forwarding_without_a_signing_key_is_rejected(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cw.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-cw
        port: 10001
        image: ghcr.io/test/finelog:latest
        remote_log_dir: s3://bucket/x
        deployment:
          k8s:
            namespace: iris
        forwarding:
          target: https://finelog.oa.dev
          cluster: cw-rno2a
        """,
    )
    with pytest.raises(ValueError, match="forwarding is missing signing_key"):
        load_finelog_config(str(cfg_path))


def test_forwarding_target_must_be_https() -> None:
    """The bearer is a hub credential; plaintext http would ship it in the clear."""
    with pytest.raises(ValueError, match="must be an https:// url"):
        ForwardingConfig(target="http://finelog.oa.dev", cluster="cw", signing_key=("env:K",))


def test_forwarding_cluster_must_be_named() -> None:
    """The hub records rows under the cluster this sender's key authenticates. An empty
    name would make every sender's rows indistinguishable from the hub's own."""
    with pytest.raises(ValueError, match="must name the origin cluster"):
        ForwardingConfig(target="https://finelog.oa.dev", cluster="", signing_key=("env:K",))


def test_a_forwarding_server_must_stamp_under_its_forwarding_cluster(tmp_path: Path) -> None:
    """The forwarder ships rows that carry its own name. A server stamping local rows
    with any other name would make them look forwarded, so they would never leave."""
    cfg_path = tmp_path / "finelog-cw.yaml"
    cfg_path.write_text(textwrap.dedent(_FORWARDING_YAML) + "cluster: cw-other\n")
    with pytest.raises(ValueError, match=r"differs from forwarding\.cluster"):
        load_finelog_config(str(cfg_path))


@pytest.mark.parametrize("value", ["123", "Cw_Rno2a"])
def test_load_config_rejects_a_malformed_local_cluster(tmp_path: Path, value: str) -> None:
    """An unquoted number loads as an int and must get the same error as a bad name."""
    cfg_path = tmp_path / "finelog-cw.yaml"
    cfg_path.write_text(textwrap.dedent(_FORWARDING_YAML) + f"cluster: {value}\n")
    with pytest.raises(ValueError, match="cluster must match"):
        load_finelog_config(str(cfg_path))


def test_load_config_parses_the_local_cluster(tmp_path: Path) -> None:
    cfg_path = tmp_path / "finelog-cw.yaml"
    cfg_path.write_text(textwrap.dedent(_FORWARDING_YAML) + "cluster: cw-rno2a\n")
    assert load_finelog_config(str(cfg_path)).cluster == "cw-rno2a"


def _bundled_configs() -> dict[str, FinelogConfig]:
    """Every config shipped in `lib/finelog/config/`, keyed by name.

    Discovered rather than listed, so a config added without a matching hub entry fails
    the checks below instead of being silently skipped.
    """
    names = sorted(p.stem for p in _bundled_config_dir().glob("*.yaml"))
    assert names, "no bundled finelog configs found"
    return {name: load_finelog_config(name) for name in names}


def test_every_bundled_sender_names_a_cluster_some_bundled_hub_trusts() -> None:
    """A sender whose cluster appears in no hub's `jwt` layer can never authenticate.

    The hub stamps each row with the cluster its trusted key maps to, and rejects a push
    naming any other, so `forwarding.cluster` here and `keys[].cluster` there must agree
    exactly — a typo is a silent, total forwarding outage. This pairs the two by name
    across the bundled configs; it cannot check that the key halves match (the private
    half lives in Secret Manager) nor that the sender points at that particular hub.
    """
    configs = _bundled_configs()
    trusted = {
        entry.cluster
        for cfg in configs.values()
        for layer in cfg.auth
        if isinstance(layer, JwtAuthLayer)
        for entry in layer.keys
    }
    senders = {name: cfg.forwarding.cluster for name, cfg in configs.items() if cfg.forwarding}
    assert senders, "expected at least one bundled config to forward"
    for name, cluster in senders.items():
        assert cluster in trusted, f"{name}: forwards as {cluster!r}, which no bundled hub's jwt layer trusts"


def test_bundled_forwarding_configs_use_node_local_k8s_storage() -> None:
    """Keep every regional forwarder's best-effort buffer on node-local storage."""
    for name, cfg in _bundled_configs().items():
        if cfg.forwarding is not None:
            assert cfg.deployment.k8s is not None, f"{name}: forwards but deploys on gcp"
            assert (
                cfg.deployment.k8s.cache_storage is K8sCacheStorage.NODE_LOCAL
            ), f"{name}: forwarding cache uses shared persistent storage"


def test_marin_cw_hub_loads_with_jwt_and_loopback_cidr_and_hub_k8s_knobs() -> None:
    """The CoreWeave hub config parses k8s placement, VSO secrets, and ingress, and
    pairs per-cluster JWT keys with loopback-only CIDR auth."""
    cfg = load_finelog_config("marin-cw")
    k8s = cfg.deployment.k8s
    assert k8s is not None
    assert k8s.cache_storage is K8sCacheStorage.NODE_LOCAL
    assert dict(k8s.node_selector) == {"marin.oa.dev/control-plane": "true"}
    assert k8s.tolerations == (
        K8sToleration(
            key="marin.oa.dev/control-plane",
            operator="Equal",
            value="true",
            effect="NoSchedule",
        ),
    )
    assert k8s.secrets_volume_secret_name == "finelog-hub-secrets"
    assert k8s.ingress == K8sIngress(
        host="finelog.oa.dev",
        ingress_class="traefik",
        cluster_issuer="letsencrypt-http01-prod",
        tls_secret="finelog-hub-tls",
        allow_source_ranges=("192.112.160.0/20", "166.19.0.0/16", "10.0.0.0/8"),
    )

    cidr_layers = [layer for layer in cfg.auth if isinstance(layer, CidrAuthLayer)]
    assert [layer.cidrs for layer in cidr_layers] == [("127.0.0.1/32", "::1/128")]
    jwt_clusters = {entry.cluster for layer in cfg.auth if isinstance(layer, JwtAuthLayer) for entry in layer.keys}
    assert jwt_clusters >= {"marin", "cw-rno2a", "cw-us-east-02a", "cw-us-east-08a"}


def test_forwarding_signing_key_list_preserves_resolution_order(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cw-list.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-cw
        port: 10001
        image: ghcr.io/test/finelog:latest
        remote_log_dir: s3://bucket/x
        deployment:
          k8s:
            namespace: iris
        forwarding:
          target: https://finelog.oa.dev
          cluster: cw-rno2a
          signing_key:
            - file:/run/rigging/secrets/FINELOG_SIGNING_KEY
            - gcp-secret://projects/p/secrets/s/versions/1
        """,
    )
    forwarding = load_finelog_config(str(cfg_path)).forwarding
    assert forwarding is not None
    assert forwarding.signing_key == (
        "file:/run/rigging/secrets/FINELOG_SIGNING_KEY",
        "gcp-secret://projects/p/secrets/s/versions/1",
    )


def test_k8s_ingress_rejects_malformed_source_range(tmp_path: Path) -> None:
    cfg_path = tmp_path / "bad-ingress.yaml"
    _write_config(
        cfg_path,
        """
        name: finelog-hub
        port: 10001
        image: ghcr.io/test/finelog:latest
        remote_log_dir: s3://bucket/x
        deployment:
          k8s:
            namespace: finelog-hub
            ingress:
              host: finelog.oa.dev
              allow_source_ranges: [not-a-cidr]
        """,
    )
    with pytest.raises(ValueError, match="does not appear to be"):
        load_finelog_config(str(cfg_path))
