# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest
from click.testing import CliRunner
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from rigging import image_scan


def _docker_available() -> bool:
    result = subprocess.run(["docker", "info"], capture_output=True)
    return result.returncode == 0


def _generate_private_key_pem() -> bytes:
    return Ed25519PrivateKey.generate().private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _write_blob(layout: Path, content: bytes) -> str:
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    blob_path = layout / "blobs" / "sha256" / digest.split(":", 1)[1]
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(content)
    return digest


def _create_oci_layout(layout: Path, *, layer_files: dict[str, bytes], config_env: tuple[str, ...] = ()) -> None:
    config_doc = {"architecture": "amd64", "os": "linux", "config": {"Env": list(config_env)}}
    config_digest = _write_blob(layout, json.dumps(config_doc).encode())

    layer_buf = io.BytesIO()
    with tarfile.open(fileobj=layer_buf, mode="w") as tar:
        for rel_path, payload in layer_files.items():
            info = tarfile.TarInfo(rel_path)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    layer_digest = _write_blob(layout, layer_buf.getvalue())

    manifest = {
        "schemaVersion": 2,
        "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": config_digest},
        "layers": [{"mediaType": "application/vnd.oci.image.layer.v1.tar", "digest": layer_digest}],
    }
    manifest_digest = _write_blob(layout, json.dumps(manifest).encode())
    index = {"schemaVersion": 2, "manifests": [{"digest": manifest_digest}]}
    (layout / "index.json").write_text(json.dumps(index), encoding="utf-8")


@pytest.mark.timeout(120)
def test_cli_allow_path_suppresses_only_matching_layer_secret(tmp_path: Path) -> None:
    if not _docker_available():
        pytest.skip("docker daemon unavailable")
    key_pem = _generate_private_key_pem()
    runner = CliRunner()

    layer_layout = tmp_path / "layer-secret"
    _create_oci_layout(layer_layout, layer_files={"etc/ssl/private/ssl-cert-snakeoil.key": key_pem})

    unallowed = runner.invoke(image_scan.main, [str(layer_layout)])
    assert unallowed.exit_code != 0, unallowed.output

    allowed = runner.invoke(
        image_scan.main,
        ["--allow-path", r"^etc/ssl/private/ssl-cert-snakeoil\.key$", str(layer_layout)],
    )
    assert allowed.exit_code == 0, allowed.output

    config_layout = tmp_path / "config-secret"
    _create_oci_layout(
        config_layout,
        layer_files={"etc/hostname": b"postgres\n"},
        config_env=(f"PRIVATE_KEY={key_pem.decode()}",),
    )
    config_result = runner.invoke(image_scan.main, ["--allow-path", ".*", str(config_layout)])
    assert config_result.exit_code != 0, config_result.output
