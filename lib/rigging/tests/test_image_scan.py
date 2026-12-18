# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import tarfile
from pathlib import Path

import yaml
from click.testing import CliRunner
from rigging import image_scan


def _write_blob(layout: Path, content: bytes) -> str:
    digest = f"sha256:{hashlib.sha256(content).hexdigest()}"
    blob_path = layout / "blobs" / "sha256" / digest.split(":", 1)[1]
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(content)
    return digest


def _create_minimal_oci_layout(layout: Path) -> None:
    config_digest = _write_blob(layout, json.dumps({"architecture": "amd64", "os": "linux"}).encode())

    layer_buf = io.BytesIO()
    with tarfile.open(fileobj=layer_buf, mode="w") as tar:
        payload = b"dummy-key"
        info = tarfile.TarInfo("etc/ssl/private/ssl-cert-snakeoil.key")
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


def test_cli_allow_path_applies_to_layers_not_image_config(tmp_path: Path, monkeypatch) -> None:
    layout = tmp_path / "oci"
    _create_minimal_oci_layout(layout)

    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_run_trivy(_mount_source: Path, _target_args: list[str], description: str, allowed_paths) -> None:
        calls.append((description, tuple(allowed_paths)))

    monkeypatch.setattr(image_scan, "_run_trivy", fake_run_trivy)

    pattern = r"^etc/ssl/private/ssl-cert-snakeoil\.key$"
    result = CliRunner().invoke(image_scan.main, ["--allow-path", pattern, str(layout)])
    assert result.exit_code == 0, result.output
    assert len(calls) == 2

    config_desc, config_allowed = calls[0]
    layer_desc, layer_allowed = calls[1]
    assert "configuration" in config_desc
    assert config_allowed == ()
    assert "layer sha256:" in layer_desc
    assert layer_allowed == (pattern,)

    parsed = yaml.safe_load(image_scan._secret_config(layer_allowed))
    assert [rule["path"] for rule in parsed["allow-rules"]] == [image_scan.INSTALLED_PACKAGE_PATHS, pattern]
