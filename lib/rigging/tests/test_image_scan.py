# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import subprocess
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


def _extract_volume_host_path(cmd: list[str], container_mount: str) -> Path:
    for index, arg in enumerate(cmd):
        if arg == "--volume":
            host_path, mount_path, *_ = cmd[index + 1].split(":")
            if mount_path == container_mount:
                return Path(host_path)
    raise AssertionError(f"Missing volume mount for {container_mount} in {cmd}")


def test_cli_allow_path_writes_trivy_allow_rule_only_for_layers(tmp_path: Path, monkeypatch) -> None:
    layout = tmp_path / "oci"
    _create_minimal_oci_layout(layout)

    scanned_allow_rules: dict[str, list[str]] = {}

    def fake_subprocess_run(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
        scan_dir = _extract_volume_host_path(cmd, image_scan.SCAN_MOUNT)
        secret_config_path = _extract_volume_host_path(cmd, image_scan.SECRET_CONFIG_MOUNT)
        trivy_config = yaml.safe_load(secret_config_path.read_text(encoding="utf-8"))
        paths = [rule["path"] for rule in trivy_config["allow-rules"]]
        if (scan_dir / image_scan.IMAGE_CONFIG_FILENAME).is_file():
            scanned_allow_rules["config"] = paths
        elif (scan_dir / "etc/ssl/private/ssl-cert-snakeoil.key").is_file():
            scanned_allow_rules["layer"] = paths
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)

    pattern = r"^etc/ssl/private/ssl-cert-snakeoil\.key$"
    result = CliRunner().invoke(image_scan.main, ["--allow-path", pattern, str(layout)])
    assert result.exit_code == 0, result.output
    assert set(scanned_allow_rules) == {"config", "layer"}
    assert pattern not in scanned_allow_rules["config"]
    assert pattern in scanned_allow_rules["layer"]
