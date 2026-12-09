# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry the published private sampled charts forward when releasing the viewer."""

import json
import os
import subprocess
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import click
import requests
from marina.client import DEFAULT_MARINA_URL, applet_origin, bearer_token, marina_request, marina_token_provider

WEB = Path(__file__).resolve().parent
APP = WEB.parent
APPLET_ID = tomllib.loads((APP / "applet.toml").read_text())["applet_id"]
ASSETS = tuple(json.loads((WEB / "sampled-assets.json").read_text()))


def stage_charts(origin: str, versions: list[int], headers: dict[str, str], root: Path) -> None:
    for version in versions:
        source = f"{origin}/a/{APPLET_ID}/v/{version}/sampled/"
        response = requests.head(source + "index.html", headers=headers, timeout=30, allow_redirects=False)
        if response.status_code == 200:
            break
        if response.status_code != 404:
            raise click.ClickException(
                f"Could not check for charts in revision {version} (HTTP {response.status_code})."
            )
    else:
        raise click.ClickException("No retained revision contains the sampled charts.")

    def fetch_asset(name: str) -> None:
        response = requests.get(source + name, headers=headers, timeout=30, allow_redirects=False)
        if response.status_code != 200:
            raise click.ClickException(f"Could not read chart asset {name} from revision {version}.")
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(response.content)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch_asset, ASSETS))


@click.command()
@click.option("--release-branch", help="Release from a pushed integration branch.")
@click.option("--dry-run", is_flag=True, help="Verify the carried charts and build the package without publishing.")
def release(release_branch: str | None, dry_run: bool) -> None:
    """Build the viewer with the chart assets from a retained private release."""
    provider = marina_token_provider()
    details = marina_request(DEFAULT_MARINA_URL, "GET", f"/api/marina/applets/{APPLET_ID}", token_provider=provider)
    if not isinstance(details, dict) or details.get("mode") != "private":
        raise click.ClickException("The sampled charts require a private Mochi applet.")
    version = details["current_version"]
    origin = applet_origin(DEFAULT_MARINA_URL, details["authenticated_url"])
    versions = [version, *(revision["version"] for revision in details["versions"] if revision["version"] != version)]
    headers = {"Authorization": f"Bearer {bearer_token(provider)}"}

    with tempfile.TemporaryDirectory(prefix="mochi-sampled-charts-") as directory:
        stage_charts(origin, versions, headers, Path(directory))

        command = ["marina", "release", str(APP), "--base-version", str(version), "--mode", "private"]
        if release_branch:
            command.extend(("--release-branch", release_branch))
        if dry_run:
            command.append("--dry-run")
        subprocess.run(command, env=os.environ | {"MOCHI_SAMPLED_CHARTS_DIR": directory}, check=True)


if __name__ == "__main__":
    release()
