# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CLI and Iris service entrypoint for the keyless web search and fetch gateways."""

import argparse
import asyncio
import base64
import contextlib
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.cluster.types import PROXY_TIMEOUT_METADATA_KEY, EndpointAccess
from rigging.secrets import get_secret

from marin.web.cache import CallerBudget
from marin.web.fetch import FetchConfig, WebFetcher
from marin.web.gateway import ServiceRole, create_app
from marin.web.search_service import SearchConfig, WebSearcher

logger = logging.getLogger(__name__)

DEFAULT_SEARXNG_PORT = 8080


def render_searxng_settings(*, port: int = DEFAULT_SEARXNG_PORT) -> str:
    """Render SearXNG settings.yml for the local keyless search backend."""
    key = secrets.token_hex(32)
    return f"""use_default_settings: true
general:
  debug: false
  instance_name: "Marin Keyless Search"
search:
  safe_search: 0
  autocomplete: ""
  default_lang: "all"
  formats:
    - html
    - json
server:
  port: {port}
  bind_address: "127.0.0.1"
  secret_key: "{key}"
  limiter: false
  public_instance: false
  image_proxy: false
outgoing:
  request_timeout: 20.0
  max_request_timeout: 25.0
  pool_connections: 64
  pool_maxsize: 32
  enable_http2: false
engines:
  - name: bing
    disabled: false
  - name: quark
    disabled: false
  - name: mwmbl
    disabled: false
  - name: wikipedia
    disabled: false
  - name: wikidata
    disabled: false
  - name: duckduckgo
    disabled: false
  - name: baidu
    disabled: false
  - name: sogou
    disabled: false
  - name: 360search
    disabled: false
  - name: mojeek
    disabled: false
  - name: google
    disabled: true
  - name: brave
    disabled: true
  - name: startpage
    disabled: true
  - name: qwant
    disabled: true
"""


def _prepare_searxng_rootfs(*, image: str, work_dir: Path) -> Path:
    """Pull and unpack a digest-pinned SearXNG OCI image via skopeo + umoci."""
    oci_dir = work_dir / "oci"
    bundle_dir = work_dir / "bundle"
    rootfs = bundle_dir / "rootfs"
    marker = work_dir / "image.txt"
    if rootfs.is_dir() and marker.is_file() and marker.read_text(encoding="utf-8").strip() == image:
        return rootfs

    shutil.rmtree(oci_dir, ignore_errors=True)
    shutil.rmtree(bundle_dir, ignore_errors=True)
    cmd = [
        "skopeo",
        "--insecure-policy",
        "copy",
        "--override-os",
        "linux",
        "--override-arch",
        "amd64",
    ]
    auth_file: Path | None = None
    if "cr.hf.co" in image:
        token = get_secret("HF_TOKEN")
        if token:
            auth_file = work_dir / "cr-hf-auth.json"
            creds = base64.b64encode(f"hf:{token}".encode()).decode()
            auth_file.write_text(json.dumps({"auths": {"cr.hf.co": {"auth": creds}}}), encoding="utf-8")
            os.chmod(auth_file, 0o600)
            cmd.extend(["--src-authfile", str(auth_file)])
    cmd.extend([f"docker://{image}", f"oci:{oci_dir}:pinned"])
    logger.info("Pulling pinned SearXNG image %s via skopeo", image)
    try:
        subprocess.run(cmd, check=True)
    finally:
        if auth_file is not None and auth_file.exists():
            auth_file.unlink()
    logger.info("Unpacking SearXNG OCI bundle into %s", bundle_dir)
    unpack_cmd = ["umoci", "unpack", "--image", f"{oci_dir}:pinned", str(bundle_dir)]
    if os.geteuid() != 0:
        unpack_cmd.insert(2, "--rootless")
    subprocess.run(unpack_cmd, check=True)
    marker.write_text(image, encoding="utf-8")
    return rootfs


@contextlib.contextmanager
def managed_searxng(*, port: int, work_dir: Path, image: str | None = None) -> Iterator[subprocess.Popen[bytes]]:
    """Start local SearXNG (native or unpacked OCI image in bwrap) and wait for readiness."""
    work_dir.mkdir(parents=True, exist_ok=True)
    settings_content = render_searxng_settings(port=port)

    if image:
        rootfs = _prepare_searxng_rootfs(image=image, work_dir=work_dir)
        settings_path = rootfs / "etc" / "searxng" / "settings.yml"
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(settings_content, encoding="utf-8")
        if Path("/etc/resolv.conf").exists():
            shutil.copy2("/etc/resolv.conf", rootfs / "etc" / "resolv.conf")
        venv_py = "/usr/local/searxng/.venv/bin/python"
        # Use lexists because the venv symlink resolves inside the bwrap rootfs, not on the host.
        if not os.path.lexists(rootfs / venv_py.lstrip("/")):
            venv_py = "/usr/bin/python3"
        cmd = [
            "bwrap",
            "--bind",
            str(rootfs),
            "/",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--share-net",
            "--setenv",
            "SEARXNG_SETTINGS_PATH",
            "/etc/searxng/settings.yml",
            "--setenv",
            "VIRTUAL_ENV",
            "/usr/local/searxng/.venv",
            "--setenv",
            "PYTHONPATH",
            "/usr/local/searxng",
            "--setenv",
            "PATH",
            "/usr/local/searxng/.venv/bin:/usr/local/bin:/usr/bin:/bin",
            venv_py,
            "-m",
            "searx.webapp",
        ]
        env = None
        logger.info("Starting SearXNG in bwrap on 127.0.0.1:%d from %s", port, image)
    else:
        settings_path = work_dir / "settings.yml"
        settings_path.write_text(settings_content, encoding="utf-8")
        searx_python = Path("/usr/local/searxng/.venv/bin/python")
        python_bin = str(searx_python) if searx_python.exists() else sys.executable
        env = {
            **os.environ,
            "SEARXNG_SETTINGS_PATH": str(settings_path),
            "PYTHONPATH": (
                "/usr/local/searxng" + (f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else "")
            ),
        }
        cmd = [python_bin, "-m", "searx.webapp"]
        logger.info("Starting SearXNG on 127.0.0.1:%d using %s", port, python_bin)

    proc = subprocess.Popen(cmd, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(timeout=3.0, trust_env=False) as client:
            for _ in range(90):
                if proc.poll() is not None:
                    raise RuntimeError(f"SearXNG exited early with code {proc.returncode}")
                try:
                    resp = client.get(f"{url}/healthz")
                    if resp.status_code < 500:
                        logger.info("SearXNG ready on %s (status=%d)", url, resp.status_code)
                        break
                except httpx.HTTPError:
                    try:
                        resp = client.get(f"{url}/")
                        if resp.status_code < 500:
                            logger.info("SearXNG ready on %s (root status=%d)", url, resp.status_code)
                            break
                    except httpx.HTTPError:
                        pass
                time.sleep(0.5)
            else:
                raise RuntimeError("SearXNG did not become ready within 45s")
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def _default_cache_dir() -> Path:
    nvme = Path("/mnt/local/keyless-web-search")
    try:
        nvme.mkdir(parents=True, exist_ok=True)
        return nvme
    except OSError as exc:
        logger.warning("NVMe cache dir %s unavailable (%s); falling back to /tmp/keyless-web-search", nvme, exc)
        fallback = Path("/tmp/keyless-web-search")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _bind_socket(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(128)
    return sock


@contextlib.contextmanager
def _maybe_register_iris_endpoint(
    endpoint_name: str | None,
    *,
    role: ServiceRole,
    bound_port: int,
    proxy_timeout_seconds: int = 180,
) -> Iterator[None]:
    if not endpoint_name:
        yield
        return

    ctx = iris_ctx()
    info = get_job_info()
    if info is None:
        raise RuntimeError("--register-endpoint requires running inside an Iris task")
    address = f"http://{info.advertise_host}:{bound_port}"
    metadata = {
        "role": role.value,
        PROXY_TIMEOUT_METADATA_KEY: str(proxy_timeout_seconds),
    }
    with ctx.registry.registered(
        endpoint_name,
        address,
        metadata,
        access=EndpointAccess.ENDPOINT_ACCESS_LINK,
    ):
        logger.info("Registered Iris endpoint name=%s address=%s role=%s", endpoint_name, address, role.value)
        yield


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Marin keyless web search / fetch HTTP gateway.")
    parser.add_argument("--role", type=ServiceRole, choices=list(ServiceRole), required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--searxng-url", default=f"http://127.0.0.1:{DEFAULT_SEARXNG_PORT}")
    parser.add_argument("--searxng-port", type=int, default=DEFAULT_SEARXNG_PORT)
    parser.add_argument("--start-searxng", action="store_true")
    parser.add_argument(
        "--searxng-image",
        default=None,
        help="Optional digest-pinned OCI image (e.g. cr.hf.co/open-athena/searxng-keyless@sha256:...) to run in bwrap.",
    )
    parser.add_argument("--register-endpoint", default=None, help="Iris endpoint name (e.g. /websearch or /webfetch).")
    parser.add_argument("--enable-caller-budgets", action="store_true")
    parser.add_argument("--search-budget-per-hour", type=int, default=60)
    parser.add_argument("--fetch-budget-per-hour", type=int, default=120)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    cache_dir: Path = args.cache_dir or _default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    searxng_url = f"http://127.0.0.1:{args.searxng_port}" if args.start_searxng else args.searxng_url

    searcher: WebSearcher | None = None
    fetcher: WebFetcher | None = None
    if args.role in {ServiceRole.SEARCH, ServiceRole.BOTH}:
        searcher = WebSearcher(
            SearchConfig(
                searxng_url=searxng_url,
                cache_path=cache_dir / "search_cache.sqlite",
                health_db_path=cache_dir / "engine_health.sqlite",
            )
        )
    if args.role in {ServiceRole.FETCH, ServiceRole.BOTH}:
        fetcher = WebFetcher(
            FetchConfig(
                cache_path=cache_dir / "fetch_cache.sqlite",
            )
        )

    search_budget = CallerBudget(args.search_budget_per_hour) if args.enable_caller_budgets else None
    fetch_budget = CallerBudget(args.fetch_budget_per_hour) if args.enable_caller_budgets else None

    app = create_app(
        role=args.role,
        searcher=searcher,
        fetcher=fetcher,
        search_budget=search_budget,
        fetch_budget=fetch_budget,
    )

    with contextlib.ExitStack() as stack:
        if args.start_searxng and args.role in {ServiceRole.SEARCH, ServiceRole.BOTH}:
            stack.enter_context(
                managed_searxng(port=args.searxng_port, work_dir=cache_dir / "searxng", image=args.searxng_image)
            )

        sock = _bind_socket(args.host, args.port)
        stack.callback(sock.close)
        bound_port = sock.getsockname()[1]
        stack.enter_context(_maybe_register_iris_endpoint(args.register_endpoint, role=args.role, bound_port=bound_port))

        config = uvicorn.Config(app, log_level="info", access_log=False)
        server = uvicorn.Server(config)

        def _handle_signal(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d; shutting down gateway", signum)
            server.should_exit = True

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        try:
            asyncio.run(server.serve(sockets=[sock]))
        finally:

            async def _cleanup() -> None:
                if searcher is not None:
                    await searcher.aclose()
                if fetcher is not None:
                    await fetcher.aclose()

            asyncio.run(_cleanup())


if __name__ == "__main__":
    main()
