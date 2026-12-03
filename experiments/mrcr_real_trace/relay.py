"""Resolve the six pinned cw-rno2a GLM/DeepSeek relay endpoints through the Iris resolver (reviewed in launch-b5)."""
import os
import json
import urllib.request

RELAY_JOB_PATHS = [
    "/muchanem/glm53-relay-rno2a/glm-5.3",
    "/muchanem/glm53-relay-rno2a-b/glm-5.3",
    "/muchanem/glm53-relay-rno2a-c/glm-5.3",
    "/muchanem/glm53-relay-rno2a-d/glm-5.3",
    "/muchanem/glm53-relay-rno2a-f-20261027T0147Z/glm-5.3",
    "/muchanem/glm53-relay-rno2a-g-20261027T0414Z/glm-5.3",
]


def resolve_live_relay_urls() -> tuple[str, ...]:
    """Resolve pinned cw-rno2a relay endpoints via Iris resolver (never prints URLs)."""
    from iris.client.client import iris_ctx
    from iris.cluster.types import JobName

    ctx = iris_ctx()
    client = getattr(ctx, "client", None)
    if client is None:
        raise RuntimeError("Iris client context unavailable for relay resolution")
    urls: list[str] = []
    for endpoint_name in RELAY_JOB_PATHS:
        try:
            parts = endpoint_name.strip("/").split("/")
            job_str = "/" + "/".join(parts[:2])
            resolved = client.resolver_for_job(JobName.from_string(job_str)).resolve(parts[2])
            for ep in resolved.endpoints:
                base_url = ep.url.rstrip("/")
                addr = base_url if base_url.endswith("/v1") else f"{base_url}/v1"
                if addr not in urls:
                    urls.append(addr)
        except Exception:
            continue
    if not urls:
        raise RuntimeError("No live endpoints resolved from pinned RELAY_JOB_PATHS")
    print(f"Resolved {len(urls)} relay endpoints", flush=True)
    return tuple(urls)
