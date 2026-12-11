"""Re-grade the judge-failed attempts of one finished chat eval by resuming its result root. Serves no model.

The evaluation library is the unmodified code of the source run, so the corpus, prompts, graders, parsing and judge
route are those of the first grading. A resume retries only the attempts whose final outcome is an infrastructure
error, and reuses each one's stored model response when its grader, not the model, failed. Graded attempts are kept.

- The solver endpoint is a loopback stub that refuses every request with HTTP 400; the run fails if it saw one.
- All judge calls go through a loopback proxy that adds the real key. It accepts only the judge model and provider
  route stored in the run's config, sends that route upstream, and turns any reply served by another provider into a
  502. Script graders in sandboxes share this host's loopback, so the proxy covers them too. Graders see a random
  token, never the key.

Canary mode tests the same path on a new scratch root and never writes to the source: it seeds a run with the
source's stored answers for --rows judge-failed rows while the judge answers HTTP 402, then resumes it.

Usage: regrade_resume.py --root <results root> [--canary <scratch root> --rows N] [--receipt FILE]
The judge key is the secret OPENROUTER_API_KEY.
"""

import argparse
import asyncio
import collections
import json
import logging
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
from finestore.reader import ReadView
from marin.evaluation.task_worker import execute
from marin.rollouts.evaluation import RUN_OBJECT, EvaluationInfrastructureError, EvaluationRunConfig, _latest_attempts
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import require_secret
from verifyit.modes.grade_judge import JudgeConnection

UPSTREAM = "https://openrouter.ai/api/v1/chat/completions"
# OpenRouter's provider slug for routing and the name it reports for the serving provider.
SERVED_BY = {"crusoe": "Crusoe", "together": "Together"}
JUDGE_TIMEOUT = 1200.0
MAX_PASSES = 5
PASS_WAIT = 60.0


class JudgeProxy:
    """A loopback server that pins judge requests to the run's own route and refuses solver requests."""

    def __init__(self, api_key: str, model: str, route: dict):
        (slug,) = route["only"]
        assert route == {"only": [slug], "allow_fallbacks": False}, route
        self.model, self.route, self.served_by = model, route, SERVED_BY[slug]
        self.token = secrets.token_hex(16)
        self.counts: collections.Counter[str] = collections.Counter()
        self._lock = threading.Lock()
        self._client = httpx.Client(timeout=JUDGE_TIMEOUT, trust_env=False)
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def reply(self, status: int, body: bytes, retry_after: str | None = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if retry_after:
                    self.send_header("Retry-After", retry_after)
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path.startswith("/solver/"):
                    proxy.count("solver_requests_refused")
                    self.reply(400, b'{"error":{"message":"regrade serves no model"}}')
                elif self.path != "/judge/v1/chat/completions":
                    proxy.count("unknown_path")
                    self.reply(404, b'{"error":{"message":"unknown path"}}')
                elif self.headers.get("Authorization") != f"Bearer {proxy.token}":
                    proxy.count("bad_token")
                    self.reply(401, b'{"error":{"message":"bad token"}}')
                else:
                    self.reply(*proxy.judge(body, api_key))

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.base = f"http://127.0.0.1:{self._server.server_port}"

    def count(self, name: str) -> None:
        with self._lock:
            self.counts[name] += 1

    def judge(self, body: bytes, api_key: str) -> tuple[int, bytes, str | None]:
        request = json.loads(body)
        if request.get("model") != self.model or request.get("provider", self.route) != self.route:
            self.count("unexpected_judge_request")
            return 400, b'{"error":{"message":"unexpected judge request"}}', None
        try:
            response = self._client.post(
                UPSTREAM, json={**request, "provider": self.route}, headers={"Authorization": f"Bearer {api_key}"}
            )
        except httpx.HTTPError as error:
            self.count(f"transport_{type(error).__name__}")
            return 502, b'{"error":{"message":"judge transport failed"}}', None
        self.count(f"http_{response.status_code}")
        if response.status_code != 200:
            return response.status_code, response.content, response.headers.get("Retry-After")
        provider = response.json().get("provider")
        self.count(f"provider_{provider}")
        if provider != self.served_by:
            return 502, b'{"error":{"message":"judge reply from another provider"}}', None
        return 200, response.content, None

    def __enter__(self) -> "JudgeProxy":
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_) -> None:
        self._server.shutdown()
        self._client.close()


class PaymentRequiredProxy(JudgeProxy):
    """Answers every judge request with HTTP 402, as OpenRouter did when the account ran out of credits."""

    def judge(self, body: bytes, api_key: str) -> tuple[int, bytes, str | None]:
        self.count("forced_402")
        return 402, b'{"error":{"message":"Insufficient credits","code":402}}', None


def stored_run(root: str) -> tuple[tuple[str, ...], EvaluationRunConfig]:
    run = json.loads(ReadView(root).read_blob(RUN_OBJECT))
    return tuple(entry["root"] for entry in run["datasets"]), EvaluationRunConfig.model_validate(run["config"])


def final_attempts(root: str) -> dict[tuple[str, str], dict]:
    reader = ReadView(root)
    out = {}
    for attempt in _latest_attempts(reader).values():
        raw = json.loads(reader.read_blob(attempt.result_blob))
        out[(attempt.task_id, str(attempt.trial))] = {
            "outcome": str(attempt.outcome),
            "retry": int(attempt.retry),
            "result_blob": attempt.result_blob,
            "reused_retry": raw.get("reused_response_from_retry"),
            "reused_run": raw.get("reused_response_from_run"),
        }
    return out


def regrade(root: str, api_key: str) -> dict:
    configure_coreweave_s3()
    datasets, config = stored_run(root)
    assert config.judge is not None
    route = config.judge.extra_body["provider"]
    before = final_attempts(root)
    failed = sorted(key for key, attempt in before.items() if attempt["outcome"] == "infra_error")
    with JudgeProxy(api_key, config.judge.default_model, route) as proxy:
        judge = JudgeConnection(f"{proxy.base}/judge/v1", proxy.token)
        for remaining in reversed(range(MAX_PASSES)):
            try:
                asyncio.run(execute(datasets, root, config, f"{proxy.base}/solver/v1", "unused", judge))
                break
            except EvaluationInfrastructureError:
                if not remaining or proxy.counts["solver_requests_refused"]:
                    break
                time.sleep(PASS_WAIT)
    after = final_attempts(root)
    kept = [key for key in before if key not in failed]
    result = {
        "root": root,
        "judge_model": config.judge.default_model,
        "route": route,
        "proxy": dict(proxy.counts),
        "items": len(after),
        "failed_before": len(failed),
        "outcomes_after": dict(collections.Counter(attempt["outcome"] for attempt in after.values())),
        "regraded": sum(after[key]["outcome"] != "infra_error" for key in failed),
        "regraded_reusing_stored_answer": sum(after[key]["reused_retry"] is not None for key in failed),
        "others_unchanged": sum(after[key] == before[key] for key in kept),
        "others": len(kept),
    }
    result["ok"] = (
        after.keys() == before.keys()
        and result["regraded"] == result["regraded_reusing_stored_answer"] == len(failed) > 0
        and result["others_unchanged"] == len(kept)
        and not proxy.counts["solver_requests_refused"]
        and set(proxy.counts) <= {"http_200", "http_429", f"provider_{proxy.served_by}"}
    )
    return result


def seed_canary(source: str, scratch: str, rows: int) -> dict:
    """A new run on ``scratch`` holding ``rows`` judge-failed rows of ``source``, each ending in a judge failure."""
    configure_coreweave_s3()
    datasets, config = stored_run(source)
    attempts = _latest_attempts(ReadView(source)).values()
    failed_rows = sorted({attempt.source_row for attempt in attempts if str(attempt.outcome) == "infra_error"})
    config = config.model_copy(update={"source_rows": tuple(failed_rows[:rows])})
    with PaymentRequiredProxy("unused", config.judge.default_model, config.judge.extra_body["provider"]) as proxy:
        judge = JudgeConnection(f"{proxy.base}/judge/v1", proxy.token)
        try:
            asyncio.run(
                execute(datasets, scratch, config, f"{proxy.base}/solver/v1", "unused", judge, responses_from=source)
            )
        except EvaluationInfrastructureError:
            pass
    seeded = final_attempts(scratch)
    assert seeded and all(a["outcome"] == "infra_error" and a["reused_run"] for a in seeded.values()), seeded
    return {"source": source, "seed_proxy": dict(proxy.counts), "seeded": len(seeded)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--canary")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    key = require_secret("OPENROUTER_API_KEY")
    if args.canary:
        seed = seed_canary(args.root, args.canary, args.rows)
        result = {**regrade(args.canary, key), **seed}
    else:
        result = regrade(args.root, key)
    print("RESULT " + json.dumps(result, sort_keys=True))
    if args.receipt:
        args.receipt.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
