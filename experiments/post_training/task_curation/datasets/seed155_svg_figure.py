# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score an SVG answer on the constraints its prompt states, then on what it draws.

The answer must carry one SVG element that ``rsvg-convert`` rasterizes on the configured canvas, must
not use a ``<text>`` element when the prompt forbids text, and must draw something: a document that
rasterizes to an empty canvas does not count. Those checks are preconditions. When they hold, the
rendered drawing goes to the pinned vision-language judge staged as ``/tests/judge.toml``, which says
whether the picture depicts the subject the prompt names and the details the prompt states.

Grading runs as a script in the agent's own machine, so it needs only ``rsvg-convert``, Pillow and the
standard library. The judge endpoint arrives as ``VERIFYIT_JUDGE_BASE_URL``, its key as
``VERIFYIT_JUDGE_API_KEY`` and its model as ``VERIFYIT_JUDGE_MODEL``; ``VERIFYIT_JUDGE_EXTRA_BODY``
adds request-body fields. A judge that cannot answer is an infrastructure failure, never a zero.

The answer file is the task's own declaration: the grader reads ``answer_path`` from
``VERIFY_TASK_CONFIG`` and treats a configuration that declares no absolute path as a malformed task.
"""

import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

from PIL import Image

SVG = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)
FENCED = re.compile(r"```(?:svg|xml|html)?\n(.*?)```", re.DOTALL)
INK_SIZE = 64
DEFAULT_MIN_INK = 0.02
CANVAS_TOLERANCE = 1.05
RENDER_TIMEOUT = 120
JUDGE_SPEC_PATH = Path("/tests/judge.toml")
JUDGE_IMAGE_SIZE = 640
JUDGE_DEFAULT_TOKENS = 2048
JUDGE_DEFAULT_TIMEOUT = 180.0
JUDGE_DEFAULT_ATTEMPTS = 3
JUDGE_DEFAULT_BUDGET = 600.0
JUDGE_DEFAULT_PARSE_ATTEMPTS = 2
RETRY_DELAY = 2.0
USER_AGENT = "MarinSvgJudge/1.0"
"""Cloudflare in front of the approved judge route rejects the standard-library default agent."""
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
BASE_URL_ENV = "VERIFYIT_JUDGE_BASE_URL"
API_KEY_ENV = "VERIFYIT_JUDGE_API_KEY"
MODEL_ENV = "VERIFYIT_JUDGE_MODEL"
EXTRA_BODY_ENV = "VERIFYIT_JUDGE_EXTRA_BODY"
VERDICT_PATTERN = re.compile(r"\b(PASS|FAIL)\b")
VERDICT_WINDOW = 200
"""Verdicts count only in the reply's closing window, so a verdict quoted mid-reasoning is not a grade."""
VERDICT_SCORES = {"PASS": 1.0, "FAIL": 0.0}
CANDIDATE_NOTE = "The attached image is the submission, rendered from the SVG file the model wrote."


class JudgeUnavailable(RuntimeError):
    """The pinned judge could not answer, so the attempt has no grade."""


class JudgeEndpoint:
    """The OpenAI-compatible judge endpoint a staged contract is served from."""

    def __init__(self, base_url: str, api_key: str, model: str, extra_body: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.extra_body = extra_body or {}


def extract(answer: str) -> str | None:
    """The answer's SVG element, from a fenced block first and the whole reply second."""
    for candidate in [*FENCED.findall(answer), answer]:
        found = SVG.search(candidate)
        if found:
            return found.group(0).strip()
    return None


def canvas(svg: str) -> tuple[float, float] | None:
    """The drawing's declared canvas, from ``width``/``height`` in user units or the ``viewBox``."""
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return None
    numbers = re.findall(r"-?\d+(?:\.\d+)?", root.get("viewBox", ""))
    if len(numbers) == 4:
        return float(numbers[2]), float(numbers[3])
    width = re.findall(r"-?\d+(?:\.\d+)?", root.get("width", ""))
    height = re.findall(r"-?\d+(?:\.\d+)?", root.get("height", ""))
    if width and height:
        return float(width[0]), float(height[0])
    return None


def render(svg: str, workdir: Path) -> bytes | None:
    """Rasterize an SVG with ``rsvg-convert``, or None when it does not render."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "figure.svg").write_text(svg)
    result = subprocess.run(
        ["rsvg-convert", "-o", "figure.png", "figure.svg"],
        cwd=workdir,
        capture_output=True,
        timeout=RENDER_TIMEOUT,
    )
    raster = workdir / "figure.png"
    if result.returncode != 0 or not raster.is_file():
        return None
    return raster.read_bytes()


def ink_fraction(raster: bytes) -> float:
    """The share of the downscaled canvas that the drawing paints at least half opaque."""
    with Image.open(io.BytesIO(raster)) as image:
        pixels = list(image.convert("RGBA").resize((INK_SIZE, INK_SIZE)).getdata())
    return sum(1 for pixel in pixels if pixel[3] >= 128) / len(pixels)


def evaluate(svg: str, raster: bytes, config: dict) -> tuple[float, dict]:
    """The answer's reward and detail, from its SVG text and the raster it produced."""
    if config.get("forbid_text") and re.search(r"<text\b", svg, re.IGNORECASE):
        return 0.0, {"reason": "text_in_drawing"}
    ink = ink_fraction(raster)
    threshold = float(config.get("min_ink", DEFAULT_MIN_INK))
    if ink < threshold:
        return 0.0, {"reason": "blank_drawing", "ink": round(ink, 4), "min_ink": threshold}
    return 1.0, {"reason": "drawing_present", "ink": round(ink, 4)}


class Precheck(NamedTuple):
    """The stated constraints' verdict and, when they all hold, the raster the judge reviews."""

    reward: float
    detail: dict
    raster: bytes | None


def precheck(answer: str, config: dict, workdir: Path) -> Precheck:
    """Score the answer on the constraints its prompt states."""
    svg = extract(answer)
    if svg is None:
        return Precheck(0.0, {"reason": "no_svg"}, None)
    declared = canvas(svg)
    if declared is None:
        return Precheck(0.0, {"reason": "no_canvas"}, None)
    expected = config.get("canvas")
    if expected and not all(abs(declared[index] - expected[index]) <= CANVAS_TOLERANCE for index in (0, 1)):
        return Precheck(0.0, {"reason": "wrong_canvas", "canvas": list(declared), "expected": expected}, None)
    raster = render(svg, workdir)
    if raster is None:
        return Precheck(0.0, {"reason": "does_not_render"}, None)
    reward, detail = evaluate(svg, raster, config)
    return Precheck(reward, detail, raster if reward == 1.0 else None)


def judge_image(raster: bytes) -> bytes:
    """The raster re-encoded as an opaque PNG no larger than the judge's image budget.

    SVG drawings are usually transparent, and a transparent field renders as nothing to a viewer, so the
    drawing is composited onto white before the judge sees it.
    """
    with Image.open(io.BytesIO(raster)) as image:
        picture = image.convert("RGBA")
        background = Image.new("RGBA", picture.size, (255, 255, 255, 255))
        flattened = Image.alpha_composite(background, picture).convert("RGB")
        flattened.thumbnail((JUDGE_IMAGE_SIZE, JUDGE_IMAGE_SIZE))
        buffer = io.BytesIO()
        flattened.save(buffer, format="PNG")
    return buffer.getvalue()


def judge_messages(contract: dict) -> tuple[str, str]:
    """The judge's system prompt and its user prompt for this task."""
    template = contract.get("prompt_template") or ""
    references = contract.get("references") or [""]
    prompt = template.format(question=contract.get("question") or "", reference=references[0], candidate=CANDIDATE_NOTE)
    return contract.get("system_prompt") or "", prompt


def judge_request(contract: dict, image: bytes, endpoint: JudgeEndpoint) -> dict:
    """One Chat Completions request that shows the judge the task and the rendered drawing."""
    system, prompt = judge_messages(contract)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{base64.b64encode(image).decode()}"},
                },
            ],
        }
    )
    sampling = contract.get("sampling") or {}
    payload = {
        "model": endpoint.model,
        "messages": messages,
        "max_tokens": int(contract.get("max_completion_tokens") or JUDGE_DEFAULT_TOKENS),
        **endpoint.extra_body,
    }
    if "temperature" in sampling:
        payload["temperature"] = float(sampling["temperature"])
    chat_template_kwargs = contract.get("chat_template_kwargs") or {}
    if chat_template_kwargs:
        # The contract types these as strings; a chat template reads "false" as true.
        payload["chat_template_kwargs"] = {
            key: {"true": True, "false": False}.get(str(value).lower(), value)
            for key, value in chat_template_kwargs.items()
        }
    return payload


def post_json(url: str, payload: dict, api_key: str, timeout: float) -> dict:
    """POST one JSON body and return the decoded reply, mapping HTTP failures to ``JudgeUnavailable``."""
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": USER_AGENT},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read()[:2000].decode("utf-8", "replace")
        raise JudgeUnavailable(f"judge returned HTTP {error.code}", {"status": error.code, "body": detail}) from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise JudgeUnavailable(f"judge transport failed: {error}") from error


def reply_text(reply: dict) -> str:
    """The assistant text of an OpenAI-compatible chat completion, before any reasoning it kept apart."""
    choices = reply.get("choices") or []
    if not choices:
        raise JudgeUnavailable("judge reply carried no choices", {"reply": str(reply)[:2000]})
    message = choices[0].get("message") or {}
    return str(message.get("content") or message.get("reasoning_content") or "")


def verdict_table(contract: dict) -> tuple[re.Pattern, dict[str, float]]:
    """The verdict patterns and label scores the staged contract declares.

    The contract is the pin, so a changed pattern or label changes grading without a code edit.
    """
    patterns = [re.compile(pattern) for pattern in contract.get("verdict_patterns") or []] or [VERDICT_PATTERN]
    scores = {str(label): float(score) for label, score in (contract.get("label_scores") or VERDICT_SCORES).items()}
    return re.compile("|".join(f"(?:{pattern.pattern})" for pattern in patterns), re.IGNORECASE), scores


def judge_verdict(contract: dict, raster: bytes, endpoint: JudgeEndpoint) -> dict:
    """Ask the pinned judge whether the drawing shows the requested subject; fail closed on no verdict."""
    image = judge_image(raster)
    payload = judge_request(contract, image, endpoint)
    pattern, scores = verdict_table(contract)
    timeout = float(contract.get("request_timeout") or JUDGE_DEFAULT_TIMEOUT)
    attempts = int(contract.get("transport_attempts") or JUDGE_DEFAULT_ATTEMPTS)
    parse_attempts = int(contract.get("parse_attempts") or JUDGE_DEFAULT_PARSE_ATTEMPTS)
    budget = float(contract.get("transport_budget") or JUDGE_DEFAULT_BUDGET)
    url = f"{endpoint.base_url}/chat/completions"
    started = time.monotonic()
    tried = 0
    text = ""
    while tried < parse_attempts:
        tried += 1
        reply: dict | None = None
        for attempt in range(1, attempts + 1):
            remaining = budget - (time.monotonic() - started)
            if remaining <= 0:
                raise JudgeUnavailable("judge transport budget exhausted", {"attempts": attempt - 1})
            try:
                reply = post_json(url, payload, endpoint.api_key, min(timeout, remaining))
                break
            except JudgeUnavailable as error:
                status = (error.args[1] if len(error.args) > 1 else {}).get("status")
                if (status is not None and status not in RETRYABLE_STATUSES) or attempt == attempts:
                    raise
                time.sleep(min(RETRY_DELAY * attempt, max(0.0, budget - (time.monotonic() - started))))
        text = reply_text(reply or {})
        matches = [label for match in pattern.finditer(text[-VERDICT_WINDOW:]) for label in match.groups() if label]
        if matches:
            label = matches[-1].upper()
            return {
                "label": label,
                "score": scores[label],
                "model": endpoint.model,
                "image_bytes": len(image),
                "reply": text[-2000:],
            }
    raise JudgeUnavailable("judge reply named no verdict", {"reply": text[-2000:]})


def score(
    answer: str,
    config: dict,
    workdir: Path,
    contract: dict | None = None,
    endpoint: JudgeEndpoint | None = None,
) -> tuple[float, dict]:
    """The answer's reward and the detail the verdict records."""
    checked = precheck(answer, config, workdir)
    if checked.raster is None or not contract or endpoint is None:
        return checked.reward, checked.detail
    verdict = judge_verdict(contract, checked.raster, endpoint)
    return verdict["score"], {**checked.detail, "reason": f"judge_{verdict['label'].lower()}", "judge": verdict}


def judge_contract() -> dict:
    """The staged judge contract, or an empty table when the task declares no judge."""
    if not JUDGE_SPEC_PATH.is_file():
        return {}
    return tomllib.loads(JUDGE_SPEC_PATH.read_text())


def judge_endpoint(contract: dict) -> JudgeEndpoint:
    """The connection the runtime supplies to a script judge's machine."""
    base_url = os.environ.get(BASE_URL_ENV, "").strip()
    model = str(contract.get("model") or os.environ.get(MODEL_ENV, "")).strip()
    if not base_url or not model:
        raise JudgeUnavailable(f"the judge endpoint needs {BASE_URL_ENV} and a model")
    extra_body = json.loads(os.environ.get(EXTRA_BODY_ENV) or "{}")
    return JudgeEndpoint(base_url, os.environ.get(API_KEY_ENV) or "unused", model, extra_body)


def answer_file(config: dict) -> Path:
    """The file the task declares as its answer.

    A config that declares none is a malformed task: the grader has no declared file to read, and
    inventing one would grade a path the prompt never named.
    """
    declared = config.get("answer_path")
    if not isinstance(declared, str) or not declared.startswith("/"):
        raise ValueError(f"the grader config declares no absolute answer_path, got {declared!r}")
    return Path(declared)


def main() -> None:
    """Read the grader's configuration and the declared answer, then write the reward on stdout."""
    config = json.loads(os.environ["VERIFY_TASK_CONFIG"])
    answer_path = answer_file(config)
    text = answer_path.read_text(errors="replace") if answer_path.is_file() else ""
    contract = judge_contract()
    endpoint = None
    if config.get("require_judge") and not contract:
        print(json.dumps({"reason": "judge_unavailable", "error": "the task requires a judge and none is staged"}))
        sys.exit(1)
    if contract or config.get("require_judge"):
        try:
            endpoint = judge_endpoint(contract)
        except JudgeUnavailable as error:
            print(json.dumps({"reason": "judge_unavailable", "error": str(error)}, sort_keys=True))
            sys.exit(1)
    with tempfile.TemporaryDirectory(prefix="svg-grade-") as scratch:
        try:
            reward, detail = score(text, config, Path(scratch), contract=contract, endpoint=endpoint)
        except JudgeUnavailable as error:
            detail = {
                "reason": "judge_unavailable",
                "error": str(error),
                **(error.args[1] if len(error.args) > 1 else {}),
            }
            print(json.dumps(detail, sort_keys=True))
            sys.exit(1)
    print(json.dumps(detail, sort_keys=True))
    print(f"{reward:.4f}")


if __name__ == "__main__":
    sys.exit(main())
