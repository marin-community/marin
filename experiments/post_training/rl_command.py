# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import traceback
from urllib.parse import urlencode

import click
from finestore.rl.rl_progress import Verdict
from finestore.rl.run_records import AttemptRecord
from iris.cluster.types import gh_issue_url
from marin.rl.skyrl import SkyRLReceiptLookupError
from marin.rl.skyrl_records import RecordedLaunch
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.redaction import REDACTED_VALUE, is_sensitive_key_name, redact_string, redact_value

from experiments.post_training.rl_compose import utc_millis
from experiments.post_training.rl_measurements import InvalidComparison

EXIT_CODES = {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.INVALID: 2, None: 3}
REFUSAL_EXIT_CODE = 4
GRAFANA_URL = "https://grafana.oa.dev/d/marin-rl-runs/rl-post-training"

ISSUE_REPOSITORY = "marin-community/marin"
ISSUE_URL_PREFIX = f"https://github.com/{ISSUE_REPOSITORY}/issues/"


def issue_number(_context: click.Context, _param: click.Parameter, value: str | None) -> int | None:
    """Parse a Marin issue reference as the issue number stored by RL."""
    if value is None:
        return None
    try:
        url = gh_issue_url(f"{ISSUE_REPOSITORY}#{int(value)}" if value.isdecimal() else value)
    except ValueError:
        raise click.BadParameter(
            f"{value!r} is not an issue: use its number, {ISSUE_REPOSITORY}#<n> or {ISSUE_URL_PREFIX}<n>"
        ) from None
    if not url.startswith(ISSUE_URL_PREFIX):
        raise click.BadParameter(
            f"{value!r} is not in {ISSUE_REPOSITORY}. Run records store issue numbers from that repository."
        )
    return int(url.removeprefix(ISSUE_URL_PREFIX))


def visible_setting(text: str) -> str:
    """Render an authored setting for publication without credential values."""
    key, _, value = text.partition("=")
    if is_sensitive_key_name(key):
        return f"{key}={REDACTED_VALUE}"
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return f"{key}={redact_string(value)}"
    redacted = redact_value(parsed)
    return f"{key}={json.dumps(redacted)}" if redacted != parsed else text


def grafana_url(
    run_id: str,
    cluster: str,
    training_type: str | None,
    started_at: str,
    finished_at: str | None = None,
    *,
    job_id: str | None = None,
) -> str:
    """Link a native run to its UTC submission or execution window."""
    query = urlencode(
        {
            "orgId": 1,
            "timezone": "utc",
            "from": utc_millis(started_at),
            "to": utc_millis(finished_at) if finished_at else "now",
            "var-training_type": training_type or "sync",
            "var-cluster": cluster,
            "var-run": run_id,
            "var-job": job_id or "$__all",
            "var-execution": "$__all",
        },
        safe="$",
    )
    return f"{GRAFANA_URL}?{query}"


def attempt_grafana_url(receipt: AttemptRecord, launch: RecordedLaunch) -> str | None:
    result = receipt.native.result
    if result.started_at:
        return grafana_url(
            receipt.index_run_id,
            launch.cluster,
            launch.training_type,
            result.started_at,
            result.finished_at,
            job_id=result.iris_job_id,
        )
    return None


class RLCommand(click.Command):
    def make_context(self, *args, **kwargs):
        try:
            return super().make_context(*args, **kwargs)
        except click.UsageError as error:
            error.exit_code = REFUSAL_EXIT_CODE
            raise

    def invoke(self, context):
        try:
            configure_coreweave_s3()
            return super().invoke(context)
        except click.UsageError as error:
            error.exit_code = REFUSAL_EXIT_CODE
            raise
        except (InvalidComparison, SkyRLReceiptLookupError, FileNotFoundError) as error:
            click.echo(
                json.dumps(
                    {"preset": context.params["preset_name"], "verdict": Verdict.INVALID.value, "reason": str(error)}
                )
            )
            raise click.exceptions.Exit(REFUSAL_EXIT_CODE) from None
        except click.exceptions.Exit:
            raise
        except Exception:
            traceback.print_exc()
            raise click.exceptions.Exit(EXIT_CODES[None]) from None
