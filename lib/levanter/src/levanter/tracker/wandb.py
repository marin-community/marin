# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import atexit
import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import typing
import warnings
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, TypedDict, Union

import fsspec
import jax
import numpy as np
import wandb
from draccus import field
from git import InvalidGitRepositoryError, NoSuchPathError, Repo
from rigging.provenance import Provenance
from rigging.secrets import get_secret

from levanter.tracker.background import maybe_wrap_background
from levanter.tracker.helpers import generate_pip_freeze, infer_experiment_git_root
from levanter.tracker.histogram import SummaryStats
from levanter.tracker.tracker import Tracker, TrackerConfig, artifact_size_bytes
from levanter.utils.multihost import multihost_allgather_sync

logger = logging.getLogger(__name__)

WandbRun: typing.TypeAlias = wandb.sdk.wandb_run.Run


_WANDB_ARTIFACT_NAME_MAX_LENGTH = 128
MAX_WANDB_ARTIFACT_BYTES = 20 * 1_000_000
_WANDB_INIT_ERROR_KEY = "error"
_WANDB_INIT_METADATA_KEY = "metadata"
_WANDB_INIT_PROCESS_INDEX_KEY = "process_index"
_WANDB_FORK_FROM_PATTERN = re.compile(r"(?P<run_id>[^?]+)\?_step=(?P<step>\d+)")


class _WandbInitStatus(TypedDict):
    process_index: int
    error: str | None
    metadata: dict[str, Any] | None


def _validate_wandb_artifact_size(artifact_path: str | os.PathLike[str], *, artifact_name: str | None = None) -> None:
    size = artifact_size_bytes(artifact_path)
    if size > MAX_WANDB_ARTIFACT_BYTES:
        display_name = artifact_name or os.path.basename(os.fspath(artifact_path)) or "artifact"
        raise ValueError(
            f"Refusing W&B artifact {display_name!r} at {artifact_path}: {size:,} bytes exceeds the "
            f"{MAX_WANDB_ARTIFACT_BYTES:,}-byte limit."
        )


def _teardown_wandb_service_bounded(timeout: float) -> None:
    """Tear down the wandb-core service without letting it block the JAX shutdown barrier.

    wandb starts a wandb-core service subprocess and registers its own atexit hook to
    join it, but every wait on that service is hard-coded unbounded: ``run.finish()``
    -> ``_atexit_cleanup`` uses ``wait_or(timeout=None)`` and the service-teardown hook
    ends in a bare ``subprocess.wait()`` (wandb 0.26.0 exposes no timeout for either).
    When the service wedges on a stuck upload those joins never return, which on a
    multi-slice run holds the primary slice past the JAX distributed shutdown-barrier
    deadline and SIGABRTs the whole job.

    We run the public ``wandb.teardown()`` on a daemon watchdog thread and wait up to
    ``timeout``. ``teardown()`` unregisters wandb's own atexit hook before it blocks, so
    once it has started the main thread will not get stuck on wandb at interpreter exit
    even if the upload is wedged. On timeout we abandon the watchdog thread — the same
    thing :meth:`BackgroundTracker.finish` already does with its worker — and let the
    process teardown reap the orphaned service. Metrics are mirrored to finelog, so
    dropping the wandb upload tail is acceptable.
    """
    done = threading.Event()

    def _run() -> None:
        try:
            wandb.teardown()
        except Exception:
            logger.exception("wandb.teardown() raised during bounded service teardown.")
        finally:
            done.set()

    threading.Thread(target=_run, name="wandb-service-teardown", daemon=True).start()

    if not done.wait(timeout):
        logger.warning(
            "wandb-core service did not tear down within %.1fs; abandoning it so the JAX shutdown "
            "barrier is not blocked (wandb upload tail dropped; metrics are mirrored to finelog).",
            timeout,
        )


class WandbTracker(Tracker):
    name: str = "wandb"
    run: WandbRun

    def __init__(
        self,
        run: Optional[WandbRun],
        replicate_path: Optional[str] = None,
        suppress_logging: bool = False,
        minimum_log_step: int = 0,
    ):
        if run is None:
            if wandb.run is None:
                logger.warning("Wandb run is not initialized. Initializing a new run.")
                runx = wandb.init()
                if runx is None:
                    raise RuntimeError("Wandb run is not initialized.")
                self.run = runx
            else:
                self.run = wandb.run
        else:
            self.run = run

        self._last_warning_step = -500
        self._replicate_path = replicate_path
        self._suppress_logging = suppress_logging
        self._minimum_log_step = minimum_log_step

    # The prepare hooks do the full wandb-side conversion (SummaryStats expansion,
    # wandb.Histogram construction) so the background worker only uploads. They are
    # idempotent, so re-running them on an already-prepared payload is a no-op.

    def _prepare_log(self, metrics):
        return _convert_metrics_to_wandb_loggable(metrics)

    def _prepare_summary(self, metrics):
        return _convert_value_to_loggable_rec(metrics)

    def _prepare_hyperparameters(self, hparams):
        return _convert_value_to_loggable_rec(hparams)

    def log_hyperparameters(self, hparams: dict[str, Any]):
        if self._suppress_logging:
            return
        self.run.config.update(self._prepare_hyperparameters(hparams), allow_val_change=True)

    def log(self, metrics: typing.Mapping[str, Any], *, step, commit=None):
        if step is None and not commit:
            step = self.run.step

        if step < self._minimum_log_step:
            if step - self._last_warning_step > 500:
                logger.warning(
                    f"Step {step} is less than the current step {self._minimum_log_step}. "
                    "Cowardly refusing to log metrics."
                )
                self._last_warning_step = step
            return

        step = int(step)

        to_log = self._prepare_log(metrics)

        if self._suppress_logging:
            return

        if step < self.run.step:
            if step - self._last_warning_step > 500:
                logger.warning(
                    f"Step {step} is less than the current step {self.run.step}. Cowardly refusing to log metrics."
                )
                self._last_warning_step = step
            return

        self.run.log(to_log, step=step, commit=commit)

    def log_summary(self, metrics: typing.Mapping[str, Any]):
        if self._suppress_logging:
            return
        self.run.summary.update(self._prepare_summary(metrics))

    @property
    def max_artifact_bytes(self) -> Optional[int]:
        return MAX_WANDB_ARTIFACT_BYTES

    def log_artifact(self, artifact_path, *, name: Optional[str] = None, type: Optional[str] = None):
        if self._suppress_logging:
            return
        if self.skip_artifact_over_limit(artifact_path, name=name):
            return
        artifact_name = name if name is not None else _default_wandb_artifact_name(artifact_path)
        self.run.log_artifact(
            artifact_path,
            name=_truncate_wandb_artifact_name(artifact_name),
            type=type,
        )
        self._maybe_replicate_artifact(artifact_path, name=name, type=type)

    def log_html(self, key: str, html_path, *, step: Optional[int], commit: Optional[bool] = None):
        if step is None and not commit:
            step = self.run.step
        if step is not None and step < self.run.step:
            if step - self._last_warning_step > 500:
                logger.warning(
                    f"Step {step} is less than the current step {self.run.step}. Cowardly refusing to log HTML."
                )
                self._last_warning_step = step
            return

        wandb_step = None if step is None else int(step)
        self.run.log({key: wandb.Html(str(html_path))}, step=wandb_step, commit=commit)

    def finish(self):
        if self._suppress_logging:
            return

        # Write the replicate file before touching wandb: run.finish() can wedge
        # past the background finish timeout, and by the time it raises the
        # process is tearing down and fsspec can no longer schedule writes.
        # This write is best-effort insurance — its failure must not keep
        # run.finish() from running — and its summary may miss the final
        # commit, so a successful finish rewrites the file with the flushed
        # values below.
        try:
            self._write_replicate_file()
        except Exception:
            logger.exception("Pre-finish replicate write failed; retrying after wandb finish.")

        logger.info("Finishing wandb run...")
        self.run.finish()
        self._write_replicate_file()

    def _write_replicate_file(self):
        if self._replicate_path is None:
            return

        metrics_file = f"{self._replicate_path}/tracker_metrics.jsonl"
        fs, _, _ = fsspec.get_fs_token_paths(metrics_file)
        fs.makedirs(self._replicate_path, exist_ok=True)

        record = {
            "config": _convert_value_to_loggable_rec(dict(self.run.config)),
            "summary": _convert_value_to_loggable_rec(_summary_for_replicate(self.run)),
            "wandb": {
                "id": getattr(self.run, "id", None),
                "name": getattr(self.run, "name", None),
                "project": getattr(self.run, "project", None),
                "group": getattr(self.run, "group", None),
                "tags": list(getattr(self.run, "tags", []) or []),
                "url": getattr(self.run, "url", None),
            },
        }
        # Write to a temp name and rename into place so a failed write can never
        # truncate an existing tracker_metrics.jsonl (e.g. the pre-finish copy).
        tmp_file = f"{metrics_file}.tmp"
        with fs.open(tmp_file, "w") as f:
            f.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        fs.mv(tmp_file, metrics_file)

    def _maybe_replicate_artifact(self, artifact_path, *, name: Optional[str], type: Optional[str]) -> None:
        if self._replicate_path is None:
            return
        if type != "lm_eval_output" and not (name and name.startswith("lm_eval_harness_results")):
            return
        if not isinstance(artifact_path, str) or not os.path.isfile(artifact_path):
            return

        source_name = os.path.basename(artifact_path)
        dest_name = name or source_name
        if "." not in os.path.basename(dest_name):
            _, ext = os.path.splitext(source_name)
            dest_name = f"{dest_name}{ext}"
        safe_name = dest_name.replace("/", "_")
        dest_path = f"{self._replicate_path}/lm_eval_artifacts/{safe_name}"
        fs, _, _ = fsspec.get_fs_token_paths(dest_path)
        fs.makedirs(os.path.dirname(dest_path), exist_ok=True)
        with open(artifact_path, "rb") as src, fs.open(dest_path, "wb") as dst:
            shutil.copyfileobj(src, dst)


def _summary_for_replicate(run: WandbRun) -> dict[str, Any]:
    """Read final W&B summary in a way that survives `run.finish()`."""
    # run.summary can be stale before finish(); _final_summary has the fully flushed values
    final_summary = getattr(run, "_final_summary", None)
    if final_summary is None:
        return dict(run.summary)

    summary: dict[str, Any] = {}
    for item in final_summary.item:
        path: list[str] = list(item.nested_key)
        if item.key:
            path.append(item.key)
        if not path:
            continue

        try:
            value = json.loads(item.value_json)
        except (TypeError, json.JSONDecodeError):
            value = item.value_json

        _set_nested(summary, path, value)

    return summary


def _set_nested(target: dict[str, Any], path: list[str], value: Any) -> None:
    cur = target
    for key in path[:-1]:
        next_val = cur.get(key)
        if not isinstance(next_val, dict):
            next_val = {}
            cur[key] = next_val
        cur = next_val
    cur[path[-1]] = value


# Device-to-host copies kept in flight while a payload is fetched. PJRT's GPU client finishes
# pending copies on a work queue that starts a thread whenever queued work exceeds its idle
# threads and never stops one, so starting thousands of copies at once leaves hundreds of idle
# threads in every process. A short lookahead keeps most of the overlap and bounds that pool.
_HOST_FETCH_WINDOW = 8


def _fetch_arrays_to_host(tree: Any) -> None:
    """Copy every ``jax.Array`` leaf to host with at most ``_HOST_FETCH_WINDOW`` copies in flight.

    Each array caches its host value, so the conversion that follows reads host memory only.
    """
    arrays = [leaf for leaf in jax.tree.leaves(tree) if isinstance(leaf, jax.Array)]
    for leaf in arrays[:_HOST_FETCH_WINDOW]:
        leaf.copy_to_host_async()
    for i, leaf in enumerate(arrays):
        if i + _HOST_FETCH_WINDOW < len(arrays):
            arrays[i + _HOST_FETCH_WINDOW].copy_to_host_async()
        np.asarray(leaf)


def _convert_metrics_to_wandb_loggable(metrics: typing.Mapping[str, Any]) -> dict[str, Any]:
    """Flatten metrics into a wandb-ready dict.

    Expands every :class:`SummaryStats` value into its individual loggable keys
    (building ``wandb.Histogram`` as needed) and passes every other value through
    :func:`_convert_value_to_loggable_rec`.

    Pure conversion: no wandb run state is touched. Safe to call on the producer
    thread before handing off to a :class:`BackgroundTracker` worker, and
    idempotent when called a second time on an already-flat dict.
    """
    _fetch_arrays_to_host(dict(metrics))

    to_log: dict[str, Any] = {}
    for k, v in metrics.items():
        if isinstance(v, SummaryStats):
            to_log.update(_convert_summary_stats_to_loggable(k, v))
        else:
            to_log[k] = _convert_value_to_loggable_rec(v)
    return to_log


def _convert_value_to_loggable_rec(value: Any):
    if isinstance(value, (list, tuple)):
        return [_convert_value_to_loggable_rec(v) for v in value]
    elif isinstance(value, typing.Mapping):
        return {k: _convert_value_to_loggable_rec(v) for k, v in value.items()}
    elif isinstance(value, jax.Array):
        if value.ndim == 0:
            return value.item()
        else:
            return np.array(value)
    elif isinstance(value, np.ndarray):
        if value.ndim == 0:
            return value.item()
        else:
            return value.tolist()
    elif isinstance(value, np.generic):
        return value.item()
    elif isinstance(value, SummaryStats):
        return _convert_summary_stats_to_loggable("", value, include_prefix=False)
    else:
        return value


def _convert_summary_stats_to_loggable(prefix: str, value: SummaryStats, *, include_prefix: bool = True):
    out: dict[str, Any] = {}
    base = f"{prefix}/" if include_prefix and prefix else ""
    out[f"{base}min"] = _convert_value_to_loggable_rec(value.min)
    out[f"{base}max"] = _convert_value_to_loggable_rec(value.max)
    out[f"{base}num"] = _convert_value_to_loggable_rec(value.num)
    out[f"{base}nonzero_count"] = _convert_value_to_loggable_rec(value.nonzero_count)
    out[f"{base}sum"] = _convert_value_to_loggable_rec(value.sum)
    out[f"{base}sum_squares"] = _convert_value_to_loggable_rec(value.sum_squares)
    out[f"{base}mean"] = _convert_value_to_loggable_rec(value.mean)
    out[f"{base}variance"] = _convert_value_to_loggable_rec(value.variance)
    out[f"{base}rms"] = _convert_value_to_loggable_rec(value.rms)
    if value.histogram is not None:
        counts, limits = value.histogram.to_numpy_histogram()
        out[f"{base}histogram"] = wandb.Histogram(np_histogram=(counts.tolist(), limits.tolist()))
    return out


@TrackerConfig.register_subclass("wandb")
@dataclass
class WandbConfig(TrackerConfig):
    """
    Configuration for wandb.
    """

    entity: Optional[str] = None  # An entity is a username or team name where you send runs
    project: Optional[str] = "levanter"  # The name of the project where you are sending the enw run.
    name: Optional[str] = None  # A short display name for this run, which is how you'll identify this run in the UI.
    tags: List[str] = field(default_factory=list)  # Will populate the list of tags on this run in the UI.
    id: Optional[str] = None  # A unique ID for this run, used for resuming. It must be unique in the project
    group: Optional[str] = None  # Specify a group to organize individual runs into a larger experiment.
    mode: Optional[str] = None  # Can be "online", "offline" or "disabled". If None, it will be whatever W&B decides.
    resume: Optional[Union[bool, str]] = "allow"
    """
    Set the resume behavior. Options: "allow", "must", "never", "auto" or None.
    By default, if the new run has the same ID as a previous run, this run overwrites that data.
    Please refer to [init](https://docs.wandb.ai/ref/python/init) and [resume](https://docs.wandb.ai/guides/runs/resuming)
    document for more details.
    """

    fork_from: Optional[str] = None
    """Fork a new run from ``<source-run-id>?_step=<step>``.

    W&B does not allow ``fork_from`` and ``resume`` in the same initialization.
    A fork starts a new child run; recover a stopped child with a subsequent
    configuration that omits ``fork_from`` and resumes the child run ID.
    """

    save_code: Union[bool, str] = True
    """If string, will save code from that directory. If True, will attempt to sniff out the main directory (since we
    typically don't run from the root of the repo)."""

    replicate_path: Optional[str] = None
    """If set, write config and summary to this path (local or GCS) on finish()."""

    background: bool = True
    """If True (default), forward all log calls through a background thread that catches
    exceptions from W&B. This keeps long-running training jobs alive when W&B is
    unreachable, runs out of storage quota, or returns transient errors. Set to False
    only if you need synchronous, fail-fast behavior (e.g. from tests)."""

    background_max_queue_size: int = 10000
    """Max number of pending tracker calls. If exceeded, additional calls are dropped
    with a rate-limited warning rather than blocking the trainer."""

    background_finish_timeout: float = 120.0
    """Maximum seconds to wait for the background thread to drain on finish()."""

    service_teardown_timeout: float = 60.0
    """Maximum seconds to wait for the wandb-core service to tear down at interpreter exit
    before abandoning it. wandb's own service-teardown atexit hook is unbounded, which can
    hold a slice past the JAX distributed shutdown-barrier deadline and SIGABRT a
    multi-slice job. Kept well under that deadline."""

    def init(self, run_id: Optional[str]) -> Tracker:
        if run_id is not None and self.id is not None and run_id != self.id:
            warnings.warn(
                f"Both trainer's id {run_id} and WandB's id {self.id} are set. WandB will use the id set in its"
                " config."
            )

        id = self.id
        if id is None:
            id = run_id

        fork_from = self._validated_fork_from(id)

        hparams_to_save = {}

        # for distributed runs, we only want the primary worker to use wandb, so we make everyone else be disabled
        # however, we do share information about the run id, so that we can link to it from the other workers
        is_primary_process = jax.process_index() == 0
        if is_primary_process:
            mode = self.mode or os.environ.get("WANDB_MODE")
        else:
            mode = "disabled"

        git_settings = self._git_settings()
        git_config = _git_run_config(git_settings.get("git_commit"), self._code_dir() or ".")
        hparams_to_save.update(git_config)
        if "git_commit" in git_config:
            git_settings["git_commit"] = git_config["git_commit"]

        process_count = jax.process_count()
        initialization_error = None
        try:
            if mode not in {"disabled", "offline", "dryrun"} and (key := get_secret("WANDB_API_KEY")):
                git_settings["api_key"] = key
            init_kwargs = dict(
                entity=self.entity,
                project=self.project,
                name=self.name,
                tags=self.tags,
                id=id,
                group=self.group,
                mode=mode,
                config=hparams_to_save,
                settings=git_settings,
                allow_val_change=True,
            )
            if fork_from is None:
                init_kwargs["resume"] = self.resume
            else:
                init_kwargs["fork_from"] = fork_from
            r = wandb.init(**init_kwargs)
            if r is None:
                raise RuntimeError("W&B initialization returned no run")
        except Exception as e:
            initialization_error = e
            r = None

        metadata: dict[str, Any] | None = None
        if r is not None and is_primary_process:
            metadata = {
                # entity=r.entity,
                "project": r.project,
                "name": r.name,
                "tags": r.tags,
                "id": r.id,
                "group": r.group,
                "minimum_log_step": int(r.step),
            }

        initialization_status: _WandbInitStatus = {
            _WANDB_INIT_PROCESS_INDEX_KEY: jax.process_index(),
            _WANDB_INIT_ERROR_KEY: (
                f"{type(initialization_error).__name__}: {initialization_error}"
                if initialization_error is not None
                else None
            ),
            _WANDB_INIT_METADATA_KEY: metadata,
        }
        if process_count > 1:
            try:
                initialization_statuses = multihost_allgather_sync(initialization_status)
            except Exception as coordination_error:
                if initialization_error is not None:
                    raise initialization_error from coordination_error
                raise
        else:
            initialization_statuses = [initialization_status]

        failed_statuses = [status for status in initialization_statuses if status[_WANDB_INIT_ERROR_KEY] is not None]
        if failed_statuses:
            if initialization_error is not None:
                raise initialization_error
            failures = "; ".join(
                f"process {status[_WANDB_INIT_PROCESS_INDEX_KEY]}: {status[_WANDB_INIT_ERROR_KEY]}"
                for status in failed_statuses
            )
            raise RuntimeError(f"W&B initialization failed on {failures}")

        assert r is not None

        if r.step != 0:
            logger.info("Resuming wandb run. Attempting to mitigate issues.")

        minimum_log_step = int(r.step)
        if process_count > 1:
            metadata_to_share = initialization_statuses[0][_WANDB_INIT_METADATA_KEY]
            assert metadata_to_share is not None
            minimum_log_step = int(metadata_to_share["minimum_log_step"])

            # if jax.process_index() != 0:
            # assert r.mode == "disabled", f"Only the primary worker should be using wandb. Got {r.mode}"
            # for k, v in metadata_to_share.items():
            #     setattr(r, k, v)

            logger.info(f"Synced wandb run information from process 0: {r.name} {r.id}")

        # generate a pip freeze
        if is_primary_process:
            with tempfile.TemporaryDirectory() as tmpdir:
                requirements_path = os.path.join(tmpdir, "requirements.txt")
                requirements = generate_pip_freeze()
                with open(requirements_path, "w") as f:
                    f.write(requirements)
                if wandb.run is not None:
                    wandb.run.log_artifact(str(requirements_path), name="requirements.txt", type="requirements")

            wandb.summary["num_devices"] = jax.device_count()  # type: ignore
            wandb.summary["num_hosts"] = jax.process_count()  # type: ignore
            wandb.summary["backend"] = jax.default_backend()  # type: ignore

            # Only the primary process owns a wandb-core service subprocess whose teardown
            # can wedge. Register the bounded teardown after wandb.init() so it runs before
            # wandb's own (unbounded) teardown hook at exit — atexit is LIFO.
            atexit.register(_teardown_wandb_service_bounded, self.service_teardown_timeout)

        return maybe_wrap_background(
            WandbTracker(
                r,
                replicate_path=self.replicate_path,
                suppress_logging=not is_primary_process,
                minimum_log_step=minimum_log_step,
            ),
            # Only the primary process sends anything to W&B. A suppressed tracker still
            # materializes log payloads on the calling thread, keeping device work
            # symmetric across hosts, and has no I/O to move to a worker. A
            # background wrapper would also make non-primary hosts stage (copy) large
            # profile artifacts they discard.
            enabled=self.background and is_primary_process,
            max_queue_size=self.background_max_queue_size,
            finish_timeout=self.background_finish_timeout,
        )

    def _validated_fork_from(self, child_run_id: Optional[str]) -> Optional[str]:
        if self.fork_from is None:
            return None

        match = _WANDB_FORK_FROM_PATTERN.fullmatch(self.fork_from)
        if match is None:
            raise ValueError("fork_from must have the form '<source-run-id>?_step=<nonnegative-step>'.")

        source_run_id = match["run_id"]
        if child_run_id == source_run_id:
            raise ValueError("fork_from must name a different run from the new child run ID.")

        return self.fork_from

    def _code_dir(self) -> Optional[str]:
        """The source directory to capture, or ``None`` when source capture is off."""
        if isinstance(self.save_code, str):
            return self.save_code
        if self.save_code:
            return infer_experiment_git_root() or "."  # type: ignore
        return None

    def _git_settings(self):
        other_settings = dict()
        code_dir = self._code_dir()
        if code_dir is not None:
            try:
                _validate_wandb_artifact_size(code_dir, artifact_name="source code")
            except ValueError as exc:
                logger.error(
                    "Automatic W&B source capture is disabled: %s. Set save_code=False or choose a smaller "
                    "source directory.",
                    exc,
                )
            else:
                logger.info(f"Setting wandb code_dir to {code_dir}")
                other_settings["code_dir"] = code_dir
                other_settings["git_root"] = code_dir
        # The commit is run metadata, so record it whether or not the source is captured.
        # wandb doesn't populate it on its own.
        commit_dir = code_dir or "."
        try:
            sha = self._get_git_sha(commit_dir)
        except Exception as exc:
            # The commit is optional metadata; a broken checkout must not stop training.
            logger.warning("Could not get git sha for %s (%s). Will not log git commit.", commit_dir, exc)
            sha = None
        if sha is not None:
            other_settings["git_commit"] = sha

        return other_settings

    def _get_git_sha(self, code_dir) -> Optional[str]:
        if "GIT_COMMIT" in os.environ:
            return os.environ["GIT_COMMIT"]

        try:
            repo = Repo(code_dir)
            git_sha = repo.head.commit.hexsha
        except (NoSuchPathError, InvalidGitRepositoryError):
            logger.warning(f"Could not find git repo at {code_dir}")
            return None
        except ValueError as e:
            if "SHA is empty" in str(e):
                # we have another workaround, which is to use the git command line
                # git --git-dir={code_dir}/.git rev-parse HEAD
                try:
                    out = subprocess.run(
                        ["git", "--git-dir", f"{code_dir}/.git", "rev-parse", "HEAD"], check=True, capture_output=True
                    )
                    git_sha = out.stdout.decode().strip()
                except subprocess.CalledProcessError:
                    return None
            else:
                raise e

        return git_sha


def _git_run_config(commit: Optional[str], source_dir: str) -> dict[str, Any]:
    """Run-config entries for the commit and working-tree state of the launch.

    A job submitted through Iris runs from a bundle without ``.git``, but inherits the
    submitter's git provenance in ``MARIN_PROVENANCE``. Only the commit, the dirty flag,
    and the tree hash are recorded: the full provenance also holds the submitter's
    username, command line, and remote URL, which do not belong in a W&B config.

    Args:
        commit: The commit from ``GIT_COMMIT`` or a local checkout, if one was found.
        source_dir: The checkout the commit was read from. Without ``MARIN_PROVENANCE``, the
            dirty flag is read from this checkout, which can differ from the working directory.
    """
    provenance = Provenance.capture(Path(source_dir))
    if not provenance.base_commit:
        return {"git_commit": commit} if commit else {}
    if commit is not None and not commit.startswith(provenance.base_commit):
        # The provenance describes a different checkout, so its dirty flag does not apply.
        return {"git_commit": commit}
    return {
        "git_commit": commit or provenance.base_commit,
        "git_dirty": provenance.dirty,
        "git_tree_hash": provenance.tree_hash,
    }


def _truncate_wandb_artifact_name(name: Optional[str]) -> Optional[str]:
    """Truncate artifact names to keep within WandB's artifact-name limit."""
    if name is None:
        return None
    if len(name) <= _WANDB_ARTIFACT_NAME_MAX_LENGTH:
        return name
    # Keep names stable and unique across different long inputs by keeping a short hash suffix.
    hash_suffix = hashlib.sha256(name.encode("utf-8")).hexdigest()[:7]
    max_truncated_prefix_len = _WANDB_ARTIFACT_NAME_MAX_LENGTH - len(hash_suffix) - 1
    truncated = f"{name[:max_truncated_prefix_len]}-{hash_suffix}"
    logger.warning(
        "Wandb artifact name exceeds %d characters and will be truncated: %s -> %s",
        _WANDB_ARTIFACT_NAME_MAX_LENGTH,
        name,
        truncated,
    )
    return truncated


_WANDB_RUN_NAME_MAX_LENGTH = 64
_WANDB_RUN_NAME_MIN_PREFIX_LENGTH = 24
_WANDB_RUN_NAME_AGGRESSIVE_TRUNCATION_CHARS = 16
_WANDB_RUN_NAME_SUFFIX_MARKERS = ("_seed", "-seed", "_step", "-step")


def _preferred_wandb_suffix_start(name: str) -> int | None:
    """Return the preferred suffix start for a truncated W&B run name.

    We prefer underscore-delimited semantic tails like ``lr7.5e-7_seed2`` or
    ``foo_step400``. This avoids splitting on the ``-`` inside scientific
    notation, which would corrupt names like ``lr7.5e-7``.
    """
    for marker in _WANDB_RUN_NAME_SUFFIX_MARKERS:
        marker_start = name.rfind(marker)
        if marker_start == -1:
            continue

        prior_slash = name.rfind("/", 0, marker_start)
        prior_underscore = name.rfind("_", 0, marker_start)
        if prior_underscore > prior_slash:
            return prior_underscore
        return marker_start

    last_underscore = name.rfind("_")
    if last_underscore == -1:
        return None

    prior_slash = name.rfind("/", 0, last_underscore)
    second_last_underscore = name.rfind("_", 0, last_underscore)
    if second_last_underscore > prior_slash:
        return second_last_underscore

    return last_underscore


def truncate_wandb_run_name(name: str) -> str:
    """Truncate a run name to fit within W&B's run-name length limit.

    W&B rejects run names longer than 64 characters. This trims an over-long name
    while preserving a readable prefix and the trailing semantic suffix (e.g.
    ``lr7.5e-7_seed2``), avoiding splits inside scientific-notation tails, and logs
    a warning so the truncation is visible. Exposed as a public helper so callers
    (e.g. experiment configs) share one run-name policy.
    """
    if len(name) <= _WANDB_RUN_NAME_MAX_LENGTH:
        return name

    old_name = name
    suffix_start = _preferred_wandb_suffix_start(name)

    if suffix_start is None:
        name = name[:_WANDB_RUN_NAME_MAX_LENGTH]
        preserved_suffix = ""
    else:
        suffix = name[suffix_start:]
        preserved_suffix = suffix
        if len(suffix) >= _WANDB_RUN_NAME_MAX_LENGTH:
            name = name[:_WANDB_RUN_NAME_MAX_LENGTH]
            preserved_suffix = ""
        else:
            prefix_budget = _WANDB_RUN_NAME_MAX_LENGTH - len(suffix)
            prefix = name[:prefix_budget]

            # Prefer trimming at a token boundary so the retained prefix stays readable.
            boundary = max(prefix.rfind("_"), prefix.rfind("/"))
            if boundary >= _WANDB_RUN_NAME_MIN_PREFIX_LENGTH:
                prefix = prefix[:boundary]

            name = prefix + suffix

    logger.warning(f"Truncated name from {old_name} to {name} to fit within WANDB limits.")

    removed_chars = len(old_name) - len(name)
    retained_prefix_len = len(name) - len(preserved_suffix)
    if (
        removed_chars >= _WANDB_RUN_NAME_AGGRESSIVE_TRUNCATION_CHARS
        or retained_prefix_len < _WANDB_RUN_NAME_MIN_PREFIX_LENGTH
    ):
        logger.warning(
            "W&B run name %r required aggressive truncation to %r. Consider shortening the explicit name.",
            old_name,
            name,
        )

    return name


def _default_wandb_artifact_name(artifact_path: Any) -> str:
    path = os.fspath(artifact_path)
    basename = os.path.basename(path.rstrip("/\\"))
    return basename or "artifact"
