# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Research-loop arm driver for the Marin Belay speedrun (belay-wn plan node bs) on one 8xH100 host.

The speedrun's baseline command is ``experiments.grug.fast_track.belay_s7 --ladder s7n --size d512 --num-steps 3030``
(``experiments/belay/config.py``, Track ``speedrun``). Belay submits it as an Iris job whose coordinator dispatches the
train child through Fray. A research-loop arm already owns one 8xH100 host, so this driver builds exactly that run's
``GrugRunConfig`` through the same launcher (``belay_s7.recipe_args`` -> ``launch.main``) and runs the recipe's own
in-process entry point ``train._run_grug_local`` here, with the env the dispatcher would give the child
(``_apply_runtime_defaults`` + ``resolve_training_env``). Only bookkeeping changes: W&B goes to the campaign's project,
checkpoints and outputs to ``$LOOP_GCS_DIR``, and each run gets one W&B run per process attempt.

Commands:
  pair  --variant {softcap,nonsi} --seed S : same-seed control and variant on this host (order alternates with the
        seed), stage A at the baseline's 3030 steps; stage B (equal time) when the variant's s/step differs from the
        control's by more than 1%: the variant again at round(3030 * control s/step / variant s/step) steps.
  single --variant V --seed S [--num-steps N] : one run (the control arm).
  run-one ...                              : one training process (used by the two above).
  check                                    : CPU: build every variant's config (reads the eval sets' records).
"""

import argparse
import dataclasses
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

DATA_PREFIX = "s3://marin-us-east-02a/marin"
BASELINE_STEPS = 3030
BASELINE_PALOMA_MACRO = 3.0441  # belay-8min-ckpt-oct20 (experiments/belay/config.py)
STEP_TIME_TOLERANCE = 0.01
SKIP_STEPS = 5  # Belay's results.SKIP_STEPS: compile and warm-up steps left out of the median s/step
PALOMA_MACRO = "eval/paloma/macro_loss"
PALOMA_MACRO_BPB = "eval/paloma/macro_bpb"
SOFTCAP = ("radial_muonh=softcap", "radial_muonh_cap=2.0")
LQK = ("learnable_qk_mult=true",)
# variant -> (--opt-set settings, --model-set settings). lqk: the recipe's learnable_qk_mult (plan revision 166).
VARIANTS = {
    "control": ((), ()),
    "softcap": (SOFTCAP, ()),
    "nonsi": (("radial_muonh=nonsi",), ()),
    "control-lqk": ((), LQK),
    "softcap-lqk": (SOFTCAP, LQK),
}
VARIANT_OPT_SETS = {name: opt for name, (opt, _) in VARIANTS.items()}
TIMING_FROM_STEP = 100  # plan revision 167: step time over steps 100 to the end
STARTED = time.time()


def log(message: str) -> None:
    print(f"[speedrun_arm {time.strftime('%H:%M:%S')}] {message}", flush=True)


def run_dir() -> Path:
    path = Path(os.environ.get("LOOP_RUN_DIR", "/tmp/loop-run"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def store() -> str:
    value = os.environ.get("LOOP_GCS_DIR")
    if not value:
        raise RuntimeError("LOOP_GCS_DIR is not set; outputs and checkpoints need a durable store")
    return value.rstrip("/")


def progress(fraction: float, **metrics) -> None:
    with open(run_dir() / "progress.jsonl", "a") as f:
        f.write(json.dumps({"fraction": round(min(max(fraction, 0.0), 1.0), 4), "metrics": metrics}) + "\n")


def read_json(url: str):
    from rigging.filesystem.storage_path import StoragePath

    path = StoragePath(url)
    return json.loads(path.read_bytes()) if path.exists() else None


def write_json(url: str, value) -> None:
    from rigging.filesystem.storage_path import StoragePath

    StoragePath(url).write_bytes(json.dumps(value, indent=1, sort_keys=True).encode())


# ---------------------------------------------------------------- building the recipe's run


def recipe_args(variant: str, seed: int, num_steps: int, run_id: str) -> list[str]:
    from experiments.grug.fast_track import belay_s7

    args = [*belay_s7.recipe_args(belay_s7.Ladder.S7N, "d512"), "--num-steps", str(num_steps)]
    args += ["--run-id", run_id, "--seed", str(seed)]
    opt_sets, model_sets = VARIANTS[variant]
    for setting in opt_sets:
        args += ["--opt-set", setting]
    for setting in model_sets:
        args += ["--model-set", setting]
    return args


def build_step(args: list[str]):
    """The ``ArtifactStep`` the Belay launcher builds for ``args`` (captured; nothing is run or printed)."""
    import marin.experiment.cli as cli

    from experiments.grug.fast_track import launch

    captured = {}
    original = launch.build_h100_ladder_run

    def capture(**kwargs):
        step = original(**kwargs)
        captured["step"], captured["kwargs"] = step, kwargs
        return step

    launch.build_h100_ladder_run = capture
    printer = cli._print_plan
    cli._print_plan = lambda handles: None
    try:
        launch.main.main(args=args, standalone_mode=False)
    finally:
        launch.build_h100_ladder_run = original
        cli._print_plan = printer
    if "step" not in captured:
        raise RuntimeError(f"the launcher built no run for {args}")
    return captured["step"], captured["kwargs"]


def build_config(variant: str, seed: int, num_steps: int, run_id: str, out: str):
    from marin.execution.lazy import StepContext

    step, kwargs = build_step(recipe_args(variant, seed, num_steps, run_id))
    ctx = StepContext.for_run(output_path=out, prefix=DATA_PREFIX, runtime_args=step.runtime_args, deps=step.deps)
    return step.build_config(ctx), kwargs


def check_recipe_assumptions(config) -> dict:
    """The frozen set of ``radial_muonh`` (``RADIAL_FROZEN``) assumes the recipe's MLA q/k norms and latent MoE."""
    model = config.model
    facts = {
        "mla": model.mla,
        "mla_q_norm": model.mla_q_norm,
        "mla_k_norm": model.mla_k_norm,
        "learnable_qk_mult": model.learnable_qk_mult,
        "qk_norm": model.qk_norm,
        "latent_dim": model.latent_dim,
        "local_mixer": str(model.local_mixer),
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
    }
    if not (model.mla and model.mla_q_norm and model.mla_k_norm and not model.qk_norm and model.latent_dim):
        raise RuntimeError(f"recipe no longer matches radial_muonh's frozen set assumptions: {facts}")
    return facts


def localize(config, *, sub: str, wandb_name: str, wandb_id: str):
    """Point W&B at the campaign's project and checkpoints at this arm's store; leave the training recipe alone."""
    trainer_cfg = config.trainer
    trainer = trainer_cfg.trainer
    tracker = dataclasses.replace(
        trainer.tracker,
        entity=os.environ.get("WANDB_ENTITY") or trainer.tracker.entity,
        project=os.environ.get("WANDB_PROJECT") or "research-loop-belay-wn",
        name=wandb_name,
        id=wandb_id,
        group=os.environ.get("WANDB_RUN_GROUP") or "belay-wn-bs",
        tags=["belay-speedrun", "belay-wn", "bs", *trainer.tracker.tags],
        mode="online",
        replicate_path=f"{store()}/{sub}/wandb",
    )
    checkpointer = dataclasses.replace(
        trainer.checkpointer,
        base_path=f"{store()}/{sub}/checkpoints",
        temporary_base_path=f"{store()}/{sub}/checkpoints-tmp",
    )
    trainer = dataclasses.replace(
        trainer,
        id=wandb_id,
        tracker=tracker,
        checkpointer=checkpointer,
        load_checkpoint_path=[checkpointer.base_path, checkpointer.temporary_base_path],
    )
    return dataclasses.replace(config, trainer=dataclasses.replace(trainer_cfg, trainer=trainer))


# ---------------------------------------------------------------- one training process


class Recorder:
    """Every value the run logs to W&B that this arm reports, captured at the tracker's ``log`` call."""

    KEEP = re.compile(r"^(train/loss|throughput/duration|throughput/total_tokens|eval/|params/norm/)")

    def __init__(self):
        self.url = None
        self.loss = {}
        self.duration = {}
        self.eval = {}
        self.norms_first = None
        self.norms_last = None
        self.norm_steps = []

    def record(self, tracker, metrics, step):
        if self.url is None:
            try:
                self.url = tracker.run.url
            except Exception:  # noqa: BLE001
                pass
        norms = {}
        for key, value in metrics.items():
            if not isinstance(key, str) or not self.KEEP.match(key):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if key == "train/loss":
                self.loss[step] = number
            elif key == "throughput/duration":
                self.duration[step] = number
            elif key.startswith("params/norm/"):
                norms[key] = number
            else:
                self.eval[key] = number
        if norms:
            if self.norms_first is None:
                self.norms_first = (step, norms)
            self.norms_last = (step, norms)
            self.norm_steps.append(step)


def install_recorder(recorder: Recorder, num_steps: int, fraction_base: float, fraction_span: float, label: str):
    from levanter.tracker import wandb as levanter_wandb

    original = levanter_wandb.WandbTracker.log

    def log_and_record(self, metrics, *, step, commit=None):
        try:
            recorder.record(self, metrics, step)
            if "train/loss" in metrics and step is not None and step % 250 == 0:
                progress(
                    fraction_base + fraction_span * step / max(num_steps, 1),
                    run=label,
                    step=int(step),
                    train_loss=recorder.loss.get(step),
                )
        except Exception as exc:  # noqa: BLE001
            log(f"recorder error (ignored): {exc!r}")
        return original(self, metrics, step=step, commit=commit)

    levanter_wandb.WandbTracker.log = log_and_record


def family_radii(recorder: Recorder) -> dict:
    """Per parameter family (layer indices folded): final weight norm over the first logged one (a log-radius
    exp(s) for a radial MuonH family, 1 for a plain MuonH family)."""
    if recorder.norms_first is None or recorder.norms_last is None:
        return {}
    first, last = recorder.norms_first[1], recorder.norms_last[1]
    fam_first, fam_last = {}, {}
    for key, value in last.items():
        if key not in first:
            continue
        family = re.sub(r"[./](\d+)(?=[./]|$)", "", key.removeprefix("params/norm/"))
        fam_first[family] = fam_first.get(family, 0.0) + first[key] ** 2
        fam_last[family] = fam_last.get(family, 0.0) + value**2
    return {
        family: math.sqrt(fam_last[family]) / math.sqrt(fam_first[family])
        for family in sorted(fam_first)
        if fam_first[family] > 0
    }


def run_one(args) -> None:
    """One training process: the recipe run, then its summary in the store (read by ``pair``/``single``)."""
    from experiments.grug.fast_track import launch

    sub = args.tag
    summary_url = f"{store()}/{sub}/summary.json"
    done = read_json(summary_url)
    if done is not None:
        log(f"{sub}: already finished ({summary_url}); not retraining")
        (run_dir() / f"{sub}.json").write_text(json.dumps(done, indent=1, sort_keys=True))
        return
    attempt = time.strftime("%m%d%H%M%S")
    run_id = os.environ.get("LOOP_RUN_ID", "local")
    wandb_id = re.sub(r"[^A-Za-z0-9_-]+", "-", f"bs-{run_id}-{sub}-{attempt}")[:64]
    wandb_name = f"{os.environ.get('WANDB_NAME') or 'belay-wn-bs-' + run_id}-{sub}"
    out = f"{store()}/{sub}/run"
    os.environ.setdefault("MARIN_PREFIX", DATA_PREFIX)
    os.environ.setdefault("MARIN_TEMP_PREFIX", f"{store()}/tmp")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax-compilation-cache")

    config, kwargs = build_config(args.variant, args.seed, args.num_steps, wandb_id, out)
    facts = check_recipe_assumptions(config)
    config = localize(config, sub=sub, wandb_name=wandb_name, wandb_id=wandb_id)
    opt = config.optimizer
    log(
        f"{sub}: variant={args.variant} seed={args.seed} steps={config.trainer.trainer.num_train_steps} "
        f"batch={config.trainer.trainer.train_batch_size} lr={opt.learning_rate} adam_lr={opt.adam_lr} "
        f"radial_muonh={opt.radial_muonh} cap={opt.radial_muonh_cap} decay_power={opt.muonh_decay_power} "
        f"schedule={opt.lr_schedule} model={facts}"
    )

    from experiments.grug.fast_track import train as fast_train
    from marin.training.training import resolve_training_env

    ragged = config.model.moe_implementation == fast_train.RAGGED_MOE_IMPLEMENTATION
    fast_train._apply_runtime_defaults(
        inline_watch_enabled=config.trainer.trainer.watch.is_enabled,
        ragged_transport=config.ragged_transport if ragged else None,
        processes_per_task=config.processes_per_task,
    )
    for name, value in resolve_training_env(base_env=dict(os.environ), resources=config.resources).items():
        os.environ.setdefault(name, value)
    log(f"XLA_FLAGS={os.environ.get('XLA_FLAGS')}")

    # No JAX device call here: the trainer runs jax.distributed.initialize(), which must precede any backend use
    # (smoke r0579). Count the GPUs with nvidia-smi instead.
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    gpu_names = [line.strip() for line in smi.stdout.splitlines() if line.strip()]
    log(f"GPUs: {gpu_names}")
    if len(gpu_names) != 8 or not all("H100" in name for name in gpu_names):
        raise RuntimeError(f"the speedrun needs one 8xH100 node, got {gpu_names}")

    recorder = Recorder()
    install_recorder(recorder, args.num_steps, args.fraction_base, args.fraction_span, sub)
    begin = time.time()
    fast_train._run_grug_local(config)
    wall = time.time() - begin

    durations = [d for s, d in sorted(recorder.duration.items()) if s >= TIMING_FROM_STEP]
    if not durations:  # short smoke runs
        durations = [d for s, d in sorted(recorder.duration.items()) if s >= SKIP_STEPS]
    durations_skip5 = [d for s, d in sorted(recorder.duration.items()) if s >= SKIP_STEPS]
    if PALOMA_MACRO not in recorder.eval:
        raise RuntimeError(f"{sub}: no {PALOMA_MACRO} was logged (eval keys: {sorted(recorder.eval)[:20]})")
    if not durations:
        raise RuntimeError(f"{sub}: no {SKIP_STEPS}+ step durations were logged")
    s_step = statistics.median(durations)
    tokens_per_step = config.trainer.trainer.train_batch_size * launch.SEQ_LEN
    last_steps = sorted(recorder.loss)[-50:]
    summary = {
        "tag": sub,
        "variant": args.variant,
        "seed": args.seed,
        "num_steps": args.num_steps,
        "steps_logged": len(recorder.loss),
        "last_step": max(recorder.loss) if recorder.loss else None,
        "paloma_macro_loss": recorder.eval[PALOMA_MACRO],
        "paloma_macro_bpb": recorder.eval.get(PALOMA_MACRO_BPB),
        "eval": {k: v for k, v in recorder.eval.items() if k.count("/") <= 2},
        "step_time_s": s_step,
        "step_time_mean_s": statistics.fmean(durations),
        "step_time_from_step": TIMING_FROM_STEP if len(recorder.duration) > TIMING_FROM_STEP else SKIP_STEPS,
        "step_time_median_skip5_s": statistics.median(durations_skip5) if durations_skip5 else None,
        "train_wall_s": wall,
        "tokens_per_second": tokens_per_step / s_step,
        "train_loss_final": recorder.loss[max(recorder.loss)] if recorder.loss else None,
        "train_loss_last50": statistics.fmean(recorder.loss[s] for s in last_steps) if last_steps else None,
        "family_radius_ratio": family_radii(recorder),
        "norm_steps": [recorder.norm_steps[0], recorder.norm_steps[-1]] if recorder.norm_steps else [],
        "tracking_url": recorder.url,
        "wandb_id": wandb_id,
        "optimizer": {
            "learning_rate": opt.learning_rate,
            "adam_lr": opt.adam_lr,
            "radial_muonh": opt.radial_muonh,
            "radial_muonh_cap": opt.radial_muonh_cap,
            "muonh_decay_power": opt.muonh_decay_power,
            "lr_schedule": opt.lr_schedule,
        },
        "model": facts,
        "train_cache": kwargs.get("train_cache_dir"),
        "hardware": gpu_names[:1],
        "source_commit": os.environ.get("SOURCE_COMMIT") or os.environ.get("GIT_COMMIT"),
    }
    if not recorder.url:
        raise RuntimeError(f"{sub}: no online W&B run URL was captured")
    write_json(summary_url, summary)
    (run_dir() / f"{sub}.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    log(f"{sub}: paloma macro {summary['paloma_macro_loss']:.5f}, {s_step:.4f} s/step, {recorder.url}")


def train_child(variant, seed, num_steps, tag, fraction_base, fraction_span) -> dict:
    command = [
        sys.executable, "-m", "experiments.belay_loop.speedrun_arm", "run-one",
        "--variant", variant, "--seed", str(seed), "--num-steps", str(num_steps), "--tag", tag,
        "--fraction-base", repr(fraction_base), "--fraction-span", repr(fraction_span),
    ]  # fmt: skip
    log(f"launch {tag}: {' '.join(command)}")
    begin = time.time()
    code = subprocess.run(command, check=False).returncode
    log(f"{tag} exited {code} after {time.time() - begin:.0f}s")
    path = run_dir() / f"{tag}.json"
    if code != 0 or not path.exists():
        raise RuntimeError(f"{tag} failed (exit {code})")
    return json.loads(path.read_text())


# ---------------------------------------------------------------- arm commands


def accelerator_hours() -> float:
    return 8 * (time.time() - STARTED) / 3600


def write_result(metrics: dict, state: dict, tracking_url: str, extra: dict) -> None:
    result = {"metrics": metrics, "state": state, "cost": accelerator_hours(), "tracking_url": tracking_url, **extra}
    (run_dir() / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))


def radius_state(summary: dict, prefix: str = "") -> dict:
    radii = summary.get("family_radius_ratio") or {}
    state = {f"{prefix}radius_ratio/{family}": value for family, value in radii.items()}
    if radii:
        state[f"{prefix}weight_matrix_norm"] = statistics.median(radii.values())
        state[f"{prefix}weight_matrix_norm_max"] = max(radii.values())
    state[f"{prefix}tokens_per_second"] = summary["tokens_per_second"]
    state[f"{prefix}validation_loss"] = summary["paloma_macro_loss"]
    return state


def pair(args) -> None:
    variant, seed = args.variant, args.seed
    order = ["control", variant] if seed % 2 == 0 else [variant, "control"]
    runs = {}
    for i, name in enumerate(order):
        runs[name] = train_child(name, seed, BASELINE_STEPS, f"{name}-s{seed}", 0.45 * i, 0.45)
    control, cand = runs["control"], runs[variant]
    step_change = cand["step_time_s"] / control["step_time_s"] - 1
    metrics = {
        "paloma_macro_loss": cand["paloma_macro_loss"],
        "validation_loss": cand["paloma_macro_loss"],
        "control_paloma_macro_loss": control["paloma_macro_loss"],
        "paloma_macro_loss_diff_vs_control": cand["paloma_macro_loss"] - control["paloma_macro_loss"],
        "paloma_macro_bpb": cand["paloma_macro_bpb"],
        "control_paloma_macro_bpb": control["paloma_macro_bpb"],
        "step_time_s": cand["step_time_s"],
        "control_step_time_s": control["step_time_s"],
        "step_time_change": step_change,
        "tokens_per_second": cand["tokens_per_second"],
        "train_loss_final": cand["train_loss_final"],
        "control_train_loss_final": control["train_loss_final"],
        "train_loss_last50_diff_vs_control": cand["train_loss_last50"] - control["train_loss_last50"],
        "steps": BASELINE_STEPS,
        "seed": seed,
    }
    if abs(step_change) > STEP_TIME_TOLERANCE:
        steps = round(BASELINE_STEPS * control["step_time_s"] / cand["step_time_s"])
        log(f"stage B: {variant} s/step differs by {step_change:+.2%}; equal time at {steps} steps")
        eq = train_child(variant, seed, steps, f"{variant}-s{seed}-eqtime{steps}", 0.9, 0.1)
        runs["equal_time"] = eq
        metrics.update(
            equal_time_steps=steps,
            equal_time_paloma_macro_loss=eq["paloma_macro_loss"],
            equal_time_diff_vs_control=eq["paloma_macro_loss"] - control["paloma_macro_loss"],
            equal_time_train_wall_s=eq["train_wall_s"],
        )
    state = {**radius_state(cand), **radius_state(control, "control_")}
    urls = {name: summary["tracking_url"] for name, summary in runs.items()}
    write_result(metrics, state, cand["tracking_url"], {"tracking_urls": urls, "runs": runs, "order": order})


def single(args) -> None:
    summary = train_child(args.variant, args.seed, args.num_steps, f"{args.variant}-s{args.seed}-n{args.num_steps}", 0, 1)
    metrics = {
        "paloma_macro_loss": summary["paloma_macro_loss"],
        "validation_loss": summary["paloma_macro_loss"],
        "paloma_macro_bpb": summary["paloma_macro_bpb"],
        "diff_vs_belay_baseline": summary["paloma_macro_loss"] - BASELINE_PALOMA_MACRO,
        "step_time_s": summary["step_time_s"],
        "tokens_per_second": summary["tokens_per_second"],
        "train_loss_final": summary["train_loss_final"],
        "steps": args.num_steps,
        "seed": args.seed,
    }
    write_result(metrics, radius_state(summary), summary["tracking_url"], {"runs": {args.variant: summary}})


def unit_tests() -> dict:
    """The radial_muonh unit tests on CPU (routing, the numeric scale-invariance check of the frozen set, the rule)."""
    if subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest"], check=False)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-rfE", "--tb=short", "-o", "addopts=", "-p", "no:cacheprovider",
         "experiments/grug/fast_track/test_radial_muonh.py"],
        capture_output=True, text=True, env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )  # fmt: skip
    output = proc.stdout + proc.stderr
    (run_dir() / "pytest.txt").write_text(output)
    for marker in ("radial_muonh routing", "relative output change"):
        at = output.find(marker)
        if at >= 0:
            print(output[at : at + 4000])
    for line in output.splitlines():
        if line.startswith(("FAILED", "ERROR", "E  ")) or " passed" in line or " failed" in line:
            print(line[:400])
    print(output[-6000:])
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    return {
        "pytest_exit": proc.returncode,
        "passed": int(passed.group(1)) if passed else 0,
        "failed": int(failed.group(1)) if failed else 0,
    }


def check(args) -> None:
    """Unit tests, then each variant's config built the way a training arm does (eval-set records included), on CPU."""
    tests = unit_tests()
    os.environ.setdefault("MARIN_PREFIX", DATA_PREFIX)
    report = {}
    for variant in VARIANT_OPT_SETS:
        config, kwargs = build_config(variant, 0, BASELINE_STEPS, f"check-{variant}", f"{store()}/check/{variant}")
        opt = config.optimizer
        report[variant] = {
            "model": check_recipe_assumptions(config),
            "num_train_steps": config.trainer.trainer.num_train_steps,
            "train_batch_size": config.trainer.trainer.train_batch_size,
            "optimizer": {
                f.name: getattr(opt, f.name)
                for f in dataclasses.fields(opt)
                if isinstance(getattr(opt, f.name), (int, float, str, bool, type(None)))
            },
            "eval_components": sorted(config.data.components),
            "train_cache": kwargs.get("train_cache_dir"),
        }
    base = {k: v for k, v in report["control"]["optimizer"].items() if not k.startswith("radial_muonh")}
    for variant in ("softcap", "nonsi"):
        other = {k: v for k, v in report[variant]["optimizer"].items() if not k.startswith("radial_muonh")}
        if other != base:
            raise RuntimeError(f"{variant} changes more than radial_muonh: {set(other.items()) ^ set(base.items())}")
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    (run_dir() / "config-check.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    metrics = {
        **tests,
        "configs_built": len(report),
        "eval_components": len(report["control"]["eval_components"]),
        "paloma_components": sum("paloma" in c for c in report["control"]["eval_components"]),
    }
    write_result(metrics, {}, "", {"report": "config-check.json"})
    if tests["pytest_exit"] != 0 or tests["passed"] == 0:
        raise SystemExit(f"unit tests failed: {tests}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pair")
    p.add_argument("--variant", choices=tuple(v for v in VARIANTS if v != "control"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p = sub.add_parser("single")
    p.add_argument("--variant", choices=tuple(VARIANT_OPT_SETS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-steps", type=int, default=BASELINE_STEPS)
    p = sub.add_parser("run-one")
    p.add_argument("--variant", choices=tuple(VARIANT_OPT_SETS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-steps", type=int, default=BASELINE_STEPS)
    p.add_argument("--tag", required=True)
    p.add_argument("--fraction-base", type=float, default=0.0)
    p.add_argument("--fraction-span", type=float, default=1.0)
    sub.add_parser("check")
    args = parser.parse_args()
    {"pair": pair, "single": single, "run-one": run_one, "check": check}[args.command](args)


if __name__ == "__main__":
    main()
