# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit the standard Transformers Qwen3.5 sequence regressor on frozen regional judgments."""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from datasets import load_dataset
from rigging.filesystem.buckets import filesystem_for
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EvalPrediction,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import chunk_gated_delta_rule

from experiments.post_training.loop_rubric_judge.reward_metrics import regression_metrics
from experiments.post_training.loop_rubric_judge.score import SHARED_SERIES_RUN_PREFIXES

PACKAGES = ("torch", "transformers", "accelerate", "flash-linear-attention", "fla-core", "triton")


def publish_checkpoint(directory: Path, destination: str) -> None:
    """Publish all checkpoint files and a completion receipt after successful uploads."""
    fs, base = filesystem_for(destination)
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(directory))
        fs.put_file(str(path), base + "/" + relative)
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        assert fs.size(base + "/" + relative) == path.stat().st_size
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": digest})
    fs.pipe(base + "/COMPLETE.json", json.dumps({"files": files}).encode())


class RegionalCheckpoints(TrainerCallback):
    def __init__(self, destination: str):
        self.destination = destination

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            name = f"checkpoint-{state.global_step}"
            publish_checkpoint(Path(args.output_dir) / name, self.destination + "/" + name)


def stage_training_data(catalog_uri: str, work: Path) -> dict:
    """Verify completed preparation receipts and stage their regional Parquet files for Arrow."""
    fs, key = filesystem_for(catalog_uri)
    raw = fs.cat(key)
    manifest = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    local_files: dict[str, list[str]] = {"train": [], "validation": []}
    counts = Counter()
    series_counts = {name: Counter() for name in ("105", "115", "91")}
    prepared_runs = []
    runs: dict[str, list[str]] = {"train": [], "validation": []}
    for run in manifest["runs"]:
        receipt = run["preparation"]
        assert receipt["manifest_sha256"] == manifest["preparation_manifest_sha256"] and receipt["run"] == run["name"]
        split = receipt["split"]
        assert split in local_files
        runs[split].append(run["name"])
        n = receipt["counts"].get("scored_inputs_reconstructed", 0)
        eligible = receipt["counts"].get("eligible", 0)
        assert n == run["coverage"]["results"].get("scored", 0)
        assert eligible + receipt["counts"].get("excluded_long", 0) == n
        assert sum(file["rows"] for file in receipt["files"]) == eligible
        counts.update(receipt["counts"])
        memberships = ("105", "115") if run["name"].startswith(SHARED_SERIES_RUN_PREFIXES) else (run["series"],)
        for name in memberships:
            series_counts[name].update(receipt["counts"])
        prepared_runs.append(receipt)
        for file in receipt["files"]:
            sf, sk = filesystem_for(file["uri"])
            path = work / "parquet" / f"{len(local_files['train']) + len(local_files['validation']):06d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.get_file(sk, str(path))
            with path.open("rb") as source:
                assert hashlib.file_digest(source, "sha256").hexdigest() == file["sha256"]
            local_files[split].append(str(path))
    assert not set(runs["train"]) & set(runs["validation"])
    assert all(local_files.values())
    return {
        "catalog_sha256": digest,
        "preparation_manifest": manifest["preparation_manifest"],
        "preparation_manifest_sha256": manifest["preparation_manifest_sha256"],
        "selection": manifest["selection"],
        "unprepared_runs": manifest["unprepared_runs"],
        "local_files": local_files,
        "counts": dict(counts),
        "per_series_counts": {name: dict(value) for name, value in series_counts.items()},
        "prepared_runs": prepared_runs,
        "runs": runs,
        "model": manifest["model"],
    }


def load_regressor(directory: Path):
    """Load the standard pretrained backbone with one scalar head and FP32 optimizer parameters."""
    assert chunk_gated_delta_rule is not None, "Qwen3.5 training requires the FLA Gated DeltaNet kernel"
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    assert tokenizer.pad_token_id is not None
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        str(directory),
        num_labels=1,
        problem_type="regression",
        dtype=torch.float32,
        attn_implementation="sdpa",
        output_loading_info=True,
        local_files_only=True,
    )
    assert set(loading["missing_keys"]) <= {"score.weight"}, loading["missing_keys"]
    assert all(key == "lm_head.weight" or key.startswith("mtp.") for key in loading["unexpected_keys"]), loading[
        "unexpected_keys"
    ]
    model.model.visual.requires_grad_(False)
    model.config.get_text_config().use_cache = False
    model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    # The model's MSE is already a mean; Trainer owns accumulation and device averaging.
    model.accepts_loss_kwargs = False
    return model, tokenizer


def trainer_metrics(prediction: EvalPrediction) -> dict:
    return regression_metrics(prediction.predictions, prediction.label_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    probe = operations.add_parser("probe")
    fit = operations.add_parser("fit")
    resume = operations.add_parser("resume")
    evaluate = operations.add_parser("evaluate")
    for operation in (probe, fit, resume, evaluate):
        operation.add_argument("--initial-weights", required=True)
        operation.add_argument("--output", required=True)
        operation.add_argument("--seed", type=int, required=True)
    probe.add_argument("--probe-tokens", type=int, required=True)
    for operation in (fit, resume, evaluate):
        operation.add_argument("--catalog", required=True)
    for operation in (fit, resume):
        operation.add_argument("--epochs", type=float, required=True)
        operation.add_argument("--learning-rate", type=float, required=True)
        operation.add_argument("--accumulation", type=int, required=True)
        operation.add_argument("--save-steps", type=int, required=True)
    evaluate.add_argument("--training-receipt", required=True)
    evaluate.add_argument("--training-code-sha256", required=True)
    resume.add_argument("--license-source", required=True)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    set_seed(args.seed)
    work = Path("/tmp/loop-reward-training")
    work.mkdir(exist_ok=True)
    weights = work / "initial-model"
    if rank == 0:
        fs, key = filesystem_for(args.initial_weights)
        fs.get(key, str(weights), recursive=True)
        if args.operation in ("resume", "evaluate"):
            checkpoint = json.loads(fs.cat(key + "/COMPLETE.json"))
            for file in checkpoint["files"]:
                path = weights / file["path"]
                assert path.stat().st_size == file["bytes"]
                with path.open("rb") as source:
                    assert hashlib.file_digest(source, "sha256").hexdigest() == file["sha256"]
        if args.operation == "resume":
            license_fs, license_key = filesystem_for(args.license_source)
            license_fs.get_file(license_key, str(weights / "LICENSE"))
    dist.barrier()
    model, tokenizer = load_regressor(weights)
    versions = {package: importlib.metadata.version(package) for package in PACKAGES}
    if args.operation == "probe":
        model.cuda(local_rank).train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        parallel = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, fused=True)
        phrase = tokenizer.encode("The agent examines new compiler errors and applies a focused correction.")
        ids = (phrase * (args.probe_tokens // len(phrase) + 1))[: args.probe_tokens]
        tokens = torch.tensor([ids], device=f"cuda:{local_rank}")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = parallel(
                input_ids=tokens,
                attention_mask=torch.ones_like(tokens),
                labels=torch.tensor([1.0], device=tokens.device),
            ).loss
        assert torch.isfinite(loss)
        loss.backward()
        assert model.score.weight.grad is not None and torch.isfinite(model.score.weight.grad).all()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(gradient_norm)
        optimizer.step()
        peaks = [None] * dist.get_world_size()
        dist.all_gather_object(peaks, torch.cuda.max_memory_allocated())
        if rank == 0:
            result = {
                "probe": "distributed_forward_backward_optimizer_passed",
                "input": "synthetic repeated sentence; probe weights are discarded",
                "tokens": args.probe_tokens,
                "gpu_peak_allocated_bytes": peaks,
                "versions": versions,
            }
            fs, key = filesystem_for(args.output)
            fs.pipe(key + "/PROBE.json", json.dumps(result).encode())
            print(json.dumps(result), flush=True)
        dist.destroy_process_group()
        return
    catalog_path = work / "catalog.json"
    if rank == 0:
        catalog_path.write_text(json.dumps(stage_training_data(args.catalog, work)))
    dist.barrier()
    catalog = json.loads(catalog_path.read_text())
    data = load_dataset("parquet", data_files=catalog["local_files"], cache_dir=str(work / "arrow"))
    train, validation = data["train"], data["validation"]
    assert len(set(train["key"])) == len(train) and len(set(validation["key"])) == len(validation)
    assert not set(train["key"]) & set(validation["key"])
    code_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    training_arguments = vars(args)
    training_code_sha256 = code_sha256
    training_metrics = {}
    if args.operation in ("fit", "resume"):
        training_args = TrainingArguments(
            output_dir=str(work / "checkpoints"),
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            label_names=["labels"],
            gradient_accumulation_steps=args.accumulation,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            ddp_find_unused_parameters=False,
            optim="adamw_torch_fused",
            weight_decay=0.01,
            warmup_ratio=0.03,
            eval_strategy="no",
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            logging_steps=10,
            dataloader_num_workers=0,
            report_to=[],
            seed=args.seed,
        )
    else:
        assert args.initial_weights == args.output + "/model"
        receipt_fs, receipt_key = filesystem_for(args.training_receipt)
        training_record = json.loads(receipt_fs.cat(receipt_key))
        training_arguments = training_record["arguments"]
        assert training_arguments["catalog"] == args.catalog and training_arguments["output"] == args.output
        assert training_arguments["seed"] == args.seed and training_record["versions"] == versions
        training_metrics = training_record["metrics"]
        training_code_sha256 = args.training_code_sha256
        assert training_code_sha256 == training_record["code_sha256"]
        training_args = TrainingArguments(
            output_dir=str(work / "evaluation"),
            per_device_eval_batch_size=1,
            label_names=["labels"],
            bf16=True,
            dataloader_num_workers=0,
            report_to=[],
            seed=args.seed,
        )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train if args.operation in ("fit", "resume") else None,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=trainer_metrics,
        callbacks=[RegionalCheckpoints(args.output)] if args.operation in ("fit", "resume") else [],
    )
    if args.operation in ("fit", "resume"):
        resume_step = (
            json.loads((weights / "trainer_state.json").read_text())["global_step"] if args.operation == "resume" else 0
        )
        training = trainer.train(resume_from_checkpoint=str(weights) if args.operation == "resume" else None)
        final = work / "final"
        trainer.save_model(str(final))
        if rank == 0:
            tokenizer.save_pretrained(str(final))
            shutil.copyfile(weights / "LICENSE", final / "LICENSE")
            publish_checkpoint(final, args.output + "/model")
            fs, key = filesystem_for(args.output)
            fs.pipe(
                key + "/TRAINING.json",
                json.dumps(
                    {
                        "metrics": training.metrics,
                        "arguments": vars(args),
                        "versions": versions,
                        "code_sha256": code_sha256,
                        "resumed_from": args.initial_weights if args.operation == "resume" else None,
                        "starting_step": resume_step,
                        "completed_step": trainer.state.global_step,
                        "metrics_scope": (
                            "Trainer resume segment; train_loss is not a complete-epoch mean"
                            if resume_step
                            else "complete fit"
                        ),
                    },
                    allow_nan=False,
                    indent=2,
                ).encode(),
            )
            print("Training complete; model and TRAINING.json published; run evaluate in a fresh job", flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return
    assert trainer.label_names == ["labels"]
    smoke_data = validation.select(range(8))
    smoke = trainer.predict(smoke_data, metric_key_prefix="contract")
    assert smoke.predictions.shape == (8, 1) and smoke.label_ids.shape == (8,)
    assert np.array_equal(smoke.label_ids, np.asarray(smoke_data["label"]))
    if rank == 0:
        fs, key = filesystem_for(args.output)
        fs.pipe(
            key + "/PREDICTION_SMOKE.json",
            json.dumps({"validation": "passed", "rows": 8, "label_names": trainer.label_names}).encode(),
        )
        print("Prediction contract passed: eight scalar logits and eight correctly ordered labels", flush=True)
    dist.barrier()
    prediction = trainer.predict(validation)
    if rank == 0:
        values = np.asarray(prediction.predictions).reshape(-1)
        targets = np.asarray(prediction.label_ids).reshape(-1)
        assert np.array_equal(targets, np.asarray(validation["label"])), "prediction order differs from source metadata"
        fs, key = filesystem_for(args.output)
        predictions = [
            {"key": validation[index]["key"], "prediction": float(value), "target": float(targets[index])}
            for index, value in enumerate(values)
        ]
        fs.pipe(
            key + "/validation_predictions.jsonl.gz",
            gzip.compress("\n".join(json.dumps(row) for row in predictions).encode(), mtime=0),
        )
        memberships = validation["series_memberships"]
        series = {}
        for name in ("105", "115", "91"):
            mask = np.array([name in member for member in memberships])
            series[name] = regression_metrics(values[mask], targets[mask])
        train_labels = np.asarray(train["label"])
        train_length = np.minimum(np.asarray(train["generated_tokens"]) / 32768, 1)
        val_length = np.minimum(np.asarray(validation["generated_tokens"]) / 32768, 1)
        coefficients = np.linalg.lstsq(np.column_stack((np.ones(len(train)), train_length)), train_labels, rcond=None)[0]
        length_predictions = np.column_stack((np.ones(len(validation)), val_length)) @ coefficients
        mismatches = np.flatnonzero((values < 0) != (targets < 0))
        order = sorted(mismatches.tolist(), key=lambda index: abs(values[index] - targets[index]), reverse=True)[:10]
        examples = [
            {
                **{
                    key: validation[index][key]
                    for key in ("key", "run", "series_memberships", "input_sha256", "generated_tokens", "flags")
                },
                "judge_reward": float(targets[index]),
                "predicted_reward": float(values[index]),
            }
            for index in order
        ]
        result = {
            "validation": regression_metrics(values, targets),
            "per_series": series,
            "constant_baseline": regression_metrics(np.full(len(targets), train_labels.mean()), targets),
            "length_only_baseline": regression_metrics(length_predictions, targets),
            "disagreements": examples,
            "data": catalog,
            "training": training_metrics,
            "arguments": training_arguments,
            "evaluation_arguments": vars(args),
            "versions": versions,
            "world_size": dist.get_world_size(),
            "code_sha256": code_sha256,
            "training_code_sha256": training_code_sha256,
        }
        fs, key = filesystem_for(args.output)
        fs.pipe(key + "/RESULTS.json", json.dumps(result, allow_nan=False, indent=2).encode())
        print(json.dumps(result, allow_nan=False), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
