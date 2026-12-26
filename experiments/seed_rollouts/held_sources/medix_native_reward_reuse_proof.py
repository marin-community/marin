# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade saved MediX image responses using the published reward and regional weights."""

import ast
import asyncio
import dataclasses
import json
import sys
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import httpx
import torch
from iris.client.client import iris_ctx
from levanter.compat.hf_checkpoints import load_tokenizer
from marin.evaluation.task_worker import execution_config, model_client
from marin.rollouts import shards
from marin.rollouts.evaluation import EvaluationRunConfig, JudgeIdentity, run_evaluation
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat import ChatModel
from sentence_transformers import SentenceTransformer
from taskcompendium.models import NoGrader
from transformers import AutoModelForCausalLM, AutoTokenizer
from verifyit.modes.grade_judge import JudgeConnection

BASE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
OUT = f"{BASE}/held_sources/medix-native-vision"
SHARD = "medix-kimi-native-vision-proof"
JUDGE = "medix-native-composite-v1"
JUDGE_REPO = "Qwen/Qwen3-4B-Instruct-2507"
EMBED_REPO = "abhinand/MedEmbed-large-v0.1"
REVISION = "8bf6a152a340f541df022e5d656da607a3e338b0"
SOURCE = (
    f"https://raw.githubusercontent.com/mbzuai-oryx/MediX-R1/{REVISION}/training/examples/reward_function/medical.py"
)
CHAT = f"{BASE}/nonagentic_chat"


def materialize(root):
    receipt = json.loads(StoragePath(f"{OUT}/reward-models/receipt.json").read_text())
    weights = {}
    for repo, attrs in receipt["artifacts"].items():
        for filename, signature in attrs["files"].items():
            target = root / repo / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = sha256()
            source = StoragePath(f"{OUT}/reward-models/{repo}/{attrs['pin']}/{filename}")
            with source.open("rb") as incoming, target.open("wb") as outgoing:
                while data := incoming.read(8 << 20):
                    digest.update(data)
                    outgoing.write(data)
            if digest.hexdigest() != signature["sha256"] or target.stat().st_size != signature["bytes"]:
                raise ValueError("Runtime weight failed its regional staging receipt")
        weights[repo] = root / repo
    return weights


class NativeReward:
    def __init__(self, artifacts):
        source = httpx.get(SOURCE, timeout=25).raise_for_status().text
        module = ast.parse(source)
        assignment = [
            node
            for node in module.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "embed_model" for target in node.targets)
        ]
        if len(assignment) != 1:
            raise ValueError("The pinned reward changed the model initialization contract")
        module.body.remove(assignment[0])
        self.embedding = SentenceTransformer(
            str(artifacts[EMBED_REPO]), trust_remote_code=False, local_files_only=True, device="cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(artifacts[JUDGE_REPO], local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            artifacts[JUDGE_REPO], local_files_only=True, torch_dtype=torch.bfloat16
        ).eval()
        self.runtime_failures = 0
        self.judge_calls = 0
        self.embedding_calls = 0
        self.score = {"embed_model": self}
        exec(compile(module, "published-medix-reward", "exec"), self.score)
        self.score["chat_with_vllm"] = self.chat

    def encode(self, *args, **kwargs):
        self.embedding_calls += 1
        try:
            return self.embedding.encode(*args, **kwargs)
        except Exception:
            self.runtime_failures += 1
            raise

    def chat(self, prompt, **unused_options):
        self.judge_calls += 1
        try:
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                return_dict=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            with torch.inference_mode():
                tokens = self.model.generate(
                    **inputs, max_new_tokens=4, do_sample=False, temperature=None, top_p=None, top_k=None
                )
            return self.tokenizer.decode(tokens[0, inputs["input_ids"].size(1) :], skip_special_tokens=True)
        except Exception:
            self.runtime_failures += 1
            raise

    def evaluate(self, payload):
        before = self.runtime_failures
        score = self.score["compute_score"]([{"response": payload["candidate"], "ground_truth": payload["reference"]}])[
            0
        ]
        if before != self.runtime_failures:
            raise RuntimeError("A native reward model failed before producing its verdict")
        components = tuple(int(score[field]) for field in ("format", "accuracy_llm", "accuracy_embed", "modality"))
        print(
            json.dumps(
                {
                    "medix_native_components": components,
                    "native_overall": score["overall"],
                    "judge_calls": self.judge_calls,
                    "embedding_calls": self.embedding_calls,
                }
            ),
            flush=True,
        )
        return "native" + "".join(map(str, components))


def start_server(scorer):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                request = json.loads(payload["messages"][-1]["content"])
                label = scorer.evaluate(request)
                result = {
                    "id": "chatcmpl-medix-native",
                    "object": "chat.completion",
                    "created": 0,
                    "model": JUDGE,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": label}, "finish_reason": "stop"}
                    ],
                }
                data = json.dumps(result).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (KeyError, ValueError, RuntimeError):
                self.send_error(503, "Native reward unavailable")

        def log_message(self, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


async def evaluate_phase(config, corpus, archive, endpoint, tokenizer, *, reused=None, judge=None, failure_fraction=0.0):
    deployment = config.deployment.context(cleanup_timeout=config.limits.cleanup_timeout)
    async with (
        model_client(endpoint, "not-required", config.limits.model_turn_timeout) as client,
        deployment as machines,
    ):
        await run_evaluation(
            (corpus,),
            archive,
            config,
            ChatModel(client, config.model.name, max_tokens=None),
            machines=machines,
            tokenizer=tokenizer,
            judge_connection=judge,
            reuse_from=reused,
            final_pass=True,
            max_infra_failure_fraction=failure_fraction,
        )


def judge_config(config):
    receipt = json.loads(StoragePath(f"{OUT}/reward-models/receipt.json").read_text())
    revisions = [REVISION, *(record["pin"] for _, record in sorted(receipt["artifacts"].items()))]
    identity = sha256(":".join(revisions).encode()).hexdigest()
    return config.model_copy(
        update={
            "judge": JudgeIdentity(deployment="medix-native-regional-cpu", default_model=JUDGE, models={JUDGE: identity})
        }
    )


def current_endpoint(name):
    instances = iris_ctx().client.list_endpoint_instances(name)
    if len(instances) != 1:
        raise ValueError(f"Expected one current service instance for {name}")
    endpoint = instances[0].address.rstrip("/")
    if not endpoint.startswith(("http://", "https://")):
        endpoint = f"http://{endpoint}"
    return f"{endpoint}/v1"


def proof():
    configure_coreweave_s3()
    torch.set_num_threads(8)
    slot = json.loads(StoragePath(f"{BASE}/nonagentic_chat/queues/kimi-v2-rno2a-0.json").read_text())
    config = execution_config(EvaluationRunConfig.model_validate_json(StoragePath(slot["config"]).read_text()))
    manifest = shards.read_shard_manifest(f"{OUT}/manifest.native-proof.parquet")
    shard = next(shard for shard in manifest if shard.shard_id == SHARD)
    statement = (shard.task_keys[0],)
    seed_rows = shards.read_seed_rows(shard.pool, statement)
    cases = shards.build_cases(shard, seed_rows, config=config, task_keys=statement)
    protocol = shards.shard_protocol(shard)
    base = f"{OUT}/native-cross-region-reuse-proof"
    generate = [
        dataclasses.replace(
            case,
            task=case.task.model_copy(
                update={"grader": NoGrader(reason="This archived generation is scored separately by the native reward.")}
            ),
        )
        for case in cases
    ]
    original_corpus = shards.shard_corpus(f"{base}/corpus.generation", generate, protocol, shard=shard)
    judged_corpus = shards.shard_corpus(f"{base}/corpus.judged", cases, protocol, shard=shard)
    tokenizer = load_tokenizer(
        config.model.tokenizer,
        revision=config.model.tokenizer_revision,
        trust_remote_code=config.model.trust_remote_code,
    )
    endpoint = current_endpoint(slot["endpoint"])
    generation_archive = f"{base}/generation"
    judged_archive = f"{base}/judged"
    asyncio.run(
        evaluate_phase(
            config.model_copy(update={"judge": None}), original_corpus, generation_archive, endpoint, tokenizer
        )
    )
    with TemporaryDirectory(prefix="regional-medix-reuse-") as temporary:
        reward = NativeReward(materialize(Path(temporary)))
        server = start_server(reward)
        try:
            judged_config = judge_config(config)
            judge = JudgeConnection(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="not-required")
            asyncio.run(
                evaluate_phase(
                    judged_config,
                    judged_corpus,
                    judged_archive,
                    "http://127.0.0.1:9/v1",
                    tokenizer,
                    reused=generation_archive,
                    judge=judge,
                )
            )
        finally:
            server.shutdown()
            server.server_close()
    rollouts = shards.collect_rollout_rows(judged_archive, shard=shard, seed_rows=seed_rows, run_id="native-reuse-smoke")
    if len(rollouts) != 1 or rollouts[0]["outcome"] != "graded" or rollouts[0]["grade"] is None:
        raise ValueError("Region-separated generation did not produce a real native grade")
    print(
        json.dumps(
            {"medix_reuse_proof": 1, "native_grade": rollouts[0]["grade"], "grading_solver_connection": "disabled"}
        ),
        flush=True,
    )


def execute_phase(phase, rows, config, tokenizer, *, endpoint, judge=None):
    for shard in rows:
        if shard.teacher_revision != config.model.revision or shard.source != "MBZUAI/medix-rl-data":
            raise ValueError("The assigned model revision or source differs from the native manifest")
        target = f"{CHAT}/rollouts/{shard.shard_id}.parquet"
        written = shards.written_task_keys(target)
        if written.issuperset(shard.task_keys):
            continue
        seed_rows = shards.read_seed_rows(shard.pool, shard.task_keys)
        protocol = shards.shard_protocol(shard)
        root = f"{OUT}/production/{shard.shard_id}"
        generation = f"{root}/generation"
        if phase == "generate":
            cases = shards.build_cases(shard, seed_rows, config=config, task_keys=shard.task_keys)
            cases = [
                dataclasses.replace(
                    case,
                    task=case.task.model_copy(
                        update={
                            "grader": NoGrader(
                                reason="This archived generation is scored separately by the native reward."
                            )
                        }
                    ),
                )
                for case in cases
            ]
            corpus = shards.shard_corpus(f"{root}/generation-corpus", cases, protocol, shard=shard)
            asyncio.run(evaluate_phase(config, corpus, generation, endpoint, tokenizer, failure_fraction=1.0))
            complete = shards.collect_rollout_rows(generation, shard=shard, seed_rows=seed_rows, run_id=shard.shard_id)
            count = sum(row["outcome"] == "graded" for row in complete)
            print(json.dumps({"phase": phase, "shard_id": shard.shard_id, "stored_responses": count}), flush=True)
            continue
        if not StoragePath(generation).exists():
            print(json.dumps({"phase": phase, "shard_id": shard.shard_id, "stored_responses": 0}), flush=True)
            continue
        saved = shards.collect_rollout_rows(generation, shard=shard, seed_rows=seed_rows, run_id=shard.shard_id)
        pending = tuple(sorted({row["pool_task_key"] for row in saved if row["outcome"] == "graded"} - written))
        if not pending:
            continue
        cases = shards.build_cases(shard, seed_rows, config=config, task_keys=pending)
        identity = shards.shard_identity(shard, pending, protocol, config)
        corpus = shards.shard_corpus(f"{root}/grade-corpus-{identity}", cases, protocol, shard=shard)
        archive = f"{root}/grade-{identity}"
        asyncio.run(
            evaluate_phase(
                config, corpus, archive, endpoint, tokenizer, reused=generation, judge=judge, failure_fraction=1.0
            )
        )
        collected = shards.collect_rollout_rows(archive, shard=shard, seed_rows=seed_rows, run_id=identity)
        grades = [row for row in collected if row["outcome"] == "graded" and row["grade"] is not None]
        if grades:
            shards.pack_shard_evidence(archive, archive_root=f"{CHAT}/archives", shard=shard, seed_rows=seed_rows)
            shards.write_rollout_parquet(target, shards.merge_rollout_rows(target, grades))
        print(
            json.dumps(
                {"phase": phase, "shard_id": shard.shard_id, "native_grades": len(grades), "pending": len(pending)}
            ),
            flush=True,
        )


def production(phase, manifest, slot_name):
    if phase not in {"generate", "grade"}:
        raise ValueError(f"Unknown production stage {phase!r}")
    configure_coreweave_s3()
    slot = json.loads(StoragePath(f"{CHAT}/queues/{slot_name}.json").read_text())
    if slot.get("driver") != "medix-native":
        raise ValueError("This queue is missing its native MediX assignment")
    wanted = {row["shard_id"] for row in slot["shards"]}
    rows = [row for row in shards.read_shard_manifest(manifest) if row.shard_id in wanted]
    if len(rows) != len(wanted) or any(row.teacher != slot["teacher"] for row in rows):
        raise ValueError("The MediX queue has missing or inconsistent shard assignments")
    config = execution_config(EvaluationRunConfig.model_validate_json(StoragePath(slot["config"]).read_text()))
    tokenizer = shards.load_shard_tokenizer(rows[0], config)
    if phase == "generate":
        execute_phase(
            phase,
            rows,
            config.model_copy(update={"judge": None}),
            tokenizer,
            endpoint=current_endpoint(slot["endpoint"]),
        )
        return
    torch.set_num_threads(8)
    with TemporaryDirectory(prefix="regional-medix-production-") as temporary:
        server = start_server(NativeReward(materialize(Path(temporary))))
        try:
            judge = JudgeConnection(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="not-required")
            execute_phase(phase, rows, judge_config(config), tokenizer, endpoint="http://127.0.0.1:9/v1", judge=judge)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    production(*sys.argv[1:]) if len(sys.argv) > 1 else proof()
