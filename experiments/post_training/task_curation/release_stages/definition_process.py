# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one sample inside its own pinned checkout/interpreter, without the driver imports.

This file is invoked by absolute path. Its imports of converters and grading
code resolve through the selected checkout's own environment, including for
the sealed producer baseline. It does not import the current driver's package.
"""

import argparse
import base64
import dataclasses
import enum
import importlib
import json
import time
from functools import partial
from pathlib import Path


def freeze_value(value):
    """Freeze the registered converter/configuration without serializing executable bytecode."""
    if value is None or type(value) in (str, int, float, bool):
        return {"kind": "scalar", "value": value}
    if isinstance(value, bytes):
        return {"kind": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, enum.Enum):
        return {"kind": "enum", "module": type(value).__module__, "name": type(value).__qualname__, "value": value.value}
    if isinstance(value, partial):
        return {
            "kind": "partial",
            "function": freeze_value(value.func),
            "args": [freeze_value(item) for item in value.args],
            "keywords": {key: freeze_value(item) for key, item in value.keywords.items()},
        }
    if isinstance(value, Path):
        return {"kind": "path", "value": str(value)}
    if isinstance(value, dict):
        return {"kind": "dict", "items": {key: freeze_value(item) for key, item in value.items()}}
    if isinstance(value, list | tuple):
        return {"kind": "tuple" if isinstance(value, tuple) else "list", "items": [freeze_value(item) for item in value]}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "kind": "dataclass",
            "module": type(value).__module__,
            "name": type(value).__qualname__,
            "parameters": {field.name: freeze_value(getattr(value, field.name)) for field in dataclasses.fields(value)},
        }
    if hasattr(value, "model_dump"):
        return {
            "kind": "model",
            "module": type(value).__module__,
            "name": type(value).__qualname__,
            "parameters": value.model_dump(mode="json"),
        }
    if callable(value) and "<" not in value.__qualname__:
        return {"kind": "function", "module": value.__module__, "name": value.__qualname__}
    raise ValueError(f"Registered converter configuration is not replayable: {type(value).__name__}")


def thaw_value(value):
    kind = value["kind"]
    if kind == "scalar":
        return value["value"]
    if kind == "bytes":
        return base64.b64decode(value["value"], validate=True)
    if kind == "path":
        return Path(value["value"])
    if kind == "dict":
        return {key: thaw_value(item) for key, item in value["items"].items()}
    if kind in {"list", "tuple"}:
        items = [thaw_value(item) for item in value["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "partial":
        return partial(
            thaw_value(value["function"]),
            *[thaw_value(item) for item in value["args"]],
            **{key: thaw_value(item) for key, item in value["keywords"].items()},
        )
    target = importlib.import_module(value["module"])
    for name in value["name"].split("."):
        target = getattr(target, name)
    if kind == "function":
        return target
    if kind == "enum":
        return target(value["value"])
    if kind == "model":
        return target.model_validate(value["parameters"])
    if kind == "dataclass":
        return target(**{name: thaw_value(item) for name, item in value["parameters"].items()})
    raise ValueError(f"Unknown frozen configuration kind: {kind}")


def run_probe(request):
    """Reconvert the exact raw row, then use this interpreter's production checks."""
    from taskcompendium.models import TaskSpec  # noqa: PLC0415
    from taskcompendium.pipeline.inputs import ConversionContext  # noqa: PLC0415
    from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow  # noqa: PLC0415

    package = importlib.import_module("taskcompendium")
    if not Path(package.__file__).resolve().is_relative_to(Path(request["code_root"]).resolve()):
        raise ValueError("The grading runtime resolves outside its frozen executable tree")

    record = request["record"]
    original = TaskSpec.model_validate_json(record["task_spec"])
    if request["adapter"] == "task-spec-import":
        from experiments.post_training.task_curation.prebuilt import require_runnable_grader  # noqa: PLC0415

        if request["baseline"]:
            task = original
        else:
            from experiments.post_training.task_curation.prebuilt import read_stored_task  # noqa: PLC0415

            task = read_stored_task(record["task_spec"])
        require_runnable_grader(task)
    else:
        converter = thaw_value(request["converter"])
        from rigging.filesystem.storage_path import StoragePath  # noqa: PLC0415

        context = ConversionContext(
            inputs={name: StoragePath(value) for name, value in request["inputs"].items()},
            grader_environment=thaw_value(request["grader_environment"]),
        )
        data = thaw_value(record["raw"])
        decode = thaw_value(request["decode"])
        if decode is not None:
            data = decode(data, context)
        converted = converter(RawRow(original.id, original.source, data), context)
        if isinstance(converted, ImportRejection):
            return {
                "task_id": original.id,
                "state": "unavailable",
                "outcome": None,
                "detail": f"The converter cannot qualify this frozen raw row: {converted.reason}",
            }
        task = converted.task if isinstance(converted, NormalizedTask) else converted
    if task.id != original.id or task.source != original.source:
        raise ValueError("Re-verification converter changed the frozen task identity or raw-row provenance")
    if request["baseline"] and task.model_dump(mode="json") != original.model_dump(mode="json"):
        raise ValueError("Old-definition replay does not reproduce the sealed TaskSpec")
    if request["mode"] == "emit-task":
        from taskcompendium.identity import task_spec_json, task_spec_sha256  # noqa: PLC0415

        return {
            "task_id": original.id,
            "state": "passed",
            "outcome": {"task_spec": task_spec_json(task), "task_sha256": task_spec_sha256(task)},
        }
    if request["mode"] == "static":
        from taskcompendium.runtime.resources import has_oracle_solution  # noqa: PLC0415

        from experiments.post_training.task_curation.calibration_inventory import (  # noqa: PLC0415
            CALIBRATION_SOLUTION_BLOCKER,
            task_blockers,
        )

        if has_oracle_solution(task):
            raise ValueError("No-oracle sample unexpectedly contains an oracle")
        if request.get("docker_build_execution") is None:
            measured = task_blockers(task)
            if "task_spec_unresolved_build" in measured:
                return {
                    "task_id": original.id,
                    "state": "unavailable",
                    "outcome": None,
                    "detail": "Static Docker build route is not bound to qualification evidence",
                }
        else:
            from taskcompendium.models import DockerBuildExecution  # noqa: PLC0415

            measured = task_blockers(task, docker_build=DockerBuildExecution(request["docker_build_execution"]))
        blockers = sorted(measured - {CALIBRATION_SOLUTION_BLOCKER})
        return {
            "task_id": original.id,
            "state": "passed",
            "outcome": {"retained": not blockers},
            "observations": {"blockers": blockers},
        }
    raise ValueError("This worker executes static audits; physical oracle/noop controls require their registered worker")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    started = time.monotonic()
    if "records" in request:
        if request["mode"] != "static":
            raise ValueError("Provider controls require one owned task process per invocation")
        tasks = []
        for record in request["records"]:
            item = {**request, "record": record}
            try:
                tasks.append(run_probe(item))
            except Exception as error:
                tasks.append(
                    {
                        "task_id": json.loads(record["task_spec"])["id"],
                        "state": "unavailable",
                        "outcome": None,
                        "detail": f"{type(error).__name__}: {error}",
                    }
                )
        args.output.write_text(
            json.dumps({"tasks": tasks, "elapsed_seconds": time.monotonic() - started}, sort_keys=True) + "\n"
        )
        return
    try:
        result = run_probe(request)
    except Exception as error:
        result = {
            "task_id": json.loads(request["record"]["task_spec"])["id"],
            "state": "unavailable",
            "outcome": None,
            "detail": f"{type(error).__name__}: {error}",
        }
    result["elapsed_seconds"] = time.monotonic() - started
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
