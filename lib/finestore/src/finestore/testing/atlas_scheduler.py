# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stateful external-scheduler substitute shared by independent test processes."""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from finestore.atlas.dispatch import DispatchPlan, dispatch_plan_sha256
from finestore.atlas.reconciliation import OpenDispatch, RunningDispatch, TerminalDispatch, UnresolvedDispatch

Observation = RunningDispatch | TerminalDispatch


@dataclass(frozen=True)
class FileScheduler:
    """Files model an external provider's durable state, never the Atlas authority."""

    root: Path
    exit_after_acceptance: bool = False

    @contextmanager
    def prepare(self, plan: DispatchPlan) -> Iterator["PreparedFileDispatch"]:
        self.root.mkdir(parents=True, exist_ok=True)
        yield PreparedFileDispatch(self, plan)

    def lookup(self, dispatch: OpenDispatch) -> RunningDispatch | TerminalDispatch | UnresolvedDispatch:
        path = self.root / f"{dispatch.id}.json"
        if not path.exists():
            return UnresolvedDispatch(reason="scheduler substitute has no accepted job")
        value = json.loads(path.read_text())
        return TypeAdapter(Observation).validate_python(value["observation"])

    def submit(self, plan: DispatchPlan) -> None:
        path = self.root / f"{plan.intent_id}.json"
        self.root.mkdir(parents=True, exist_ok=True)
        value = {
            "digest": dispatch_plan_sha256(plan),
            "observation": RunningDispatch(scheduler_job=plan.scheduler_job_name).model_dump(mode="json"),
        }
        with path.open("x") as stream:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if self.exit_after_acceptance:
            os._exit(73)

    def terminal(self, dispatch: OpenDispatch, observation: TerminalDispatch) -> None:
        path = self.root / f"{dispatch.id}.json"
        value = json.loads(path.read_text())
        value["observation"] = observation.model_dump(mode="json")
        path.write_text(json.dumps(value))


@dataclass(frozen=True)
class PreparedFileDispatch:
    scheduler: FileScheduler
    plan: DispatchPlan

    def submit(self) -> None:
        self.scheduler.submit(self.plan)
