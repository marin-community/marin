# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Show one ProgramGym package's network declarations before and after the converter's rewrite."""

import json
import tomllib
from pathlib import Path

from huggingface_hub import snapshot_download
from taskcompendium.importers.harbor.config import HarborTaskConfig
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets import programgym
from experiments.post_training.task_curation.datasets.programgym import lower_offline
from experiments.post_training.task_curation.harbor_packages import package_archive

REPO = "ProgramGym/programgym-1648"
REVISION = "f5316a06083461745124f8e12b290b4733356402"
NAME = "003random--getjs.4346a2d"


def main() -> None:
    root = Path(
        snapshot_download(
            REPO, repo_type="dataset", revision=REVISION, local_dir="/tmp/programgym-one", allow_patterns=[f"{NAME}/**"]
        )
    )
    directory = root / NAME
    before = tomllib.loads((directory / "task.toml").read_text())
    print(f"BEFORE {json.dumps(before, sort_keys=True, default=str)}", flush=True)
    print(f"AGENT {json.dumps(before.get('agent'), sort_keys=True, default=str)}", flush=True)
    print(f"ENVIRONMENT {json.dumps(before.get('environment'), sort_keys=True, default=str)}", flush=True)
    print(f"VERIFIER {json.dumps(before.get('verifier'), sort_keys=True, default=str)}", flush=True)

    rejected = programgym._offline_network(before)
    print(f"REJECTED {rejected}", flush=True)
    print(f"AFTER_ENVIRONMENT {json.dumps(before.get('environment'), sort_keys=True, default=str)}", flush=True)
    print(f"AFTER_AGENT {json.dumps(before.get('agent'), sort_keys=True, default=str)}", flush=True)

    config = HarborTaskConfig.model_validate(before)
    print(
        f"RESOLVED environment={config.environment.network.value} agent_internet={config.agent_internet} "
        f"verifier_internet={config.verifier_internet} verifier_environment={config.verifier_environment.network.value}",
        flush=True,
    )
    row = RawRow(
        id=f"ProgramGym:programgym-1648:{NAME}",
        source=Source(dataset=REPO, revision=REVISION, row=NAME, importer_revision="1"),
        data={"name": NAME, "archive": package_archive(directory)},
    )
    task = programgym.convert(row, ConversionContext({}, None))
    print(f"TASK agent_network={task.environment_requirements.network.value}", flush=True)
    placement = task.grader.placement
    print(f"TASK grader_network={getattr(placement.environment, 'network', None)}", flush=True)


if __name__ == "__main__":
    main()
