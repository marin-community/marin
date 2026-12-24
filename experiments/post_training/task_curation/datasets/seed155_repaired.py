# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired RL datasets from the #155 rollout (agentic v59 / chat v58) imported as canonical TaskSpecs.

Each source imports the private open-athena release built from the approved manifest's distinct eligible
keys and the pinned repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. The release rows preserve the
production pools' repaired TaskSpecs (task content, environment, tools and graders). License receipts
quote the upstream source license at the pinned upstream revision.
"""

import base64
from dataclasses import replace

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    LicenseEvidence,
    LicenseReceipt,
)
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import (
    TASK_SPEC_COLUMN,
    PrebuiltCohort,
    import_canonical_prebuilt,
)
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
RELEASE_VERSION = "2026.12.24.1"
RESOLVED_AT = "2026-12-24T21:50:00+00:00"
CUA_GYM_REPO = "open-athena/seed155-xlangai-cua-gym"
CUA_GYM_REVISION = "b967b82d24732eb0db1386f06d1751c6a791c240"
CUA_GYM_README_SHA256 = "844c7a2083c236e470b1deac71a22da00a93993218bcc55afa085ed3b399a33a"
CUA_GYM_SETUP_RESOURCE = "home/user/initial_setup.py"
CUA_GYM_STAGED_SETUP_RESOURCE = "setup_files/initial_setup.py"
CUA_GYM_SETUP_COMMAND = "python3 /home/user/initial_setup.py"
CUA_GYM_APT_INSTALL = "python3-tk fonts-dejavu-core dbus-x11"
CUA_GYM_EXTRA_APT_PACKAGES = ("procps", "chromium")
CUA_GYM_REPAIRED_APT_INSTALL = f"{CUA_GYM_APT_INSTALL} {' '.join(CUA_GYM_EXTRA_APT_PACKAGES)}"
CUA_GYM_PIP_INSTALL = "RUN pip install --no-cache-dir openpyxl==3.1.5 pyautogui==0.9.54"
CUA_GYM_REPAIRED_PIP_INSTALL = f"{CUA_GYM_PIP_INSTALL} ezodf==0.3.2 lxml==6.2.1"
CUA_GYM_CHROME_SYMLINK = "RUN ln -sf /usr/bin/chromium /usr/local/bin/google-chrome"


def _repair_cua_gym_dockerfile(environment: EnvironmentRequirements) -> EnvironmentRequirements:
    docker_build = environment.docker_build
    if docker_build is None:
        raise ValueError("CUA-Gym requires a docker_build environment")
    files = list(docker_build.files)
    indexes = [index for index, resource in enumerate(files) if resource.path == "Dockerfile"]
    if len(indexes) != 1:
        raise ValueError(f"CUA-Gym requires one Dockerfile, found {len(indexes)}")
    index = indexes[0]
    dockerfile = base64.b64decode(files[index].source.content_base64).decode("utf-8")
    changed = False
    if any(package not in dockerfile for package in CUA_GYM_EXTRA_APT_PACKAGES):
        if CUA_GYM_APT_INSTALL not in dockerfile:
            raise ValueError("CUA-Gym Dockerfile is missing the expected apt install line")
        dockerfile = dockerfile.replace(CUA_GYM_APT_INSTALL, CUA_GYM_REPAIRED_APT_INSTALL, 1)
        changed = True
    if "ezodf==" not in dockerfile or "lxml==" not in dockerfile:
        if CUA_GYM_PIP_INSTALL not in dockerfile:
            raise ValueError("CUA-Gym Dockerfile is missing the expected pip install line")
        dockerfile = dockerfile.replace(CUA_GYM_PIP_INSTALL, CUA_GYM_REPAIRED_PIP_INSTALL, 1)
        changed = True
    if "google-chrome" not in dockerfile:
        dockerfile = f"{dockerfile.rstrip()}\n{CUA_GYM_CHROME_SYMLINK}\n"
        changed = True
    if changed:
        updated_source = files[index].source.model_copy(
            update={"content_base64": base64.b64encode(dockerfile.encode("utf-8")).decode("ascii")}
        )
        files[index] = files[index].model_copy(update={"source": updated_source})
        docker_build = docker_build.model_copy(update={"files": tuple(files)})
    return environment.model_copy(update={"docker_build": docker_build})


def repair_cua_gym_task(task: TaskSpec) -> TaskSpec:
    """Stage the desktop setup script under /setup_files and install missing image packages."""
    worker = list(task.resources.worker)
    matches = [index for index, resource in enumerate(worker) if resource.path == CUA_GYM_SETUP_RESOURCE]
    if len(matches) != 1:
        raise ValueError(f"{task.id}: expected one {CUA_GYM_SETUP_RESOURCE} worker resource, found {len(matches)}")
    worker[matches[0]] = worker[matches[0]].model_copy(update={"path": CUA_GYM_STAGED_SETUP_RESOURCE})

    environment = _repair_cua_gym_dockerfile(task.environment_requirements)
    commands = list(environment.setup_commands)
    if len(commands) != 3 or commands[1].strip() != CUA_GYM_SETUP_COMMAND:
        raise ValueError(f"{task.id}: unexpected CUA-Gym setup commands {commands!r}")
    combined = f"set -eu\npython3 /{CUA_GYM_STAGED_SETUP_RESOURCE}\n{commands[2]}"
    updated_environment = environment.model_copy(update={"setup_commands": (commands[0], combined)})
    return task.model_copy(
        update={
            "environment_requirements": updated_environment,
            "resources": task.resources.model_copy(update={"worker": tuple(worker)}),
        }
    )


def convert_cua_gym_row(row: RawRow, _context: ConversionContext) -> TaskSpec:
    """Read a CUA-Gym canonical TaskSpec and repair its resource-dependent setup command."""
    return repair_cua_gym_task(TaskSpec.model_validate_json(row.data[TASK_SPEC_COLUMN]))


def _cua_gym_source() -> RlDataSource[CurationRecipe]:
    info = SourceInfo(
        origin=SourceOrigin.XLANGAI,
        upstream_dataset="CUA-Gym",
        upstream_name="xlangai/CUA-Gym",
        subset=None,
        variant=None,
        build_path="Pinned repaired #155 rollout TaskSpec release",
        data_restriction=DataRestriction.OPEN,
        family="computer-use",
        tags=("agentic", "computer-use", "vision"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(CUA_GYM_REPO, CUA_GYM_REVISION),
        license_receipt=_license_receipt(
            "xlangai:CUA-Gym",
            CUA_GYM_REPO,
            CUA_GYM_REVISION,
            CUA_GYM_README_SHA256,
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        notes=(
            "Repaired #155 agentic TaskSpecs for xlangai/CUA-Gym: 32 distinct eligible keys from the approved"
            " v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9."
            " Upstream pin ['3c021d06e2b01bbb6ad28cfddec41d856e4a78c5']. Private canonical release"
            f" {CUA_GYM_REPO}@{CUA_GYM_REVISION}."
        ),
    )
    recipe = CurationRecipe(
        name="xlangai-cua-gym",
        version=RELEASE_VERSION,
        source=HfSource(CUA_GYM_REPO, CUA_GYM_REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
        convert=convert_cua_gym_row,
        intended_use=IntendedUse.TRAIN,
    )
    return RlDataSource(info=info, config=recipe, pipeline=process_rows)


def _license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line):
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=repo,
        revision=revision,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/README.md",
                kind="readme_license",
                sha256=readme_sha256,
                license_ids=list(license_ids),
                quoted_lines=[license_line],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _release(
    source_id,
    origin,
    upstream_dataset,
    subset,
    variant,
    upstream_name,
    family,
    tags,
    notes,
    repo,
    revision,
    rows,
    readme_sha256,
    license_ids,
    license_line,
):
    cohort = PrebuiltCohort(
        name=source_id.replace(":", "-").replace("/", "-").replace("@", "-").lower(),
        version=RELEASE_VERSION,
        repo=repo,
        revision=revision,
        expected_rows=rows,
    )
    info = SourceInfo(
        origin=origin,
        upstream_dataset=upstream_dataset,
        upstream_name=upstream_name,
        subset=subset,
        variant=variant,
        build_path="Pinned repaired #155 rollout TaskSpec release",
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=tags,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(repo, revision),
        license_receipt=_license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line),
        notes=notes,
    )
    return RlDataSource(info=replace(info, dataset=cohort.dataset), config=cohort, pipeline=import_canonical_prebuilt)


def sources() -> list[RlDataSource]:
    return [
        _release(
            "AI-Institute-BSC:SystemVerilog-RL-12k",
            SourceOrigin.AI_INSTITUTE_BSC,
            "SystemVerilog-RL-12k",
            None,
            None,
            "AI-Institute-BSC/SystemVerilog-RL-12k",
            "hardware-design",
            ("agentic", "systemverilog", "verilog"),
            "Repaired #155 agentic TaskSpecs for AI-Institute-BSC/SystemVerilog-RL-12k: 10,565 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['AI-Institute-BSC/SystemVerilog-RL-12k@68e44713d828dd25867b00303439c4f7044f6e5f']. Private canonical release open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k@b5f6588373601819a98003602afc98be29fd0b2c.",
            "open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k",
            "b5f6588373601819a98003602afc98be29fd0b2c",
            10565,
            "8d4161c4033bf8a5ea3e2bd5a355d8bb74251136588c5e2d67a086e95c54d269",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "ByteDance-Seed:BeyondAIME@fuzzed",
            SourceOrigin.BYTEDANCE_SEED,
            "BeyondAIME",
            None,
            "fuzzed",
            "ByteDance-Seed/BeyondAIME (fuzzed)",
            "math-answer",
            ("agentic", "math", "fuzzed"),
            "Repaired #155 agentic TaskSpecs for ByteDance-Seed/BeyondAIME (fuzzed): 56 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['ByteDance-Seed/BeyondAIME@c705198ae1043810b1e1693bd879250b51a7a523+fuzzed:rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']. Private canonical release open-athena/seed155-bytedance-seed-beyondaime-fuzzed@b345a5d03f1795ffc5563e1623f8c5fd9cb5669f.",
            "open-athena/seed155-bytedance-seed-beyondaime-fuzzed",
            "b345a5d03f1795ffc5563e1623f8c5fd9cb5669f",
            56,
            "49c72a863da04cae85f23cb8323bbe9b77a456384f83c35a719f5c7c23c6fd64",
            ["cc0-1.0"],
            "Upstream source license: cc0-1.0",
        ),
        _release(
            "FineEnvs:geoguesser-tasks",
            SourceOrigin.FINEENVS,
            "geoguesser-tasks",
            None,
            None,
            "FineEnvs/geoguesser-tasks",
            "vision-qa",
            ("agentic", "vision", "geo"),
            "Repaired #155 agentic TaskSpecs for FineEnvs/geoguesser-tasks: 32 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['FineEnvs/geoguesser-tasks@d47fbdf0a69bc0c32e1a5d7006144e47cf7f684b']. Private canonical release open-athena/seed155-fineenvs-geoguesser-tasks@05397a5258fe41b11dfbd569aa22cf8093432be6.",
            "open-athena/seed155-fineenvs-geoguesser-tasks",
            "05397a5258fe41b11dfbd569aa22cf8093432be6",
            32,
            "617c5bfe27f8062aac4f0dd8dec75ecdf6a2c4d93a6d0a6a2895b77a1f2fec0f",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "PrincetonPLI:Goedel-Prover-V3-train/v3-repaired",
            SourceOrigin.PRINCETON_PLI,
            "Goedel-Prover-V3-train",
            "v3-repaired",
            None,
            "Goedel v3",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for Goedel v3: 209 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['PrincetonPLI/Goedel-Prover-V3-train@2205e193110016515f81a5a799e2526910159add']. Private canonical release open-athena/seed155-goedel-v3@b6860f421c145ce82261f48f7f99ba1fee1a35e4.",
            "open-athena/seed155-goedel-v3",
            "b6860f421c145ce82261f48f7f99ba1fee1a35e4",
            209,
            "835fed8e2817a8099a7d8d9b232862e54fd19dcd7d17bd1f9da76a33e67473d9",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_completion",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_completion",
            None,
            "GoedelLM:RL_dataset_V2/lean4_completion",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for GoedelLM:RL_dataset_V2/lean4_completion: 19,969 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion@bef7035246fba066bf8a5b7a9e062b9c58aaaeb9.",
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion",
            "bef7035246fba066bf8a5b7a9e062b9c58aaaeb9",
            19969,
            "1276c1976f17248db663d7dd1df04096098f01fcbebfe8a15d35d23cbbbee8a3",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_revision",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_revision",
            None,
            "GoedelLM:RL_dataset_V2/lean4_revision",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for GoedelLM:RL_dataset_V2/lean4_revision: 19,971 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision@29a8ce441e284684790569f93279c46e4287fde9.",
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision",
            "29a8ce441e284684790569f93279c46e4287fde9",
            19971,
            "fd6b633e442c578086ceadcb002d8a96288c94c03f90d009d74972cb7f89053e",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "MBZUAI:medix-rl-data",
            SourceOrigin.MBZUAI,
            "medix-rl-data",
            None,
            None,
            "MBZUAI/medix-rl-data",
            "medical-vision-qa",
            ("vision", "medical", "chat"),
            "Repaired #155 chat TaskSpecs for MBZUAI/medix-rl-data: 32 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['MBZUAI/medix-rl-data@1ab805fac30e50527e9ff8644ce5ba7a663a6057']. Private canonical release open-athena/seed155-mbzuai-medix-rl-data@ec1563754bf4a9a30b315f70f50c00beb066eeaa.",
            "open-athena/seed155-mbzuai-medix-rl-data",
            "ec1563754bf4a9a30b315f70f50c00beb066eeaa",
            32,
            "2295cb8b042e7fcb9574a7ecd16aca1b8e0f4fc188f93b49b1f531a8ade61f81",
            ["cc"],
            "Upstream source license: cc",
        ),
        _release(
            "Praha-Labs:tikz-qwen4-datikz-422k",
            SourceOrigin.PRAHA_LABS,
            "tikz-qwen4-datikz-422k",
            None,
            None,
            "Praha-Labs/tikz-qwen4-datikz-422k",
            "diagram-rendering",
            ("agentic", "tikz", "latex"),
            "Repaired #155 agentic TaskSpecs for Praha-Labs/tikz-qwen4-datikz-422k: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['Praha-Labs/tikz-qwen4-datikz-422k@e28d09cbdd717dfc0cb3e7b219135132fd446bf3']. Private canonical release open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k@fad4884d86e5640236264a99ad991855929f5a9e.",
            "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k",
            "fad4884d86e5640236264a99ad991855929f5a9e",
            20000,
            "87d10022fd1332daaae92719b544f572605f1d7df7e5d7613d9179a1a3021d9e",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Tiger-lab:WebInstruct-verified",
            SourceOrigin.TIGER_LAB,
            "WebInstruct-verified",
            None,
            None,
            "TIGER-Lab/WebInstruct-verified",
            "instruction-following",
            ("agentic", "math", "instruction-following"),
            "Repaired #155 agentic TaskSpecs for TIGER-Lab/WebInstruct-verified: 19,881 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['TIGER-Lab/WebInstruct-verified@3e8a350b3a935d68fe70bdf379692500abc9ff51']. Private canonical release open-athena/seed155-tiger-lab-webinstruct-verified@cbaf09eee6238049d453035426d13c8da71b1c65.",
            "open-athena/seed155-tiger-lab-webinstruct-verified",
            "cbaf09eee6238049d453035426d13c8da71b1c65",
            19881,
            "5de902d2e352a496e8c71fd3853c3442beea9263f90a5c2220b6b7719f52924a",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-citation-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            "Repaired #155 agentic TaskSpecs for TaskTrove:laion__nemotron-gym-instruction-following-citation-v2: 9,033 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2@3fe864c221ffe2279f794390e64f73bb229363d1.",
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2",
            "3fe864c221ffe2279f794390e64f73bb229363d1",
            9033,
            "6649bf90c0957380cf627e30a7d7ef0c0e4331344acf00a970237885fb5aedda",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-freeform-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            "Repaired #155 agentic TaskSpecs for TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2: 8,869 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2@e1ce6767a1c9700e1e21b7af9abec76b148410ff.",
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2",
            "e1ce6767a1c9700e1e21b7af9abec76b148410ff",
            8869,
            "83c83a43037499ff8fc6183fc780fb2be54ecb1cba0b944b0ff7bf364aa49cce",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__toolscale-v4",
            SourceOrigin.TASKTROVE,
            "laion__toolscale-v4",
            None,
            None,
            "TaskTrove:laion__toolscale-v4",
            "tool-use",
            ("agentic", "tool-use"),
            "Repaired #155 agentic TaskSpecs for TaskTrove:laion__toolscale-v4: 4,048 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release open-athena/seed155-tasktrove-laion-toolscale-v4@194a6006e8d38c0405a7bd0a0d7bb5e618f91b51.",
            "open-athena/seed155-tasktrove-laion-toolscale-v4",
            "194a6006e8d38c0405a7bd0a0d7bb5e618f91b51",
            4048,
            "73095c4935a620c8c8d43b41e3d6591a883d7e6310717829377c794f98bb8f54",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "alea-institute:alea-web-svg",
            SourceOrigin.ALEA_INSTITUTE,
            "alea-web-svg",
            None,
            None,
            "alea-institute/alea-web-svg",
            "svg-rendering",
            ("agentic", "svg", "geometry"),
            "Repaired #155 agentic TaskSpecs for alea-institute/alea-web-svg: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['alea-institute/alea-web-svg@f09291b2fc865ffaab910faa1ca96d64dbd18d4d']. Private canonical release open-athena/seed155-alea-institute-alea-web-svg@f9f05e4767f9c739c46c93817576874e8694e7e1.",
            "open-athena/seed155-alea-institute-alea-web-svg",
            "f9f05e4767f9c739c46c93817576874e8694e7e1",
            20000,
            "c428fc7ab691afd086f3b59b76f9c6ac0a9d1b08ec1719efca61b3dfba6afb5b",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "ccore:ThreeJS-3D-Scenes-v2",
            SourceOrigin.CCORE,
            "ThreeJS-3D-Scenes-v2",
            None,
            None,
            "ccore/ThreeJS-3D-Scenes-v2",
            "threejs",
            ("agentic", "threejs", "web"),
            "Repaired #155 agentic TaskSpecs for ccore/ThreeJS-3D-Scenes-v2: 5,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['370b2cf95727666a3ac570f7fdb3f63f4552d382']. Private canonical release open-athena/seed155-ccore-threejs-3d-scenes-v2@02874d7a5f313879e6c76ad0880eb0ec38146cee.",
            "open-athena/seed155-ccore-threejs-3d-scenes-v2",
            "02874d7a5f313879e6c76ad0880eb0ec38146cee",
            5000,
            "ec175348833a71430dfdcf60f8c2f2800c018d6a70eb09a9d8464299075c86d7",
            ["mit"],
            "Upstream source license: mit",
        ),
        _release(
            "crawlshark:text-to-svg",
            SourceOrigin.CRAWLSHARK,
            "text-to-svg",
            None,
            None,
            "crawlshark/text-to-svg",
            "svg-rendering",
            ("agentic", "svg", "drawing"),
            "Repaired #155 agentic TaskSpecs for crawlshark/text-to-svg: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['crawlshark/text-to-svg@83cc50128306547b9cd57db5cf962f427dcb553b']. Private canonical release open-athena/seed155-crawlshark-text-to-svg@1739235ee81a8976c875a6766eebfdf0d3aad3e6.",
            "open-athena/seed155-crawlshark-text-to-svg",
            "1739235ee81a8976c875a6766eebfdf0d3aad3e6",
            20000,
            "02e3ff4c74cc2ef609cfb9daab5569cd88d37286e89b103a7212ae7c982ebc6d",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "datajuicer:VeriSciQA",
            SourceOrigin.DATAJUICER,
            "VeriSciQA",
            None,
            None,
            "datajuicer/VeriSciQA",
            "science-vision-qa",
            ("vision", "science", "chat"),
            "Repaired #155 chat TaskSpecs for datajuicer/VeriSciQA: 32 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['datajuicer/VeriSciQA@4bcedd981e57436242fa95ae07ef01ed90b52d65']. Private canonical release open-athena/seed155-datajuicer-verisciqa@1d2c3c087718a191eb8d4994d73f87d5a0acc5a1.",
            "open-athena/seed155-datajuicer-verisciqa",
            "1d2c3c087718a191eb8d4994d73f87d5a0acc5a1",
            32,
            "50475f1fb7a77699726994851ebd649bd5a0d3baba256926f33156b1f020dfc3",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "dattasid:draftforge-cad-engineering-drawings",
            SourceOrigin.DATTASID,
            "draftforge-cad-engineering-drawings",
            None,
            None,
            "dattasid/draftforge-cad-engineering-drawings",
            "cad",
            ("agentic", "cad", "vision"),
            "Repaired #155 agentic TaskSpecs for dattasid/draftforge-cad-engineering-drawings: 32 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['dattasid/draftforge-cad-engineering-drawings@c9bd71eaf44075f8a589f38297d5b4312cd9dafa']. Private canonical release open-athena/seed155-dattasid-draftforge-cad-engineering-drawings@7d781e524347a835d6f34c24f91f80da12523fd6.",
            "open-athena/seed155-dattasid-draftforge-cad-engineering-drawings",
            "7d781e524347a835d6f34c24f91f80da12523fd6",
            32,
            "1c06a125ed77c64384d1279f2ac9554d7d367abcc3831dbb32cecc0701423fb5",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "extreme1228:ScaleCUA",
            SourceOrigin.EXTREME1228,
            "ScaleCUA",
            None,
            None,
            "extreme1228/ScaleCUA",
            "computer-use",
            ("agentic", "computer-use"),
            "Repaired #155 agentic TaskSpecs for extreme1228/ScaleCUA: 4 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['extreme1228/ScaleCUA@ca4266e614883a8bed5b8e9caf4f0fcbccb6a023']. Private canonical release open-athena/seed155-extreme1228-scalecua@86563324afa7cbc4876981aef144c147f8193d0c.",
            "open-athena/seed155-extreme1228-scalecua",
            "86563324afa7cbc4876981aef144c147f8193d0c",
            4,
            "b1397647f372068cde56297fe805398b2677bea832ba06b3974d0f24a5bca8e6",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
        _release(
            "kyhe:spec-first-geometry-tikz",
            SourceOrigin.KYHE,
            "spec-first-geometry-tikz",
            None,
            None,
            "kyhe/spec-first-geometry-tikz",
            "diagram-rendering",
            ("agentic", "tikz", "geometry"),
            "Repaired #155 agentic TaskSpecs for kyhe/spec-first-geometry-tikz: 16,242 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['kyhe/spec-first-geometry-tikz@7656a85f9dedd2338c310cf5c85f37064757f8bb']. Private canonical release open-athena/seed155-kyhe-spec-first-geometry-tikz@9eae2567bc20050b1a31f1023e4cd69a525223c1.",
            "open-athena/seed155-kyhe-spec-first-geometry-tikz",
            "9eae2567bc20050b1a31f1023e4cd69a525223c1",
            16242,
            "e65f6148d5f28d67239edbb45e40a3609c67a0302e1450af1a5be1ed55facd94",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "marcusm117:ProofNet-Verified@fuzzed",
            SourceOrigin.MARCUSM117,
            "ProofNet-Verified",
            None,
            "fuzzed",
            "marcusm117:ProofNet-Verified (fuzzed)",
            "math-proof",
            ("agentic", "lean", "theorem-proving", "fuzzed"),
            "Repaired #155 agentic TaskSpecs for marcusm117:ProofNet-Verified (fuzzed): 69 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['marcusm117/ProofNet-Verified@08d4c516eb92d2c1442612a1e5afd5d25d86f4e4+fuzzed:rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']. Private canonical release open-athena/seed155-marcusm117-proofnet-verified-fuzzed@8d6acf38418b5ad6473fa09c41b5cb5e6af02213.",
            "open-athena/seed155-marcusm117-proofnet-verified-fuzzed",
            "8d6acf38418b5ad6473fa09c41b5cb5e6af02213",
            69,
            "aff1be81cf267db22309c56ddb082a3fd040ef0b35f8fb40073ddcb8df8813c2",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Nvidia:Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            SourceOrigin.NVIDIA,
            "Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            None,
            None,
            "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            "tool-use",
            ("agentic", "tool-use", "conversational"),
            "Repaired #155 agentic TaskSpecs for nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1@9715a833ae2de4863e321067211f25efe42f6ebe']. Private canonical release open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1@c3876887ed3625e9146d89f91c48044d23d13795.",
            "open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1",
            "c3876887ed3625e9146d89f91c48044d23d13795",
            20000,
            "bc8e9a3285778dddb55e9266250fa928f275020eb8a639252f930d0c15f524f7",
            ["openmdw-1.1"],
            "Upstream source license: openmdw-1.1",
        ),
        _release(
            "piyushgupta53:english-to-latex-notation-sft",
            SourceOrigin.PIYUSHGUPTA53,
            "english-to-latex-notation-sft",
            None,
            None,
            "piyushgupta53:english-to-latex-notation-sft",
            "math-notation",
            ("agentic", "latex", "math"),
            "Repaired #155 agentic TaskSpecs for piyushgupta53:english-to-latex-notation-sft: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['piyushgupta53/english-to-latex-notation-sft@9301953a5c7928b4a6cc34f1eb5ac580bf2228b9']. Private canonical release open-athena/seed155-piyushgupta53-english-to-latex-notation-sft@dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686.",
            "open-athena/seed155-piyushgupta53-english-to-latex-notation-sft",
            "dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686",
            20000,
            "b3d371f6a107bfb1af9454f1441e0d9ed7ee980bc613addd4cfc948463296c10",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "project-numina:Kimina-Prover-Promptset",
            SourceOrigin.PROJECT_NUMINA,
            "Kimina-Prover-Promptset",
            None,
            None,
            "project-numina/Kimina-Prover-Promptset",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for project-numina/Kimina-Prover-Promptset: 19,789 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['project-numina/Kimina-Prover-Promptset@3009c548d90160d0f5e963d72238610c6732f812']. Private canonical release open-athena/seed155-project-numina-kimina-prover-promptset@79cc361cd34b71518fbabb4e48e7f1c19925c84f.",
            "open-athena/seed155-project-numina-kimina-prover-promptset",
            "79cc361cd34b71518fbabb4e48e7f1c19925c84f",
            19789,
            "52c5572276bf61d74ac805ca8ed277288cde7792bba31c9b9e27026ba6063a20",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
        _release(
            "sagawa:ZINC-canonicalized",
            SourceOrigin.SAGAWA,
            "ZINC-canonicalized",
            None,
            None,
            "sagawa/ZINC-canonicalized",
            "chemistry",
            ("agentic", "chemistry", "smiles"),
            "Repaired #155 agentic TaskSpecs for sagawa/ZINC-canonicalized: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['sagawa/ZINC-canonicalized@5497e797c551617bc1d94a859e4f3429f3d0b32d']. Private canonical release open-athena/seed155-sagawa-zinc-canonicalized@cd42695a6636f350d08beccad159cf77a86f3023.",
            "open-athena/seed155-sagawa-zinc-canonicalized",
            "cd42695a6636f350d08beccad159cf77a86f3023",
            20000,
            "2128106478001b8fd2c9dda5608d00b0276414c1787407564fa1b0d6d1ebbda4",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "vinod-anbalagan:chart-reasoning-verified",
            SourceOrigin.VINOD_ANBALAGAN,
            "chart-reasoning-verified",
            None,
            None,
            "vinod-anbalagan/chart-reasoning-verified",
            "chart-reasoning",
            ("agentic", "vision", "chart"),
            "Repaired #155 agentic TaskSpecs for vinod-anbalagan/chart-reasoning-verified: 32 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['vinod-anbalagan/chart-reasoning-verified@05eaa0153e41abcdcc76879bbcc1f6b0db3e2f27']. Private canonical release open-athena/seed155-vinod-anbalagan-chart-reasoning-verified@00dffc18130f6b9c8ae2988df53516c1468fe290.",
            "open-athena/seed155-vinod-anbalagan-chart-reasoning-verified",
            "00dffc18130f6b9c8ae2988df53516c1468fe290",
            32,
            "396c7661c611abf74b0c588c1459e050b47f7905ac744d57fb7bd3bf7680e928",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _cua_gym_source(),
    ]
