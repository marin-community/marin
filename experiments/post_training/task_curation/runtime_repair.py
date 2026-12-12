# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair the combined mix's runtime and source-judge declarations."""

import base64
import hashlib
import json
import shlex
from collections.abc import Mapping

import tomlkit
from shellbox.image import DockerBuildContext
from taskcompendium.models import TaskResource, TaskSpec
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.swe_rebench_training import SWE_REBENCH_DATASET
from experiments.post_training.task_curation.tasktrove.harbor_export import archive_bytes

MATH_TIR_IMAGE = (
    "ghcr.io/marin-community/rl-data-nemo-skills-sandbox@sha256:"
    "fdf1637dd948d0aacda5c3c3d023273f3b5476cc6dbda24a80715597b66f1b67"
)
REASONING_GYM_LOCK = (
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/"
    "images/env-e5891dc7192e1b35/2026.10.08/requirements.lock"
)
CURRICULUM_EASY_LOCK = "s3://marin-us-east-02a/marin/images/env-278169f50750da36/2026.10.08/requirements.lock"


def curriculum_easy_daytona(task_json: str, build: DockerBuildContext) -> str:
    """Move the frozen curriculum verifier lock into its equivalent Daytona build."""
    task = TaskSpec.model_validate_json(task_json).model_dump(mode="json")
    if not task["id"].startswith("tasktrove-curriculum_easy-"):
        raise ValueError(f"Expected a curriculum_easy task: {task['id']}")
    environment = task["grader"]["placement"]["environment"]
    if environment["packages_lock"] != CURRICULUM_EASY_LOCK:
        raise ValueError(f"Unexpected curriculum_easy verifier lock: {task['id']}")
    environment.update(packages_lock=None, docker_build=build.model_dump(mode="json"), required_backend="daytona")
    TaskSpec.model_validate(task)
    return json.dumps(task, separators=(",", ":"), ensure_ascii=False)


def substitute_reply_judge(task_json: str, original_model: str, substitute_model: str) -> str:
    """Replace one reply grader's model while retaining its scorer and prompts."""
    task = json.loads(task_json)
    grader = task["grader"]
    if grader["kind"] != "verifyit" or grader["mode"] != "judge" or grader.get("placement") is not None:
        raise ValueError(f"Expected an in-process reply judge: {task['id']}")
    if grader["parameters"]["model"] != original_model:
        raise ValueError(f"Reply judge does not name {original_model}: {task['id']}")
    grader["parameters"]["model"] = substitute_model
    TaskSpec.model_validate(task)
    return json.dumps(task, separators=(",", ":"), ensure_ascii=False)


def relocate_registry_images(task_json: str, images: Mapping[str, str]) -> str:
    """Relocate pinned images and Dockerfile bases, preserving the task's execution contract."""
    task = json.loads(task_json)

    def replace_images(value):
        if isinstance(value, list):
            for item in value:
                replace_images(item)
            return
        if not isinstance(value, dict):
            return
        if value.get("docker_image") in images:
            value["docker_image"] = images[value["docker_image"]]
        source = value.get("source")
        if value.get("path", "").rsplit("/", 1)[-1] == "Dockerfile" and isinstance(source, dict):
            original = base64.b64decode(source["content_base64"]).decode()
            migrated = original
            for before, after in images.items():
                migrated = migrated.replace(before, after)
            if migrated != original:
                source["content_base64"] = base64.b64encode(migrated.encode()).decode()
        for item in value.values():
            replace_images(item)

    original_resources = task["resources"]["verifier"]
    before_resources = json.dumps(original_resources, sort_keys=True)
    replace_images(task)
    if json.dumps(task["resources"]["verifier"], sort_keys=True) != before_resources:
        resources = task["resources"]["verifier"]
        files = {resource["path"]: resource_bytes(TaskResource.model_validate(resource)) for resource in resources}
        modes = {resource["path"]: resource["mode"] for resource in resources if resource.get("mode")}
        if "native_archive_sha256" in task["labels"]:
            task["labels"]["native_archive_sha256"] = hashlib.sha256(archive_bytes(files, modes)).hexdigest()
    TaskSpec.model_validate(task)
    return json.dumps(task, separators=(",", ":"), ensure_ascii=False)


def reasoning_gym_daytona(task_json: str, image: str) -> str:
    """Move the frozen Reasoning Gym grader environment to its qualified image."""
    task = json.loads(task_json)
    grader = task["grader"]
    if not task["id"].startswith("nemotron_ultra_rlvr1_ultra_sft_step3200_reasoning_gym-"):
        raise ValueError(f"Expected the Reasoning Gym v11 cohort: {task['id']}")
    environment = grader["placement"]["environment"]
    if grader["timeout"] != 60 or environment["packages_lock"] != REASONING_GYM_LOCK:
        raise ValueError(f"Unexpected Reasoning Gym grader contract: {task['id']}")
    environment.update(packages_lock=None, docker_image=image, required_backend="daytona")
    environment["environment_variables"] = {**environment["environment_variables"], "NLTK_DATA": "/srv/nltk_data"}
    TaskSpec.model_validate(task)
    return json.dumps(task, separators=(",", ":"), ensure_ascii=False)


def math_tir_image(task_json: str, image: str) -> str:
    """Replace only the retained math task's image, preserving its serialized fields."""
    task = json.loads(task_json)
    requirements = task["environment_requirements"]
    if requirements["docker_image"] != MATH_TIR_IMAGE or requirements.get("required_backend") is not None:
        raise ValueError(f"Expected the unpinned-backend math_tir release: {task['id']}")
    requirements["docker_image"] = image
    TaskSpec.model_validate(task)
    return json.dumps(task, separators=(",", ":"), ensure_ascii=False)


def swe_rebench_bash(task_json: str) -> str:
    """Wrap admitted and archived setup in Bash and hash the revised package."""
    task = json.loads(task_json)
    if task["source"]["dataset"] != SWE_REBENCH_DATASET:
        raise ValueError(f"Expected the released SWE-rebench wrapper: {task['id']}")
    (script,) = task["environment_requirements"]["setup_commands"]
    resources = task["resources"]["verifier"]
    (config,) = [resource for resource in resources if resource["path"] == "task.toml"]
    document = tomlkit.parse(resource_bytes(TaskResource.model_validate(config)).decode())
    if document["environment"]["setup"]["command"] != script:
        raise ValueError(f"Archived and admitted setup differ: {task['id']}")
    # A non-login Bash preserves the image's PATH, including its Conda tools.
    command = f"bash -c {shlex.quote(script)}"
    document["environment"]["setup"]["command"] = command
    task["environment_requirements"]["setup_commands"] = [command]
    config["source"] = {
        "kind": "inline_file",
        "content_base64": base64.b64encode(tomlkit.dumps(document).encode()).decode(),
    }
    files = {resource["path"]: resource_bytes(TaskResource.model_validate(resource)) for resource in resources}
    modes = {resource["path"]: resource["mode"] for resource in resources if resource.get("mode")}
    task["labels"]["native_archive_sha256"] = hashlib.sha256(archive_bytes(files, modes)).hexdigest()
    TaskSpec.model_validate(task)
    return json.dumps(task, separators=(",", ":"), ensure_ascii=False)
