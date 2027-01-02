# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Marin's MuJoCo control-observable tasks, graded by re-simulating the published model.

Each task publishes a complete MuJoCo simulation contract: the MJCF model text, the initial joint
state, the constant control input, the step count and the observable to read afterwards. The reply
is one number; the grader compiles and steps the same model with the MuJoCo build this environment
pins and scores the reply against the recomputed observable, so a guessed or hardcoded number
cannot pass. Four model families vary the physics a task exercises: a torque-driven pendulum, a
force-driven cart-pole, a damped spring slider and a free body under contact.

The task population is Marin's own registry. The pinned staged input is the exact MuJoCo wheel the
grader environment installs; conversion reads its ``METADATA`` to confirm the distribution and
version the contracts were written against.
"""

import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics
from taskcompendium.convert.script_grader import grade_script, script_package, shipped_files
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, IntendedUse, OracleCommand, RawRow, Reply
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import PHYSICS_SIMULATOR_ENVIRONMENT
from experiments.post_training.task_curation.pipeline import CurationRecipe, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).resolve().parent
DATASET = "mujoco-control-observables"
DISTRIBUTION = "mujoco"
SIMULATOR_VERSION = "3.2.3"
SOURCE_ID = source_identifier(SourceOrigin.MARIN, DATASET, "train", None)
VERSION = "2026.12.28.1"
WHEEL = "mujoco-3.2.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
WHEEL_URL = (
    "https://files.pythonhosted.org/packages/61/45/"
    "440301561a579f84d289ab47b2cc7b1a3b09862e0160ece72bbe4f17394a/" + WHEEL
)
WHEEL_SHA256 = "e46b0ca9db0c19df482cd0e6e8c95ddefcc4368b25ef28d34ed383f46f4a3bff"
LICENSE_URL = "https://raw.githubusercontent.com/google-deepmind/mujoco/3.2.3/LICENSE"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
LICENSE_LINES = ("Apache License", "Version 2.0, January 2004")
GRADER_TIMEOUT = 120.0
TOLERANCE = 1e-4
"""Absolute tolerance on a reported observable; the simulations resolve to far finer than this."""
AGENT_CPUS = 2
AGENT_MEMORY_MB = 4096
SWING_TIMESTEP = 0.002
CONTACT_TIMESTEP = 0.001
GRADE_SCRIPT = grade_script(HERE / "grade.py", *shipped_files(HERE.parent, "submission.py"))
ORACLE_PROGRAM = (HERE / "oracle.py").read_bytes()
ANSWER_FILE = "answer.txt"


def license_receipt() -> LicenseReceipt:
    """The Apache-2.0 terms of the pinned MuJoCo build the contracts are written against."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=WHEEL,
        revision=WHEEL_SHA256,
        resolved_at="2026-12-28T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=LICENSE_URL,
                kind="license_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=list(LICENSE_LINES),
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _model(body: str, actuator: str = "", *, gravity: str = "0 0 -9.81", timestep: float) -> str:
    """One MJCF document around a worldbody and, when the task drives the model, an actuator."""
    drive = f"  <actuator>\n{actuator}\n  </actuator>\n" if actuator else ""
    return (
        f'<mujoco model="{DATASET}">\n'
        f'  <compiler angle="radian"/>\n'
        f'  <option timestep="{timestep:g}" gravity="{gravity}" integrator="Euler"/>\n'
        f"  <worldbody>\n{body}\n  </worldbody>\n"
        f"{drive}</mujoco>"
    )


def _contract(
    *,
    model_xml: str,
    timestep: float,
    steps: int,
    initial: dict[str, dict[str, Any]],
    control: dict[str, float],
    observable: dict[str, Any],
    quantity: str,
    units: str,
    state_units: str,
) -> dict[str, Any]:
    return {
        "simulator": f"MuJoCo {SIMULATOR_VERSION}",
        "model_xml": model_xml,
        "timestep": timestep,
        "steps": steps,
        "initial": initial,
        "control": control,
        "observable": observable,
        "quantity": quantity,
        "units": units,
        "state_units": state_units,
        "tolerance": TOLERANCE,
    }


def pendulum(
    *, length: float, mass: float, damping: float, torque: float, initial_angle: float, duration: float
) -> dict[str, Any]:
    """A hinge pendulum with a motor applying ``torque`` for ``duration`` seconds."""
    body = (
        '    <body name="arm" pos="0 0 1.5">\n'
        f'      <joint name="hinge" type="hinge" axis="0 1 0" damping="{damping:g}"/>\n'
        f'      <geom name="rod" type="capsule" fromto="0 0 0 0 0 -{length:g}" size="0.02" mass="{mass:g}"/>\n'
        "    </body>"
    )
    actuator = '    <motor name="drive" joint="hinge" gear="1"/>'
    return _contract(
        model_xml=_model(body, actuator, timestep=SWING_TIMESTEP),
        timestep=SWING_TIMESTEP,
        steps=round(duration / SWING_TIMESTEP),
        initial={"qpos": {"hinge": initial_angle}, "qvel": {}},
        control={"drive": torque},
        observable={"kind": "qpos", "name": "hinge", "index": 0},
        quantity="the hinge angle",
        units="radians",
        state_units="the hinge angle is in radians and the model's lengths are in metres",
    )


def cart_pole(
    *,
    cart_mass: float,
    cart_damping: float,
    pole_mass: float,
    pole_damping: float,
    force: float,
    duration: float,
) -> dict[str, Any]:
    """A sliding cart carrying a hinged pole, driven by a constant force on the cart."""
    body = (
        '    <body name="cart" pos="0 0 0.25">\n'
        f'      <joint name="slide" type="slide" axis="1 0 0" damping="{cart_damping:g}"/>\n'
        f'      <geom name="cart" type="box" size="0.12 0.06 0.06" mass="{cart_mass:g}"/>\n'
        '      <body name="pole" pos="0 0 0.06">\n'
        f'        <joint name="pole" type="hinge" axis="0 1 0" damping="{pole_damping:g}"/>\n'
        f'        <geom name="pole" type="capsule" fromto="0 0 0 0 0 0.5" size="0.02" mass="{pole_mass:g}"/>\n'
        "      </body>\n"
        "    </body>"
    )
    actuator = '    <motor name="drive" joint="slide" gear="1"/>'
    return _contract(
        model_xml=_model(body, actuator, timestep=SWING_TIMESTEP),
        timestep=SWING_TIMESTEP,
        steps=round(duration / SWING_TIMESTEP),
        initial={"qpos": {"slide": 0.0, "pole": 0.0}, "qvel": {}},
        control={"drive": force},
        observable={"kind": "qpos", "name": "pole", "index": 0},
        quantity="the pole's hinge angle relative to the cart",
        units="radians",
        state_units="the cart's slide position is in metres and the pole's hinge angle is in radians",
    )


def spring_slider(
    *, mass: float, stiffness: float, damping: float, displacement: float, duration: float
) -> dict[str, Any]:
    """A mass on a spring-damper slide joint, released from ``displacement`` with gravity off."""
    body = (
        '    <body name="slider" pos="0 0 0.1">\n'
        f'      <joint name="slide" type="slide" axis="1 0 0" stiffness="{stiffness:g}" springref="0"'
        f' damping="{damping:g}"/>\n'
        f'      <geom name="mass" type="sphere" size="0.05" mass="{mass:g}"/>\n'
        "    </body>"
    )
    return _contract(
        model_xml=_model(body, gravity="0 0 0", timestep=SWING_TIMESTEP),
        timestep=SWING_TIMESTEP,
        steps=round(duration / SWING_TIMESTEP),
        initial={"qpos": {"slide": displacement}, "qvel": {}},
        control={},
        observable={"kind": "qpos", "name": "slide", "index": 0},
        quantity="the slider's position along its axis",
        units="metres",
        state_units="the slide position is in metres and gravity is disabled",
    )


def projectile(*, mass: float, velocity: tuple[float, float], height: float, duration: float) -> dict[str, Any]:
    """A free body launched from ``height`` into a plane, landing under gravity and contact."""
    body = (
        '    <geom name="floor" type="plane" size="4 4 0.1" solref="0.004 1"/>\n'
        f'    <body name="ball" pos="0 0 {height:g}">\n'
        '      <freejoint name="free"/>\n'
        f'      <geom name="ball" type="sphere" size="0.08" mass="{mass:g}" solref="0.004 1"/>\n'
        "    </body>"
    )
    return _contract(
        model_xml=_model(body, timestep=CONTACT_TIMESTEP),
        timestep=CONTACT_TIMESTEP,
        steps=round(duration / CONTACT_TIMESTEP),
        initial={"qpos": {}, "qvel": {"free": [velocity[0], 0.0, velocity[1], 0.0, 0.0, 0.0]}},
        control={},
        observable={"kind": "body", "name": "ball", "axis": 2},
        quantity="the ball's centre height",
        units="metres",
        state_units="the free joint's linear velocity is in metres per second and positions are in metres",
    )


PENDULUMS = (
    (0.4, 0.6, 0.05, 2.0, 0.9, 0.8),
    (0.7, 1.2, 0.4, 5.0, 0.2, 1.6),
    (1.0, 0.8, 1.2, -3.0, 1.4, 1.0),
    (0.55, 1.6, 0.2, 8.0, 0.6, 2.0),
    (0.85, 0.9, 0.8, 1.0, 2.0, 1.2),
)
CART_POLES = (
    (1.0, 0.2, 0.3, 0.05, 1.5, 1.0),
    (2.0, 1.0, 0.2, 0.2, 4.0, 2.0),
    (1.4, 0.05, 0.4, 0.01, -2.5, 1.5),
    (0.8, 0.6, 0.1, 0.3, 0.7, 0.9),
)
SPRINGS = (
    (1.5, 20.0, 0.5, 0.25, 2.0),
    (0.8, 60.0, 2.0, 0.15, 1.0),
    (1.0, 120.0, 0.8, 0.2, 0.5),
    (0.6, 35.0, 0.2, 0.3, 1.5),
)
PROJECTILES = (
    (0.35, (1.2, 2.5), 1.2, 1.2),
    (0.5, (0.8, 3.2), 0.9, 1.0),
    (0.25, (2.0, 1.0), 1.5, 1.4),
)


def registry() -> tuple[tuple[str, dict[str, Any]], ...]:
    """Every task in the population, in a fixed order with a stable identifier."""
    tasks: list[tuple[str, dict[str, Any]]] = []
    for index, (length, mass, damping, torque, angle, duration) in enumerate(PENDULUMS):
        tasks.append(
            (
                f"mujoco-pendulum-{index:02d}",
                pendulum(
                    length=length,
                    mass=mass,
                    damping=damping,
                    torque=torque,
                    initial_angle=angle,
                    duration=duration,
                ),
            )
        )
    for index, (cart_mass, cart_damping, pole_mass, pole_damping, force, duration) in enumerate(CART_POLES):
        tasks.append(
            (
                f"mujoco-cart-pole-{index:02d}",
                cart_pole(
                    cart_mass=cart_mass,
                    cart_damping=cart_damping,
                    pole_mass=pole_mass,
                    pole_damping=pole_damping,
                    force=force,
                    duration=duration,
                ),
            )
        )
    for index, (mass, stiffness, damping, displacement, duration) in enumerate(SPRINGS):
        tasks.append(
            (
                f"mujoco-spring-{index:02d}",
                spring_slider(
                    mass=mass,
                    stiffness=stiffness,
                    damping=damping,
                    displacement=displacement,
                    duration=duration,
                ),
            )
        )
    for index, (mass, velocity, height, duration) in enumerate(PROJECTILES):
        tasks.append(
            (
                f"mujoco-projectile-{index:02d}",
                projectile(mass=mass, velocity=velocity, height=height, duration=duration),
            )
        )
    return tuple(tasks)


def _journal(values: dict[str, Any]) -> str:
    """A joint-state mapping as the prompt writes it."""
    if not values:
        return "none"
    return ", ".join(f"`{name}` = {json.dumps(value)}" for name, value in values.items())


def prompt(contract: dict[str, Any]) -> str:
    """The public task text: the whole contract, and the reply format the grader reads."""
    observable = contract["observable"]
    if observable["kind"] in {"qpos", "qvel"}:
        read_back = f"`data.{observable['kind']}` at joint `{observable['name']}`"
    else:
        read_back = f"`data.{'site_xpos' if observable['kind'] == 'site' else 'xpos'}` of `{observable['name']}`"
    return (
        f"Simulate the MuJoCo model below with {contract['simulator']} and report "
        f"{contract['quantity']} after the final step.\n\n"
        "Model (MJCF):\n\n"
        f"```xml\n{contract['model_xml']}\n```\n\n"
        "Protocol:\n\n"
        "1. Load the model with `mujoco.MjModel.from_xml_string` and create `mujoco.MjData`.\n"
        f"2. Set the initial state before the first step: qpos {_journal(contract['initial']['qpos'])};"
        f" qvel {_journal(contract['initial']['qvel'])}. {contract['state_units'].capitalize()}.\n"
        + (
            "3. Before every step, set the actuator control "
            f"{_journal(contract['control'])}, then call `mujoco.mj_step`.\n"
            if contract["control"]
            else "3. Call `mujoco.mj_step` with no control input applied.\n"
        )
        + f"4. Take exactly {contract['steps']} steps, each of {contract['timestep']:g} s, with no other forcing, "
        "seeding or state changes.\n"
        f"5. Read {read_back} after the last step; that value is {contract['quantity']}.\n\n"
        f"Report {contract['quantity']} in {contract['units']} to at least eight significant digits; a value within "
        f"{contract['tolerance']:g} of the simulated observable is accepted. Reply with one fenced json block "
        'containing only {"value": <number>}.'
    )


def read_registry(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Confirm the staged wheel is the pinned MuJoCo build, then yield the task registry."""
    with path.open("rb") as stream, zipfile.ZipFile(stream) as wheel:
        name = next(member for member in wheel.namelist() if member.endswith(".dist-info/METADATA"))
        header = wheel.read(name).decode("utf-8").split("\n\n", 1)[0].splitlines()
    fields = dict(line.split(": ", 1) for line in header if ": " in line)
    if (fields.get("Name", "").lower(), fields.get("Version")) != (DISTRIBUTION, SIMULATOR_VERSION):
        raise ValueError(f"Staged wheel is {fields.get('Name')} {fields.get('Version')}, not {DISTRIBUTION}")
    for task_id, contract in registry():
        yield {"id": task_id, "contract": contract}


def convert(row: RawRow, context: ConversionContext) -> TaskSpec:
    contract = row.data["contract"]
    package = script_package(
        GRADE_SCRIPT,
        {"contract": contract},
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        packages_lock=required_grader_environment(context).packages_lock,
        cpus=AGENT_CPUS,
        memory_mb=AGENT_MEMORY_MB,
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=prompt(contract)),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=package.grader,
        resources=ResourceGroups(
            oracle=(
                inline_resource("oracle.py", ORACLE_PROGRAM),
                inline_resource("oracle.json", json.dumps({"contract": contract}, sort_keys=True).encode()),
            ),
            verifier=package.resources,
        ),
        tags=("rlvr", "single-turn", "simulation", "physics", "mujoco"),
        labels={"simulator": DISTRIBUTION, "simulator_version": SIMULATOR_VERSION},
    )


ORACLE_COMMAND = f"python3 /oracle.py /oracle.json {ANSWER_FILE}"


def golden(_task: TaskSpec) -> OracleCommand:
    """Run the reference solver in the task's environment; its answer file is the submission."""
    return OracleCommand(ORACLE_COMMAND, answer_file=ANSWER_FILE)


def negative(_task: TaskSpec) -> Reply:
    """A well-formed reply that states a number no simulation in this population produces."""
    return Reply(TextMessage(role="assistant", content='```json\n{"value": 0.0}\n```'))


CONTROLS = Controls(golden=golden, negative=negative, memory_mb=AGENT_MEMORY_MB)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.MARIN,
                upstream_dataset=DATASET,
                upstream_name="Marin MuJoCo control observables",
                subset="train",
                build_path="Marin physics-simulator task generator",
                family="scientific-simulator",
                tags=("rlvr", "single-turn", "simulation", "physics", "mujoco", "license:apache-2.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "Marin's own MuJoCo control tasks: each row publishes an MJCF model and a step protocol and "
                    "asks for one simulated observable, which the grader recomputes with the pinned MuJoCo build "
                    "instead of trusting a stored value. The staged input is that build's wheel."
                ),
            ),
            config=CurationRecipe(
                name="mujoco-control-observables-train",
                source=UrlSource(WHEEL_URL, WHEEL_SHA256, WHEEL, SourceFormat.GENERATED, read=read_registry),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                controls=CONTROLS,
                grader=PHYSICS_SIMULATOR_ENVIRONMENT,
            ),
        )
    ]
