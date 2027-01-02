# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""EnvCommons molecular property prediction and Enigma cryptanalysis tasks.

ADME and BioActive are the repositories' single-turn property tasks generated from their
``prepare_data.py`` scripts over the TDC tables; EnigmaDecrypt is the repository's procedural
Enigma I key-recovery environment. The Enigma tasks use the repository's own generator and a
grading script that scores a submitted key against the hidden plaintext.
"""

import importlib
import json
import sys
import tarfile
import tempfile
from collections.abc import Iterator
from pathlib import Path

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import answer_task, source_defect
from taskcompendium.convert.script_grader import grade_script
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import NumericSpec

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, UrlSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

ADME_REPO = "EnvCommons/ADME"
ADME_REVISION = "0215e0c154571b5bb7f4f1350179b6b5fa27f76d"
ADME_URL = f"https://codeload.github.com/{ADME_REPO}/tar.gz/{ADME_REVISION}"
ADME_TARBALL_SHA256 = "4a498337ea8746f85e5f89b95d8237d511453487adce2d7badb4b25a9be90bb4"
ADME_FILENAME = "EnvCommons-ADME.tar.gz"
ADME_README_SHA256 = "67c55fe6b9523414e1723752fe4d2a37454bc9af278c5446ca06d5cbbd24ec83"
ADME_DATASET = "ADME"
ADME_SOURCE_ID = source_identifier(SourceOrigin.ENVCOMMONS, ADME_DATASET, "train", None)

BIO_REPO = "EnvCommons/BioActive"
BIO_REVISION = "bb326e984f4ad06c01becaa7f97898eb6da9b203"
BIO_URL = f"https://codeload.github.com/{BIO_REPO}/tar.gz/{BIO_REVISION}"
BIO_TARBALL_SHA256 = "3cacf1a95052127ae68e98a400974aec2f313454ec35fe3753e2fc6e246e0d57"
BIO_FILENAME = "EnvCommons-BioActive.tar.gz"
BIO_README_SHA256 = "3394880307819ba9a4732ff9a76550009454fa9a97f1266d519e7b511e74f470"
BIO_DATASET = "BioActive"
BIO_SOURCE_ID = source_identifier(SourceOrigin.ENVCOMMONS, BIO_DATASET, "train", None)

ENIGMA_REPO = "EnvCommons/EnigmaDecrypt"
ENIGMA_REVISION = "ae1cf9aa01a71b38dff31d8c52eea60f5962a71b"
ENIGMA_URL = f"https://codeload.github.com/{ENIGMA_REPO}/tar.gz/{ENIGMA_REVISION}"
ENIGMA_TARBALL_SHA256 = "4ed5885abe7142b0a7e53ab44d35268cf3e2688b39c46f22785d8e4f2814c42c"
ENIGMA_FILENAME = "EnvCommons-EnigmaDecrypt.tar.gz"
ENIGMA_README_SHA256 = "6540b6876abd64c7f7d7b470589d9d1383a76c6714ff3c9737c48ca40387c77c"
ENIGMA_DATASET = "EnigmaDecrypt"
ENIGMA_SOURCE_ID = source_identifier(SourceOrigin.ENVCOMMONS, ENIGMA_DATASET, "train", None)

TDC_REPO = "open-athena/seed155-envcommons-adme-bioactive-data"
TDC_REVISION = "97fe8cb2e2a2fda49671ed09e778bfa298396953"
TDC_INPUT = "tdc"
ADME_TRAIN_SHA256 = "c8cc17f36fe94cc7e2c144c709de8a9732f698b3e3b6a466733114737ea09dce"
BIO_TRAIN_SHA256 = "6df50c6e8bbb59a5fd5d520536b7563c66ab67ea31ce41609e161372354cf415"
VERSION = "2026.12.31.1"
RESOLVED_AT = "2026-12-25T12:00:00+00:00"
ENIGMA_GRADE_SCRIPT = Path(__file__).with_name("enigma_decrypt_grade.py")
ENIGMA_WORKSPACE = "/workspace"
ENIGMA_SUBMISSION = f"{ENIGMA_WORKSPACE}/submit_key.json"
ENIGMA_DOCKERFILE = f"""FROM python:3.12.13-bookworm AS generator
RUN apt-get update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl \\
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "{ENIGMA_URL}" -o /tmp/enigma.tgz \\
 && echo "{ENIGMA_TARBALL_SHA256}  /tmp/enigma.tgz" | sha256sum -c - \\
 && tar -xzf /tmp/enigma.tgz -C /tmp \\
 && pip install --no-cache-dir numpy scipy \\
 && cd /tmp/EnigmaDecrypt-{ENIGMA_REVISION} \\
 && python -c "import tasks; open('/opt/german_sample.txt', 'w').write(tasks.sample_text())" \\
 && rm -f /tmp/enigma.tgz

# The task discloses its (level, seed) id, so the released generator must not reach the agent: only the
# reference simulator and the style sample ship, never tasks.py or german.py, which rebuild the key.
FROM python:3.12.13-bookworm
RUN apt-get update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates \\
 && rm -rf /var/lib/apt/lists/* \\
 && pip install --no-cache-dir numpy scipy
COPY --from=generator /opt/german_sample.txt /opt/german_sample.txt
COPY --from=generator /tmp/EnigmaDecrypt-{ENIGMA_REVISION}/enigma_machine.py /opt/enigma/enigma_machine.py
WORKDIR {ENIGMA_WORKSPACE}
"""
ENIGMA_BUILD = DockerBuildContext(files=(inline_resource("Dockerfile", ENIGMA_DOCKERFILE.encode()),))


def _license_receipt(
    source_id: str,
    filename: str,
    tarball_sha256: str,
    *,
    repo: str,
    revision: str,
    readme_sha256: str,
    license_id: str,
    quote: str,
):
    """The pinned upstream card's receipt, bound to the URL source's own filename and digest."""
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=filename,
        revision=tarball_sha256,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://raw.githubusercontent.com/{repo}/{revision}/README.md",
                kind="readme_license",
                sha256=readme_sha256,
                license_ids=[license_id],
                quoted_lines=[quote],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _read_tdc_tasks(filename: str):
    def read(_path, context: ConversionContext) -> Iterator[dict]:
        payload = json.loads((context.inputs[TDC_INPUT] / filename).read_text(encoding="utf-8"))
        yield from payload

    return read


def _adme_prompt(row: dict) -> str:
    question = str(row["question"]).strip()
    question = question.replace(
        "Submit your prediction as a single floating-point number using the submit_prediction tool.",
        "Give your final prediction as a single floating-point number in the form \\boxed{value}.",
    )
    return question


def _bio_prompt(row: dict) -> str:
    question = str(row["question"]).strip()
    question = question.replace(
        "Submit your prediction as 0 or 1 using the submit_prediction tool.",
        "Give your final classification as 0 or 1 in the form \\boxed{0} or \\boxed{1}.",
    )
    return question


def convert_adme(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        task_id = str(row.data["task_id"])
        answer = float(row.data["answer"])
        prompt = _adme_prompt(dict(row.data))
        if not prompt:
            raise ValueError("empty question")
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("malformed_envcommons_row", str(error))
    proxy = RawRow(id=f"envcommons_adme:{task_id}", source=row.source, data=row.data)
    task = answer_task(
        proxy,
        prompt=prompt,
        spec=NumericSpec(str(answer), tolerance_abs=0.0, tolerance_rel=0.0, sech_scale=3.0),
        evidence={
            "task_id": task_id,
            "smiles": row.data.get("smiles"),
            "property_name": row.data.get("property_name"),
            "property_units": row.data.get("property_units"),
            "answer": answer,
        },
    )
    return task.model_copy(update={"tags": ("rlvr", "single-turn", "chemistry", "adme")})


def convert_bioactive(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        task_id = str(row.data["task_id"])
        answer = int(row.data["answer"])
        if answer not in (0, 1):
            raise ValueError(f"answer must be 0 or 1, got {answer}")
        prompt = _bio_prompt(dict(row.data))
        if not prompt:
            raise ValueError("empty question")
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("malformed_envcommons_row", str(error))
    proxy = RawRow(id=f"envcommons_bioactive:{task_id}", source=row.source, data=row.data)
    task = answer_task(
        proxy,
        prompt=prompt,
        spec=NumericSpec(str(answer), tolerance_abs=0.0, tolerance_rel=0.0),
        evidence={"task_id": task_id, "smiles": row.data.get("smiles"), "answer": answer},
    )
    return task.model_copy(update={"tags": ("rlvr", "single-turn", "bioactivity")})


def _group(text: str) -> str:
    return " ".join(text[i : i + 5] for i in range(0, len(text), 5))


def _machine_spec(module) -> str:
    rotors = "\n".join(
        f"- {name}: {spec['wiring']} (turnover when the window shows {spec['turnover']})"
        for name, spec in module.ROTORS.items()
    )
    reflectors = "\n".join(f"- {name}: {wiring}" for name, wiring in module.REFLECTORS.items())
    cases = [
        (["I", "II", "III"], [1, 1, 1], [1, 1, 1], [], "AAAAAAAAAA"),
        (["II", "IV", "V"], [2, 21, 12], [1, 5, 22], ["AV", "BS", "CG", "DL", "FU"], "QWERTZUIOPASDFGHJKLYXCVBNM"),
        (["V", "I", "III"], [7, 3, 25], [17, 4, 21], ["EQ", "IZ", "KX", "MO", "NR", "PT"], "A" * 30),
    ]
    lines = []
    for order, rings, pos, plugs, text in cases:
        out = module.EnigmaMachine(order, rings, pos, "UKW-B", [(p[0], p[1]) for p in plugs]).encrypt(text)
        lines.append(
            f"- rotors {' '.join(order)}, UKW-B, rings {rings}, positions {pos}, "
            f"plugs {' '.join(plugs) or '(none)'}: {text} ({len(text)} letters) -> {out}"
        )
    return f"""## Machine specification (Enigma I)

Rotor wirings (entry contact A..Z maps to the letter shown):
{rotors}

Reflectors:
{reflectors}

Stepping, before each letter is enciphered: if the middle rotor's window shows its
turnover letter, the middle and left rotors both step (double step); else if the
right rotor's window shows its turnover letter, the middle rotor steps. The right
rotor always steps. Turnover depends on the window letter, not the ring setting.

A rotor at window position p (0-25, A=0) with ring setting r (0-25, A=0) has
offset o = p - r: a signal entering at contact x leaves at wiring[(x + o) % 26] - o.
The signal path is plugboard, right, middle, left rotor, reflector, back through
left, middle, right (inverse wirings), plugboard.

Test vectors (rings and positions numbered 1-26 here, A=1, as in submit_key):
{chr(10).join(lines)}
"""


def _enigma_task_text(task: dict, machine_spec: str) -> str:
    t, known = task, task["known"]
    lines = [
        f"# Enigma task {t['id']}",
        "",
        f"Ciphertext: {len(t['ciphertext'])} letters, also in `ciphertext.txt` (groups of five):",
        "",
        _group(t["ciphertext"]),
        "",
        "Known:",
        f"- Machine: Enigma I, three rotors chosen from I-V, reflector {known['reflector']}.",
        f"- Plugboard: exactly {known['plugboard_pairs']} pairs.",
    ]
    if "rotor_order" in known:
        lines.append(f"- Rotor order (left to right): {' '.join(known['rotor_order'])}.")
    else:
        lines.append("- Rotor order: unknown (any 3 distinct rotors of I-V, in any order).")
    lines.append("- Ring settings and start positions: unknown.")
    if t["cribs"]:
        lines += ["", "Cribs (known plaintext; positions are 0-indexed letter offsets into the ciphertext):"]
        lines += [f"- {c['text']} at position {c['position']}" for c in t["cribs"]]
        if t["level"] == 1:
            lines.append("- The middle rotor does not step within the crib.")
        else:
            lines.append("- The left rotor does not move between the first and last crib.")
    else:
        lines += ["", "No cribs: this is a ciphertext-only task.", "- The left rotor does not move during this message."]
    lines += [
        "",
        "Plaintext conventions: German military text, A-Z only. X marks a full stop, ZZ a comma,",
        "Q stands for CH, umlauts are written AE/OE/UE, and numbers are spelled out (ZWO for 2).",
        "",
    ]
    if t["kit"]:
        lines += [
            "Also in this directory:",
            "- `enigma_reference.py`: a correct but slow reference simulator (importable). Use it to check "
            "any faster implementation.",
            "- `german_sample.txt`: German military messages of the same style (not this message), "
            "for letter and n-gram statistics.",
            "",
        ]
    else:
        lines += [machine_spec]
    return "\n".join(lines)


def _enigma_prompt(task: dict, machine_spec: str) -> str:
    attack = (
        "You have known plaintext (cribs) to work from."
        if task.get("cribs")
        else "There is no known plaintext: you will need a statistical attack."
    )
    task_text = _enigma_task_text(task, machine_spec)
    return f"""Recover the Enigma key for an intercepted German military message.

You have a Linux sandbox with Python 3 (numpy and scipy installed) and no network.
Everything you are given is in {ENIGMA_WORKSPACE}: start with `{ENIGMA_WORKSPACE}/task.md`.
{attack}

{task_text}
When you have the key, write it once as a JSON object to `{ENIGMA_SUBMISSION}` with:
- rotor_order: three rotors, left to right, e.g. "II IV V" (or a list)
- reflector: e.g. "UKW-B"
- ring_settings: three values left to right, numbers 1-26 or letters, e.g. "6 9 1" or "FIA"
- initial_positions: the three start positions (window letters), e.g. "1 5 18" or "AER"
- plugboard: the pairs separated by spaces, e.g. "AV BS CG"

The grader decrypts the ciphertext with your key and scores the letter accuracy
against the true plaintext (crib positions excluded), corrected for chance: a
random key scores 0 and a key that decrypts the whole message correctly scores 1.
Partly right keys get partial credit.
"""


def read_enigma_tasks(path, _context: ConversionContext) -> Iterator[dict]:
    with tempfile.TemporaryDirectory(prefix="enigma-convert-") as directory:
        with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r:gz") as archive:
            archive.extractall(directory, filter="data")
        root = next(Path(directory).iterdir())
        sys.path.insert(0, str(root))
        try:
            for name in ("tasks", "german", "enigma_machine"):
                sys.modules.pop(name, None)
            tasks_mod = importlib.import_module("tasks")
            machine_mod = importlib.import_module("enigma_machine")
            machine_spec = _machine_spec(machine_mod)
            for spec in tasks_mod.list_specs("train"):
                task = tasks_mod.build_task(spec["level"], spec["seed"])
                yield {
                    "id": task["id"],
                    "task": task,
                    "machine_spec": machine_spec,
                }
        finally:
            sys.path.remove(str(root))
            for name in ("tasks", "german", "enigma_machine"):
                sys.modules.pop(name, None)


def convert_enigma(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    try:
        task_data = dict(row.data["task"])
        task_id = str(task_data["id"])
        machine_spec = str(row.data.get("machine_spec") or "")
        prompt = _enigma_prompt(task_data, machine_spec)
        task_text = _enigma_task_text(task_data, machine_spec)
        ciphertext = _group(str(task_data["ciphertext"]))
        meta = {
            "id": task_id,
            "level": task_data["level"],
            "seed": task_data["seed"],
            "plaintext": task_data["plaintext"],
            "ciphertext": task_data["ciphertext"],
            "cribs": task_data["cribs"],
            "known": task_data["known"],
        }
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("malformed_enigma_row", str(error))
    kit_copy = (
        f"; cp /opt/enigma/enigma_machine.py {ENIGMA_WORKSPACE}/enigma_reference.py; "
        f"cp /opt/german_sample.txt {ENIGMA_WORKSPACE}/german_sample.txt"
        if task_data.get("kit")
        else ""
    )
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=ENIGMA_BUILD,
        capabilities=("shell", "filesystem"),
        working_directory=ENIGMA_WORKSPACE,
        setup_commands=(
            f"mkdir -p {ENIGMA_WORKSPACE}; "
            f"cp /setup_files/ciphertext.txt {ENIGMA_WORKSPACE}/ciphertext.txt; "
            f"cp /setup_files/task.md {ENIGMA_WORKSPACE}/task.md{kit_copy}",
        ),
        network=NetworkPolicy.ALLOW,
        offline_after_setup=True,
        cpus=2,
        memory_mb=4096,
        storage_mb=10240,
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=AgentMachine(),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=180.0,
    )
    return TaskSpec(
        id=f"envcommons_enigma:{task_id}",
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=environment,
        output_paths=(ENIGMA_SUBMISSION,),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(
            worker=(
                inline_resource("setup_files/ciphertext.txt", ciphertext.encode()),
                inline_resource("setup_files/task.md", task_text.encode()),
            ),
            verifier=(
                *grade_script(ENIGMA_GRADE_SCRIPT),
                inline_resource("meta.json", json.dumps(meta, allow_nan=False, sort_keys=True).encode()),
            ),
        ),
        tags=("agentic", "multi-turn", "cryptanalysis", "enigma"),
        labels={"level": str(task_data["level"]), "seed": str(task_data["seed"])},
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ENVCOMMONS,
                upstream_dataset=ADME_DATASET,
                upstream_name="EnvCommons/ADME",
                subset="train",
                build_path="EnvCommons TDC task intake",
                family="molecular-property",
                tags=("rlvr", "single-turn", "chemistry", "molecular-property", "license:cc-by-4.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=f"https://github.com/{ADME_REPO}/tree/{ADME_REVISION}",
                license_receipt=_license_receipt(
                    ADME_SOURCE_ID,
                    ADME_FILENAME,
                    ADME_TARBALL_SHA256,
                    repo=ADME_REPO,
                    revision=ADME_REVISION,
                    readme_sha256=ADME_README_SHA256,
                    license_id="cc-by-4.0",
                    quote="CC BY 4.0",
                ),
                notes=(
                    "1,000 train tasks generated by the pinned EnvCommons/ADME prepare_data.py logic over the "
                    "TDC ADME regression tables, graded in process with the repository's 1/cosh(3*relative_error) "
                    "continuous reward."
                ),
            ),
            config=CurationRecipe(
                name="envcommons-adme-train",
                source=UrlSource(
                    ADME_URL,
                    ADME_TARBALL_SHA256,
                    ADME_FILENAME,
                    SourceFormat.GENERATED,
                    read=_read_tdc_tasks("adme_train.json"),
                ),
                convert=convert_adme,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                inputs={TDC_INPUT: HfSource(TDC_REPO, TDC_REVISION, ("adme_train.json",), SourceFormat.GENERATED)},
            ),
        ),
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ENVCOMMONS,
                upstream_dataset=BIO_DATASET,
                upstream_name="EnvCommons/BioActive",
                subset="train",
                build_path="EnvCommons TDC task intake",
                family="bioactivity",
                tags=("rlvr", "single-turn", "bioactivity", "license:cc-by-4.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=f"https://github.com/{BIO_REPO}/tree/{BIO_REVISION}",
                license_receipt=_license_receipt(
                    BIO_SOURCE_ID,
                    BIO_FILENAME,
                    BIO_TARBALL_SHA256,
                    repo=BIO_REPO,
                    revision=BIO_REVISION,
                    readme_sha256=BIO_README_SHA256,
                    license_id="cc-by-4.0",
                    quote="CC BY 4.0",
                ),
                notes=(
                    "1,000 train tasks generated by the pinned EnvCommons/BioActive prepare_data.py logic over "
                    "the TDC HIV table (stratified ~30% active), graded in process with the binary activity label."
                ),
            ),
            config=CurationRecipe(
                name="envcommons-bioactive-train",
                source=UrlSource(
                    BIO_URL,
                    BIO_TARBALL_SHA256,
                    BIO_FILENAME,
                    SourceFormat.GENERATED,
                    read=_read_tdc_tasks("bio_train.json"),
                ),
                convert=convert_bioactive,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                inputs={TDC_INPUT: HfSource(TDC_REPO, TDC_REVISION, ("bio_train.json",), SourceFormat.GENERATED)},
            ),
        ),
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.ENVCOMMONS,
                upstream_dataset=ENIGMA_DATASET,
                upstream_name="EnvCommons/EnigmaDecrypt",
                subset="train",
                build_path="EnvCommons procedural task intake",
                family="cryptanalysis",
                tags=("agentic", "multi-turn", "cryptanalysis", "license:mit"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=f"https://github.com/{ENIGMA_REPO}/tree/{ENIGMA_REVISION}",
                license_receipt=_license_receipt(
                    ENIGMA_SOURCE_ID,
                    ENIGMA_FILENAME,
                    ENIGMA_TARBALL_SHA256,
                    repo=ENIGMA_REPO,
                    revision=ENIGMA_REVISION,
                    readme_sha256=ENIGMA_README_SHA256,
                    license_id="mit",
                    quote="MIT",
                ),
                notes=(
                    "10,000 procedural Enigma I key-recovery tasks from the pinned EnvCommons/EnigmaDecrypt "
                    "generator, with the repository's machine simulator and transcription-metric key grader."
                ),
            ),
            config=CurationRecipe(
                name="envcommons-enigmadecrypt-train",
                source=UrlSource(
                    ENIGMA_URL,
                    ENIGMA_TARBALL_SHA256,
                    ENIGMA_FILENAME,
                    SourceFormat.GENERATED,
                    read=read_enigma_tasks,
                ),
                convert=convert_enigma,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
        ),
    ]
