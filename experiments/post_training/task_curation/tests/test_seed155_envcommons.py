# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter

from finestore.rl.licenses import LicenseCheckRule, check_license
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import ScriptGrader, Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import NumericSpec

from experiments.post_training.task_curation.datasets import enigma_decrypt_grade, seed155_envcommons
from experiments.post_training.task_curation.sources import all_sources


def _row(data: dict) -> RawRow:
    return RawRow("row-1", Source(dataset="fixture", revision="pin", row="0", importer_revision="1"), data)


def test_envcommons_sources_pin_github_cards_and_pass_license_checks():
    declared = all_sources()
    sources = seed155_envcommons.sources()
    assert {source.info.id for source in sources} == {
        "EnvCommons:ADME/train",
        "EnvCommons:BioActive/train",
        "EnvCommons:EnigmaDecrypt/train",
    }
    rules = Counter()
    for source in sources:
        assert source.info.id in declared
        assert declared[source.info.id].name == source.name
        assert declared[source.info.id].version == source.version
        receipt = source.info.license_receipt
        assert receipt is not None
        dataset = source.dataset
        assert dataset is not None
        # The receipt belongs to the tarball pin the source holds, and its evidence is the upstream card.
        assert (receipt.dataset_id, receipt.revision) == (dataset.name, dataset.revision)
        assert receipt.evidence[0].url.startswith("https://raw.githubusercontent.com/EnvCommons/")
        source.require_license()
        check = check_license(receipt)
        assert check.rule_id is LicenseCheckRule.PERMISSIVE
        rules[check.rule_id] += 1
    assert rules == Counter({LicenseCheckRule.PERMISSIVE: 3})


def test_adme_and_bioactive_convert_to_in_process_numeric_graders():
    adme = seed155_envcommons.convert_adme(
        _row(
            {
                "task_id": "adme_train_100",
                "question": (
                    "Predict the LogP for SMILES CCO. Submit your prediction as a single floating-point "
                    "number using the submit_prediction tool."
                ),
                "answer": 1.25,
                "smiles": "CCO",
                "property_name": "Lipophilicity",
                "property_units": "LogP",
            }
        ),
        ConversionContext({}, None),
    )
    assert isinstance(adme, TaskSpec)
    assert adme.id == "envcommons_adme:adme_train_100"
    assert isinstance(adme.grader, VerifyitGrader)
    spec = verifyit_spec(adme.grader)
    assert isinstance(spec, NumericSpec)
    assert spec.sech_scale == 3.0 and spec.expected == "1.25"
    assert "CCO" in adme.context.events[0].content

    bio = seed155_envcommons.convert_bioactive(
        _row(
            {
                "task_id": "bio_train_101",
                "question": (
                    "Predict HIV activity for SMILES CCO. Submit your prediction as 0 or 1 using the "
                    "submit_prediction tool."
                ),
                "answer": 1,
                "smiles": "CCO",
            }
        ),
        ConversionContext({}, None),
    )
    assert isinstance(bio, TaskSpec)
    assert bio.id == "envcommons_bioactive:bio_train_101"
    assert isinstance(bio.grader, VerifyitGrader) and isinstance(verifyit_spec(bio.grader), NumericSpec)


def test_bioactive_rejects_non_binary_answers():
    rejected = seed155_envcommons.convert_bioactive(
        _row({"task_id": "bio_train_1", "question": "Predict CCO.", "answer": 2}),
        ConversionContext({}, None),
    )
    assert isinstance(rejected, ImportRejection) and rejected.reason == "malformed_envcommons_row"


def test_tdc_reader_uses_the_staged_auxiliary_file(tmp_path):
    payload = [{"task_id": "adme_train_1", "question": "Q", "answer": 1.0}]
    (tmp_path / "adme_train.json").write_text(json.dumps(payload), encoding="utf-8")
    context = ConversionContext({seed155_envcommons.TDC_INPUT: StoragePath(str(tmp_path))}, None)
    reader = seed155_envcommons._read_tdc_tasks("adme_train.json")
    assert list(reader(StoragePath(str(tmp_path / "ignored.tar.gz")), context)) == payload


def _enigma_fixture() -> dict:
    return {
        "id": "L1-0",
        "task": {
            "id": "L1-0",
            "level": 1,
            "seed": 0,
            "plaintext": "ABCDEFGHIJ",
            "ciphertext": "BDZGOWCXLT",
            "cribs": [{"text": "ABCDEFGH", "position": 0}],
            "known": {"reflector": "UKW-B", "plugboard_pairs": 0, "rotor_order": ["I", "II", "III"]},
            "kit": True,
        },
        "machine_spec": "spec",
    }


def test_enigma_conversion_keeps_plaintext_private_and_stages_workspace_resources():
    task = seed155_envcommons.convert_enigma(_row(_enigma_fixture()), ConversionContext({}, None))
    assert isinstance(task, TaskSpec)
    assert task.id == "envcommons_enigma:L1-0"
    assert "ABCDEFGHIJ" not in task.context.events[0].content
    meta = json.loads({r.path: resource_bytes(r) for r in task.resources.verifier}["meta.json"])
    assert meta["plaintext"] == "ABCDEFGHIJ"
    assert meta["ciphertext"] == "BDZGOWCXLT"
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.placement.kind == "agent_machine"


def test_enigma_grader_scores_matching_key_one_and_rejects_noop():
    task = {
        "plaintext": "AAAAAAAAAA",
        "ciphertext": "BDZGOWCXLT",
        "cribs": [],
    }
    key = enigma_decrypt_grade.parse_key(
        {
            "rotor_order": "I II III",
            "reflector": "UKW-B",
            "ring_settings": "1 1 1",
            "initial_positions": "1 1 1",
            "plugboard": "",
        }
    )
    assert enigma_decrypt_grade._score(task, key) == 1.0
    machine = enigma_decrypt_grade.EnigmaMachine(["I", "II", "III"], [1, 1, 1], [1, 1, 1], "UKW-B", [])
    assert machine.encrypt("AAAAAAAAAA") == "BDZGOWCXLT"


def _run_shipped_enigma_grader(tmp_path, monkeypatch, meta: dict, submission: dict | None) -> float:
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    submission_path = tmp_path / "submit_key.json"
    if submission is not None:
        submission_path.write_text(json.dumps(submission), encoding="utf-8")
    else:
        submission_path.unlink(missing_ok=True)
    reward_path = tmp_path / "reward.txt"
    monkeypatch.setattr(enigma_decrypt_grade, "META_PATH", meta_path)
    monkeypatch.setattr(enigma_decrypt_grade, "SUBMISSION_PATH", submission_path)
    monkeypatch.setattr(enigma_decrypt_grade, "REWARD_PATH", reward_path)
    enigma_decrypt_grade.main()
    return float(reward_path.read_text(encoding="utf-8").strip())


def _enigma_gradable_fixture() -> dict:
    """A row whose ciphertext the fixture key actually decrypts, so the meta payload is scoreable as shipped."""
    return {
        "id": "L1-0",
        "task": {
            "id": "L1-0",
            "level": 1,
            "seed": 0,
            "plaintext": "AAAAAAAAAA",
            "ciphertext": "BDZGOWCXLT",
            "cribs": [],
            "known": {"reflector": "UKW-B", "plugboard_pairs": 0, "rotor_order": ["I", "II", "III"]},
            "kit": True,
        },
        "machine_spec": "spec",
    }


def test_enigma_grader_reads_the_meta_payload_its_converter_ships(tmp_path, monkeypatch):
    task = seed155_envcommons.convert_enigma(_row(_enigma_gradable_fixture()), ConversionContext({}, None))
    meta = json.loads({resource.path: resource_bytes(resource) for resource in task.resources.verifier}["meta.json"])
    key = {
        "rotor_order": "I II III",
        "reflector": "UKW-B",
        "ring_settings": [1, 1, 1],
        "initial_positions": [1, 1, 1],
        "plugboard": [],
    }
    assert _run_shipped_enigma_grader(tmp_path, monkeypatch, meta, key) == 1.0
    assert _run_shipped_enigma_grader(tmp_path, monkeypatch, meta, None) == 0.0
    assert _run_shipped_enigma_grader(tmp_path, monkeypatch, meta, {**key, "initial_positions": [2, 3, 4]}) == 0.0
