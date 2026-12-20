# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for the LCE synthetic generators.

The properties under test are the ones the design depends on: every sample is
verifiable from its own spec, a rerun is byte-identical, every family and
sub-family renders, the answer never sits outside generator-authored text, and a
tampered answer is rejected.
"""

from __future__ import annotations

import random

import pytest

from experiments.lce_synth import artifacts, vocab
from experiments.lce_synth.families import FAMILIES, build_sample, derive_answer
from experiments.lce_synth.families.base import FamilyContext, band_positions
from experiments.lce_synth.plan import SamplePlan
from experiments.lce_synth.text import UnitFactory, WhitespaceCounter, flatten_turns
from experiments.lce_synth.verify import verify_sample

TEST_TARGET_TOKENS = 8000
TEST_SEED = 424242


def _context(split: str = "train") -> FamilyContext:
    counter = WhitespaceCounter()
    return FamilyContext(
        factory=UnitFactory(counter),
        counter=counter,
        split=split,
        subject_pool=tuple(vocab.build_subject_pool("svc", split, 60)),
    )


def _build(family: str, subfamily: str, *, seed: int = TEST_SEED, split: str = "train") -> SamplePlan:
    ctx = _context(split)
    return build_sample(
        family=family,
        ctx=ctx,
        rng=random.Random(seed),
        target_tokens=TEST_TARGET_TOKENS,
        seed=seed,
        hash_value=vocab.hash_prefix(split, seed),
        subfamily=subfamily,
    )


ALL_SUBFAMILIES = [(family, subfamily) for family, module in FAMILIES.items() for subfamily in module.SUBFAMILY_WEIGHTS]


@pytest.mark.parametrize(("family", "subfamily"), ALL_SUBFAMILIES)
def test_every_subfamily_renders_a_verifiable_sample(family: str, subfamily: str) -> None:
    plan = _build(family, subfamily)
    verification = verify_sample(plan, WhitespaceCounter())

    assert plan.turns[-1].role == "user"
    assert plan.answer.strip()
    assert derive_answer(family, plan.derivation) == plan.answer
    assert verification.flattened_tokens > 0
    assert verification.answer_tokens > 0


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_rerun_with_the_same_seed_is_identical(family: str) -> None:
    first = _build(family, random.Random(0).choice(list(FAMILIES[family].SUBFAMILY_WEIGHTS)))
    second = _build(family, first.subfamily)

    assert flatten_turns(first.turns) == flatten_turns(second.turns)
    assert first.answer == second.answer
    assert first.derivation == second.derivation


def test_a_tampered_answer_is_rejected() -> None:
    plan = _build("instance_recall", "ordinal_recall")
    plan.answer = plan.answer + " and also the next record"

    with pytest.raises(AssertionError, match="not derivable from the spec"):
        verify_sample(plan, WhitespaceCounter())


def test_answer_must_lie_inside_generator_text() -> None:
    plan = _build("instance_recall", "ordinal_recall")
    plan.derivation = {
        **plan.derivation,
        "instances": [{**entry, "body": "unrelated"} for entry in plan.derivation["instances"]],
    }

    with pytest.raises(AssertionError):
        verify_sample(plan, WhitespaceCounter())


def test_band_positions_cover_distinct_slots() -> None:
    positions = band_positions(random.Random(7), n_slots=400, count=8)

    assert len(set(positions)) == 8
    bands = {position * 8 // 400 for position in positions}
    assert bands == set(range(8))


def test_a_metric_carries_its_own_unit() -> None:
    ctx = _context()
    rng = random.Random(9)

    records = [ctx.filler_record(rng, "svc-brelt") for _ in range(50)]

    assert all(record.unit == vocab.unit_for(record.metric) for record in records)


def test_subject_vocabularies_are_split_private() -> None:
    train = set(vocab.build_subject_pool("svc", "train", 200))
    dev = set(vocab.build_subject_pool("svc", "dev", 200))

    assert not (train & dev)


def test_denylist_rejects_a_candidate_sharing_a_banned_ngram() -> None:
    denylist = vocab.EvalDenylist(
        version="test",
        banned_strings=frozenset({"svc-kvarn"}),
        banned_ngrams=vocab.word_ngrams("the special magic number for service is", 4),
    )

    assert not denylist.admits("svc-kvarn")
    assert not denylist.admits("special magic number for service")
    assert denylist.admits("svc-brelt")


def test_style_gate_catches_a_banned_register() -> None:
    assert artifacts.style_gate_violations(["a short poem for the service"]) == [
        "poem in 'a short poem for the service'"
    ]
    assert artifacts.style_gate_violations(["incident postmortem for svc-brelt"]) == []


def test_eval_phrase_gate_rejects_mrcr_and_ruler_wording() -> None:
    assert artifacts.eval_phrase_violations(["Prepend 8e1f to the 2nd poem about tapirs"])
    assert artifacts.eval_phrase_violations(["the special magic number for alpha is 4"])
    assert artifacts.eval_phrase_violations(["Quote verbatim, beginning with 8e1f, the 4 run log"]) == []


def test_template_ids_cannot_claim_the_eval_namespace() -> None:
    artifacts.assert_namespace(artifacts.template_id("train", "ordinal_recall"))

    with pytest.raises(ValueError, match="reserved eval namespace"):
        artifacts.assert_namespace("marin.eval.mrcr.ordinal.v1")
