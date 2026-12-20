# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for the LCE synthetic generators.

The properties under test are the ones the design depends on: every sample is
verifiable from its own spec, a rerun is byte-identical, every family and
sub-family renders, the answer never sits outside generator-authored text, and a
tampered answer is rejected.
"""

from __future__ import annotations

import dataclasses
import json
import random

import pytest

from experiments.lce_synth import artifacts, vocab
from experiments.lce_synth.families import FAMILIES, build_sample, derive_answer
from experiments.lce_synth.families.base import FamilyContext, band_positions, place_sized
from experiments.lce_synth.plan import SamplePlan
from experiments.lce_synth.text import Turn, UnitFactory, WhitespaceCounter, flatten_turns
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


@pytest.mark.parametrize(("family", "subfamily"), ALL_SUBFAMILIES)
def test_answers_are_derivable_from_the_serialized_manifest(family: str, subfamily: str) -> None:
    plan = _build(family, subfamily)

    stored = json.loads(json.dumps(plan.manifest()))

    assert derive_answer(family, stored["derivation"]) == plan.answer


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_rerun_with_the_same_seed_is_identical(family: str) -> None:
    first = _build(family, random.Random(0).choice(list(FAMILIES[family].SUBFAMILY_WEIGHTS)))
    second = _build(family, first.subfamily)

    assert flatten_turns(first.turns) == flatten_turns(second.turns)
    assert first.answer == second.answer
    assert first.derivation == second.derivation


def test_an_unknown_subfamily_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown aggregation subfamily"):
        _build("aggregation", "not_a_subfamily")


def test_a_tampered_answer_is_rejected() -> None:
    plan = _build("instance_recall", "ordinal_recall")
    plan.answer = plan.answer + " and also the next record"

    with pytest.raises(AssertionError, match="not derivable from the spec"):
        verify_sample(plan, WhitespaceCounter())


def test_a_quoted_answer_outside_generator_text_is_rejected() -> None:
    plan = _build("instance_recall", "ordinal_recall")
    plan.needles = (dataclasses.replace(plan.needles[0], span="a note the generator never wrote"),)

    with pytest.raises(AssertionError, match="generator-authored needle span"):
        verify_sample(plan, WhitespaceCounter())


def test_ordering_names_the_record_that_appears_first() -> None:
    plan = _build("instance_recall", "ordering")

    earlier_ticket = plan.answer.split("\n")[0]
    candidates = [needle for needle in plan.needles if needle.ordinal in plan.derivation["candidates"]]
    earlier = next(needle for needle in candidates if needle.ticket == earlier_ticket)
    later = next(needle for needle in candidates if needle.ticket != earlier_ticket)

    assert earlier.turn_index < later.turn_index
    assert plan.derivation["first_ordinal"] == earlier.ordinal


def test_band_positions_cover_distinct_slots() -> None:
    positions = band_positions(random.Random(7), n_slots=400, count=8)

    assert len(set(positions)) == 8
    bands = {position * 8 // 400 for position in positions}
    assert bands == set(range(8))


def test_placed_units_do_not_follow_their_ordinal() -> None:
    ctx = _context()
    units = [
        ctx.factory.make([Turn("user", f"payload {index}"), Turn("assistant", f"body {index}")]) for index in range(8)
    ]

    slots = place_sized(random.Random(11), 400, units)

    order = [slots.index(unit) for unit in units]
    assert order != sorted(order)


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
    assert artifacts.style_gate_violations(["a short poem for the service"])
    assert artifacts.style_gate_violations(["incident postmortem for svc-brelt"]) == []


def test_eval_phrase_gate_rejects_mrcr_and_ruler_wording() -> None:
    assert artifacts.eval_phrase_violations(["Prepend 8e1f to the 2nd poem about tapirs"])
    assert artifacts.eval_phrase_violations(["the special magic number for alpha is 4"])
    assert artifacts.eval_phrase_violations(["Quote verbatim, beginning with 8e1f, the 4 run log"]) == []


def test_template_ids_cannot_claim_the_eval_namespace() -> None:
    artifacts.assert_namespace(artifacts.template_id("train", "ordinal_recall"))

    with pytest.raises(ValueError, match="reserved eval namespace"):
        artifacts.assert_namespace("marin.eval.mrcr.ordinal.v1")
