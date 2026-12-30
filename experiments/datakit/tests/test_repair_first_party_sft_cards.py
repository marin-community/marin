# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marin.datakit.sft_sources import all_sft_sources, first_party_sft_repair

from experiments.datakit.repair_first_party_sft_cards import RepairTarget, licensed_card, repair_targets


def test_a_missing_card_declares_only_the_first_party_licence():
    assert licensed_card(None) == "---\nlicense: openmdw-1.1\n---\n"
    assert licensed_card("   \n") == "---\nlicense: openmdw-1.1\n---\n"


def test_a_card_gains_the_licence_without_losing_its_body():
    card = "---\npretty_name: Theseus traces\nconfigs:\n- config_name: default\n---\n\n# Theseus traces\n"

    repaired = licensed_card(card)

    assert repaired == (
        "---\nlicense: openmdw-1.1\npretty_name: Theseus traces\nconfigs:\n- config_name: default\n---\n\n"
        "# Theseus traces\n"
    )
    assert licensed_card(repaired) == repaired


def test_a_card_without_front_matter_gains_front_matter():
    assert licensed_card("# Traces\n") == "---\nlicense: openmdw-1.1\n---\n\n# Traces\n"


def test_a_card_that_already_declares_the_licence_is_untouched():
    card = "---\nlicense: openmdw-1.1\nlicense_name: OpenMDW\n---\nbody\n"

    assert licensed_card(card) == card


def test_a_card_declaring_another_licence_is_not_overwritten():
    with pytest.raises(ValueError, match=r"cc-by-4\.0"):
        licensed_card("---\nlicense: cc-by-4.0\n---\nbody\n")


def test_every_first_party_export_repairs_one_repository():
    targets = repair_targets()
    first_party = {name for name in all_sft_sources() if first_party_sft_repair(name) is not None}

    assert {source for target in targets for source in target.sources} == first_party
    assert len({target.repository for target in targets}) == len(targets)
    assert all(isinstance(target, RepairTarget) and target.repository for target in targets)
