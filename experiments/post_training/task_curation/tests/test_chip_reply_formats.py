# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The chip sources whose prompts ask for one fenced block send the model that prompt and nothing more."""

import pytest
from taskcompendium.submission import render_instruction

from experiments.post_training.task_curation.datasets.chip_sim.epfl_combinational import tasks as epfl
from experiments.post_training.task_curation.datasets.chip_sim.ibex_sva import tasks as ibex
from experiments.post_training.task_curation.datasets.chip_sim.openabc_d import tasks as openabc
from experiments.post_training.task_curation.datasets.chip_sim.riscv_formal import tasks as riscv
from experiments.post_training.task_curation.tests.conversion import converted_task

PROMPT = "Reply with one fenced block."
NETLIST_ROW = {"prompt": PROMPT, "name": "adder", "metric": "size", "netlist": b"netlist"}
IBEX_ROW = {
    "prompt": PROMPT,
    "module": "secded_assert",
    "ports": "input clk_i",
    "testbench": "module tb; endmodule",
    "encoder": "module enc; endmodule",
    "decoder": "module dec; endmodule",
    "mutants": {"correction": "module dec; endmodule"},
    "macros": "",
}
RISCV_ROW = {
    "prompt": PROMPT,
    "module": "insn_add",
    "encoding": "insn[6:0] == 7'b0110011",
    "defines": "",
    "reference": "module insn_add; endmodule",
}


@pytest.mark.parametrize(
    ("source_module", "row"),
    [(epfl, NETLIST_ROW), (openabc, NETLIST_ROW), (ibex, IBEX_ROW), (riscv, RISCV_ROW)],
    ids=["epfl", "openabc", "ibex", "riscv"],
)
def test_the_stated_reply_format_is_the_only_instruction(source_module, row):
    (source,) = source_module.sources()

    assert render_instruction(converted_task(source.config, row)) == f"User:\n{PROMPT}\n"
