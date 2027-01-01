# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Cascade-2 TRAIN subsets, preserving supported original NeMo grading contracts."""

import json
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.nemotron_ultra import blend_task, contract_task, text_request
from taskcompendium.grader import verifyit_package
from taskcompendium.models import StatedFormat
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, NormalizedTask, RawRow
from verifyit.grade import InvalidTask
from verifyit.modes.grade_cascade import MATH_AGENT, MCQA_AGENT, STRUCTURED_OUTPUTS_AGENT
from verifyit.modes.grade_ifeval import resolve_checks
from verifyit.spec import CascadeSpec, Constraint, IfevalSpec

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REVISION = "05bbaf03bac608e804efc86c5f8bf99844f2d197"
SCORER_REVISION = "39d2bde61e426f93e4bc00c0255fc1d839f859e6"
# The Cascade-2 subsets the Atlas serves: the agentic pair, plus the two mixed
# subsets whose supported components share this module's verifier contracts.
ATLAS_V49_SUBSETS = ("IF-RL", "SWE-RL", "MOPD", "multi-domain-RL")
IF_AGENT = "instruction_following_simple_agent"
SUPPORTED_AGENTS = (MCQA_AGENT, STRUCTURED_OUTPUTS_AGENT, MATH_AGENT, IF_AGENT)
RUBRIC = """
Assess the full public conversation against the original hidden scoring contract. Check missing inputs,
conflicting choices, indefensible answer keys, and contradictory structural requirements. A source
reference is grading data, not proof of a passing oracle. MCQA retains the original boxed/regex parsing;
structured outputs retain the original strict schema transformation and format parsers. Math retains
the primary server configuration's boxed-answer requirement and disabled LLM fallback. Instruction-following
rows are graded by Marin's Apache-2.0 verifyit IFEval verifier, with qc155 Cascade IF-RL task-level drops
retained as typed rejections. Flag defects in that contract separately from candidate quality. Live
workplace environments and empty SWE requests must not be converted into terminal-answer tasks.
"""

# qc155-c Cascade IF-RL BROKEN task ids (task_id suffix is the row's ``id`` field), grouped by
# the defect class recorded in the qc155 drop request. These rows are task-level drops; the two
# qc155 HARNESS ids are listed separately and are not drop requests.
QC155_IF_RL_DROPS: dict[str, frozenset[str]] = {
    "ambiguous_approximate_language_checker": frozenset(
        """
        3622 4733 8672 10263 11176 11389 13276 13338 17654 19333 21644 21764 22231 22937 23510 23804 29421 29537
        35590 38172 40401 42339 44531 45366
        """.split()
    ),
    "ambiguous_han_start_end_word_tokenization": frozenset(
        """
        65 464 3411 3466 3745 3834 3846 3946 4292 5983 6587 7710 7774 9969 9996 10565 10788 11095 12305 14093 14110
        14471 16313 16627 16650 16850 18132 21380 21509 21980 22057 23246 23305 24714 26807 27217 29530 33707 33939
        35206 36532 37396 37627 37836 38168 39170 39414 40424 41359 41565 41633 42680 42970 43203 43485 43718 44352
        44377 45629
        """.split()
    ),
    "contradictory_or_impossible_constraints": frozenset(
        """
        1 19 89 110 126 148 175 180 182 227 240 312 342 349 415 457 520 525 566 591 672 712 729 736 745 792 858 898
        913 1078 1091 1120 1237 1287 1428 1450 1487 1511 1566 1648 1666 1684 1755 1761 1777 1783 1811 1869 1873 1914
        1935 1949 1960 2054 2071 2098 2127 2154 2189 2194 2238 2248 2285 2291 2306 2310 2335 2351 2374 2392 2410
        2434 2445 2493 2558 2561 2616 2620 2632 2647 2674 2726 2770 2778 2835 2843 2895 2916 2950 3061 3076 3085
        3088 3096 3124 3141 3185 3200 3264 3280 3282 3341 3377 3398 3429 3446 3467 3474 3484 3503 3518 3635 3654
        3697 3758 3831 3904 3931 4007 4016 4130 4172 4239 4286 4303 4380 4386 4416 4475 4490 4520 4728 4782 4899
        4911 4921 4930 4931 4942 4944 4960 4966 4983 5120 5146 5207 5226 5256 5300 5301 5342 5379 5396 5400 5437
        5605 5641 5669 5696 5764 5776 5823 5889 5914 5980 5981 5992 6088 6151 6212 6250 6253 6263 6295 6343 6405
        6499 6543 6553 6554 6613 6635 6731 6738 6774 6855 6876 6924 6932 6958 6962 6963 7000 7074 7137 7167 7212
        7291 7368 7411 7477 7502 7523 7725 7764 7789 7835 7907 7924 7981 7986 8018 8058 8232 8235 8306 8357 8381
        8395 8406 8443 8463 8487 8492 8553 8562 8638 8701 8733 8839 8867 8929 8959 9015 9125 9127 9152 9173 9176
        9190 9196 9229 9235 9238 9375 9457 9470 9532 9542 9617 9757 9784 9809 10000 10063 10157 10198 10290 10336
        10348 10353 10438 10465 10484 10485 10591 10667 10696 10772 10790 10827 10829 10890 10926 10965 11012 11070
        11125 11130 11133 11163 11232 11292 11322 11329 11351 11370 11381 11387 11404 11454 11458 11480 11525 11531
        11581 11617 11718 11736 11790 11913 11941 12076 12096 12137 12201 12320 12327 12338 12385 12401 12442 12484
        12611 12647 12655 12688 12772 12774 12780 12849 12884 12908 12991 13063 13155 13188 13227 13231 13247 13270
        13318 13353 13391 13494 13584 13590 13627 13634 13692 13721 13766 13771 13776 13813 13824 13879 13917 13933
        13986 14092 14096 14238 14262 14311 14425 14458 14544 14751 14757 14786 14818 14831 14844 14896 14929 14941
        14957 14966 14999 15007 15188 15199 15212 15228 15355 15366 15402 15421 15478 15567 15581 15633 15683 15850
        15895 15910 15918 15934 15963 15996 16023 16103 16139 16141 16151 16197 16278 16349 16408 16462 16467 16560
        16584 16609 16646 16682 16754 16769 16938 16943 17025 17038 17040 17054 17279 17360 17439 17467 17509 17527
        17539 17624 17643 17659 17662 17772 17778 17788 17976 18044 18069 18086 18155 18160 18214 18242 18274 18285
        18331 18409 18475 18611 18639 18663 18686 18697 18702 18748 18782 18824 18832 18886 18988 19120 19149 19193
        19208 19253 19307 19423 19516 19617 19637 19644 19717 19803 19814 19817 19876 19956 19962 20031 20035 20036
        20189 20236 20261 20299 20379 20413 20455 20456 20545 20602 20636 20639 20690 20697 20732 20828 20851 20859
        20875 20920 20934 21009 21044 21083 21117 21127 21142 21145 21230 21368 21395 21403 21426 21427 21435 21450
        21462 21485 21511 21532 21534 21544 21561 21565 21568 21595 21625 21627 21673 21691 21715 21735 21783 21788
        21833 21916 21988 22024 22062 22065 22070 22164 22165 22166 22183 22221 22273 22294 22305 22360 22368 22400
        22427 22431 22473 22520 22547 22593 22643 22741 22807 22836 22862 22883 22914 22947 22955 22961 23038 23043
        23184 23236 23276 23293 23295 23301 23310 23526 23797 23826 23827 23890 23919 23927 23938 23993 24034 24059
        24074 24124 24141 24155 24175 24224 24251 24347 24394 24424 24434 24451 24474 24530 24661 24710 24734 24767
        24784 24809 24841 24860 24923 24989 25031 25051 25073 25120 25191 25245 25272 25348 25386 25404 25662 25677
        25699 25802 25855 25899 26007 26035 26101 26140 26156 26245 26388 26612 26698 26703 26753 26824 26855 26869
        26903 26948 26962 27027 27031 27049 27135 27153 27162 27168 27190 27205 27206 27236 27294 27295 27316 27384
        27396 27527 27557 27575 27605 27617 27619 27762 27826 27844 27873 27920 27948 27950 27971 27977 28042 28044
        28066 28183 28188 28190 28211 28290 28375 28376 28442 28468 28534 28780 28921 28976 28988 29070 29094 29116
        29178 29188 29199 29245 29281 29354 29393 29416 29442 29463 29491 29534 29557 29607 29619 29634 29640 29738
        29742 29746 29763 29928 29966 30066 30130 30175 30220 30252 30371 30595 30657 30692 30695 30696 30770 30849
        30901 30938 31057 31073 31094 31128 31192 31255 31320 31330 31337 31349 31403 31438 31496 31514 31529 31538
        31544 31581 31592 31629 31654 31656 31696 31712 31724 31726 31735 31748 31788 31825 31903 31935 32117 32123
        32125 32158 32221 32476 32554 32704 32724 32787 32848 32853 32859 33014 33041 33079 33083 33086 33123 33135
        33218 33238 33271 33276 33289 33301 33326 33359 33403 33438 33445 33475 33607 33712 33738 33779 33817 33882
        33886 33926 33953 33998 34019 34082 34139 34149 34178 34216 34233 34286 34312 34459 34533 34564 34573 34615
        34662 34680 34717 34920 34932 34963 34997 35025 35047 35115 35176 35205 35216 35528 35553 35629 35633 35732
        35795 35904 35912 35946 35996 36056 36065 36268 36270 36317 36376 36413 36467 36598 36650 36724 36831 36875
        36877 36978 37005 37028 37077 37100 37106 37163 37186 37210 37227 37309 37334 37353 37372 37380 37385 37406
        37418 37546 37573 37604 37608 37610 37612 37619 37631 37654 37668 37796 37819 37905 37965 38160 38265 38278
        38309 38314 38418 38451 38457 38561 38571 38643 38651 38755 38771 38795 38813 38841 38902 38910 38921 38936
        38944 38959 38998 39026 39051 39214 39261 39333 39347 39355 39454 39458 39516 39523 39543 39610 39625 39687
        39729 39770 39811 39873 39896 39918 39977 40055 40066 40098 40153 40182 40280 40284 40344 40351 40406 40407
        40415 40443 40457 40494 40572 40644 40648 40654 40808 40828 40895 40930 40957 40990 41034 41062 41096 41110
        41136 41189 41210 41313 41390 41391 41392 41400 41430 41582 41608 41651 41695 41737 41795 41839 41938 41976
        41982 42035 42040 42080 42097 42109 42194 42221 42292 42351 42402 42417 42453 42466 42477 42485 42503 42562
        42579 42626 42642 42645 42761 42779 42787 42806 42857 42892 42903 42940 42991 43053 43084 43144 43160 43188
        43217 43230 43249 43286 43313 43339 43354 43355 43363 43430 43434 43505 43579 43721 43780 43849 43860 43952
        43958 43984 43999 44074 44162 44187 44190 44205 44218 44255 44303 44310 44379 44438 44456 44464 44507 44520
        44638 44700 44761 44825 44834 44951 44961 45045 45052 45066 45136 45146 45269 45271 45274 45279 45425 45438
        45442 45455 45495 45528 45546 45565 45588 45601 45605 45643 45664 45673 45758 45912 45924 45941 46000 46006
        46121 46151 46244 46288 46291 46334
        """.split()
    ),
    "start_end_word_conflicts_with_trailing_punctuation_or_markup": frozenset(
        """
        1302 4301 5224 6711 7133 7257 7501 7551 8097 8548 8720 11566 14372 16511 16612 18261 19471 22815 23413 25068
        32538 33118 34624 37230 38784 42132
        """.split()
    ),
}
QC155_IF_RL_DROP_REASON: dict[str, str] = {
    task_id: defect for defect, task_ids in QC155_IF_RL_DROPS.items() for task_id in task_ids
}


def _if_rl_drop(data: Any) -> ImportRejection | None:
    """Typed drop for a qc155 Cascade IF-RL BROKEN row, recording its defect class."""
    task_id = data.get("id")
    if not isinstance(task_id, (str, int)) or isinstance(task_id, bool):
        return None
    defect = QC155_IF_RL_DROP_REASON.get(str(task_id))
    if defect is None:
        return None
    return source_defect(f"qc155_drop_{defect}", f"qc155 Cascade IF-RL drop list: {defect}")


def _decode_constraint_field(value: Any, field: str) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as error:
            raise ValueError(f"Cannot parse {field} JSON: {error}") from error
    return value


def _ifeval_constraints(data: Any) -> tuple[Constraint, ...] | ImportRejection:
    """Decode the row's IFEval instruction ids and arguments, rejecting uncovered ids."""
    try:
        names = _decode_constraint_field(data.get("instruction_id_list"), "instruction_id_list")
        parameters = _decode_constraint_field(data.get("kwargs"), "kwargs")
    except ValueError as error:
        return source_defect("invalid_instruction_constraints", str(error))
    if (
        not isinstance(names, list)
        or not isinstance(parameters, list)
        or len(names) != len(parameters)
        or not names
        or not all(
            isinstance(name, str) and (arguments is None or isinstance(arguments, dict))
            for name, arguments in zip(names, parameters, strict=True)
        )
    ):
        return source_defect(
            "invalid_instruction_constraints", "Instruction names and parameter objects must be nonempty and aligned"
        )
    constraints = tuple(
        Constraint(name, {key: value for key, value in (arguments or {}).items() if value is not None})
        for name, arguments in zip(names, parameters, strict=True)
    )
    try:
        resolve_checks(constraints)
    except (InvalidTask, ValueError) as error:
        return unsupported("ifeval_unsupported_constraint", str(error))
    return constraints


def _convert_if_rl(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Convert an instruction-following row to the Apache-2.0 verifyit IFEval verifier."""
    if (drop := _if_rl_drop(row.data)) is not None:
        return drop
    request = text_request(row.data, (IF_AGENT,))
    if isinstance(request, ImportRejection):
        return request
    constraints = _ifeval_constraints(request.contract)
    if isinstance(constraints, ImportRejection):
        return constraints
    package = verifyit_package(IfevalSpec(constraints=constraints))
    return blend_task(row, request, package, answer_format=StatedFormat())


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    agent = row.data["agent_ref"]["name"]
    if agent == IF_AGENT:
        return _convert_if_rl(row, context)
    if agent == "swe_agents_train":
        return unsupported(
            "swe_workspace_reconstruction_required",
            "Released input is empty; metadata requires the original SWE workspace reconstruction runtime",
        )
    if agent == "workplace_assistant_simple_agent":
        return unsupported(
            "workplace_live_provider_required", "The original task requires its 27 live workplace tools and state"
        )
    # Each row's own text states its answer contract (boxed, JSON schema, or an option-letter
    # marker), so StatedFormat appends no competing plain-text instruction.
    return contract_task(
        row,
        text_request(row.data, SUPPORTED_AGENTS),
        CascadeSpec(),
        required_grader_environment(context),
        answer_format=StatedFormat(),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NEMOTRON,
                upstream_dataset="Nemotron-Cascade-2-RL-data",
                upstream_name="Nemotron Cascade-2 RL data",
                subset=subset,
                build_path="Cascade-2 training intake",
                family="mixed",
                tags=("license:odc-by",),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    f"Original NeMo terminal graders {SCORER_REVISION}; instruction-following rows use "
                    "Apache-2.0 verifyit IFEval with qc155 Cascade IF-RL drops; unsupported components retain "
                    "typed rejections."
                ),
            ),
            config=CurationRecipe(
                name="nemotron-cascade-2-" + subset.lower(),
                source=HfSource(
                    "nvidia/Nemotron-Cascade-2-RL-data", REVISION, (f"{subset}/train.jsonl",), SourceFormat.JSONL
                ),
                convert=convert,
                version="2027.01.01.1",
                intended_use=IntendedUse.TRAIN,
                rubric=RUBRIC,
                controls=Controls(),
                grader=GRADER_PACKAGES,
            ),
        )
        for subset in ATLAS_V49_SUBSETS
    ]
