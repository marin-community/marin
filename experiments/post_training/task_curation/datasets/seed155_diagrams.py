# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout diagram and graphics datasets at their pinned full-size releases.

Prebuilt sources import the full upstream training population published in private open-athena
releases under the #155 repair commit. The crawlshark source is a CurationRecipe directly over the
pinned upstream train parquet files because its upstream split is much larger than a TaskSpec export.
Its grader checks the constraints the prompt states - one rasterizable SVG on the declared canvas, no
text when the prompt forbids it, and a drawing that is not blank - because those prompts describe a
drawing rather than supply one to match. When those hold, the rendered drawing goes to the pinned
vision-language judge, which says whether the picture depicts the subject and details the prompt names.
License receipts quote the license line recorded from the upstream source's license declaration.
"""

import json
import re
from functools import partial
from pathlib import Path

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    GraderMachine,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets import seed155_alea_web_svg
from experiments.post_training.task_curation.datasets import seed155_svg_figure as svg_figure
from experiments.post_training.task_curation.datasets import seed155_svg_vl_judge as svg_vl_judge
from experiments.post_training.task_curation.datasets.seed155_pin_release import (
    UPSTREAM_RECIPE_BUILD_PATH,
    ReductionReason,
    docker_environment,
    license_receipt,
    release,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

RELEASE_VERSION = "2026.12.29.1"
RESOLVED_AT = "2026-12-26T16:00:00+00:00"
BUILD_PATH = "Pinned repaired seed-rollout TaskSpec release"

_release = partial(
    release,
    release_version=RELEASE_VERSION,
    resolved_at=RESOLVED_AT,
    build_path=BUILD_PATH,
)

CRAWLSHARK = "crawlshark/text-to-svg"
CRAWLSHARK_PIN = "83cc50128306547b9cd57db5cf962f427dcb553b"
CRAWLSHARK_README_SHA256 = "dcb7237c81a15f9ff572760faad221ffe215f58c29c9ea8a558a9a4480b84e12"
CRAWLSHARK_DOCKERFILE = (
    "FROM python:3.12-slim\n"
    "RUN apt-get update && apt-get install -y --no-install-recommends librsvg2-bin "
    "&& rm -rf /var/lib/apt/lists/*\n"
    "RUN pip install --no-cache-dir svgpathtools numpy lxml pillow\n"
    "WORKDIR /workspace\n"
)
CRAWLSHARK_PROMPT = (
    "{task}\n\nUse a {width:g} by {height:g} unit SVG canvas. "
    "Save the finished SVG at `{path}`. Build and render it with your tools in small edits. "
    "Use your final message to confirm the file is ready."
)
CRAWLSHARK_ANSWER_PATH = "/workspace/drawing.svg"
TEXT_PROHIBITION = re.compile(r"(?i)\bno\b[^.]{0,80}\btext\b|\bwithout\s+(?:any\s+)?text\b")
CRAWLSHARK_GRADER_SOURCE = Path(__file__).with_name("seed155_svg_figure.py").read_text()
CRAWLSHARK_QC_BAD_IDS = frozenset(
    {
        "data-stories-0087565",
        "data-stories-0088894",
        "data-stories-0090780",
        "data-stories-0091273",
        "data-stories-0091834",
        "people-0088613",
        "scene-0095748",
        "scene-0096409",
        "scene-0098631",
        "scene-0098795",
    }
)
RESTRICTED_PROMPTS = re.compile(
    r"(?i)cryptanaly\w*|(?:derive|recover|extract)\s+(?:the\s+)?private key|"
    r"forge\s+(?:a\s+)?(?:digital\s+)?signature|"
    r"(?:develop|write|weaponize|reproduce)\s+(?:an?\s+)?(?:exploit|malware|ransomware)|"
    r"(?:bypass|evade)\s+(?:a\s+)?(?:DNA|synthesis)\s+screening|"
    r"(?:increase|enhance)\s+(?:the\s+)?(?:virulence|transmissibility|host range)\b"
)
LEAK_MARKERS = ("## Official Solution", "<|assistant|>", "<current_work>", "<summary>")


def convert_crawlshark(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """One drawn SVG task: the upstream prompt plus a grader for the constraints it states."""
    identifier = str(row.data.get("id") or "")
    if identifier in CRAWLSHARK_QC_BAD_IDS:
        return source_defect("atlas_qc_bad", "the row is a previously rejected Atlas QC-bad task")
    task = str(row.data.get("prompt") or "").strip()
    reference = str(row.data.get("svg") or "").strip()
    declared = svg_figure.canvas(reference)
    if not task or not reference:
        return source_defect("missing_prompt_or_svg", "prompt and svg are required")
    if RESTRICTED_PROMPTS.search(task):
        return source_defect("restricted_prompt", "the prompt matches the #155 restricted-content screen")
    if any(marker in task for marker in LEAK_MARKERS):
        return source_defect("leak_marker", "the prompt matches the #155 leak-marker screen")
    if declared is None:
        return source_defect("no_svg_canvas", "the reference SVG declares no canvas")
    width, height = declared
    config = {
        "answer_path": CRAWLSHARK_ANSWER_PATH,
        "canvas": [width, height],
        "forbid_text": TEXT_PROHIBITION.search(task) is not None,
        "min_ink": svg_figure.DEFAULT_MIN_INK,
        "require_judge": True,
    }
    grader = ScriptGrader(
        argv=("python3", "-c", CRAWLSHARK_GRADER_SOURCE),
        cwd="/workspace",
        env={"VERIFY_TASK_CONFIG": json.dumps(config, sort_keys=True)},
        # The judge credential must never reach the task machine: an agent can leave a
        # same-user process behind, and that process can read the grader's environment.
        # A grader machine receives only the captured ``output_paths``.
        placement=GraderMachine(environment=docker_environment(CRAWLSHARK_DOCKERFILE)),
        answer_path=None,
        timeout=1800.0,
        judge=svg_vl_judge.judge_spec(task),
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(
            events=(
                TextMessage(
                    role="user",
                    content=CRAWLSHARK_PROMPT.format(task=task, width=width, height=height, path=CRAWLSHARK_ANSWER_PATH),
                ),
            )
        ),
        environment_requirements=docker_environment(CRAWLSHARK_DOCKERFILE),
        resources=ResourceGroups(verifier=()),
        output_paths=(CRAWLSHARK_ANSWER_PATH,),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=grader,
        tags=("agentic", "svg", "drawing"),
    )


def sources() -> list[RlDataSource]:
    return [
        _release(
            "Praha-Labs:tikz-qwen4-datikz-422k",
            SourceOrigin.PRAHA_LABS,
            "tikz-qwen4-datikz-422k",
            None,
            None,
            "Praha-Labs/tikz-qwen4-datikz-422k",
            "diagram-rendering",
            ("agentic", "tikz", "latex"),
            (
                "Full upstream training split of Praha-Labs/tikz-qwen4-datikz-422k converted to canonical"
                " TaskSpecs with the #155 repair: 401,992 upstream rows, 401,543 published tasks, 449"
                " dropped (33 Atlas QC BAD rows and screen hits, 416 references the source's LaTeX"
                " toolchain cannot compile). Upstream pin"
                " ['Praha-Labs/tikz-qwen4-datikz-422k@e28d09cbdd717dfc0cb3e7b219135132fd446bf3']. Private"
                " canonical release"
                "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k-repaired-20261226-v1@b0a263348d5f18019e4479995c121ce0005064e5."
                " The LaTeX/TikZ grader compiles an authored preamble as written and scores 0.0 with a"
                " reason instead of exiting nonzero."
            ),
            "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k-repaired-20261226-v1",
            "b0a263348d5f18019e4479995c121ce0005064e5",
            401543,
            "d058b7fbcd51334b696dfbe5fd93a5ff110603ac35ee29c774c3b97cf21d3eb6",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            upstream_rows=401992,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=20000,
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
            (
                "Full upstream training split of alea-institute/alea-web-svg converted to canonical TaskSpecs"
                " with the #155 repair and restored JSON answer contracts: 34,890 upstream rows, 34,876 published tasks,"
                " 14 dropped (9 Atlas QC BAD rows and 5 content duplicates of QC BAD rows). Upstream pin"
                " ['alea-institute/alea-web-svg@f09291b2fc865ffaab910faa1ca96d64dbd18d4d']. Private canonical"
                " release"
                " open-athena/seed155-alea-institute-alea-web-svg-repair-2fb25f65@"
                "de01e12395cebe12a64b6faab28e09174c353565."
                " The 2026-12-31 repair restores the 1,858 prompts the publish dropped from every chat-framed"
                " row (951 of them inside that day's QC sample),"
                " states the numeric answer form the grader reads, aligns the SVG path comparison with the"
                " drawing's spelling, and corrects the one judge reference that contradicted rounded-rect"
                " geometry."
            ),
            "open-athena/seed155-alea-institute-alea-web-svg-repair-2fb25f65",
            "de01e12395cebe12a64b6faab28e09174c353565",
            34876,
            "21cfacfafeaea9793ca554363704e91739e98b3ed30068050bc0fb342435b438",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
            upstream_rows=34890,
            filter_reason=ReductionReason.QC_REJECTED_ROWS,
            manifest_subset_rows=20000,
            release_version="2026.12.31.1",
            read_task=seed155_alea_web_svg.read_task,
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
            (
                "Full upstream default train split of ccore/ThreeJS-3D-Scenes-v2 converted to canonical"
                " TaskSpecs with the #155 repair: 3,263 upstream train rows, 3,263 published tasks, 0 dropped;"
                " the validation split (182) and duplicate previews config are held out. Upstream pin"
                " ['ccore/ThreeJS-3D-Scenes-v2@370b2cf95727666a3ac570f7fdb3f63f4552d382']. Private canonical"
                " release open-athena/seed155-ccore-threejs-3d-scenes-v2@abdb5830fa4dc8d50d2dc52dfe8e097cc48719de."
            ),
            "open-athena/seed155-ccore-threejs-3d-scenes-v2",
            "abdb5830fa4dc8d50d2dc52dfe8e097cc48719de",
            3263,
            "17509b3945a42f54aa65f54e3322f24e5d547f69e2ace73d31a801360c396216",
            ["mit"],
            "license: mit",
            upstream_rows=3263,
            manifest_subset_rows=5000,
        ),
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="crawlshark-text-to-svg",
                source=HfSource(CRAWLSHARK, CRAWLSHARK_PIN, ("collections/**/train.parquet",), SourceFormat.PARQUET),
                convert=convert_crawlshark,
                version=RELEASE_VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.CRAWLSHARK,
                upstream_dataset="text-to-svg",
                upstream_name=CRAWLSHARK,
                build_path=UPSTREAM_RECIPE_BUILD_PATH,
                family="svg-rendering",
                tags=("agentic", "svg", "drawing"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                upstream_url=huggingface_dataset_url(CRAWLSHARK, CRAWLSHARK_PIN),
                license_receipt=license_receipt(
                    "crawlshark:text-to-svg",
                    CRAWLSHARK,
                    CRAWLSHARK_PIN,
                    CRAWLSHARK_README_SHA256,
                    ["cc-by-sa-4.0"],
                    "license: cc-by-sa-4.0",
                    resolved_at=RESOLVED_AT,
                ),
                notes=(
                    "Full upstream training population of crawlshark/text-to-svg: every row in the pinned"
                    " upstream train parquet files (all 20 configurations including the expanded icons"
                    " collection; 1,603,138 train rows; 10 Atlas QC BAD rows withheld, 1,603,128 published tasks) is"
                    " screened and converted with the #155 SVG workspace repair and"
                    " a grader for the constraints each prompt states (declared canvas, no text where the"
                    " prompt forbids it, a drawing that is not blank) and, once those hold, a pinned"
                    " vision-language judge of the rendered drawing; validation/test splits are eval holdouts."
                    " #155 manifest"
                    " subset provenance: provenance only, not a cap."
                ),
            ),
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
            (
                "Full upstream training split of dattasid/draftforge-cad-engineering-drawings converted to"
                " canonical TaskSpecs with the #155 repair: 21,918 upstream train rows, 21,915 published tasks,"
                " 3 dropped (oversized_image: 2, Atlas QC BAD: 1); reference_drawing path typo fixed. Upstream pin"
                " ['dattasid/draftforge-cad-engineering-drawings@0bc085237c4abea45accacb01b27525e95417dc7']."
                " Private canonical release"
                " open-athena/seed155-dattasid-draftforge-cad-engineering-drawings-repair-2fb25f65@"
                "a6b1658495e59a93b33fb2e6ab47341ce091cc9d."
            ),
            "open-athena/seed155-dattasid-draftforge-cad-engineering-drawings-repair-2fb25f65",
            "a6b1658495e59a93b33fb2e6ab47341ce091cc9d",
            21915,
            "7fcf5f248552e9d3500d487739f7367fe4e2f4f552e2aa43dcde7793ca9c2d6a",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
            upstream_rows=21918,
            filter_reason=ReductionReason.FAILED_REPAIR,
            manifest_subset_rows=32,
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
            (
                "Full upstream training configs of kyhe/spec-first-geometry-tikz converted to canonical"
                " TaskSpecs with the #155 repair: 16,242 upstream train rows, 16,242 published tasks, 0 dropped;"
                " evaluation configs are held out. Upstream pin"
                " ['kyhe/spec-first-geometry-tikz@7656a85f9dedd2338c310cf5c85f37064757f8bb']. Private canonical"
                " release"
                " open-athena/seed155-kyhe-spec-first-geometry-tikz@9eae2567bc20050b1a31f1023e4cd69a525223c1."
            ),
            "open-athena/seed155-kyhe-spec-first-geometry-tikz",
            "9eae2567bc20050b1a31f1023e4cd69a525223c1",
            16242,
            "e65f6148d5f28d67239edbb45e40a3609c67a0302e1450af1a5be1ed55facd94",
            ["apache-2.0"],
            "license: apache-2.0",
            upstream_rows=16242,
            manifest_subset_rows=16242,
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
            (
                "Full upstream training split of piyushgupta53:english-to-latex-notation-sft converted to"
                " canonical TaskSpecs with the #155 repair: 22,460 upstream train rows, 22,434 published tasks,"
                " 26 Atlas QC BAD rows dropped; 2,496 validation rows held out as an eval split. Upstream pin"
                " ['piyushgupta53/english-to-latex-notation-sft@9301953a5c7928b4a6cc34f1eb5ac580bf2228b9']."
                " Private canonical release"
                " open-athena/seed155-piyushgupta53-english-to-latex-notation-sft-repair-2fb25f65@"
                "7c33ac13b6e0420e2735eb529303b098b34dcaac."
            ),
            "open-athena/seed155-piyushgupta53-english-to-latex-notation-sft-repair-2fb25f65",
            "7c33ac13b6e0420e2735eb529303b098b34dcaac",
            22434,
            "2ce6900f5e27cb1ac81f2c7587e350e148327c2a1885bffdcb3abae648d42244",
            ["apache-2.0"],
            "license: apache-2.0",
            upstream_rows=22460,
            filter_reason=ReductionReason.QC_REJECTED_ROWS,
            manifest_subset_rows=20000,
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
            (
                "Full upstream training split of vinod-anbalagan/chart-reasoning-verified converted to canonical"
                " TaskSpecs with the #155 repair: 6,883 upstream train rows, 6,873 published tasks,"
                " 10 Atlas QC BAD rows dropped;"
                " reference_chart path typo fixed; validation (298) and test (319) rows held out. Upstream pin"
                " ['vinod-anbalagan/chart-reasoning-verified@05eaa0153e41abcdcc76879bbcc1f6b0db3e2f27']."
                " Private canonical release"
                " open-athena/seed155-vinod-anbalagan-chart-reasoning-verified-repair-2fb25f65@"
                "74109cd472a0cf391f02da5a146ec2c04c4854dc."
            ),
            "open-athena/seed155-vinod-anbalagan-chart-reasoning-verified-repair-2fb25f65",
            "74109cd472a0cf391f02da5a146ec2c04c4854dc",
            6873,
            "2179ed94149148873e748a96d6986ef0ac62cdfba0adb0c3ccc159a7872813cc",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
            upstream_rows=6883,
            filter_reason=ReductionReason.QC_REJECTED_ROWS,
            manifest_subset_rows=32,
        ),
    ]
