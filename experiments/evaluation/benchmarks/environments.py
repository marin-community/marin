# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned grader dependencies and source data archives."""

from taskcompendium.importers.pdbthink import PDBTHINK_REVISION

from experiments.post_training.task_curation.datasets.environments import MATH_SCORERS, PUNKT_TAB
from experiments.post_training.task_curation.environment import Archive, Environment

BASIC_GRADER = Environment(requirements=("tomli-w==1.2.0",))
PYTHON_GRADER = Environment(requirements=("numpy==2.3.5",))
# The vendored LiveCodeBench scorer preloads NumPy and pandas for every submission; programs may import Numba.
LIVECODEBENCH_GRADER = Environment(requirements=(*PYTHON_GRADER.requirements, "pandas==2.2.2", "numba==0.63.1"))
TESTLIB_REVISION = "68f9f300b6abebec82d2a68d8ca04394f2664fb6"
"""MikeMirzayanov/testlib 0.9.41 (MIT), the header the LiveCodeBench Pro judge compiles checkers against."""
# Compiles replies and testlib checkers with the worker image's g++; testlib.h is installed at /srv/testlib.
LIVECODEBENCH_PRO_GRADER = Environment(
    apt=("build-essential",),
    files={
        "/srv/testlib/testlib.h": Archive(
            f"https://github.com/MikeMirzayanov/testlib/archive/{TESTLIB_REVISION}.zip",
            "017b7922992524abc86092d403562b45b1ae03bfcbcb5a3403f27f530a065505",
            f"testlib-{TESTLIB_REVISION}/testlib.h",
        )
    },
)
# Harness Unicode normalization uses NumPy's fixed-width string operations.
ALIAS_GRADER = Environment(requirements=(*BASIC_GRADER.requirements, "numpy==2.3.5"))
MATH_GRADER = Environment(requirements=("tomli-w==1.2.0", *MATH_SCORERS))
MATH_JUDGE_GRADER = Environment(requirements=(*MATH_GRADER.requirements, "openai==2.24.0"))
JUDGE_GRADER = Environment(requirements=(*BASIC_GRADER.requirements, "openai==2.24.0"))
# The ARC-AGI-2 grid grader uses verifyit's JSON Schema mode.
ARC_GRADER = Environment(requirements=(*BASIC_GRADER.requirements, "jsonschema==4.25.1", "pyyaml==6.0.3"))

NLTK_DATA_REVISION = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
NLTK_DATA_ROOT = "/srv/nltk_data"
STOPWORDS_ENGLISH = Archive(
    f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_DATA_REVISION}/packages/corpora/stopwords.zip",
    "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b",
    "stopwords/english",
)
ENGLISH_TAGGER = Archive(
    f"https://raw.githubusercontent.com/nltk/nltk_data/{NLTK_DATA_REVISION}/"
    "packages/taggers/averaged_perceptron_tagger_eng.zip",
    "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
    "averaged_perceptron_tagger_eng",
)
COMMON_REQUIREMENTS = ("nltk==3.10.3", "tomli-w==1.2.0")
PUNKT_FILES = {NLTK_DATA_ROOT + "/tokenizers/punkt_tab/english": PUNKT_TAB}
IFEVAL_GRADER = Environment(requirements=(*BASIC_GRADER.requirements, "langdetect==1.0.9"))
IFBENCH_GRADER = Environment(
    requirements=(*COMMON_REQUIREMENTS, "emoji==2.16.0", "syllapy==0.8.0"),
    files={
        **PUNKT_FILES,
        NLTK_DATA_ROOT + "/corpora/stopwords/english": STOPWORDS_ENGLISH,
        NLTK_DATA_ROOT + "/taggers/averaged_perceptron_tagger_eng": ENGLISH_TAGGER,
    },
    env={"NLTK_DATA": NLTK_DATA_ROOT},
)
INSTRUCTION_ENVIRONMENTS = (IFEVAL_GRADER, IFBENCH_GRADER)
PDBTHINK_GRADER = Environment(
    requirements=(
        *BASIC_GRADER.requirements,
        f"pdbthink @ https://github.com/Open-Athena/pdbthink/archive/{PDBTHINK_REVISION}.tar.gz",
    )
)
EVAL_MINI_GRADER_RECIPE = Environment(
    requirements=tuple(
        dict.fromkeys(
            (
                *LIVECODEBENCH_GRADER.requirements,
                *IFBENCH_GRADER.requirements,
                *JUDGE_GRADER.requirements,
                *PDBTHINK_GRADER.requirements,
            )
        )
    ),
    files=dict(IFBENCH_GRADER.files),
    env=dict(IFBENCH_GRADER.env),
)
"""Combined sandbox image recipe for the five mini_2026_11_30 script and code graders."""
