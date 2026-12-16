# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The snowball pretraining mixture rebuilt from public downloads, and its validation sets.

``build_caches.py`` tokenizes each source in ``SNOWBALL_SOURCES`` into one Levanter store and writes ``caches.json``,
a map from source name to store path. ``snowball_data_config`` reads that map and mixes the sources in proportion to
their approximate token counts in Marin's source registry. Sources under ``TAIL_THRESHOLD_B`` billion tokens are read
as one concatenated ``tail`` component, so each still contributes sequences to every mixture block.

The reference June run mixed 200 domain x quality buckets of an internal store; the classifiers behind those
buckets are not public, so this mixture weights whole sources instead. The cooldown can shift weight towards the
high-quality sources in ``COOLDOWN_UPWEIGHT_PREFIXES``, a source-level stand-in for the reference cooldown's bucket
weights.

``build_validation.py`` writes the Paloma and Uncheatable Eval caches as ``<validation-root>/<name>`` for each name
in ``VALIDATION_SETS``; they are added with weight 0.
"""

import json
import os

from levanter.data.text.datasets import ConcatDatasetComponent, DatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from marin.datakit.sources import all_sources

from experiments.marin_tokenizer import marin_tokenizer

TAIL_THRESHOLD_B = 1.0
TAIL = "tail"
# The June run's mixture block, in sequences.
MIXTURE_BLOCK_SIZE = 49_152
COOLDOWN_UPWEIGHT_PREFIXES = (
    "nemotron_cc_v2/high_quality",
    "nemotron_cc_v2_1/high_quality",
    "nemotron_specialized",
    "finepdfs",
)

# The June run's 114 sources less institutional_books (noncommercial terms), cp/stackv2_code (no longer in the
# registry) and hplt_v3 (no license on the crawled text).
SNOWBALL_SOURCES = (
    "climblab-ja",
    "coderforge",
    "cp/arxiv_abstracts",
    "cp/arxiv_papers",
    "cp/biodiversity",
    "cp/caselaw",
    "cp/data_provenance",
    "cp/doab",
    "cp/foodista",
    "cp/github_archive",
    "cp/library_of_congress",
    "cp/libretexts",
    "cp/news",
    "cp/oercommons",
    "cp/peS2o",
    "cp/peps",
    "cp/pre_1929_books",
    "cp/pressbooks",
    "cp/project_gutenberg",
    "cp/public_domain_review",
    "cp/pubmed",
    "cp/regulations",
    "cp/stackexchange",
    "cp/ubuntu_irc",
    "cp/uk_hansard",
    "cp/usgpo",
    "cp/uspto",
    "cp/wikiteam",
    "cp/youtube",
    "davinci-dev/ctx-native",
    "davinci-dev/env-native",
    "finepdfs",
    "finepdfs/arb_Arab",
    "finepdfs/ces_Latn",
    "finepdfs/cmn_Hani",
    "finepdfs/deu_Latn",
    "finepdfs/fra_Latn",
    "finepdfs/hun_Latn",
    "finepdfs/ind_Latn",
    "finepdfs/ita_Latn",
    "finepdfs/jpn_Jpan",
    "finepdfs/nld_Latn",
    "finepdfs/pol_Latn",
    "finepdfs/por_Latn",
    "finepdfs/ron_Latn",
    "finepdfs/rus_Cyrl",
    "finepdfs/spa_Latn",
    "finepdfs/swe_Latn",
    "finepdfs/tha_Thai",
    "finepdfs/ukr_Cyrl",
    "ghalogs/public",
    "gpt-oss-rollouts",
    "massive_function_calling",
    "molmo2-cap",
    "nemotron-terminal",
    "nemotron_cc_code_v1/all",
    "nemotron_cc_math_v1/3",
    "nemotron_cc_math_v1/4plus_mind",
    "nemotron_cc_v2/diverse_qa",
    "nemotron_cc_v2/high_quality",
    "nemotron_cc_v2/high_quality_synthetic",
    "nemotron_cc_v2/medium_high_quality",
    "nemotron_cc_v2/medium_quality",
    "nemotron_cc_v2/translated_diverse_qa",
    "nemotron_cc_v2_1/high_quality",
    "nemotron_cc_v2_1/high_quality_dqa",
    "nemotron_cc_v2_1/high_quality_synthetic",
    "nemotron_cc_v2_1/high_quality_translated",
    "nemotron_cc_v2_1/high_quality_translated_synthetic",
    "nemotron_cc_v2_1/medium_high_quality",
    "nemotron_cc_v2_1/medium_high_quality_synthetic",
    "nemotron_cc_v2_1/medium_high_quality_translated",
    "nemotron_cc_v2_1/medium_quality",
    "nemotron_code_v2/synthetic_code_review",
    "nemotron_code_v2/synthetic_question_answering",
    "nemotron_code_v2/synthetic_rewriting",
    "nemotron_code_v2/synthetic_student_teacher",
    "nemotron_code_v2/synthetic_transpilation",
    "nemotron_sft/sft_code",
    "nemotron_sft/sft_general",
    "nemotron_sft/sft_math",
    "nemotron_specialized/infinibyte_reasoning",
    "nemotron_specialized/math_textbooks",
    "nemotron_specialized/rqa",
    "nemotron_specialized/scientific_coding",
    "nemotron_specialized/stem_sft",
    "nemotron_specialized/wiki_rewrite",
    "nemotron_specialized_v1_1/code_concepts",
    "nemotron_specialized_v1_1/economics",
    "nemotron_specialized_v1_1/formal_logic",
    "nemotron_specialized_v1_1/multiple_choice",
    "nemotron_specialized_v1_1/unconditional_algorithmic",
    "nsf_awards",
    "safety_pt/moral_education/score_4_morals",
    "safety_pt/moral_education/score_5_morals",
    "safety_pt/refuseweb/score_4_refusal",
    "safety_pt/refuseweb/score_5_refusal",
    "safety_pt/safeweb/score_1_rephrased",
    "safety_pt/safeweb/score_3_rephrased",
    "safety_pt/safeweb/score_4_rephrased",
    "safety_pt/safeweb/score_5_rephrased",
    "starcoder2/documentation",
    "starcoder2/ir_cpp",
    "starcoder2/ir_python",
    "starcoder2/ir_rust",
    "starcoder2/kaggle",
    "superior-reasoning",
    "svg",
    "swe-rebench-openhands",
    "swe-zero-12m",
    "synthetic-1",
)

VALIDATION_SETS = (
    "paloma/4chan",
    "paloma/c4_100_domains",
    "paloma/c4_en",
    "paloma/dolma-v1_5",
    "paloma/dolma_100_programing_languages",
    "paloma/dolma_100_subreddits",
    "paloma/falcon-refinedweb",
    "paloma/gab",
    "paloma/m2d2_s2orc_unsplit",
    "paloma/m2d2_wikipedia_unsplit",
    "paloma/manosphere_meta_sep",
    "paloma/mc4",
    "paloma/ptb",
    "paloma/redpajama",
    "paloma/twitterAAE_HELM_fixed",
    "paloma/wikitext_103",
    "uncheatable_eval/ao3_english",
    "uncheatable_eval/arxiv_computer_science",
    "uncheatable_eval/arxiv_physics",
    "uncheatable_eval/bbc_news",
    "uncheatable_eval/github_cpp",
    "uncheatable_eval/github_python",
    "uncheatable_eval/wikipedia_english",
)


def _component(name: str, cache_path: str) -> DatasetComponent:
    # build_caches.py writes only a train split.
    return DatasetComponent(
        source=None,
        cache_dir=os.path.join(cache_path, "train"),
        format=TextLmDatasetFormat(),
        tags=[name],
        flat_cache=True,
    )


def _validation_component(cache_dir: str) -> DatasetComponent:
    return DatasetComponent(source=None, cache_dir=cache_dir, format=TextLmDatasetFormat(), tags=[])


def source_weights(sizes_b: dict[str, float], cooldown_upweight: float) -> dict[str, float]:
    """Each source's sampling weight before normalization: its size, times ``cooldown_upweight`` for the sources in
    ``COOLDOWN_UPWEIGHT_PREFIXES``."""
    if cooldown_upweight <= 0:
        raise ValueError(f"cooldown_upweight must be positive, got {cooldown_upweight}")
    return {
        name: size * (cooldown_upweight if name.startswith(COOLDOWN_UPWEIGHT_PREFIXES) else 1.0)
        for name, size in sizes_b.items()
    }


def snowball_data_config(*, caches_json: str, validation_root: str, cooldown_upweight: float) -> LmDataConfig:
    """The per-source snowball mixture over the stores in ``caches_json`` plus the ``VALIDATION_SETS`` caches under
    ``validation_root``. ``cooldown_upweight`` 1.0 gives size-proportional weights."""
    with open(caches_json) as f:
        caches: dict[str, str] = json.load(f)
    registry = all_sources()
    unknown = sorted(set(caches) - set(registry))
    if unknown:
        raise ValueError(f"{caches_json} names sources that are not in the registry: {unknown}")
    weights = source_weights({name: registry[name].rough_token_count_b for name in caches}, cooldown_upweight)
    tail = sorted(name for name in caches if registry[name].rough_token_count_b < TAIL_THRESHOLD_B)
    components: dict[str, DatasetComponent | ConcatDatasetComponent] = {
        name: _component(name, path) for name, path in caches.items() if name not in tail
    }
    train_weights = {name: weights[name] for name in components}
    if tail:
        components[TAIL] = ConcatDatasetComponent(
            children={name: _component(name, caches[name]) for name in tail}, tags=[TAIL]
        )
        train_weights[TAIL] = sum(weights[name] for name in tail)
    total = sum(train_weights.values())
    validation = {name: _validation_component(os.path.join(validation_root, name)) for name in VALIDATION_SETS}
    return LmDataConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        components={**components, **validation},
        train_weights={**{name: w / total for name, w in train_weights.items()}, **{name: 0.0 for name in validation}},
        auto_build_caches=False,
        mixture_block_size=MIXTURE_BLOCK_SIZE,
    )
