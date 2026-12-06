# The Language Modeling Pipeline

Our goal is to build strong base and instruction-tuned language models.
There are many components of this pipeline, all of which are represented in Marin:


1. Curating raw sources (e.g., HTML, PDF, etc.)
2. Crawling the web for additional raw sources
3. Converting raw sources into text
4. Training quality classifers
5. Filtering the raw data with those classifiers
6. Performing deduplication to produce clean data
7. Tokenization the clean data for training
8. Training a model on the tokenized data
9. Evaluating the resulting model

Currently, we leverage the following open-source tools (thanks to the authors for making them!):

- For transforming HTML into text, we use a variety of tools including trafilatura and resiliparse.
- For data filtering, we use [fastText](https://fasttext.cc/).
- For model training, it uses [Levanter](https://github.com/stanford-crfm/levanter),
  a Jax-based framework that's legible, scalable, and reproducible.
- For model evaluation, we use [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

Note that the Marin framework is agnostic to these choices and we can support other tools.

Where possible, we use the same data formats as [Dolma](https://github.com/allenai/dolma). Where not possible, we try to use "natural" extensions that stick to the spirit of the format.

The CPU integration test converts and normalizes HTML fixtures, removes exact duplicates,
tokenizes the remaining text, and trains a tiny model. The
[pytest wrapper](https://github.com/marin-community/marin/blob/main/tests/test_integration_test.py)
starts a local Iris cluster when `IRIS_CONTROLLER_URL` is unset. Leave
`MARIN_CI_S3_PREFIX` unset to use the local fixtures and a temporary output directory.

```bash
HF_HUB_OFFLINE=1 uv run --all-packages --extra cpu --extra dedup --no-default-groups --group dev \
  pytest -o addopts= -m integration tests/test_integration_test.py
```
