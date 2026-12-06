# The Language Modeling Pipeline

Our goal is to build strong base and instruction-tuned language models.
There are many components of this pipeline, all of which are represented in Marin:


1. Curating raw sources (e.g., HTML, PDF, etc.)
2. Crawling the web for additional raw sources
3. Converting raw sources into text
4. Training quality classifiers
5. Filtering documents with classifier scores
6. Performing deduplication to produce clean data
7. Tokenizing the clean data for training
8. Training a model on the tokenized data
9. Evaluating the resulting model

Marin's HTML converter extracts the main content with Resiliparse and renders it as
Markdown. Datakit normalizes input records to Parquet and stores classifier scores
as document attributes for filtering.

Marin trains models with [Levanter](https://github.com/marin-community/marin/tree/main/lib/levanter).
Levanter can evaluate during training. For standalone evaluations, see the
[evaluation overview](evaluation.md).

The CPU integration test converts and normalizes HTML fixtures, removes exact duplicates,
tokenizes the remaining text, and trains a tiny model. The
[pytest wrapper](https://github.com/marin-community/marin/blob/main/tests/test_integration_test.py)
starts a local Iris cluster when `IRIS_CONTROLLER_URL` is unset. Leave
`MARIN_CI_S3_PREFIX` unset to use the local fixtures and a temporary output directory.

```bash
HF_HUB_OFFLINE=1 uv run --all-packages --extra cpu --extra dedup --no-default-groups --group dev \
  pytest -o addopts= -m integration tests/test_integration_test.py
```
