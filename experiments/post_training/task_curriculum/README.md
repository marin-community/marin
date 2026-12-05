# Task curriculum

This experiment turns a broad subject inventory into trainable curricula and maps tasks onto reviewed sections. It
keeps curriculum design separate from task correctness:
TaskCompendium owns model-visible task semantics and private verifier contracts; a curriculum describes observable
capabilities, boundaries, and examples. A separate catalog-level pass proposes learning prerequisites after those
capability boundaries are stable.

The canonical cross-domain v3 catalog is the immutable object registered by `catalog_artifact.py`. Canonical means
versioned and addressable. It contains all 45 D-series subject roots and 2,405 globally unique nodes: 1,999 trainable
capabilities and 406 organizational groups. Its catalog-level learning graph adds 1,812 reviewed same-subject edges;
the capability definitions otherwise retain production v2. Twenty-four subjects are `pilot_ready`; 21 remain
explicitly provisional after the stopping rule. `HISTORY.md` records the experiments and tradeoffs. The 7.6 MB
canonical JSON payload lives in CoreWeave S3.

- Artifact handle: `TASK_CURRICULUM`, version `2026.09.20.1`
- Catalog: `s3://marin-us-east-02a/marin/task-curriculum/catalogs/2026.09.20-subject-local-v3-0ce32038771d/curriculum.json`
- Progression summary: `s3://marin-us-east-02a/marin/task-curriculum/catalogs/2026.09.20-subject-local-v3-0ce32038771d/summary.json`
- Capability scores: `s3://marin-us-east-02a/marin/task-curriculum/catalogs/2026.09.20-subject-local-v3-0ce32038771d/comparison.json`
- Routing audit: `s3://marin-us-east-02a/marin/task-curriculum/catalogs/2026.09.20-subject-local-v3-0ce32038771d/routing_audit.json`
- Evidence: `s3://marin-us-east-02a/marin/task-curriculum/catalogs/2026.09.20-subject-local-v3-0ce32038771d/evidence.tar.gz`
- Human viewer: [Task curriculum](https://applets.marina.oa.dev/a/67f69132-2ef4-4c9e-b8b5-77cabd126442/)

Materialize the JSON before local validation or mapping:

```bash
uv run fsutil cp \
  s3://marin-us-east-02a/marin/task-curriculum/catalogs/2026.09.20-subject-local-v3-0ce32038771d/curriculum.json \
  /tmp/task-curriculum-cross-domain-v3.json
```

`fsutil` reads `CW_KEY_ID` and `CW_KEY_SECRET` for this bucket. CoreWeave Iris tasks receive the same credentials from
their task environment.

## Inputs

- `TASK_CURRICULUM_SUBJECT_INVENTORY` is the `2026.09.18-cross-domain-v1` inventory: 45 D-series subject roots and
  356 guideposts. Its typed artifact loads `subject_inventory.json` from
  `s3://marin-us-east-02a/marin/task-curriculum/inventories/2026.09.18-cross-domain-v1-ef10281c71ad/`. ISCED-F, CIP,
  Frascati, evaluation inventories, and occupational taxonomies are coverage checks rather than curriculum node
  definitions.
- `prompts/rubric.md` defines the cross-subject review criteria. The other files in `prompts/` are the exact durable
  role prompts.
- `workflow.md` is the resumable operating procedure and defines role isolation, artifact contracts, and promotion.
- `HISTORY.md` summarizes each completed generation, review, source-audit, and mapping experiment and links its
  external evidence artifact.
- The general workflow uses model-visible discovery tasks and holds out evaluation
  examples for coverage probes. Out-of-distribution evaluations contribute domain
  and task-format metadata only. Source names, solutions and verifier implementations
  are excluded from generation. TaskCompendium facets provide optional vocabulary.

Earlier catalog versions and their evidence are described in [HISTORY.md](HISTORY.md).
The production v2 blind-fit result reused a diagnostic set influenced by an earlier
fit summary; it is not a fresh holdout measurement.

## Curriculum iteration

Follow [workflow.md](workflow.md) for generation, independent review, blind-fit
checks and promotion. Structural readiness and evidence confidence are separate:
a coherent graph can enter the catalog with low evidence confidence, while a
systematic operation-family gap blocks promotion during initial calibration.
Freeze blind tasks across repairs and report their fit separately from the holistic
score.

A `capability` is a trainable outcome and can receive task assignments and entry
and representative probes. A `group` organizes scope and has no outcome or
probes. Catalog-level learning edges connect capabilities; the current v3 graph
contains only same-subject edges. Reusable knowledge dimensions belong in a capability's `sampling_facets`; task annotations supply
their concrete values.

Publish a reviewed catalog as a new immutable object and update
`catalog_artifact.py`; do not check in catalog payloads or task-level experiment
artifacts. Mapping is diagnostic and is excluded from the promotion gate.

## Task mapping

Task mapping uses a curriculum-independent description and two routing stages:

```text
task instructions and public contract -> bounded instruction text -> one cached Harrier vector
curriculum root scopes               -> cached anchor vectors       -> primary subject per facet
curriculum capabilities              -> cached anchor vectors       -> ranked capabilities in that subject
```

The shared embedding rubric asks for required knowledge and the decisive operation. Direct embedding uses
bounded instruction excerpts. Optional model rewrites produce 15–40 words naming the environment and operation.
Intermediate groups remain navigation nodes; root scopes supply subject membership anchors.

The [curation embedding pipeline](../task_curation/README.md#task-and-curriculum-embeddings) owns task descriptions,
task embeddings, curriculum anchor embeddings and assignment. The curriculum experiment supplies the immutable
catalog; it has no separate embedding CLI or database.

The pipeline describes instructions and public answer/tool contracts without opening task files or exposing private
grading resources. It retains task identity separately from public-content identity, so repeated content shares
inference across source populations. Task and curriculum texts use the same Harrier checkpoint, tokenizer, embedding
instruction, last-token pooling and L2 normalization. Curriculum outcomes and includes provide capability anchors;
root scopes provide subject membership anchors. Groups receive navigation rollups.

FineStore caches validated description requests and content-addressed vectors. A curriculum edit renders and embeds
changed anchors, then realigns cached task vectors. Changing the description prompt/model regenerates descriptions;
changing the embedding specification requires new vectors. Outputs remain outside the curriculum JSON.

Exact cosine scoring ranks subjects and capabilities in bounded task batches. The nearest subject per routing facet
is the primary match. It retains the three highest-ranked subject and capability candidates, including the nearest
match, their similarities, winning anchors and capability margins. No acceptance threshold is applied during matching.
Aggregation and display apply runtime distance cutoffs to these stored scores. Changing a cutoff does not recompute
matches or embeddings. Mapping remains a diagnostic signal and is excluded from the curriculum promotion gate.

## Experiment history

[`HISTORY.md`](HISTORY.md) summarizes the generation, review, blind-fit, source-survey, and production-repair
experiments that led to the cross-domain v2 catalog. Full one-off inputs and outputs remain in the external evidence
artifacts named there.

## Provenance

- [UNESCO ISCED Fields of Education and Training](https://uis.unesco.org/sites/default/files/documents/isced-fields-of-education-and-training-2013-en.pdf)
- [NCES Classification of Instructional Programs 2020](https://nces.ed.gov/ipeds/cipcode/browse.aspx?y=56)
- [OECD Frascati Manual](https://www.oecd.org/en/publications/frascati-manual-2015_9789264239012-en.html)
- [O*NET Content Model](https://www.onetcenter.org/content.html)
- [TaskTrove competency coverage audit](https://storage.googleapis.com/marin-public/benjaminfeuer/tasktrove-competency-coverage/2026.09.03/index.html)
- [Coverage issue #8879](https://github.com/marin-community/marin/issues/8879)
- [Evaluation policy #9193](https://github.com/marin-community/marin/issues/9193)
- [TaskCompendium PR #9187](https://github.com/marin-community/marin/pull/9187)
