# Task curriculum

The curriculum describes trainable capabilities, their boundaries and sample
tasks. TaskCompendium owns the model-visible tasks and private grading contracts.

Cross-domain v3 covers 45 subject roots with 1,999 capabilities and 406
groups. It adds 1,812 reviewed learning edges within subjects and retains
the production v2 capability definitions. Twenty-four subjects are
`pilot_ready` and 21 are provisional.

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

For local `fsutil` commands, use [temporary CoreWeave S3 credentials](../../../docs/ops/coreweave-user-migration.md#3-local-coreweave-s3-access-fsutil-and-scripts).
The Marin hub issues storage credentials to ordinary Iris jobs.

## Update the curriculum

Use the [workflow](workflow.md) and [review rubric](prompts/rubric.md) to
extend the subject inventory, review capabilities and publish a new immutable
catalog. Update [`catalog_artifact.py`](catalog_artifact.py) after publication.
Keep task-level evidence in the linked artifact.

The production v2 blind-fit result reused a diagnostic set influenced by an
earlier fit summary. See [the experiment history](HISTORY.md) for calibration,
earlier releases and the evidence behind v3.

## Task mapping

The [curation embedding pipeline](../task_curation/README.md#task-and-curriculum-embeddings)
matches public task inputs to the catalog. It routes by subject, then ranks
capabilities within each subject. Task files, solutions and private grader
resources stay outside the inputs. Mapping provides coverage diagnostics and
does not gate catalog promotion.

## Provenance

- [UNESCO ISCED Fields of Education and Training](https://uis.unesco.org/sites/default/files/documents/isced-fields-of-education-and-training-2013-en.pdf)
- [NCES Classification of Instructional Programs 2020](https://nces.ed.gov/ipeds/cipcode/browse.aspx?y=56)
- [OECD Frascati Manual](https://www.oecd.org/en/publications/frascati-manual-2015_9789264239012-en.html)
- [O*NET Content Model](https://www.onetcenter.org/content.html)
- [TaskTrove competency coverage audit](https://storage.googleapis.com/marin-public/benjaminfeuer/tasktrove-competency-coverage/2026.09.03/index.html)
- [Coverage issue #8879](https://github.com/marin-community/marin/issues/8879)
- [Evaluation policy #9193](https://github.com/marin-community/marin/issues/9193)
- [TaskCompendium PR #9187](https://github.com/marin-community/marin/pull/9187)
