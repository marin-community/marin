# Stack v3 transform and normalization validation

[PR #7564](https://github.com/marin-community/marin/pull/7564) records fixes for
three failures during Stack v3 processing:

- Empty source paths caused the repository transform to fail. The transform
  renders `(unknown path)` while retaining the original path in metadata; a
  regression test covers the serialized document.
- Inferred nullable metadata types differed between batches. Explicit Parquet
  schemas preserve nullable values across transform and normalization. A local
  test wrote and read a null `github_metadata.forked_from` value.
- CoreWeave normalization workers exited with code 137 under 32 GiB limits.
  The change requests 64 GiB for repository-scale normalization workers.

The original notes recorded production validation of the schema and memory
changes as pending. They do not establish the outcome of subsequent GCP or
CoreWeave runs.
