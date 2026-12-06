# Understanding `MARIN_PREFIX`

Marin uses a storage prefix as the default root for experiment artifacts. Set the
`MARIN_PREFIX` environment variable to choose the root for a run.

## What is the Prefix Used For?

The prefix defines the root directory where Marin will store:
-   **Tokenized Datasets:** Processed datasets ready for training.
-   **Model Checkpoints:** Saved states of your models during and after training.
-   **Experiment Configurations and Logs:** JSON files detailing experiment setups, along with other logs.
-   **Evaluation Results:** Outputs from evaluation harnesses.

Produced lazy artifacts default to `{prefix}/{name}/{version}`. A step can specify
an `output_path_prefix` for its own outputs. Adopted or pinned artifacts resolve to
their existing locations. See [Lazy artifacts](lazy-artifacts.md).

## Specifying the Prefix

Set `MARIN_PREFIX` in the environment the experiment runs in. Run the
[two-step example](https://github.com/marin-community/marin/blob/main/experiments/tutorials/hello_world.py)
from the repository root to write artifacts under a local directory.

```bash
export MARIN_PREFIX=./local_store
uv run python -m experiments.tutorials.hello_world
```

For a one-off run, set it inline:

```bash
MARIN_PREFIX=./local_store uv run python -m experiments.tutorials.hello_world
```

CoreWeave Iris configurations supply `MARIN_PREFIX` in the task environment.
With the variable unset, Marin uses the configured storage root, then the GCS
root derived from VM region metadata, then `/tmp/marin` for a local run.

## Acceptable Storage Backends and Paths

Marin leverages the `fsspec` library, allowing you to use various storage backends. The path you provide should be a URI understandable by `fsspec`. Common examples include:

*   **Local Filesystem:**
    *   `export MARIN_PREFIX=/path/to/local/directory`
    *   `export MARIN_PREFIX=./relative/path/to/output` (relative to where you run the script)

*   **Amazon S3 / CoreWeave AI Object Storage:**
    *   `export MARIN_PREFIX=s3://your-s3-bucket/path/to/output`
    (Requires credentials for the bucket.)

*   **Google Cloud Storage (GCS):**
    *   `export MARIN_PREFIX=gs://your-gcs-bucket/path/to/output`
    (Requires Google Cloud credentials for the bucket.)

## Important Considerations for Distributed Environments

When running Marin in a distributed setup (e.g., across multiple nodes via Iris), it is **critical** that the specified prefix path:

*   **Is accessible by all worker nodes:** Each machine involved in the experiment must have the necessary permissions and network access to read from and write to this location.
*   **Points to the same shared storage location for all workers:** Using a local path like `/tmp/marin_output` on each machine will result in data being scattered and inaccessible, not a unified output. You must use a shared filesystem (like NFS) or a cloud storage solution (S3, GCS) for distributed runs.

Choosing a suitable shared storage solution is crucial for the successful execution and reproducibility of your experiments in a distributed setting.
