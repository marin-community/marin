# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Improve the repaired RST (rts-1k-rootless-apptainer) pin's environment-only rows.

The v4 repaired release differs from the served pin in exactly 50 rows whose Dockerfile
heredoc syntax the maintained BuildKit route rejects (the rows carry digest-pinned arm64
images, the ``shell-heredoc-repair-v1`` label and the repair's oracle marker); the two
port-3000 rows drop under the coordinator's 2026-11-27 ruling, recorded in the checked-in
``ruled_task_exclusions.json``. This module carries those 50 row ids as pinned constants
(asserted against the pinned release's ``identity-inventory.jsonl``), converts every staged
release row verbatim — the candidate pin's bytes are the release's own — and claims the 50
changed rows for the ``environment-rebuild`` class through ``IMPROVE_ROW_CLAIMS``. The
conservation diff keys rows by the stable TaskSpec identity both pins carry, so the claimed
ids are that identity, not a positional locator.
"""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    RowConverterBinding,
    retarget_row_identity,
)

REPOSITORY = "open-athena/atlas-oracle-1e0af0ebe59e0eb380bf-repaired-20261127-v4"
REVISION = "269ce8ab72c2002fa24c19ef70110651f157da10"

HEREDOC_REPAIRED_IDS = frozenset(
    {
        "rst-validated-072fc5ae9d556ee1a684e9322bad95f793dd132768ac200ce8142d2b1a858366",
        "rst-validated-10877884034f1c42a4406466405ba4b8240ef35f0358ad6462118fe3a95f6e5f",
        "rst-validated-11d1428b5b0b2c6a7edcf214f0e73f1872617a5d70ebc0cc47fb9117d3494e91",
        "rst-validated-272f8b0ea8a386b6a51f1901a197cda07628c25345e4f9f1514805aceffe3add",
        "rst-validated-33a679fb1c2382825ba3c4351133ef258850dda46047c06d7e7144ba40d28a09",
        "rst-validated-34c74309234f73ae3945555d159cf48ec3ed3450cca1476836c507d4d4f5522b",
        "rst-validated-418e3ebb7f4d256f5d8d16cfec428247e2baa60b713c7a25d6b10825cea25e5f",
        "rst-validated-49476480b6559e3be396b452ab20fcb7163eba9068b2d6073e8a14df08ab95c5",
        "rst-validated-4a234192981bbc4118119bea61e4ba425bc485a797d512c8781db1e704ff9a4b",
        "rst-validated-4d6dbd43f72f9b79a2780bb07102fe44c47c880d8aac440b61ac7797f66171dd",
        "rst-validated-4ecc6ff1c8b44091e2b96b7e69c07618b92a3d5ab14022cba553cd6e2c2b4e56",
        "rst-validated-5282e97b08137cf8c1db8fa3361568b72954159ca8b51bc809b960ea1c524764",
        "rst-validated-5c50c08849dd1dde8027587635a32e0b4e161fd3d739740b1afb1e6b318da405",
        "rst-validated-616027e46271d4125cf0a34e0cd9f85f8d837ce792efc853486df493573c47d1",
        "rst-validated-61849dd9f86c1aad4843d60f00327b89aa04407fe035fc9f1b0e473e3ba35bab",
        "rst-validated-619eda5b2df44ceb178b2196110aeb9ff86e7d6ea27d83b8eca40ead30d88e48",
        "rst-validated-654bdca3960e837c204b63ce638b998cb0b185878194fb3157f382425be9ad19",
        "rst-validated-6b663e9f78720b01f5ca8ed74251a08924d7abb9e46e3d93ffcbf7aa3748db3a",
        "rst-validated-6ee717c6137adaf4c098c34a5de3354b0c6b8cd467423bb45d35a6be4bdafd99",
        "rst-validated-7f59501c52ab92a589cbabc699b48c363f4c27786581949dbb3c09e51fc94462",
        "rst-validated-7ff5a0647907aa04986a9776a87d54ee4ab4e2d4571840e55cfe0e4682a68374",
        "rst-validated-86a986d86b2ec76abe5a4873ea8c82fb9c4a883d8d6854e65f3bb1537e26ad55",
        "rst-validated-926fd481fd71540fb52962b67010ecdfd4bbf696df33c0cf46d4ecd5a4252f2f",
        "rst-validated-95bce292e26b09c10c10e180d5b0b28e2e0db26cc7fd121b7abc24f2414b3956",
        "rst-validated-983d6e07cfc8561298779cfd9df23fd84367bcdb5f92346b05fad6fa62099f0f",
        "rst-validated-9ffd11c6990de1962f395f6464518bab3131d893b9bfa463763b4f95a6925b4c",
        "rst-validated-aa7132ee0c82e50c9bc44af78e055beaab1b0003044c1539adca10f1e31d6b0a",
        "rst-validated-ae2965ecf20a3abee546c00ae4c33fb82162adb858ac0625b38bc55db4056378",
        "rst-validated-b41aa61a02e0329bcbb16a1946efcf53a89bc9808b6dd75fa2f7849aa184cd99",
        "rst-validated-b6158c39a7c668ae9045ed8062c5b30b764262453cf4937a2d8c5e40cfa7157e",
        "rst-validated-b8368bbdb07e6782b54603f0512f44251da070a7e8d1a0c24938031ad4525d1e",
        "rst-validated-bd79f84679c5bd6ccdc7671bf575cd2b01f0955e159d3b4161d2cf184a1e5e83",
        "rst-validated-c13ee05f82ef424f0fe02d7fcb49fc164374b834e16634e50685773dd65e0928",
        "rst-validated-c62b2978476a8f86bec5078e022802db9dd7086dba63e92ffd8d6c040c7d5fdc",
        "rst-validated-c8801d042697997fb3a382388a3a36c44001b601dd89bf243c536f7ab47d1b12",
        "rst-validated-c8de22a88320a37ceef92c3cf6c0e8919fc598e0c8636763b569316d2059f0de",
        "rst-validated-cd45c68ab72842f9cd4abc79d3f4d515e538dbcb184c4e75a3516d204690986e",
        "rst-validated-ce6e536b35a226664c91ef4560c34b388ad06ec7e4b718530dbab942d60d574b",
        "rst-validated-d0b3570e232590458a4558582e3ae97ecf4ca2fadd0b3d9df2db36784409ca5a",
        "rst-validated-d5416f57fb2d6c83fd1347d0e65847d57a85178c5574a24ab600c723f04d265d",
        "rst-validated-d6c8eb6d38482609d94aa3159ae168ef98b2d798180281ca5a17a83e4e02244a",
        "rst-validated-dcfa8310abec6d9c1a07b02b68bff01acc79c7ab809aef4ab8a9c9031ce021cf",
        "rst-validated-de1181006e12ac754068c5f9c760c899f7b0a28f2aace9a7b9f3c7d13827940c",
        "rst-validated-df43efc4ff8ddbdb9e016ef20b4fbc3f6d94cd302adec003100065fd26213e95",
        "rst-validated-e0de30a669d6abc78755a6fc0ff4fe84e66915f705719048811e329acd1dde93",
        "rst-validated-ed946df87802792941d1a6820507dc5751f52248cde76de5ec63c802debf3938",
        "rst-validated-edc35f8974ec28ed72ca06284e5ebfbc27fbe7903dac95874a6f52e9026f0e5b",
        "rst-validated-f00a5456182849384f438c92bf04f4388b08b211a8a9b8cd0fcd8809b9137e3b",
        "rst-validated-f96b6fe36f4947af5ffdf8c82bde9cfd2fc9418eefe3bd79c26e905d82b23cd2",
        "rst-validated-fc40c28a1bcf25014980e0f5166cb7a6120465823e52033139e611aba2200217",
    }
)


def _select(row: RawRow, context: ConversionContext) -> bool:
    """Select every staged release row: the conservation diff partitions the full population."""
    return True


def _convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned TaskSpec row through verbatim conversion at the pipeline's identity."""
    task = TaskSpec.model_validate_json(row.data["task_spec"])
    if task.id != row.data["id"]:
        raise ValueError(f"the staged row's id differs from its TaskSpec: {row.data['id']} vs {task.id}")
    normalized, _changes = retarget_row_identity(task, row)
    return NormalizedTask(normalized, _changes)


INGEST_CONVERTER = RowConverterBinding(
    convert=_convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(golden=solve_script),
    select=_select,
)

IMPROVE_ROW_CLAIMS = {
    "environment-rebuild": sorted(HEREDOC_REPAIRED_IDS),
    "ruled-row-exclusion": [],
}
"""The claimed rows per change class: the 50 heredoc-repaired rows rebuild their
environments; the ruled rows drop and claim nothing."""
