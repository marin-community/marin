# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a local four-row repair candidate from the sealed 457-row parquet."""

import argparse
import base64
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.tasktrove.conversion.python_unit_tests import (
    ANYIO_PLUGIN_EXCLUSION,
)

ROOT = Path(__file__).parent
SEALED_SHA = "aa68c5e7c05a7800d2caa1558927ab0c87bec1cae7f78cb618797cb74b59807b"
ROWS = {
    "ca3fb09a44342b2776603fd6f6b1519c2d60be015276605b80c1f6d539e226e5": "0200",
    "7199074a16bf58c188e3e482d776ebdd05ca6be1d98ea2ae5216922a40b57331": "0487",
    "01da837d0fc5bf0a939e482f8af08737cf2627d041749aa571510cb68721cdcc": "0185",
    "babf16c8e3be0a10ed46214c4073e234d2a5f964db59932f9804bea2fc47f863": "0113",
}


def repair(spec: dict, number: str, work: Path) -> None:
    if number == "0185":
        spec["grader"]["parameters"]["args"].extend(ANYIO_PLUGIN_EXCLUSION)
        return
    patch_resources(spec, number, work)
    if number == "0200":
        spec["context"]["events"][0]["content"] = (work / "instruction.md").read_text()
    if number == "0113":
        fixtures = ROOT / "fixtures/0113/tests"
        for path in sorted(fixtures.rglob("*")):
            if path.is_file():
                resource = inline_resource(path.relative_to(fixtures).as_posix(), path.read_bytes())
                spec["resources"]["verifier"].append(resource.model_dump(mode="json"))


def patch_resources(spec: dict, number: str, work: Path) -> None:
    tests = work / "tests"
    tests.mkdir()
    resources = spec["resources"]
    inline = {"instruction.md": next(r for r in resources["oracle"] if r["path"] == "instruction.md")}
    inline["tests/test_curriculum.py"] = next(r for r in resources["verifier"] if r["path"] == "test_curriculum.py")
    for name, ref in inline.items():
        (work / name).write_bytes(base64.b64decode(ref["source"]["content_base64"]))
    subprocess.run(
        ["patch", "-p1", "-i", str((ROOT / f"{number}.patch").resolve())], cwd=work, check=True, stdin=subprocess.DEVNULL
    )
    for name, ref in inline.items():
        ref["source"]["content_base64"] = base64.b64encode((work / name).read_bytes()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sealed", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.sealed.read_bytes()).hexdigest() != SEALED_SHA:
        raise ValueError("Expected tasks.parquet from e8ca80f")
    table = pq.read_table(args.sealed)
    rows = table.to_pylist()
    changed = []
    for row in rows:
        number = ROWS.get(row["id"].rsplit("-", 1)[-1])
        if number is None:
            continue
        spec = json.loads(row["task_spec"])
        with tempfile.TemporaryDirectory() as tmp:
            repair(spec, number, Path(tmp))
        TaskSpec.model_validate(spec)
        row["task_spec"] = json.dumps(spec, separators=(",", ":"), ensure_ascii=False)
        row["task_sha256"] = hashlib.sha256(row["task_spec"].encode()).hexdigest()
        changed.append(number)
    if len(rows) != 457 or sorted(changed) != sorted(ROWS.values()):
        raise ValueError("Unexpected source population")
    with args.candidate.open("xb") as out:
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), out)


if __name__ == "__main__":
    main()
