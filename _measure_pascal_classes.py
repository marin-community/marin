#!/usr/bin/env python3
"""Cross-tabulate the Pascal release's dialect against the class its compiler was recorded under.

The release verifies objfpc and fpc-delphi rows with Free Pascal and `delphi` rows with the real
Delphi compiler, which the catalog does not carry. This job measures how many rows of each dialect
and class exist in both splits so the declaration rejects only what Free Pascal cannot build.
"""

from __future__ import annotations

import json
from collections import Counter

from huggingface_hub import hf_hub_download

REPO = "Tankoha/pascal-dialects-sft-v1"
REVISION = "b3628a1a4b9ee630581154002a87e62d6d3f4d11"
FILES = {"train": "data/v1.2/train.jsonl", "valid": "data/v1.2/valid.jsonl"}
DELPHI_UNITS = ("System.SysUtils", "System.Classes", "System.Generics", "Vcl.", "FMX.")


def main() -> None:
    report: dict[str, object] = {}
    for split, filename in FILES.items():
        path = hf_hub_download(repo_id=REPO, filename=filename, revision=REVISION, repo_type="dataset")
        cross: Counter[tuple[str, str]] = Counter()
        delphi_units: Counter[str] = Counter()
        uses_lines: Counter[str] = Counter()
        task_types: Counter[tuple[str, str]] = Counter()
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            dialect = str(row.get("dialect"))
            klass = str(row.get("class"))
            cross[(dialect, klass)] += 1
            task_types[(dialect, str(row.get("task_type")))] += 1
            answer = str(row.get("answer") or "")
            hits = [unit for unit in DELPHI_UNITS if unit in answer]
            if hits:
                delphi_units[dialect] += 1
            for line_text in answer.splitlines():
                stripped = line_text.strip()
                if stripped.lower().startswith("uses "):
                    uses_lines[stripped[:120]] += 1
        report[split] = {
            "rows": sum(cross.values()),
            "dialect_by_class": {f"{dialect}|{klass}": count for (dialect, klass), count in sorted(cross.items())},
            "dialect_by_task_type": {
                f"{dialect}|{task}": count for (dialect, task), count in sorted(task_types.items())
            },
            "rows_naming_delphi_rtl": dict(sorted(delphi_units.items())),
            "fpc_workable": sum(count for (dialect, _), count in cross.items() if dialect in ("objfpc", "fpc-delphi")),
            "delphi_fpc_approx": cross[("delphi", "fpc-approx")],
            "delphi_compiled_run": cross[("delphi", "compiled-run")],
            "top_uses_lines": dict(uses_lines.most_common(10)),
        }
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
