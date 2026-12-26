#!/usr/bin/env python3
"""Measure the RustEvo2 toolchain image's build in-region: toolchain sizes and crate vendoring.

The Daytona build of the grader image failed inside the vendoring step, so this job reproduces the
same steps on a normal Iris task: install rustup and the 14 pinned releases at the minimal profile,
report each toolchain's size, then vendor every crate version the rows name and print the cargo
error for any that fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from experiments.post_training.task_curation.datasets.rustevo2 import CRATE_PINS, TOOLCHAINS

HOME = Path.home()
RUSTUP_HOME = HOME / ".rustup"
CARGO_HOME = HOME / ".cargo"
ENV = {
    "PATH": f"{CARGO_HOME}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": str(HOME),
    "RUSTUP_HOME": str(RUSTUP_HOME),
    "CARGO_HOME": str(CARGO_HOME),
    "CARGO_TERM_COLOR": "never",
}


def run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=ENV, **kwargs)


def du(path: Path) -> str:
    return subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True).stdout.split()[0]


def main() -> None:
    print("[probe] disk", subprocess.run(["df", "-h", "/"], capture_output=True, text=True).stdout, flush=True)
    script = Path(tempfile.mkdtemp()) / "rustup-init.sh"
    script.write_bytes(subprocess.run(["curl", "-sSf", "https://sh.rustup.rs"], capture_output=True).stdout)
    installed = run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "none"])
    print(f"[probe] rustup init exit={installed.returncode} err={installed.stderr[-800:]}", flush=True)
    install = run(
        [
            str(CARGO_HOME / "bin" / "rustup"),
            "toolchain",
            "install",
            *TOOLCHAINS,
            "--profile",
            "minimal",
            "--no-self-update",
        ]
    )
    print(f"[probe] toolchains exit={install.returncode} tail={install.stderr[-800:]}", flush=True)
    toolchains = sorted(RUSTUP_HOME.glob("toolchains/*"))
    sizes = {path.name: du(path) for path in toolchains}
    print("[probe] toolchains", json.dumps(sizes, indent=2), flush=True)
    print(f"[probe] rustup total {du(RUSTUP_HOME)}", flush=True)
    print(f"[probe] disk after toolchains", subprocess.run(["df", "-h", "/"], capture_output=True, text=True).stdout, flush=True)

    cargo84 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*/bin/cargo"))))
    root = Path(tempfile.mkdtemp()) / "cargo"
    root.mkdir(parents=True)
    failures: dict[str, str] = {}
    for crate, version in CRATE_PINS:
        project = root / f"{crate}-{version}"
        (project / "src").mkdir(parents=True)
        (project / ".cargo").mkdir()
        (project / "Cargo.toml").write_text(
            f'[package]\nname = "rust_test"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n'
            f'{crate} = "={version}"\n'
        )
        (project / "src" / "lib.rs").write_text("")
        vendored = run(
            [str(cargo84), "vendor", "--versioned-dirs", "vendor"], cwd=project
        )
        if vendored.returncode != 0:
            failures[f"{crate} {version}"] = vendored.stderr[-1200:]
            print(f"[probe] VENDOR FAILED {crate} {version}", flush=True)
            print(vendored.stderr[-2000:], flush=True)
            continue
        (project / ".cargo" / "config.toml").write_text(vendored.stdout)
    print(f"[probe] failures={json.dumps(sorted(failures))}", flush=True)
    print(f"[probe] vendored total {du(root)}", flush=True)
    print(f"[probe] disk after vendoring", subprocess.run(["df", "-h", "/"], capture_output=True, text=True).stdout, flush=True)
    print(f"[probe] free tmp {shutil.disk_usage('/tmp').free // (1 << 20)} MiB", flush=True)


if __name__ == "__main__":
    main()
