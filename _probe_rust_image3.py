#!/usr/bin/env python3
"""Validate the locked-cargo-cache grader image recipe in-region.

The vendoring build failed because unpinned transitive dependencies resolved to edition-2024
releases that cargo 1.84 cannot parse. This job generates a lockfile per pinned crate with
``rust-version = "1.84.0"`` in the manifest (which turns on cargo's MSRV-aware resolution), fetches
the locked graph into one shared CARGO_HOME cache, and then proves the grader's offline code paths:
``cargo test --offline --locked`` for a crate row and ``rustc --test --edition 2015`` for a
standard-library row at the release it targets.
"""

from __future__ import annotations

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
    "CARGO_NET_OFFLINE": "false",
    "CARGO_PROFILE_DEV_DEBUG": "0",
    "CARGO_PROFILE_TEST_DEBUG": "0",
}
STDLIB_ROW = """fn is_c_string_empty(c_str: &std::ffi::CStr) -> bool {
    c_str.is_empty()
}

#[cfg(test)]
mod tests {
    use super::is_c_string_empty;
    use std::ffi::CStr;

    #[test]
    fn empty_c_string() {
        assert!(is_c_string_empty(CStr::from_bytes_with_nul(b"\\0").unwrap()));
    }
}
"""
CRATE_ROW = """pub fn checkpoint_bytes(seed: u64) -> String {
    format!("checkpoint-{seed}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_stable() {
        assert_eq!(checkpoint_bytes(7), "checkpoint-7");
    }
}
"""


def run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=ENV, **kwargs)


def du(path: Path) -> str:
    return subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True).stdout.split()[0]


def main() -> None:
    script = Path(tempfile.mkdtemp()) / "rustup-init.sh"
    script.write_bytes(subprocess.run(["curl", "-sSf", "https://sh.rustup.rs"], capture_output=True).stdout)
    run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "1.84.0"])
    install = run(
        [str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", *TOOLCHAINS, "--profile", "minimal", "--no-self-update"]
    )
    print(f"[probe] toolchains exit={install.returncode} total={du(RUSTUP_HOME)}", flush=True)

    cargo84 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*/bin/cargo"))))
    root = Path(tempfile.mkdtemp()) / "cargo"
    root.mkdir(parents=True)
    failures: list[str] = []
    for crate, version in CRATE_PINS:
        project = root / f"{crate}-{version}"
        (project / "src").mkdir(parents=True)
        (project / "Cargo.toml").write_text(
            '[package]\nname = "rust_test"\nversion = "0.1.0"\nedition = "2021"\nrust-version = "1.84.0"\n\n'
            f'[dependencies]\n{crate} = "={version}"\n'
        )
        (project / "src" / "lib.rs").write_text("")
        locked = run([str(cargo84), "generate-lockfile"], cwd=project)
        fetched = run([str(cargo84), "fetch", "--locked"], cwd=project) if locked.returncode == 0 else locked
        if fetched.returncode != 0:
            failures.append(f"{crate} {version}")
            print(f"[probe] FAILED {crate} {version}", flush=True)
            print((fetched.stderr or locked.stderr)[-1500:], flush=True)
    print(f"[probe] failures={failures}", flush=True)
    print(f"[probe] cargo home total={du(CARGO_HOME)}", flush=True)
    sources = CARGO_HOME / "registry" / "src"
    if sources.exists():
        subprocess.run(["rm", "-rf", str(sources)], check=True)
    print(f"[probe] cargo home without unpacked sources={du(CARGO_HOME)}", flush=True)

    project = root / "tokio-1.43.0"
    (project / "src" / "lib.rs").write_text(CRATE_ROW)
    tested = run([str(cargo84), "test", "--offline", "--locked", "--quiet"], cwd=project)
    print(f"[probe] crate offline test exit={tested.returncode} out={(tested.stdout + tested.stderr)[-1200:]}", flush=True)

    rustc71 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.71.0-*/bin/rustc"))))
    workdir = Path(tempfile.mkdtemp())
    source = workdir / "candidate.rs"
    source.write_text(STDLIB_ROW)
    binary = workdir / "candidate-tests"
    compiled = run([str(rustc71), "--test", "--edition", "2015", "-o", str(binary), str(source)])
    print(f"[probe] stdlib 1.71 compile exit={compiled.returncode} err={compiled.stderr[-800:]}", flush=True)
    if compiled.returncode == 0:
        tested = run([str(binary)])
        print(f"[probe] stdlib 1.71 run exit={tested.returncode} out={tested.stdout[-300:]}", flush=True)


if __name__ == "__main__":
    main()
