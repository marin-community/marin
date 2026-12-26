#!/usr/bin/env python3
"""Measure a leaner RustEvo2 grader image in-region: stripped toolchains, shared cargo cache, offline test.

The first image build ran out of the 10 GiB Daytona disk: 14 minimal toolchains occupy 7.3 GiB and
the per-crate `cargo vendor` trees add 1.2 GiB. This job measures the same image after stripping
debug sections from the toolchains and caching crate sources once in CARGO_HOME, then proves the
grader's offline `cargo test --locked` and `rustc --test` paths work against those caches.
"""

from __future__ import annotations

import json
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
STDLIB_ROW = """fn is_c_string_empty(c_str: &std::ffi::CStr) -> bool {
    c_str.is_empty()
}

#[cfg(test)]
mod tests {
    use super::is_c_string_empty;
    use std::ffi::CStr;

    #[test]
    fn empty_c_string() {
        assert!(is_c_string_empty(c""));
    }
}
"""
CRATE_ROW = """pub fn borrowed_len(c: &std::ffi::CStr) -> usize {
    c.to_bytes().len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_bytes() {
        assert_eq!(borrowed_len(c"abc"), 3);
    }
}
"""


def run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=ENV, **kwargs)


def du(path: Path) -> str:
    return subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True).stdout.split()[0]


def disk() -> str:
    return subprocess.run(["df", "-h", "/"], capture_output=True, text=True).stdout


def main() -> None:
    print(disk(), flush=True)
    script = Path(tempfile.mkdtemp()) / "rustup-init.sh"
    script.write_bytes(subprocess.run(["curl", "-sSf", "https://sh.rustup.rs"], capture_output=True).stdout)
    run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "none"])
    install = run(
        [str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", *TOOLCHAINS, "--profile", "minimal", "--no-self-update"]
    )
    print(f"[probe] toolchains exit={install.returncode} total={du(RUSTUP_HOME)}", flush=True)
    stripped = run(
        ["bash", "-c", "find /root/.rustup -name '*.so' -print0 | xargs -0 -r strip --strip-debug 2>&1 | tail -5"]
        if HOME == Path("/root")
        else ["bash", "-c", f"find {RUSTUP_HOME} -name '*.so' -print0 | xargs -0 -r strip --strip-debug 2>&1 | tail -5"]
    )
    print(f"[probe] strip .so exit={stripped.returncode} out={stripped.stdout[-400:]} total={du(RUSTUP_HOME)}", flush=True)
    stripped_libs = run(["bash", "-c", f"find {RUSTUP_HOME} -name '*.rlib' -print0 | xargs -0 -r strip --strip-debug 2>&1 | tail -5"])
    print(f"[probe] strip .rlib exit={stripped_libs.returncode} total={du(RUSTUP_HOME)}", flush=True)

    cargo84 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*/bin/cargo"))))
    root = Path(tempfile.mkdtemp()) / "cargo"
    root.mkdir(parents=True)
    for crate, version in CRATE_PINS:
        project = root / f"{crate}-{version}"
        (project / "src").mkdir(parents=True)
        (project / "Cargo.toml").write_text(
            f'[package]\nname = "rust_test"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\n{crate} = "={version}"\n'
        )
        (project / "src" / "lib.rs").write_text("")
        locked = run([str(cargo84), "generate-lockfile"], cwd=project)
        fetched = run([str(cargo84), "fetch", "--locked"], cwd=project) if locked.returncode == 0 else locked
        if fetched.returncode != 0:
            print(f"[probe] FETCH FAILED {crate} {version}: {fetched.stderr[-600:]}", flush=True)
    print(f"[probe] cargo home total={du(CARGO_HOME)}", flush=True)
    sources = CARGO_HOME / "registry" / "src"
    if sources.exists():
        subprocess.run(["rm", "-rf", str(sources)], check=True)
    print(f"[probe] cargo home after dropping unpacked sources={du(CARGO_HOME)}", flush=True)

    project = root / "tokio-1.43.0"
    (project / "src" / "lib.rs").write_text(CRATE_ROW)
    tested = run([str(cargo84), "test", "--offline", "--locked", "--quiet"], cwd=project, timeout=None)
    print(f"[probe] crate offline test exit={tested.returncode} out={(tested.stdout + tested.stderr)[-800:]}", flush=True)

    rustc71 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.71.0-*/bin/rustc"))))
    workdir = Path(tempfile.mkdtemp())
    source = workdir / "candidate.rs"
    source.write_text(STDLIB_ROW)
    binary = workdir / "candidate-tests"
    compiled = run([str(rustc71), "--test", "--edition", "2015", "-o", str(binary), str(source)])
    print(f"[probe] stdlib 1.71 compile exit={compiled.returncode} err={compiled.stderr[-600:]}", flush=True)
    if compiled.returncode == 0:
        tested = run([str(binary)])
        print(f"[probe] stdlib 1.71 run exit={tested.returncode} out={tested.stdout[-400:]}", flush=True)
    print(disk(), flush=True)
    print(f"[probe] rustup={du(RUSTUP_HOME)} cargo={du(CARGO_HOME)}", flush=True)
    print(json.dumps({"toolchains": TOOLCHAINS}), flush=True)


if __name__ == "__main__":
    main()
