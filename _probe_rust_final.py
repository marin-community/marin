#!/usr/bin/env python3
"""Validate the final RustEvo2 grader image recipe in-region and measure its size.

Steps: install the 14 pinned releases at the minimal profile; drop rustdoc and the cargo binaries
narrowed to the 1.84 toolchain; strip debug sections from the compiler driver where strip accepts
it; vendor each pinned crate project with a current cargo under MSRV fallback (1.84 cannot parse
edition-2024 manifests, but 1.84 can compile the vendored graph); then prove the grader's
``cargo test --offline --locked`` and ``rustc --test`` paths on the vendored projects and on a
standard-library row at 1.71.0.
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
    "CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS": "fallback",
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
        assert!(is_c_string_empty(CStr::from_bytes_with_nul(b"\\\\0").unwrap()));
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
    run([str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", *TOOLCHAINS, "--profile", "minimal", "--no-self-update"])
    print(f"[probe] toolchains total={du(RUSTUP_HOME)}", flush=True)
    one = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*"))))
    for sub in ("bin", "lib", "lib/rustlib/x86_64-unknown-linux-gnu/lib"):
        print(f"[probe] 1.84 {sub}: {du(one / sub)}", flush=True)
    print(
        "[probe] 1.84 big files: "
        + subprocess.run(
            ["bash", "-c", f"du -h -d2 {one} 2>/dev/null | sort -h | tail -8"], capture_output=True, text=True
        ).stdout.replace("\n", " | "),
        flush=True,
    )
    run(["bash", "-c", f"for t in {RUSTUP_HOME}/toolchains/*/; do rm -f \"${{t}}bin/rustdoc\"; case \"$t\" in *1.84.0-*) ;; *) rm -f \"${{t}}bin/cargo\" \"${{t}}bin/rustfmt\" \"${{t}}bin/rust-gdb\" ;; esac; done"])
    print(f"[probe] after trimming rustdoc/cargo total={du(RUSTUP_HOME)}", flush=True)

    resolver_install = run(
        [str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", "1.88.0", "--profile", "minimal", "--no-self-update"]
    )
    resolver = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.88.0-*/bin/cargo"))))
    print(f"[probe] resolver ready exit={resolver_install.returncode}", flush=True)
    cargo84 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*/bin/cargo"))))
    root = Path(tempfile.mkdtemp()) / "cargo"
    root.mkdir(parents=True)
    failures: list[str] = []
    for crate, version in CRATE_PINS:
        project = root / f"{crate}-{version}"
        (project / "src").mkdir(parents=True)
        (project / ".cargo").mkdir()
        (project / "Cargo.toml").write_text(
            '[package]\nname = "rust_test"\nversion = "0.1.0"\nedition = "2021"\nrust-version = "1.84.0"\n\n'
            f'[dependencies]\n{crate} = "={version}"\n'
        )
        (project / "src" / "lib.rs").write_text("")
        vendored = run([str(resolver), "vendor", "--versioned-dirs", "vendor"], cwd=project)
        if vendored.returncode != 0:
            failures.append(f"{crate} {version}")
            print(f"[probe] VENDOR FAILED {crate} {version} {vendored.stderr[-600:]}", flush=True)
            continue
        (project / ".cargo" / "config.toml").write_text(vendored.stdout)
    print(f"[probe] vendor failures={failures} total={du(root)}", flush=True)
    run([str(CARGO_HOME / "bin" / "rustup"), "toolchain", "uninstall", "1.88.0"])
    print(f"[probe] after uninstalling resolver total={du(RUSTUP_HOME)}", flush=True)

    for crate, version in (("tokio", "1.43.0"), ("hyper", "1.5.1"), ("textwrap", "0.15.2"), ("rustls", "0.21.7")):
        project = root / f"{crate}-{version}"
        (project / "src" / "lib.rs").write_text(CRATE_ROW)
        tested = run([str(cargo84), "test", "--offline", "--locked", "--quiet"], cwd=project)
        print(f"[probe] 1.84 offline test {crate} {version} exit={tested.returncode} {(tested.stdout + tested.stderr)[-500:]}", flush=True)

    rustc71 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.71.0-*/bin/rustc"))))
    workdir = Path(tempfile.mkdtemp())
    source = workdir / "candidate.rs"
    source.write_text(STDLIB_ROW)
    binary = workdir / "candidate-tests"
    compiled = run([str(rustc71), "--test", "--edition", "2015", "-o", str(binary), str(source)])
    print(f"[probe] stdlib 1.71 compile exit={compiled.returncode} err={compiled.stderr[-500:]}", flush=True)
    print(f"[probe] final rustup={du(RUSTUP_HOME)} projects={du(root)}", flush=True)


if __name__ == "__main__":
    main()
