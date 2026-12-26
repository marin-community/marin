#!/usr/bin/env python3
"""Validate crate-row grading with a current stable cargo and rustc against a shared locked cache.

The pinned 1.84 compiler cannot parse edition-2024 crate manifests and its cargo cannot read the
index cache a current cargo writes, so the crate rows compile with the image's resolver toolchain:
one toolchain, one locked project per pinned crate version, and one shared crate cache. Standard
library rows keep their per-row pinned rustc. This job proves the crate path end to end and reports
the image's size.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from experiments.post_training.task_curation.datasets.rustevo2 import CRATE_PINS, TOOLCHAINS

HOME = Path.home()
RUSTUP_HOME = HOME / ".rustup"
CARGO_HOME = HOME / ".cargo"
MODERN = "1.88.0"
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
    run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", MODERN])
    run([str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", *TOOLCHAINS, "--profile", "minimal", "--no-self-update"])
    modern_cargo = next(iter(sorted(RUSTUP_HOME.glob(f"toolchains/{MODERN}-*/bin/cargo"))))
    print(f"[probe] toolchains total={du(RUSTUP_HOME)}", flush=True)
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
        locked = run([str(modern_cargo), "generate-lockfile"], cwd=project)
        fetched = run([str(modern_cargo), "fetch", "--locked"], cwd=project) if locked.returncode == 0 else locked
        if fetched.returncode != 0:
            failures.append(f"{crate} {version}")
            print(f"[probe] FAILED {crate} {version} {(fetched.stderr or locked.stderr)[-500:]}", flush=True)
    print(f"[probe] failures={failures} cargo_home={du(CARGO_HOME)}", flush=True)

    for crate, version in (("tokio", "1.43.0"), ("hyper", "1.5.1"), ("textwrap", "0.15.2"), ("rustls", "0.21.7")):
        project = root / f"{crate}-{version}"
        (project / "src" / "lib.rs").write_text(CRATE_ROW)
        tested = run([str(modern_cargo), "test", "--offline", "--locked"], cwd=project)
        print(f"[probe] modern offline test {crate} {version} exit={tested.returncode}", flush=True)
        if tested.returncode != 0:
            print((tested.stdout + tested.stderr)[-2500:], flush=True)
    print(f"[probe] final rustup={du(RUSTUP_HOME)} cargo_home={du(CARGO_HOME)}", flush=True)


if __name__ == "__main__":
    main()
