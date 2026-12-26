#!/usr/bin/env python3
"""Validate resolving the crate lockfiles with a modern cargo and compiling them with the pinned 1.84.

Cargo 1.84 cannot even parse the manifests of crates published in edition 2024, so resolution and
fetching run once with a current stable toolchain under MSRV fallback, the resolved lockfiles and
crate cache stay in the image, and the pinned 1.84 compiler runs the graders' offline
``cargo test --locked``. This job proves both halves for the crate shapes the rows name.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from experiments.post_training.task_curation.datasets.rustevo2 import CRATE_PINS

HOME = Path.home()
RUSTUP_HOME = HOME / ".rustup"
CARGO_HOME = HOME / ".cargo"
BASE_ENV = {
    "PATH": f"{CARGO_HOME}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": str(HOME),
    "RUSTUP_HOME": str(RUSTUP_HOME),
    "CARGO_HOME": str(CARGO_HOME),
    "CARGO_TERM_COLOR": "never",
    "CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS": "fallback",
}
RESOLVER_TOOLCHAIN = "1.88.0"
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
    return subprocess.run(argv, capture_output=True, text=True, env=BASE_ENV, **kwargs)


def du(path: Path) -> str:
    return subprocess.run(["du", "-sh", str(path)], capture_output=True, text=True).stdout.split()[0]


def main() -> None:
    script = Path(tempfile.mkdtemp()) / "rustup-init.sh"
    script.write_bytes(subprocess.run(["curl", "-sSf", "https://sh.rustup.rs"], capture_output=True).stdout)
    run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "1.84.0"])
    added = run([str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", RESOLVER_TOOLCHAIN, "--profile", "minimal", "--no-self-update"])
    print(f"[probe] resolver toolchain exit={added.returncode} total={du(RUSTUP_HOME)}", flush=True)
    resolver = next(iter(sorted(RUSTUP_HOME.glob(f"toolchains/{RESOLVER_TOOLCHAIN}-*/bin/cargo"))))
    cargo84 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*/bin/cargo"))))
    print(f"[probe] resolver cargo={resolver}", flush=True)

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
        locked = run([str(resolver), "generate-lockfile"], cwd=project)
        fetched = run([str(resolver), "fetch", "--locked"], cwd=project) if locked.returncode == 0 else locked
        if fetched.returncode != 0:
            failures.append(f"{crate} {version}")
            print(f"[probe] FAILED {crate} {version}", flush=True)
            print((fetched.stderr or locked.stderr)[-900:], flush=True)
    print(f"[probe] failures={failures}", flush=True)
    print(f"[probe] cargo home total={du(CARGO_HOME)}", flush=True)
    sources = CARGO_HOME / "registry" / "src"
    if sources.exists():
        subprocess.run(["rm", "-rf", str(sources)], check=True)
    print(f"[probe] cargo home without unpacked sources={du(CARGO_HOME)}", flush=True)

    for crate, version in (("tokio", "1.43.0"), ("hyper", "1.5.1"), ("textwrap", "0.15.2"), ("rustls", "0.21.7")):
        project = root / f"{crate}-{version}"
        (project / "src" / "lib.rs").write_text(CRATE_ROW)
        tested = run([str(cargo84), "test", "--offline", "--locked", "--quiet"], cwd=project)
        print(f"[probe] 1.84 offline test {crate} {version} exit={tested.returncode} {(tested.stdout + tested.stderr)[-700:]}", flush=True)
    print(f"[probe] final rustup={du(RUSTUP_HOME)} cargo={du(CARGO_HOME)}", flush=True)


if __name__ == "__main__":
    main()
