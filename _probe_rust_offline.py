#!/usr/bin/env python3
"""Find the minimal cargo-home layout that lets rust 1.84 run ``cargo test --offline --locked``.

Resolves one crate project with a modern cargo under MSRV fallback, then reports the cargo home
layout and whether 1.84 can test offline with the unpacked sources present, after dropping them,
and with ``--frozen``.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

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


def main() -> None:
    script = Path(tempfile.mkdtemp()) / "rustup-init.sh"
    script.write_bytes(subprocess.run(["curl", "-sSf", "https://sh.rustup.rs"], capture_output=True).stdout)
    run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "1.84.0"])
    run([str(CARGO_HOME / "bin" / "rustup"), "toolchain", "install", "1.88.0", "--profile", "minimal", "--no-self-update"])
    resolver = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.88.0-*/bin/cargo"))))
    cargo84 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*/bin/cargo"))))
    project = Path(tempfile.mkdtemp()) / "tokio-1.43.0"
    (project / "src").mkdir(parents=True)
    (project / "Cargo.toml").write_text(
        '[package]\nname = "rust_test"\nversion = "0.1.0"\nedition = "2021"\nrust-version = "1.84.0"\n\n'
        '[dependencies]\ntokio = "=1.43.0"\n'
    )
    (project / "src" / "lib.rs").write_text(CRATE_ROW)
    locked = run([str(resolver), "generate-lockfile"], cwd=project)
    fetched = run([str(resolver), "fetch", "--locked"], cwd=project)
    print(f"[probe] resolve exit={locked.returncode} fetch exit={fetched.returncode}", flush=True)
    print("[probe] lock head:", " ".join((project / "Cargo.lock").read_text().splitlines()[:6]), flush=True)
    registry = CARGO_HOME / "registry"
    for child in sorted(registry.iterdir()):
        print(f"[probe] registry/{child.name}: {sorted(p.name for p in child.iterdir())[:6]}", flush=True)
    for label, args in (
        ("with-src offline+locked", ["--offline", "--locked"]),
        ("with-src frozen", ["--frozen"]),
    ):
        tested = run([str(cargo84), "test", *args, "--quiet"], cwd=project)
        print(f"[probe] {label} exit={tested.returncode} {(tested.stdout + tested.stderr)[-500:]}", flush=True)
    subprocess.run(["rm", "-rf", str(registry / "src")], check=True)
    for label, args in (
        ("without-src offline+locked", ["--offline", "--locked"]),
        ("without-src frozen", ["--frozen"]),
    ):
        tested = run([str(cargo84), "test", *args, "--quiet"], cwd=project)
        print(f"[probe] {label} exit={tested.returncode} {(tested.stdout + tested.stderr)[-500:]}", flush=True)


if __name__ == "__main__":
    main()
