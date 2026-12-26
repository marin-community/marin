#!/usr/bin/env python3
"""Test the two resolutions that can keep edition-2024 transitive crates out of cargo 1.84 resolution."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

HOME = Path.home()
RUSTUP_HOME = HOME / ".rustup"
CARGO_HOME = HOME / ".cargo"
BASE_ENV = {
    "PATH": f"{CARGO_HOME}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": str(HOME),
    "RUSTUP_HOME": str(RUSTUP_HOME),
    "CARGO_HOME": str(CARGO_HOME),
    "CARGO_TERM_COLOR": "never",
}
PINS = (("textwrap", "0.15.2"), ("textwrap", "0.16.0"), ("tokio", "1.43.0"), ("hyper", "1.5.1"), ("rustls", "0.21.7"))


def run(argv: list[str], env: dict[str, str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, env=env, **kwargs)


def main() -> None:
    script = Path(tempfile.mkdtemp()) / "rustup-init.sh"
    script.write_bytes(subprocess.run(["curl", "-sSf", "https://sh.rustup.rs"], capture_output=True).stdout)
    run(["sh", str(script), "-y", "--no-modify-path", "--profile", "minimal", "--default-toolchain", "1.84.0"], BASE_ENV)
    cargo84 = next(iter(sorted(RUSTUP_HOME.glob("toolchains/1.84.0-*/bin/cargo"))))
    for label, extra_env, manifest_extra in (
        ("fallback-env", {"CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS": "fallback"}, 'rust-version = "1.84.0"\n'),
        (
            "fallback-config-no-rust-version",
            {},
            "",
        ),
    ):
        env = dict(BASE_ENV, **extra_env)
        root = Path(tempfile.mkdtemp())
        for crate, version in PINS:
            project = root / f"{crate}-{version}"
            (project / "src").mkdir(parents=True)
            (project / "Cargo.toml").write_text(
                '[package]\nname = "rust_test"\nversion = "0.1.0"\nedition = "2021"\n'
                + (manifest_extra if label == "fallback-env" else 'rust-version = "1.84.0"\n')
                + f'\n[dependencies]\n{crate} = "={version}"\n'
            )
            (project / "src" / "lib.rs").write_text("")
            locked = run([str(cargo84), "generate-lockfile"], env, cwd=project)
            fetched = run([str(cargo84), "fetch", "--locked"], env, cwd=project) if locked.returncode == 0 else locked
            detail = (fetched.stderr or locked.stderr)[-400:].replace("\n", " | ")
            print(f"[probe] {label} {crate} {version} exit={fetched.returncode} {detail}", flush=True)
        print(f"[probe] {label} CARGO_RESOLVER env={os.environ.get('CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS')}", flush=True)


if __name__ == "__main__":
    main()
