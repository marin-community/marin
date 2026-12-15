# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compose launch documents in the SkyRL CPU environment."""

import argparse
import json
import sys
from pathlib import Path
from types import ModuleType

def verify_checkout(checkout: Path, *modules: ModuleType) -> None:
    """Require the native modules to come from the selected SkyRL checkout."""
    checkout = checkout.resolve()
    for module in modules:
        if module.__file__ is None or not Path(module.__file__).resolve().is_relative_to(checkout):
            raise RuntimeError(f"{module.__name__} loaded from outside the vendor SkyRL checkout")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True, help="checkout that supplies native modules")
    parser.add_argument("--progress-file", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    compose = commands.add_parser("compose", help="compose native launch documents")
    compose.add_argument("paths", nargs="*")
    compose.add_argument("--validate-driver", action="store_true")
    args = parser.parse_args()

    def stage(message: str) -> None:
        if args.progress_file is None:
            return
        temporary = args.progress_file.with_suffix(".tmp")
        temporary.write_text(message)
        temporary.replace(args.progress_file)

    stage("Import native modules")
    from omegaconf import OmegaConf

    import marinskyrl
    import skyrl_train
    from cloud.iris import launch_config, rl_config_translation

    verify_checkout(args.checkout, sys.modules[__name__], launch_config, rl_config_translation, skyrl_train, marinskyrl)

    from rigging.filesystem.s3_compat import configure_coreweave_s3

    configure_coreweave_s3()
    configs = []
    for index, path in enumerate(args.paths, 1):
        stage(f"Compose document {index}/{len(args.paths)}")
        configs.append(launch_config.load_launch_config(path, composing=True))
    stage("Convert native configurations")
    documents = [OmegaConf.to_container(config, resolve=True) for config in configs]
    if args.validate_driver:
        for index, config in enumerate(configs, 1):
            stage(f"Validate driver for document {index}/{len(configs)}")
            if OmegaConf.select(config, "skyrl.trainer.strategy") == "levanter":
                # The isolated CPU interpreter needs the experiment's validator
                # from the same Marin checkout as the verified SkyRL modules.
                checkout = args.checkout.resolve()
                if checkout != Path(__file__).resolve().parents[2] or checkout.parent.name != "vendor":
                    raise RuntimeError("Levanter driver validation requires the vendored SkyRL checkout")
                workspace = str(checkout.parent.parent)
                if workspace not in sys.path:
                    sys.path.append(workspace)
            launch_config.validate_launch_driver_config(config)
    print(json.dumps(documents))


if __name__ == "__main__":
    main()
