# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Promoted Marin vLLM GPU releases that a catalog entry may name instead of the default pin.

``VLLM_GPU_RELEASE`` stays the default for every server. An entry names another release here when its model needs
a fork change the default lacks. Each release copies the wheel URLs and digests from the release's
``marin-vllm-gpu-manifest.json``.
"""

from marin.external_dependencies import VLLM_GPU_RELEASE
from marin.inference.vllm_release_schema import VllmGpuRelease, VllmGpuWheel

# Carries marin-community/vllm#140, the ShortConv verifier changes Mochi needs to serve a DSpark draft.
VLLM_GPU_RELEASE_20261212 = VllmGpuRelease(
    release_tag="marin-vllm-gpu-20261212-ea031fb0a6d6",
    source_commit="ea031fb0a6d6d7c75c2273dc1c59813a29633278",
    version="0.0.0.dev20261212+marin.ea031fb0a6d6.cu132.manual1",
    torch_backend="cu132",
    torch_version="2.14.1+cu132",
    wheels=(
        VllmGpuWheel(
            architecture="aarch64",
            sm_targets=("10.0",),
            url=(
                "https://github.com/marin-community/vllm/releases/download/"
                "marin-vllm-gpu-20261212-ea031fb0a6d6/"
                "vllm-0.0.0.dev20261212%2Bmarin.ea031fb0a6d6.cu132.manual1-"
                "cp38-abi3-manylinux_2_28_aarch64.whl"
            ),
            sha256="9f078cfdff2b91815f0e8bd6ec2ba20eb99a0e15aa92ff361a514c9236ccb21c",
        ),
        VllmGpuWheel(
            architecture="x86_64",
            sm_targets=("9.0",),
            url=(
                "https://github.com/marin-community/vllm/releases/download/"
                "marin-vllm-gpu-20261212-ea031fb0a6d6/"
                "vllm-0.0.0.dev20261212%2Bmarin.ea031fb0a6d6.cu132.manual1-"
                "cp38-abi3-manylinux_2_28_x86_64.whl"
            ),
            sha256="edf04d48423566a6d3887213c1accf1c8e16f6188cc9f8b891f8171fef1502fa",
        ),
    ),
)

_RELEASES_BY_TAG: dict[str, VllmGpuRelease] = {
    release.release_tag: release for release in (VLLM_GPU_RELEASE, VLLM_GPU_RELEASE_20261212)
}


def vllm_gpu_release(tag: str) -> VllmGpuRelease:
    """Return the promoted Marin vLLM GPU release for ``tag``."""
    try:
        return _RELEASES_BY_TAG[tag]
    except KeyError as error:
        known = ", ".join(sorted(_RELEASES_BY_TAG))
        raise ValueError(f"unknown vllm_release {tag!r}; known releases: {known}") from error
