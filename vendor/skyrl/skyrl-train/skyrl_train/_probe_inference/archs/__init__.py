# Vendored verbatim from AlignmentResearch/fibs-probes@6cae61deed78157021bf141c69f626881bbd638d (MIT).
"""Probe architectures: linear (``LinearProbe``), MLP (``MLPProbe``), axial (``AxialProbe``) and
early-fusion covariance (``EFCProbe``).

Every probe maps activations to ``(batch, seq, 1)`` logits. The module and buffer names are the ones
the probe weight files use, so do not rename them.
"""

from skyrl_train._probe_inference.archs.axial import AxialAttentionBlock, AxialProbe, RMSNorm, RotaryEmbedding, apply_rotary_emb
from skyrl_train._probe_inference.archs.base import Probe
from skyrl_train._probe_inference.archs.efc import EFCProbe, FeatureMode, Normalization, Shrinkage, SpectralTransform
from skyrl_train._probe_inference.archs.linear import LinearProbe
from skyrl_train._probe_inference.archs.mlp import MLPProbe

__all__ = [
    "AxialAttentionBlock",
    "AxialProbe",
    "EFCProbe",
    "FeatureMode",
    "LinearProbe",
    "MLPProbe",
    "Normalization",
    "Probe",
    "RMSNorm",
    "RotaryEmbedding",
    "Shrinkage",
    "SpectralTransform",
    "apply_rotary_emb",
]
