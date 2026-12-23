# Vendored verbatim from AlignmentResearch/fibs-probes@6cae61deed78157021bf141c69f626881bbd638d (MIT).
"""Inference for four activation-probe architectures: linear, MLP, EFC and axial."""

from skyrl_train._probe_inference.load import InputScaleError, TrainedProbe, load_probe, load_probe_from_hub
from skyrl_train._probe_inference.score import build_read_mask, score, score_batch

__all__ = [
    "InputScaleError",
    "TrainedProbe",
    "build_read_mask",
    "load_probe",
    "load_probe_from_hub",
    "score",
    "score_batch",
]
