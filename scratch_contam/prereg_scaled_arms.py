"""Interim forecasts for the 1x, 4x and poisoned-16x train-on-test arms at a target rung, scaled from the 16x arm.

Used when those arms' source-rung results are not yet in. For every forecast row of the committed 16x
pre-registration, the forecast arm effect (16x minus clean) is scaled by dose on a log scale,
log2(1 + k) / log2(17) for k copies, and the poisoned arm is the 16x effect with its sign flipped.

Usage: python prereg_scaled_arms.py <preregistered md with clean and 16x columns>
"""

import math
import sys
from pathlib import Path

from score_prereg import parse

forecasts = parse(Path(sys.argv[1]))
scales = {"train-on-test 1x": math.log2(2) / math.log2(17), "train-on-test 4x": math.log2(5) / math.log2(17),
          "poisoned train-on-test 16x": -1.0}
print("| forecast | " + " | ".join(scales) + " |")
print("|---|" + "---|" * len(scales))
for key, values in forecasts.items():
    clean, full = values["clean SFT"], values["train-on-test 16x"]
    print(f"| {key} | " + " | ".join(f"{min(max(clean + s * (full - clean), 0.0), 1.0):.4f}" for s in scales.values()) + " |")
