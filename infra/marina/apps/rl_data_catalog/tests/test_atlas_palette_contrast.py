# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The landing page's categorical palette: WCAG contrast and colorblind separation.

The dashboard paints every bar, area and legend swatch from the ``--chart-*`` and
``--st-*`` custom properties in dashboard.css. This test reads the served
stylesheet, computes WCAG contrast against the light and dark surface colours, and
simulates protanopia, deuteranopia and tritanopia (Machado, Oliveira and
Fernandes 2009, severity 1.0) to measure CIEDE2000 separation between the colours
that a chart asks a reader to tell apart.
"""

import math
import re
from pathlib import Path

import pytest

CSS = Path(__file__).resolve().parents[1] / "dist" / "dashboard.css"
STYLE = Path(__file__).resolve().parents[1] / "dist" / "style.css"

# WCAG 2.1 SC 1.4.11: a graphical object needs 3:1 against its background.
MINIMUM_FILL_CONTRAST = 3.0
# The two categorical series are the only colors that encode meaning by hue
# alone, so they must stay apart for every simulated viewer.
MINIMUM_SERIES_SEPARATION = 20.0
# Status bars carry a text label on every row; the palette still keeps their
# colors apart for a normal viewer so adjacent bars never read as one series.
MINIMUM_STATUS_SEPARATION = 15.0

# Machado et al. 2009, severity 1.0, applied in linear RGB.
SIMULATIONS = {
    "protanopia": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "deuteranopia": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "tritanopia": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}

SERIES = ("--chart-train", "--chart-eval")
STATUS = ("--st-available", "--st-pending", "--st-excluded", "--st-deprecated", "--st-drifted", "--st-removed")


def parse_palette(css: str, style: str = "") -> dict[str, dict[str, str]]:
    """Return ``{mode: {variable: "#rrggbb"}}`` for the light and dark roots.

    ``style`` supplies the page surfaces the chart fills sit on.
    """
    light_block, dark_block = css.split("@media (prefers-color-scheme: dark)", 1)
    style_light, style_dark = style.split("@media (prefers-color-scheme: dark)", 1)
    return {
        "light": _declared_colors(light_block) | _declared_colors(style_light),
        "dark": _declared_colors(dark_block) | _declared_colors(style_dark),
    }


def _declared_colors(block: str) -> dict[str, str]:
    return dict(re.findall(r"(--[a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\s*;", block))


def _channels(color: str) -> tuple[float, float, float]:
    red, green, blue = (int(color[index : index + 2], 16) / 255 for index in (1, 3, 5))
    return red, green, blue


def _linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def luminance(color: str) -> float:
    red, green, blue = (_linear(channel) for channel in _channels(color))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(first: str, second: str) -> float:
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _lab(color: str) -> tuple[float, float, float]:
    red, green, blue = (_linear(channel) for channel in _channels(color))
    x = 0.4124 * red + 0.3576 * green + 0.1805 * blue
    y = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    z = 0.0193 * red + 0.1192 * green + 0.9505 * blue
    xn, yn, zn = 0.95047, 1.0, 1.08883

    def f(value: float) -> float:
        return value ** (1 / 3) if value > 216 / 24389 else (841 / 108) * value + 4 / 29

    return 116 * f(y / yn) - 16, 500 * (f(x / xn) - f(y / yn)), 200 * (f(y / yn) - f(z / zn))


def delta_e(first: str, second: str) -> float:
    """CIEDE2000 colour difference."""
    l1, a1, b1 = _lab(first)
    l2, a2, b2 = _lab(second)
    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    mean_c = (c1 + c2) / 2
    g = 0.5 * (1 - math.sqrt(mean_c**7 / (mean_c**7 + 25**7))) if mean_c else 0.5
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360 if c1p else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360 if c2p else 0.0
    delta_l = l2 - l1
    delta_c = c2p - c1p
    if c1p * c2p == 0:
        delta_h = 0.0
    elif abs(h2p - h1p) <= 180:
        delta_h = h2p - h1p
    elif h2p - h1p > 180:
        delta_h = h2p - h1p - 360
    else:
        delta_h = h2p - h1p + 360
    delta_big_h = 2 * math.sqrt(c1p * c2p) * math.sin(math.radians(delta_h / 2))
    mean_l = (l1 + l2) / 2
    mean_cp = (c1p + c2p) / 2
    if c1p * c2p == 0:
        mean_h = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        mean_h = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        mean_h = (h1p + h2p + 360) / 2
    else:
        mean_h = (h1p + h2p - 360) / 2
    t = (
        1
        - 0.17 * math.cos(math.radians(mean_h - 30))
        + 0.24 * math.cos(math.radians(2 * mean_h))
        + 0.32 * math.cos(math.radians(3 * mean_h + 6))
        - 0.20 * math.cos(math.radians(4 * mean_h - 63))
    )
    sl = 1 + 0.015 * (mean_l - 50) ** 2 / math.sqrt(20 + (mean_l - 50) ** 2)
    sc = 1 + 0.045 * mean_cp
    sh = 1 + 0.015 * mean_cp * t
    rt = (
        -2
        * math.sqrt(mean_cp**7 / (mean_cp**7 + 25**7))
        * math.sin(math.radians(60 * math.exp(-(((mean_h - 275) / 25) ** 2))))
    )
    return math.sqrt(
        (delta_l / sl) ** 2 + (delta_c / sc) ** 2 + (delta_big_h / sh) ** 2 + rt * (delta_c / sc) * (delta_big_h / sh)
    )


def simulate(color: str, deficiency: str) -> str:
    matrix = SIMULATIONS[deficiency]
    red, green, blue = (_linear(channel) for channel in _channels(color))
    return "#" + "".join(f"{round(_gamma(row[0] * red + row[1] * green + row[2] * blue) * 255):02x}" for row in matrix)


def _gamma(channel: float) -> float:
    channel = min(1.0, max(0.0, channel))
    return 1.055 * channel ** (1 / 2.4) - 0.055 if channel > 0.0031308 else 12.92 * channel


@pytest.fixture(scope="module")
def palette() -> dict[str, dict[str, str]]:
    return parse_palette(CSS.read_text(), STYLE.read_text())


def chart_colors(colors: dict[str, str]) -> dict[str, str]:
    return {name: value for name, value in colors.items() if name.startswith(("--chart-", "--st-"))}


def test_every_chart_fill_meets_wcag_non_text_contrast(palette: dict[str, dict[str, str]]) -> None:
    for mode in ("light", "dark"):
        surface = palette[mode]["--surface"]
        colors = chart_colors(palette[mode])
        assert colors, f"no chart colors declared for {mode}"
        for name, value in sorted(colors.items()):
            ratio = contrast(value, surface)
            assert (
                ratio >= MINIMUM_FILL_CONTRAST
            ), f"{mode} {name} {value} contrast {ratio:.2f} < {MINIMUM_FILL_CONTRAST}:1"


def test_the_two_series_stay_apart_for_every_colorblindness_type(palette: dict[str, dict[str, str]]) -> None:
    for mode in ("light", "dark"):
        colors = palette[mode]
        normal = delta_e(*(colors[name] for name in SERIES))
        assert normal >= MINIMUM_SERIES_SEPARATION * 1.5, f"{mode} Train/Eval delta E {normal:.1f}"
        for deficiency in SIMULATIONS:
            simulated = delta_e(*(simulate(colors[name], deficiency) for name in SERIES))
            assert (
                simulated >= MINIMUM_SERIES_SEPARATION
            ), f"{mode} Train/Eval collapse under {deficiency}: delta E {simulated:.1f}"


def test_status_colors_stay_apart(palette: dict[str, dict[str, str]]) -> None:
    for mode in ("light", "dark"):
        colors = palette[mode]
        for index, first in enumerate(STATUS):
            for second in STATUS[index + 1 :]:
                separation = delta_e(colors[first], colors[second])
                assert (
                    separation >= MINIMUM_STATUS_SEPARATION
                ), f"{mode} {first} and {second} differ by only {separation:.1f} delta E"


def test_the_single_series_color_is_not_a_status_or_use_color(palette: dict[str, dict[str, str]]) -> None:
    for mode in ("light", "dark"):
        colors = palette[mode]
        source = colors["--chart-source"]
        for name in (*SERIES, *STATUS):
            assert (
                delta_e(source, colors[name]) >= MINIMUM_STATUS_SEPARATION
            ), f"{mode} --chart-source is indistinguishable from {name}"
