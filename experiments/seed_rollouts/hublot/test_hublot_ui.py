# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hublot UI parity tests (no-caption rule, totals reconciliation, WCAG AA contrast).

Ports the Atlas landing-page guardrails to Hublot #155:
1. No-caption render check: top-line KPI tiles carry only label + number (no subtitles)
   and card headers carry no explanatory prose blocks.
2. Totals reconciliation: headline totals equal the sum of per-teacher table rows and
   internal partitions (pass + fail == graded, shard states == total) across all modes.
3. Contrast check: every normal, hover, and selected text/background pair for tables,
   tiles, nav/chips, badges, and the reward heatmap clears WCAG AA (4.5:1) in both
   light and dark themes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from experiments.seed_rollouts.hublot.store import SeedRolloutStore

HERE = Path(__file__).resolve().parent
CSS_PATH = HERE / "hublot_web" / "src" / "hublot155.css"
MAIN_JSX = HERE / "hublot_web" / "src" / "main.jsx"
MATRIX_JSX = HERE / "hublot_web" / "src" / "TeacherMatrixView.jsx"

WCAG_AA_TEXT = 4.5


def _channels(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    assert len(h) == 6, f"expected 6-digit hex color, got {hex_color!r}"
    return int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _luminance_rgb(rgb: tuple[float, float, float]) -> float:
    r, g, b = (_linear(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_hex(fg: str, bg: str) -> float:
    hi, lo = sorted((_luminance_rgb(_channels(fg)), _luminance_rgb(_channels(bg))), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _declared_vars(block: str) -> dict[str, str]:
    return dict(re.findall(r"(--[a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\s*;", block))


def parse_theme_palettes(css: str) -> dict[str, dict[str, str]]:
    light_part, dark_part = css.split("@media (prefers-color-scheme: dark)", 1)
    light_vars = _declared_vars(light_part)
    dark_vars = light_vars | _declared_vars(dark_part)
    return {"light": light_vars, "dark": dark_vars}


def _parse_js_ramp(source: str, const_name: str) -> list[tuple[int, int, int]]:
    m = re.search(rf"const\s+{const_name}\s*=\s*\[(.*?)\];", source, re.DOTALL)
    assert m is not None, f"Could not find {const_name} in {MATRIX_JSX.name}"
    triples = re.findall(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", m.group(1))
    assert len(triples) >= 2
    return [(int(r), int(g), int(b)) for r, g, b in triples]


def _interpolate_rgb(ramp: list[tuple[int, int, int]], v: float) -> tuple[int, int, int]:
    scaled = v * (len(ramp) - 1)
    lo = int(scaled)
    hi = min(len(ramp) - 1, lo + 1)
    t = scaled - lo
    return (
        round(ramp[lo][0] + (ramp[hi][0] - ramp[lo][0]) * t),
        round(ramp[lo][1] + (ramp[hi][1] - ramp[lo][1]) * t),
        round(ramp[lo][2] + (ramp[hi][2] - ramp[lo][2]) * t),
    )


def _best_matrix_text_hex(rgb: tuple[int, int, int]) -> str:
    bg_hex = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#ffffff" if contrast_hex("#ffffff", bg_hex) >= contrast_hex("#000000", bg_hex) else "#000000"


# ── 1. No-caption / no-subtitle presentation rule ─────────────────────────────


def test_top_line_kpi_tiles_have_no_subtitles_or_captions() -> None:
    jsx = MAIN_JSX.read_text()
    assert "kpi-sub" not in jsx, "KPI tiles must not render secondary .kpi-sub subtitle lines"

    grid_match = re.search(r'<div className="kpi-grid">(.*?)</div>\s*\n\s*<div className="card">', jsx, re.DOTALL)
    assert grid_match is not None, "Could not locate .kpi-grid in main.jsx"
    grid = grid_match.group(1)

    # Match each kpi-card block cleanly by splitting on kpi-card occurrences.
    card_blocks = re.split(r'<div[^>]*className="kpi-card"[^>]*>', grid)[1:]
    assert len(card_blocks) == 5, f"Expected 5 top-line KPI tiles, found {len(card_blocks)}"
    for idx, block in enumerate(card_blocks):
        child_classes = re.findall(r'className="([^"]+)"', block)
        assert child_classes == [
            "kpi-label",
            "kpi-value",
        ], f"KPI tile #{idx + 1} must contain only kpi-label and kpi-value, got {child_classes}"


def test_card_headers_and_matrix_view_have_no_prose_subtitles() -> None:
    main_jsx = MAIN_JSX.read_text()
    headers = re.findall(r'<div className="card-header">(.*?)</div>', main_jsx, re.DOTALL)
    assert headers, "Expected card-header blocks in main.jsx"
    for hdr in headers:
        assert '<span className="muted"' not in hdr, f"Card header must not include muted subtitle prose: {hdr.strip()}"

    matrix_jsx = MATRIX_JSX.read_text()
    assert "<p" not in matrix_jsx, "TeacherMatrixView must not render prose <p> captions/subtitles"
    assert "kpi-sub" not in matrix_jsx


# ── 2. Totals reconciliation (headline totals == per-teacher table sums) ──────


def test_canonical_work_list_and_indexed_keys(tmp_path: Path) -> None:
    store = SeedRolloutStore(db_path=tmp_path / "canonical.sqlite3", configure_s3=False)
    with store._connect() as conn:
        conn.executemany(
            "INSERT INTO shards (shard_id, mode, teacher, source, state, in_manifest, manifest_version, queue_position) "
            "VALUES (?, ?, 'mistral', 'office', ?, ?, ?, ?)",
            [
                ("pending", "agentic", "not_started", 1, 96, 1),
                ("resume", "agentic", "partial", 1, 96, 9),
                ("running", "agentic", "running", 1, 96, 2),
                ("retired", "agentic", "partial", 0, 96, 3),
                ("older", "agentic", "partial", 1, 95, 4),
                ("chat", "chat", "partial", 1, 96, 5),
            ],
        )
        conn.executemany(
            "INSERT INTO rollout_rows (parquet_path, row_index, pool_task_key, teacher, mode, task_id, source, "
            "harness, shard_id) VALUES ('rollouts', ?, ?, ?, ?, 'task', 'office', 'pi', 'resume')",
            [(0, "chat-key", "mistral", "chat"), (1, "agentic-key", "mistral", "agentic"), (2, "other", "kimi", "chat")],
        )
    remaining = {shard: "partial" for shard in ("resume", "retired", "older", "chat")}
    remaining["pending"] = "not_started"
    assert [row["shard_id"] for row in store.claimable_agentic_shards("mistral", 96, remaining)] == ["resume", "pending"]
    assert store.indexed_task_keys("mistral", ["chat-key", "agentic-key", "missing", "other"]) == [
        "agentic-key",
        "chat-key",
    ]


@pytest.mark.parametrize("mode", ["all", "chat", "agentic"])
def test_overview_headline_totals_reconcile_with_teacher_table(tmp_path: Path, mode: str) -> None:
    store = SeedRolloutStore(
        db_path=tmp_path / "reconcile.sqlite3",
        nonagentic_root=str(tmp_path / "chat"),
        agentic_root=str(tmp_path / "agentic"),
        configure_s3=False,
    )
    with store._connect() as conn:
        conn.executemany(
            """
            INSERT INTO shards (
                shard_id, mode, teacher, source, state, in_manifest, manifest_version,
                rows_written, n_tasks, completion_tokens, wall_seconds, length_stops
            ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
            """,
            [
                ("c1", "chat", "deepseek-v4.1-flash-1214", "EnvCommons/ADME", "complete", 1, 2, 2, 500, 10.0, 1),
                ("c2", "chat", "glm-5.3-awq-int4", "EnvCommons/ADME", "running", 1, 1, 2, 200, 5.0, 0),
                ("c3", "chat", "glm-5.3-awq-int4", "EnvCommons/ADME", "superseded", 0, 1, 1, 100, 2.0, 0),
                ("a1", "agentic", "deepseek-v4.1-flash-1214", "Goedel v3", "complete", 1, 2, 2, 800, 20.0, 0),
                ("a2", "agentic", "mistral-5-flash-preview", "Goedel v3", "partial", 1, 1, 2, 300, 8.0, 1),
                ("a3", "agentic", "mistral-5-flash-preview", "Goedel v3", "not_started", 1, 0, 2, 0, 0.0, 0),
                ("a4", "agentic", "hy4-nvfp4-h100", "Goedel v3", "failed", 1, 0, 1, 0, 0.0, 0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO rollouts (
                pool_task_key, teacher, mode, task_id, source, harness,
                shard_id, row_index, parquet_path, stop_reason, outcome,
                grade, completion_tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'p.parquet', ?, ?, ?, ?)
            """,
            [
                (
                    "adme:1",
                    "deepseek-v4.1-flash-1214",
                    "chat",
                    "1",
                    "EnvCommons/ADME",
                    "chat",
                    "c1",
                    "stop",
                    "graded",
                    1.0,
                    250,
                ),
                (
                    "adme:2",
                    "deepseek-v4.1-flash-1214",
                    "chat",
                    "2",
                    "EnvCommons/ADME",
                    "chat",
                    "c1",
                    "length",
                    "graded",
                    0.0,
                    250,
                ),
                (
                    "adme:1",
                    "glm-5.3-awq-int4",
                    "chat",
                    "1",
                    "EnvCommons/ADME",
                    "chat",
                    "c2",
                    "stop",
                    "ungraded",
                    None,
                    200,
                ),
                ("g:1", "deepseek-v4.1-flash-1214", "agentic", "1", "Goedel v3", "pi", "a1", "stop", "graded", 1.0, 400),
                ("g:2", "deepseek-v4.1-flash-1214", "agentic", "2", "Goedel v3", "pi", "a1", "stop", "graded", 0.0, 400),
                (
                    "g:1",
                    "mistral-5-flash-preview",
                    "agentic",
                    "1",
                    "Goedel v3",
                    "pi",
                    "a2",
                    "length",
                    "ungraded",
                    None,
                    300,
                ),
            ],
        )
        conn.commit()

    ov = store.get_overview(mode=mode)
    totals = ov["totals"]
    teachers = ov["teachers"]
    assert totals["tasks_planned"] == {"all": 8, "chat": 2, "agentic": 6}[mode]
    glm = next(t for t in teachers if t["teacher"] == "glm-5.3-awq-int4")
    assert glm["indexed_rows"] == (1 if mode in ("all", "chat") else 0)
    assert all(t["tasks_planned"] == t["shards_total"] == 0 for t in teachers if t["retired"])

    for field in (
        "shards_complete",
        "shards_running",
        "shards_partial",
        "shards_not_started",
        "shards_excluded",
        "shards_remaining",
        "shards_failed",
        "shards_total",
        "shards_superseded",
        "rows_written",
        "indexed_rows",
        "graded_rows",
        "passed_rows",
        "failed_rows",
        "ungraded_rows",
        "length_stops",
        "completion_tokens",
    ):
        assert totals[field] == sum(
            t[field] for t in teachers
        ), f"mode={mode}: headline totals[{field}]={totals[field]} != sum(teachers)={sum(t[field] for t in teachers)}"

    assert (
        totals["shards_complete"]
        + totals["shards_running"]
        + totals["shards_partial"]
        + totals["shards_not_started"]
        + totals["shards_failed"]
        + totals["shards_excluded"]
        == totals["shards_total"]
    )
    assert totals["shards_remaining"] == totals["shards_total"] - totals["shards_complete"] - totals["shards_excluded"]
    assert totals["passed_rows"] + totals["failed_rows"] == totals["graded_rows"]
    assert totals["graded_rows"] + totals["ungraded_rows"] == totals["indexed_rows"]


# ── 3. WCAG AA contrast check (normal, hover, selected in light & dark) ───────


def test_table_tile_nav_badge_and_hover_contrast_both_themes() -> None:
    css = CSS_PATH.read_text()
    # Guard against regression to hardcoded light hex on table row hover (causes white-on-white in dark mode).
    hover_rule = re.search(r"table\.data-table\s+tbody\s+tr:hover\s*\{([^}]*)\}", css)
    assert hover_rule is not None
    assert "var(--row-hover)" in hover_rule.group(1), "Table row hover must use var(--row-hover), not a hardcoded hex"

    palettes = parse_theme_palettes(css)
    pairs = [
        # Tiles & cards (normal)
        ("page text on bg", "--text", "--bg"),
        ("tile/card text on surface", "--text", "--surface"),
        ("tile label (muted) on surface", "--muted", "--surface"),
        ("table header (muted) on surface-alt", "--muted", "--surface-alt"),
        ("table footer text on surface-alt", "--text", "--surface-alt"),
        # Hover states (tables, nav buttons, teacher tabs, matrix chips/rows)
        ("row hover text on row-hover", "--text", "--row-hover"),
        ("row hover muted on row-hover", "--muted", "--row-hover"),
        # Selected / active states
        ("selected row/tab/chip text on selected-bg", "--selected-text", "--selected-bg"),
        ("active nav button fg on accent", "--accent-fg", "--accent"),
        # Badges
        ("green badge", "--green", "--green-bg"),
        ("red badge", "--red", "--red-bg"),
        ("amber badge", "--amber", "--amber-bg"),
        ("purple badge", "--purple", "--purple-bg"),
        ("blue badge", "--accent-text", "--accent-soft"),
        # Matrix tooltip
        ("matrix tooltip", "--matrix-tooltip-fg", "--matrix-tooltip-bg"),
    ]

    for mode in ("light", "dark"):
        pal = palettes[mode]
        for label, fg_var, bg_var in pairs:
            fg = pal[fg_var]
            bg = pal[bg_var]
            ratio = contrast_hex(fg, bg)
            assert (
                ratio >= WCAG_AA_TEXT
            ), f"{mode} theme {label} ({fg_var}={fg} on {bg_var}={bg}): contrast {ratio:.2f}:1 < {WCAG_AA_TEXT}:1"


def test_matrix_heatmap_cells_meet_wcag_aa_across_full_scale_both_themes() -> None:
    css = CSS_PATH.read_text()
    # Hover must highlight via outline/ring rather than brightness() filter that degrades mid-ramp contrast.
    matrix_hover = re.search(r"\.matrix-cell\.eligible:hover\s*\{([^}]*)\}", css)
    assert matrix_hover is not None
    assert "brightness(" not in matrix_hover.group(1), "Matrix cell hover must not use brightness() filter"

    jsx = MATRIX_JSX.read_text()
    ramps = {
        "light_active": _parse_js_ramp(jsx, "BLUES_LIGHT"),
        "dark_active": _parse_js_ramp(jsx, "BLUES_DARK"),
        "light_retired": _parse_js_ramp(jsx, "RETIRED_LIGHT"),
        "dark_retired": _parse_js_ramp(jsx, "RETIRED_DARK"),
    }
    for name, ramp in ramps.items():
        for step in range(51):
            v = step / 50.0
            rgb = _interpolate_rgb(ramp, v)
            variants = [("normal", rgb)]
            if "active" in name:
                gray = round(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])
                desat = (
                    round(rgb[0] + (gray - rgb[0]) * 0.55),
                    round(rgb[1] + (gray - rgb[1]) * 0.55),
                    round(rgb[2] + (gray - rgb[2]) * 0.55),
                )
                variants.append(("wide_ci_desaturated", desat))
            for variant, c_rgb in variants:
                fg = _best_matrix_text_hex(c_rgb)
                bg = f"#{c_rgb[0]:02x}{c_rgb[1]:02x}{c_rgb[2]:02x}"
                ratio = contrast_hex(fg, bg)
                assert ratio >= WCAG_AA_TEXT, (
                    f"matrix ramp {name} ({variant}) at v={v:.2f} ({fg} on {bg}): "
                    f"contrast {ratio:.2f}:1 < {WCAG_AA_TEXT}:1"
                )
