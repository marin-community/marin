import { useEffect, useMemo, useState } from 'react';

const num = new Intl.NumberFormat();
const pct1 = (v) => `${(Number(v) * 100).toFixed(1)}%`;

// ColorBrewer 9-class sequential single-hue Blues (colorblind-safe).
const BLUES_LIGHT = [
  [247, 251, 255],
  [222, 235, 247],
  [198, 219, 239],
  [158, 202, 225],
  [107, 174, 214],
  [66, 146, 198],
  [33, 113, 181],
  [8, 81, 156],
  [8, 48, 107],
];

// Dark-mode-adapted sequential single-hue Blue ramp (preserves perceptual monotonicity).
const BLUES_DARK = [
  [13, 25, 43],
  [18, 40, 71],
  [24, 58, 102],
  [31, 80, 138],
  [41, 105, 176],
  [58, 133, 209],
  [92, 164, 230],
  [140, 196, 245],
  [199, 227, 252],
];

// Muted grey sequential ramp for retired teachers (e.g., Hy4) when toggled on.
const RETIRED_LIGHT = [
  [248, 250, 252],
  [226, 232, 240],
  [203, 213, 225],
  [148, 163, 184],
  [100, 116, 139],
  [71, 85, 105],
];

const RETIRED_DARK = [
  [23, 28, 36],
  [38, 46, 58],
  [58, 69, 86],
  [88, 102, 122],
  [132, 147, 168],
  [184, 196, 212],
];

function interpolateRgb(ramp, rawVal) {
  const v = Math.max(0, Math.min(1, Number(rawVal) || 0));
  const scaled = v * (ramp.length - 1);
  const lo = Math.floor(scaled);
  const hi = Math.min(ramp.length - 1, lo + 1);
  const t = scaled - lo;
  return [
    Math.round(ramp[lo][0] + (ramp[hi][0] - ramp[lo][0]) * t),
    Math.round(ramp[lo][1] + (ramp[hi][1] - ramp[lo][1]) * t),
    Math.round(ramp[lo][2] + (ramp[hi][2] - ramp[lo][2]) * t),
  ];
}

function relativeLuminance([r, g, b]) {
  const lin = (c) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function bestTextColor(rgb) {
  const lum = relativeLuminance(rgb);
  const contrastWhite = 1.05 / (lum + 0.05);
  const contrastBlack = (lum + 0.05) / 0.05;
  return contrastWhite >= contrastBlack ? '#ffffff' : '#000000';
}

const WIDE_CI_HALF_THRESHOLD = 0.05;
const WIDE_CI_DESATURATE = 0.55;

function desaturateRgb([r, g, b], amount) {
  const gray = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
  return [
    Math.round(r + (gray - r) * amount),
    Math.round(g + (gray - g) * amount),
    Math.round(b + (gray - b) * amount),
  ];
}

function cellColors(value, { dark, retired, wideCi = false }) {
  const ramp = retired
    ? (dark ? RETIRED_DARK : RETIRED_LIGHT)
    : (dark ? BLUES_DARK : BLUES_LIGHT);
  let rgb = interpolateRgb(ramp, value);
  if (wideCi && !retired) {
    rgb = desaturateRgb(rgb, WIDE_CI_DESATURATE);
  }
  return {
    backgroundColor: `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`,
    color: bestTextColor(rgb),
  };
}

function usePrefersDark() {
  const [dark, setDark] = useState(() =>
    typeof window !== 'undefined' && window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)').matches : false
  );
  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return undefined;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = (e) => setDark(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);
  return dark;
}

export default function TeacherMatrixView({ apiGet, navigate, indexVersion, indexFailed }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [selectedArea, setSelectedArea] = useState('all');
  const [showRetired, setShowRetired] = useState(false);
  const [hiddenTeachers, setHiddenTeachers] = useState(() => new Set());
  const [hover, setHover] = useState(null);
  const dark = usePrefersDark();

  useEffect(() => {
    const ctrl = new AbortController();
    apiGet('teacher-matrix', null, ctrl.signal)
      .then((d) => {
        if (ctrl.signal.aborted) return;
        setData(d);
        setError(null);
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) setError(err.message);
      });
    return () => ctrl.abort();
  }, [apiGet, indexVersion, indexFailed]);

  const allTeachers = data?.teachers || [];
  const hasRetired = useMemo(() => allTeachers.some((t) => t.retired), [allTeachers]);

  const toggleableTeachers = useMemo(
    () => allTeachers.filter((t) => showRetired || !t.retired),
    [allTeachers, showRetired]
  );

  const visibleTeachers = useMemo(
    () => toggleableTeachers.filter((t) => !hiddenTeachers.has(t.teacher)),
    [toggleableTeachers, hiddenTeachers]
  );

  const toggleTeacher = (teacherId) => {
    setHiddenTeachers((prev) => {
      const next = new Set(prev);
      if (next.has(teacherId)) next.delete(teacherId);
      else next.add(teacherId);
      return next;
    });
  };

  // Recompute spread and best eligible teacher over currently visible active teachers,
  // then group & sort by area -> spread descending.
  const groupedAreas = useMemo(() => {
    if (!data?.sources) return [];
    const areaOrder = data.areas || [];
    const areaRank = new Map(areaOrder.map((a, i) => [a, i]));
    const activeVisible = visibleTeachers.filter((t) => !t.retired).map((t) => t.teacher);

    const enriched = data.sources
      .filter((s) => selectedArea === 'all' || s.area === selectedArea)
      .map((s) => {
        const eligibleVals = activeVisible
          .map((t) => ({ teacher: t, cell: s.cells?.[t] }))
          .filter((x) => x.cell && x.cell.eligible && x.cell.mean_reward != null);

        let spread = null;
        let bestSet = new Set();
        if (eligibleVals.length > 0) {
          const best = Math.max(...eligibleVals.map((x) => x.cell.mean_reward));
          const worst = Math.min(...eligibleVals.map((x) => x.cell.mean_reward));
          spread = eligibleVals.length >= 2 ? Number((best - worst).toFixed(4)) : 0;
          bestSet = new Set(
            eligibleVals.filter((x) => Math.abs(x.cell.mean_reward - best) < 1e-9).map((x) => x.teacher)
          );
        }
        return {
          ...s,
          _spread: spread,
          _eligibleCount: eligibleVals.length,
          _bestSet: bestSet,
        };
      });

    enriched.sort((a, b) => {
      const ra = areaRank.has(a.area) ? areaRank.get(a.area) : 999;
      const rb = areaRank.has(b.area) ? areaRank.get(b.area) : 999;
      if (ra !== rb) return ra - rb;
      const aHas = a._spread != null ? 0 : 1;
      const bHas = b._spread != null ? 0 : 1;
      if (aHas !== bHas) return aHas - bHas;
      if ((b._spread ?? -1) !== (a._spread ?? -1)) return (b._spread ?? -1) - (a._spread ?? -1);
      if (b._eligibleCount !== a._eligibleCount) return b._eligibleCount - a._eligibleCount;
      return a.source.localeCompare(b.source);
    });

    const groups = [];
    for (const row of enriched) {
      let grp = groups[groups.length - 1];
      if (!grp || grp.area !== row.area) {
        grp = { area: row.area, rows: [] };
        groups.push(grp);
      }
      grp.rows.push(row);
    }
    return groups;
  }, [data, selectedArea, visibleTeachers]);

  const tooltipRow = hover && groupedAreas.find((group) => group.area === hover.area)
    ?.rows.find((row) => row.source === hover.source);
  const tooltipTeacher = hover && visibleTeachers.find((teacher) => teacher.teacher === hover.teacher);
  const tooltipCell = tooltipRow?.cells?.[tooltipTeacher?.teacher];
  const tooltip = tooltipCell && {
    ...hover,
    teacher: tooltipTeacher.display_name,
    isBest: tooltipRow._bestSet.has(tooltipTeacher.teacher),
    cell: tooltipCell,
  };

  const handleCellEnter = (e, srcRow, teacherMeta) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.min(window.innerWidth - 260, Math.max(12, rect.left + rect.width / 2 - 120));
    const above = rect.top > 130;
    setHover({
      x,
      y: above ? rect.top - 10 : rect.bottom + 10,
      above,
      source: srcRow.source,
      area: srcRow.area,
      teacher: teacherMeta.teacher,
    });
  };

  if (error) return <div className="error-banner">Failed to load teacher matrix: {error}</div>;
  if (!data) return <div className="card">Loading reward matrix…</div>;

  const rampGradient = (dark ? BLUES_DARK : BLUES_LIGHT)
    .map((rgb) => `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`)
    .join(', ');

  return (
    <div className="card matrix-card">
      <div className="matrix-toolbar">
        <span className="muted">
          {data.as_of
            ? <>As of <time dateTime={data.as_of}>{data.as_of.replace('T', ' ').slice(0, 19)} UTC</time></>
            : 'Waiting for the index'}
          {data.as_of && !data.archive_readable && ' · index refresh incomplete'}
        </span>
        <div className="matrix-legend" aria-label="Reward heatmap legend">
          <span className="matrix-legend-item">
            <span className="matrix-legend-label">0%</span>
            <span className="matrix-ramp" style={{ background: `linear-gradient(90deg, ${rampGradient})` }} />
            <span className="matrix-legend-label">100%</span>
          </span>
          <span className="matrix-legend-item">
            <span className="matrix-swatch-ineligible" />
            <span className="matrix-legend-label">Preliminary · below the ranking threshold</span>
          </span>
          <span className="matrix-legend-item">
            <span className="matrix-swatch-wide-ci" />
            <span className="matrix-legend-label">CI &gt; ±5pp</span>
          </span>
          <span className="matrix-legend-item">
            <span className="matrix-star-sample">★</span>
            <span className="matrix-legend-label">Best</span>
          </span>
        </div>

        <div className="matrix-controls">
          <select
            className="filter-select"
            aria-label="Filter by area"
            value={selectedArea}
            onChange={(e) => setSelectedArea(e.target.value)}
          >
            <option value="all">All areas ({data.sources.length})</option>
            {(data.areas || []).map((a) => (
              <option key={a} value={a}>{a}</option>
            ))}
          </select>

          {hasRetired && (
            <label className="matrix-retired-toggle">
              <input
                type="checkbox"
                checked={showRetired}
                onChange={(e) => setShowRetired(e.target.checked)}
              />
              <span>Show retired teachers</span>
            </label>
          )}
        </div>
      </div>

      <div className="matrix-teacher-chips" role="group" aria-label="Filter teachers">
        {toggleableTeachers.map((t) => {
          const active = !hiddenTeachers.has(t.teacher);
          return (
            <button
              key={t.teacher}
              type="button"
              className={`matrix-chip ${active ? 'active' : ''} ${t.retired ? 'retired' : ''}`}
              onClick={() => toggleTeacher(t.teacher)}
            >
              {t.short_name}
            </button>
          );
        })}
      </div>

      <div className="matrix-scroll" onMouseLeave={() => setHover(null)}>
        <table className="matrix-table">
          <thead>
            <tr>
              <th className="matrix-col-source">Source</th>
              <th className="matrix-col-spread">Δ</th>
              {visibleTeachers.map((t) => (
                <th
                  key={t.teacher}
                  className={`matrix-col-teacher ${t.retired ? 'retired' : ''}`}
                  title={t.display_name}
                >
                  <span>{t.short_name}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {groupedAreas.map((grp) => (
              <AreaSection
                key={grp.area}
                group={grp}
                visibleTeachers={visibleTeachers}
                dark={dark}
                navigate={navigate}
                onCellEnter={handleCellEnter}
                onCellLeave={() => setHover(null)}
              />
            ))}
          </tbody>
          {data.excluded_sft_only?.length > 0 && (
            <tfoot>
              <tr>
                <td colSpan={visibleTeachers.length + 2}>
                  <strong>Excluded: SFT-only ({num.format(data.excluded_sft_only.length)} sources)</strong>
                  <ul>
                    {data.excluded_sft_only.map((row) => (
                      <li key={row.source}>
                        {row.source} · {num.format(row.total_tasks)} tasks
                        {row.excluded_shards != null && ` · ${num.format(row.excluded_shards)} checklist shards`}
                      </li>
                    ))}
                  </ul>
                </td>
              </tr>
            </tfoot>
          )}
        </table>
      </div>

      {tooltip && (
        <div
          className={`matrix-tooltip ${tooltip.above ? 'above' : 'below'}`}
          style={{ left: tooltip.x, top: tooltip.y }}
          role="tooltip"
        >
          <div className="matrix-tooltip-title">{tooltip.source}</div>
          <div className="matrix-tooltip-sub">
            {tooltip.teacher}
            {tooltip.isBest ? ' · ★ Best' : ''}
          </div>
          {tooltip.cell.eligible ? (
            <>
              <div className="matrix-tooltip-grid">
                <span>Mean reward</span>
                <strong>{pct1(tooltip.cell.mean_reward)}</strong>
                <span>95% CI</span>
                <strong>
                  {tooltip.cell.ci_half != null
                    ? `[${pct1(tooltip.cell.ci_low)}, ${pct1(tooltip.cell.ci_high)}] (±${pct1(tooltip.cell.ci_half)})`
                    : 'n=1'}
                </strong>
                <span>Graded tasks</span>
                <strong>{num.format(tooltip.cell.graded_tasks)}</strong>
              </div>
              {tooltip.cell.ci_half != null && (
                <div className="matrix-ci-bar" aria-hidden="true">
                  <div
                    className="matrix-ci-range"
                    style={{
                      left: `${Math.max(0, Math.min(100, tooltip.cell.ci_low * 100))}%`,
                      width: `${Math.max(1.5, Math.min(100, (tooltip.cell.ci_high - tooltip.cell.ci_low) * 100))}%`,
                    }}
                  />
                  <div
                    className="matrix-ci-mean"
                    style={{ left: `${Math.max(0, Math.min(100, tooltip.cell.mean_reward * 100))}%` }}
                  />
                </div>
              )}
            </>
          ) : (
            <div className="matrix-tooltip-grid">
              {tooltip.cell.observed_mean_reward != null && (
                <>
                  <span>Preliminary reward</span>
                  <strong>{pct1(tooltip.cell.observed_mean_reward)}</strong>
                </>
              )}
              <span>Graded / ranking threshold</span>
              <strong>
                {num.format(tooltip.cell.graded_tasks)} / {num.format(tooltip.cell.threshold)}
              </strong>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function AreaSection({ group, visibleTeachers, dark, navigate, onCellEnter, onCellLeave }) {
  const colSpan = visibleTeachers.length + 2;
  return (
    <>
      <tr className="matrix-area-row">
        <td colSpan={colSpan}>
          <span className="matrix-area-label">{group.area}</span>
          <span className="matrix-area-count">{group.rows.length}</span>
        </td>
      </tr>
      {group.rows.map((row) => (
        <tr key={row.source} className="matrix-row">
          <td className="matrix-source-cell">
            <button
              type="button"
              className="matrix-source-link"
              onClick={() => navigate({ view: 'tasks', source: row.source }, ['task', 'page'])}
              title={`${row.source} · threshold ${num.format(row.threshold)} / ${num.format(row.total_tasks)} tasks`}
            >
              {row.source}
            </button>
          </td>
          <td className="matrix-spread-cell">
            {row._spread != null && row._eligibleCount >= 2 ? pct1(row._spread) : '—'}
          </td>
          {visibleTeachers.map((t) => {
            const cell = row.cells?.[t.teacher] || {
              eligible: false,
              graded_tasks: 0,
              threshold: row.threshold,
              mean_reward: null,
            };
            const isBest = !t.retired && row._bestSet.has(t.teacher);
            if (!cell.eligible) {
              return (
                <td
                  key={t.teacher}
                  className={`matrix-cell ineligible ${t.retired ? 'retired' : ''}`}
                  onMouseEnter={(e) => onCellEnter(e, row, t)}
                  onMouseLeave={onCellLeave}
                >
                  {cell.observed_mean_reward != null && (
                    <>
                      <span className="matrix-cell-val">{pct1(cell.observed_mean_reward)}</span>
                      <span className="matrix-cell-ci">n={num.format(cell.graded_tasks)}</span>
                    </>
                  )}
                </td>
              );
            }
            const wideCi = cell.ci_half != null && cell.ci_half > WIDE_CI_HALF_THRESHOLD;
            const style = cellColors(cell.mean_reward, { dark, retired: t.retired, wideCi });
            return (
              <td
                key={t.teacher}
                className={`matrix-cell eligible ${isBest ? 'best' : ''} ${wideCi ? 'wide-ci' : ''} ${t.retired ? 'retired' : ''}`}
                style={style}
                onMouseEnter={(e) => onCellEnter(e, row, t)}
                onMouseLeave={onCellLeave}
                onClick={() => navigate({ view: 'tasks', source: row.source, teacher: t.teacher }, ['task', 'page'])}
              >
                <span className="matrix-cell-val">{pct1(cell.mean_reward)}</span>
                {cell.ci_half != null && (
                  <span className="matrix-cell-ci">±{(cell.ci_half * 100).toFixed(cell.ci_half >= 0.095 ? 0 : 1)}</span>
                )}
                {isBest && <span className="matrix-best-star" aria-label="Best eligible teacher">★</span>}
              </td>
            );
          })}
        </tr>
      ))}
    </>
  );
}
