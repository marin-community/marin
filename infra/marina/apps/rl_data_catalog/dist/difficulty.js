/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// Keep solver rows in protocol order so missing measurements do not shift model positions.
window.AtlasDifficulty = (() => {
  const titles = {small: 'Small', large: 'Large', hosted: 'Hosted', snowball: 'Snowball v0.1'};
  const solvers = Object.keys(titles);
  function selected(summary, solver) {
    return summary?.models?.find(model => model?.solver === solver);
  }
  function tooltip(model, title) {
    if (!model || model.status !== 'measured') return `${title}: ${model?.reason || 'Not measured for this pinned release.'}`;
    const interval = model.wilson_95;
    return `${title}: ${(100 * model.solve_rate).toFixed(1)}% solved · ${model.solved}/${model.n} · n=${model.n}` +
      (interval ? ` · Wilson 95% CI ${(100 * interval.low).toFixed(1)}–${(100 * interval.high).toFixed(1)}%` : '') +
      (model.model?.model ? ` · ${model.model.model} @ ${model.model?.revision || 'unknown revision'}` : '') +
      (model.protocol_id ? ` · ${model.protocol_id}` : '') +
      (model.sample?.pre_oracle_filter ? ' · Pre-oracle-filter sample; resampling required after filtering.' : '');
  }
  function comparison(summary, sourceId) {
    const chart = document.createElement(sourceId ? 'a' : 'div'); chart.className = 'difficulty-comparison';
    if (sourceId) {
      chart.href = `attempts.html?${new URLSearchParams({source: sourceId})}`;
      chart.setAttribute('aria-label', `Browse difficulty measurement evidence for ${sourceId}`);
    }
    for (const solver of solvers) {
      const model = selected(summary, solver), measured = model?.status === 'measured';
      const row = document.createElement('div'); row.className = `difficulty-model difficulty-${solver}`;
      const name = document.createElement('span'); name.className = 'difficulty-model-label'; name.textContent = titles[solver];
      const meter = document.createElement('span'); meter.className = `difficulty-track${measured ? '' : ' difficulty-unmeasured'}`;
      meter.setAttribute('aria-hidden', 'true');
      const fill = document.createElement('span'); fill.className = 'difficulty-fill';
      fill.style.width = `${measured ? 100 * model.solve_rate : 0}%`; meter.append(fill);
      const score = document.createElement('span'); score.className = 'difficulty-score';
      score.textContent = measured ? `${Math.round(100 * model.solve_rate)}%` : '—';
      row.title = tooltip(model, titles[solver]); row.setAttribute('aria-label', row.title);
      if (!sourceId) row.tabIndex = 0;
      row.append(name, meter, score); chart.append(row);
    }
    return chart;
  }

  // The dense table renders the same four measurements as one short row of
  // meters; the drawer keeps the labelled comparison.
  function inline(summary, sourceId) {
    const chart = document.createElement(sourceId ? 'a' : 'div');
    chart.className = 'difficulty-inline';
    if (sourceId) {
      chart.href = `attempts.html?${new URLSearchParams({source: sourceId})}`;
      chart.setAttribute('aria-label', `Browse difficulty measurement evidence for ${sourceId}`);
    }
    for (const solver of solvers) {
      const model = selected(summary, solver), measured = model?.status === 'measured';
      const holder = document.createElement('span');
      holder.className = `difficulty-mini difficulty-${solver}`;
      holder.title = tooltip(model, titles[solver]);
      holder.setAttribute('aria-label', holder.title);
      const label = document.createElement('span');
      label.className = 'difficulty-mini-label';
      label.textContent = titles[solver].slice(0, 2).toLowerCase();
      const meter = document.createElement('span');
      meter.className = `difficulty-track${measured ? '' : ' difficulty-unmeasured'}`;
      meter.setAttribute('aria-hidden', 'true');
      const fill = document.createElement('span');
      fill.className = 'difficulty-fill';
      fill.style.width = `${measured ? 100 * model.solve_rate : 0}%`;
      meter.append(fill);
      holder.append(label, meter);
      chart.append(holder);
    }
    return chart;
  }
  return {comparison, inline, selected, solvers, titles};
})();
