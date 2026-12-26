import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import MarkdownView from './MarkdownView.jsx';
import TeacherMatrixView from './TeacherMatrixView.jsx';
import { ToolCallView, ToolResponseView } from './ToolView.jsx';
import './hublot155.css';

const appBase = import.meta.env.BASE_URL;
const num = new Intl.NumberFormat();
const pct = (v) => `${(Number(v || 0) * 100).toFixed(1)}%`;
const UNCLOSED_PREVIEW = 2048;
const AUTO_COLLAPSE_CHARS = 1_000_000;

async function apiGet(path, params, signal) {
  const qs = params ? '?' + new URLSearchParams(params).toString() : '';
  const resp = await fetch(appBase + 'api/' + path + qs, { signal });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
  return data;
}

async function apiPost(path) {
  const resp = await fetch(appBase + 'api/' + path, { method: 'POST' });
  return resp.json();
}

function useQueryParams() {
  const [search, setSearch] = useState(window.location.search);
  useEffect(() => {
    const onPop = () => setSearch(window.location.search);
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);
  const params = new URLSearchParams(search);
  const navigate = (updates, deletes = []) => {
    const next = new URLSearchParams(window.location.search);
    for (const k of deletes) next.delete(k);
    for (const [k, v] of Object.entries(updates)) {
      if (v == null || v === '' || v === 'all') next.delete(k);
      else next.set(k, String(v));
    }
    const qs = next.toString();
    const url = qs ? `?${qs}` : window.location.pathname;
    window.history.pushState(null, '', url);
    setSearch(qs ? `?${qs}` : '');
  };
  return [params, navigate];
}

function PassBadge({ status, grade }) {
  if (status === 'pass') return <span className="badge badge-green">PASS {grade != null ? `(${grade})` : ''}</span>;
  if (status === 'fail') return <span className="badge badge-red">FAIL {grade != null ? `(${grade})` : ''}</span>;
  if (status === 'error') return <span className="badge badge-red">ERROR</span>;
  return <span className="badge badge-gray">ungraded</span>;
}

function StopBadge({ stopReason, isLengthStop }) {
  if (!stopReason) return null;
  if (isLengthStop) return <span className="badge badge-amber">{stopReason}</span>;
  return <span className="badge badge-gray">{stopReason}</span>;
}

function ThinkingBlock({ thinking, raw = false }) {
  if (!thinking || !thinking.text) return null;
  const chars = thinking.char_count ?? thinking.text.length;
  if (thinking.status === 'unclosed') {
    const truncated = thinking.text.length > UNCLOSED_PREVIEW;
    return (
      <div className="thinking-unclosed">
        <p className="thinking-unclosed-note">
          Thinking unclosed ({num.format(chars)} chars, stop: {thinking.stop_reason || 'length'})
        </p>
        <MarkdownView text={truncated ? thinking.text.slice(0, UNCLOSED_PREVIEW) + '…' : thinking.text} raw={raw} />
        {truncated && (
          <details className="thinking-details" style={{ marginTop: 6 }}>
            <summary>Expand remaining {num.format(thinking.text.length - UNCLOSED_PREVIEW)} chars</summary>
            <div style={{ marginTop: 6 }}>
              <MarkdownView text={thinking.text.slice(UNCLOSED_PREVIEW)} raw={raw} />
            </div>
          </details>
        )}
      </div>
    );
  }
  return (
    <details className="thinking-details">
      <summary>
        Thinking ({num.format(chars)} chars{thinking.source === 'reasoning_field' ? ' · reasoning' : ''})
      </summary>
      <div style={{ marginTop: 8, maxHeight: 440, overflow: 'auto' }}>
        <MarkdownView text={thinking.text} raw={raw} />
      </div>
    </details>
  );
}

function MessageCard({ msg, hideFirstUserPrompt }) {
  const content = msg.content || '';
  const images = msg.images || [];
  const [raw, setRaw] = useState(false);
  const [collapsed, setCollapsed] = useState(content.length > AUTO_COLLAPSE_CHARS);
  if (hideFirstUserPrompt && msg.role === 'user' && msg.index <= 1 && images.length === 0) return null;
  const isSystem = msg.role === 'system';

  if (isSystem) {
    return (
      <div className="msg-block" data-role="system">
        <div className="msg-head">
          <strong>system</strong>
          <span className="muted">#{msg.index + 1}</span>
          <button type="button" className={`raw-toggle ${raw ? 'active' : ''}`} onClick={() => setRaw((r) => !r)}>
            {raw ? 'Markdown' : 'Raw'}
          </button>
        </div>
        <div className="msg-body">
          <details>
            <summary className="muted" style={{ cursor: 'pointer', fontSize: 12 }}>
              System prompt ({num.format(content.length)} chars)
            </summary>
            <div style={{ marginTop: 8 }}>
              <MarkdownView text={content} raw={raw} />
            </div>
          </details>
        </div>
      </div>
    );
  }

  return (
    <div className="msg-block" data-role={msg.role}>
      <div className="msg-head">
        <strong>{msg.role}</strong>
        <span className="muted">#{msg.index + 1}</span>
        {content.length > 0 && <span className="muted">({num.format(content.length)} chars)</span>}
        {msg.tool_call_id && <span className="code-chip">{msg.tool_call_id}</span>}
        {msg.name && <span className="code-chip">{msg.name}</span>}
        {content.length > 1200 && (
          <button
            type="button"
            className="raw-toggle"
            style={{ marginLeft: 'auto' }}
            onClick={() => setCollapsed((c) => !c)}
          >
            {collapsed ? 'Expand' : 'Collapse'}
          </button>
        )}
        <button
          type="button"
          className={`raw-toggle ${raw ? 'active' : ''}`}
          style={{ marginLeft: content.length > 1200 ? 0 : 'auto' }}
          onClick={() => setRaw((r) => !r)}
        >
          {raw ? (msg.role === 'tool' ? 'Formatted' : 'Markdown') : 'Raw'}
        </button>
      </div>
      <div className="msg-body">
        <ThinkingBlock thinking={msg.thinking} raw={raw} />
        {content && (
          collapsed ? (
            <div>
              <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>
                Collapsed ({num.format(content.length)} chars) —{' '}
                <button type="button" className="raw-toggle" onClick={() => setCollapsed(false)}>
                  Expand full message
                </button>
              </div>
              <pre className="msg-pre">{content.slice(0, 400)}…</pre>
            </div>
          ) : msg.role === 'tool' ? (
            <ToolResponseView content={content} raw={raw} />
          ) : (
            <MarkdownView text={content} raw={raw} />
          )
        )}
        {images.map((src, index) => (
          <img
            key={index}
            src={src}
            alt={`Image attachment ${index + 1}`}
            loading="lazy"
            decoding="async"
            style={{ display: 'block', maxWidth: '100%', maxHeight: 560, marginBlock: 8, objectFit: 'contain' }}
          />
        ))}
        {!content && images.length === 0 && !msg.thinking && (!msg.tool_calls || msg.tool_calls.length === 0) && (
          <span className="muted">(empty message)</span>
        )}
        {msg.tool_calls && msg.tool_calls.map((tc, i) => (
          <ToolCallView key={i} call={tc} />
        ))}
      </div>
    </div>
  );
}

function CollapsibleOutput({ label, text, defaultOpen = false, previewChars = 1200, ansi = false }) {
  if (!text) return null;
  const truncated = text.length > previewChars;
  return (
    <details className="grader-details" open={defaultOpen}>
      <summary>
        {label} ({num.format(text.length)} chars)
      </summary>
      {truncated ? (
        <>
          {ansi ? <ToolResponseView content={text.slice(0, previewChars) + '…'} /> : <pre>{text.slice(0, previewChars)}…</pre>}
          <details className="grader-details" style={{ marginTop: 6 }}>
            <summary>Expand remaining {num.format(text.length - previewChars)} chars</summary>
            {ansi ? <ToolResponseView content={text.slice(previewChars)} /> : <pre>{text.slice(previewChars)}</pre>}
          </details>
        </>
      ) : (
        ansi ? <ToolResponseView content={text} /> : <pre>{text}</pre>
      )}
    </details>
  );
}

function GraderDetailBody({ grader, raw }) {
  if (!grader) return null;
  return (
    <>
      {grader.error && <div className="error-banner">{grader.error}</div>}

      {grader.kind === 'judge' && (
        <>
          {grader.gate_short_circuited && (
            <div className="grader-criterion" style={{ background: grader.pass_status === 'pass' ? '#f0fdf4' : '#fff7ed' }}>
              <div style={{ fontWeight: 600, marginBottom: 6 }}>
                {grader.gate === 'exact'
                  ? 'Judge not called — matched exact reference answer (exact gate).'
                  : `Judge not called — failed deterministic pre-gate (${grader.gate}).`}
              </div>
              {Array.isArray(grader.gate_checks) && grader.gate_checks.length > 0 && (
                <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
                  {grader.gate_checks.map((gc, i) => (
                    <li key={i} style={{ marginBottom: 4 }}>
                      <span className={`badge ${gc.passed ? 'badge-green' : 'badge-red'}`}>
                        {gc.passed ? 'PASS' : 'FAIL'}
                      </span>{' '}
                      <span className="code-chip">{gc.id}</span>
                      {gc.measurement && <> — <span>{gc.measurement}</span></>}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {grader.gate_short_circuited && Array.isArray(grader.rubric_criteria_list) && grader.rubric_criteria_list.length > 0 && (
            <details className="grader-details">
              <summary>Rubric criteria ({grader.rubric_criteria_list.length}, not evaluated — judge skipped)</summary>
              <ol style={{ margin: '8px 0 4px', paddingLeft: 20 }}>
                {grader.rubric_criteria_list.map((crit, i) => (
                  <li key={i} style={{ marginBottom: 4 }}>
                    <MarkdownView text={crit} raw={raw} />
                  </li>
                ))}
              </ol>
            </details>
          )}

          {!grader.gate_short_circuited && grader.judge_prompt && (
            <CollapsibleOutput label="Judge prompt sent" text={grader.judge_prompt} />
          )}

          {!grader.gate_short_circuited && grader.judge_completion && (
            <div className="grader-criterion">
              <div style={{ fontWeight: 600, marginBottom: 4 }}>Judge response</div>
              <MarkdownView text={grader.judge_completion} raw={raw} />
            </div>
          )}

          {Array.isArray(grader.criteria) && grader.criteria.map((c, idx) => (
            <div className="grader-criterion" key={idx}>
              <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 4 }}>
                <div>
                  <span className={`badge ${c.passed ? 'badge-green' : 'badge-red'}`}>
                    {c.passed ? 'PASS' : 'FAIL'}
                  </span>{' '}
                  <strong>{c.criterion || `Criterion ${idx + 1}`}</strong>
                </div>
                <span className="muted" style={{ fontSize: 11.5 }}>
                  {c.completion_tokens != null ? `${num.format(c.completion_tokens)} tok` : ''}
                  {c.finish_reason ? ` · ${c.finish_reason}` : ''}
                </span>
              </div>
              {c.judge_prompt && <CollapsibleOutput label="Judge prompt sent" text={c.judge_prompt} />}
              {c.judge_reasoning && (
                <details className="thinking-details" style={{ marginTop: 6 }}>
                  <summary>Judge reasoning ({num.format(c.judge_reasoning.length)} chars)</summary>
                  <div style={{ marginTop: 6, maxHeight: 360, overflow: 'auto' }}>
                    <MarkdownView text={c.judge_reasoning} raw={raw} />
                  </div>
                </details>
              )}
              {(c.judge_verdict || c.reasoning) && (
                <div style={{ marginTop: 6 }}>
                  <MarkdownView text={c.judge_verdict || c.reasoning} raw={raw} />
                </div>
              )}
            </div>
          ))}

          {grader.raw_grade_json && (
            <CollapsibleOutput label="Raw grader JSON" text={grader.raw_grade_json} />
          )}
        </>
      )}

      {grader.kind === 'script' && (
        <>
          <div style={{ marginBottom: 6 }}>
            <strong>Command:</strong> <span className="code-chip">{grader.command || '—'}</span>
            {grader.cwd && <> · <strong>cwd:</strong> <span className="code-chip">{grader.cwd}</span></>}
            {grader.exit_code != null && <> · <strong>exit code:</strong> <span className="code-chip">{grader.exit_code}</span></>}
          </div>
          <CollapsibleOutput label="Verifier stdout" text={grader.stdout} ansi />
          <CollapsibleOutput label="Verifier stderr" text={grader.stderr} ansi />
          {grader.detail && Object.keys(grader.detail).length > 0 && (
            <CollapsibleOutput label="Structured verifier details" text={JSON.stringify(grader.detail, null, 2)} defaultOpen />
          )}
        </>
      )}

      {grader.kind === 'verifyit' && (
        <>
          {grader.detail && (grader.detail.extracted != null || grader.detail.expected != null) && (
            <div className="grader-criterion">
              {grader.detail.extracted != null && (
                <div style={{ marginBottom: 6 }}>
                  <strong>Extracted answer:</strong>{' '}
                  <MarkdownView text={String(grader.detail.extracted)} raw={raw} />
                </div>
              )}
              {grader.detail.expected != null && (
                <div>
                  <strong>Expected answer:</strong>{' '}
                  <MarkdownView text={String(grader.detail.expected)} raw={raw} />
                </div>
              )}
            </div>
          )}
          {grader.detail && Object.keys(grader.detail).length > 0 && (
            <CollapsibleOutput
              label="Verifier result details"
              text={JSON.stringify(grader.detail, null, 2)}
              defaultOpen={grader.detail.extracted == null && grader.detail.expected == null}
            />
          )}
          {grader.parameters && Object.keys(grader.parameters).length > 0 && (
            <CollapsibleOutput label="VerifyitGrader spec / parameters" text={JSON.stringify(grader.parameters, null, 2)} />
          )}
        </>
      )}

      {grader.kind !== 'judge' && grader.kind !== 'script' && grader.kind !== 'verifyit' && grader.kind !== 'regraded' && grader.detail && Object.keys(grader.detail).length > 0 && (
        <CollapsibleOutput label="Grader details" text={JSON.stringify(grader.detail, null, 2)} />
      )}
    </>
  );
}

function GraderBlock({ grader }) {
  const [raw, setRaw] = useState(false);
  if (!grader || !grader.recorded) {
    return (
      <div className="grader-block grader-unrecorded">
        <div className="grader-head">
          <div>
            <strong>Grader</strong>{' '}
            <PassBadge status={grader?.pass_status || 'ungraded'} grade={grader?.reward} />
          </div>
          <span className="muted">Grader output not recorded</span>
        </div>
        {grader?.error && (
          <div className="grader-body">
            <div className="error-banner" style={{ marginBottom: 0 }}>{grader.error}</div>
          </div>
        )}
      </div>
    );
  }

  const cls =
    grader.pass_status === 'pass'
      ? 'grader-block grader-pass'
      : grader.pass_status === 'fail' || grader.pass_status === 'error'
        ? 'grader-block grader-fail'
        : 'grader-block';

  const regrade = grader.regrade;
  const orig = grader.original_grade;

  return (
    <div className={cls}>
      <div className="grader-head">
        <div>
          <strong>Grader</strong>{' '}
          <span className="badge badge-blue">{grader.kind}</span>{' '}
          <PassBadge status={grader.pass_status} grade={grader.reward} />{' '}
          <span className="code-chip">{grader.identity}</span>
        </div>
        <div className="rollout-meta">
          {grader.status && <span>status: {grader.status}</span>}
          {grader.duration_seconds != null && <span>{Number(grader.duration_seconds).toFixed(2)}s</span>}
          <button type="button" className={`raw-toggle ${raw ? 'active' : ''}`} onClick={() => setRaw((r) => !r)}>
            {raw ? 'Markdown' : 'Raw'}
          </button>
        </div>
      </div>

      <div className="grader-body">
        {regrade && (
          <div className="regrade-banner">
            <div>
              <span className="badge badge-purple">regraded</span>{' '}
              <strong>
                regraded {regrade.regraded_at || 'recently'} by{' '}
                <span className="code-chip">{regrade.job}</span>: {regrade.mode}, score{' '}
                {regrade.score != null ? regrade.score : 'ungraded'}
              </strong>
            </div>
            {regrade.formula && (
              <div className="muted" style={{ fontSize: 11.5, marginTop: 4 }}>
                Formula: <span className="code-chip">{regrade.formula}</span>
              </div>
            )}
            {!regrade.has_regraded_detail && orig && (
              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                This regrade updated <code>grade</code> in the rollout parquet; <code>archives/&lt;shard&gt;/evidence.parquet</code> still holds the superseded original verdict shown below.
              </div>
            )}
          </div>
        )}

        <GraderDetailBody grader={grader} raw={raw} />

        {orig && (
          <details className="superseded-grade" open={!regrade?.has_regraded_detail}>
            <summary className="superseded-grade-head">
              <span className="badge badge-amber">original grade (superseded)</span>{' '}
              <PassBadge status={orig.pass_status} grade={orig.reward} />{' '}
              <span className="code-chip">{orig.identity}</span>
            </summary>
            <div className="superseded-grade-body">
              <GraderDetailBody grader={orig} raw={raw} />
            </div>
          </details>
        )}
      </div>
    </div>
  );
}

function RolloutPanel({ rollout }) {
  const isAgentic = rollout.mode === 'agentic';
  return (
    <div className="rollout-card">
      <div className="rollout-card-head">
        <div>
          <strong>{rollout.display_name}</strong>{' '}
          <span className="badge badge-blue">{rollout.harness}</span>{' '}
          <PassBadge status={rollout.pass_status} grade={rollout.grade} />{' '}
          <StopBadge stopReason={rollout.stop_reason} isLengthStop={rollout.is_length_stop} />
        </div>
        <div className="rollout-meta">
          <span>Prompt: {rollout.prompt_tokens != null ? num.format(rollout.prompt_tokens) : '—'}</span>
          <span>Comp: {rollout.completion_tokens != null ? num.format(rollout.completion_tokens) : '—'}</span>
          <span>Turns: {rollout.turns ?? 1}</span>
          {rollout.wall_seconds != null && <span>{Number(rollout.wall_seconds).toFixed(1)}s</span>}
          {rollout.sandbox_org && <span>org: {rollout.sandbox_org}</span>}
        </div>
      </div>
      <div className="rollout-body">
        {rollout.error_class && (
          <div className="error-banner">Error class: {rollout.error_class}</div>
        )}
        {rollout.read_error && (
          <div className="error-banner">S3 read error: {rollout.read_error}</div>
        )}
        <div className="muted" style={{ fontSize: 11.5, marginBottom: 10 }}>
          Shard: <span className="code-chip">{rollout.shard_id}</span> · Repo: <span className="code-chip">{rollout.teacher_repo}</span>
        </div>
        {rollout.messages.map((m) => (
          <MessageCard key={m.index} msg={m} hideFirstUserPrompt={!isAgentic} />
        ))}
        <GraderBlock grader={rollout.grader_turn} />
      </div>
    </div>
  );
}

function FixedBadge({ status }) {
  const cls =
    status === 'FIXED' || status === 'FIXED (SFT)'
      ? 'badge-green'
      : status === 'VOLUME-OK-SAMPLE-FAIL'
        ? 'badge-red'
        : status === 'TEACHER-GAP'
          ? 'badge-amber'
          : status === 'LOW-VOLUME'
            ? 'badge-blue'
            : 'badge-gray';
  return <span className={`badge ${cls}`}>{status || 'NO-GRADES'}</span>;
}

function OverviewPage({ params, navigate }) {
  const mode = params.get('mode') || 'all';
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    apiGet('overview', { mode }, ctrl.signal)
      .then(setData)
      .catch((err) => { if (!ctrl.signal.aborted) setError(err.message); });
    return () => ctrl.abort();
  }, [mode]);

  if (error) return <div className="error-banner">{error}</div>;
  if (!data) return <div className="card">Loading overview…</div>;

  const { totals, teachers, sources, production_roots } = data;
  return (
    <>
      <div className="filter-bar">
        <span>Mode:</span>
        {['all', 'chat', 'agentic'].map((m) => (
          <button
            key={m}
            className={`nav-btn ${mode === m ? 'active' : ''}`}
            onClick={() => navigate({ view: 'overview', mode: m })}
          >
            {m === 'all' ? 'All modes' : m === 'chat' ? 'Non-agentic (chat)' : 'Agentic (pi / opencode)'}
          </button>
        ))}
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Rows written</div>
          <div className="kpi-value">{num.format(totals.rows_written)}</div>
          <div className="kpi-sub">
            {num.format(totals.indexed_rows)} indexed
            {totals.tasks_planned > 0 ? ` · ${num.format(totals.tasks_planned)} queued` : ''}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Shards complete (vs queue manifest)</div>
          <div className="kpi-value">{num.format(totals.shards_complete)} / {num.format(totals.shards_total)}</div>
          <div className="kpi-sub">
            {num.format(totals.shards_running)} running · {num.format(totals.shards_partial)} partial · {num.format(totals.shards_not_started || 0)} not started · {num.format(totals.shards_failed)} failed
            {(totals.shards_superseded || 0) > 0 ? ` · ${num.format(totals.shards_superseded)} superseded` : ''}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Completion tokens</div>
          <div className="kpi-value">{(totals.completion_tokens / 1e6).toFixed(1)}M</div>
          <div className="kpi-sub">
            {totals.completion_tok_per_s != null ? `${num.format(totals.completion_tok_per_s)} tok/s aggregate` : '—'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Pass rate (graded)</div>
          <div className="kpi-value">{totals.pass_rate != null ? pct(totals.pass_rate) : '—'}</div>
          <div className="kpi-sub">
            {num.format(totals.passed_rows || 0)} pass · {num.format(totals.failed_rows || 0)} fail · {num.format(totals.ungraded_rows || 0)} ungraded
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Length-stop rate</div>
          <div className="kpi-value">{pct(totals.length_stop_rate)}</div>
          <div className="kpi-sub">{num.format(totals.length_stops)} length stops</div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2>Per-teacher progress</h2>
          <span className="muted" style={{ fontSize: 12 }}>Denominator = live production queue manifests (7 active teachers; superseded/excluded shards shown separately)</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Teacher</th>
                <th className="num">Complete</th>
                <th className="num">Running</th>
                <th className="num">Partial</th>
                <th className="num">Not started</th>
                <th className="num">Failed</th>
                <th className="num">Queued shards</th>
                <th className="num">Superseded</th>
                <th className="num">Rows written</th>
                <th className="num">Pass / Fail / Ungraded</th>
                <th className="num">Pass rate</th>
                <th className="num">Comp tok/s</th>
                <th className="num">Length stops</th>
                <th className="num">Length-stop rate</th>
              </tr>
            </thead>
            <tbody>
              {teachers.map((t) => (
                <tr
                  key={t.teacher}
                  className="clickable"
                  onClick={() => navigate({ view: 'tasks', teacher: t.teacher, mode }, ['page', 'task'])}
                >
                  <td>
                    <strong>{t.display_name}</strong>
                    <div className="muted" style={{ fontSize: 11 }}>{t.teacher}</div>
                  </td>
                  <td className="num"><span className="badge badge-green">{num.format(t.shards_complete)}</span></td>
                  <td className="num"><span className="badge badge-blue">{num.format(t.shards_running)}</span></td>
                  <td className="num">{t.shards_partial > 0 ? <span className="badge badge-amber">{num.format(t.shards_partial)}</span> : '0'}</td>
                  <td className="num"><span className="badge badge-gray">{num.format(t.shards_not_started || 0)}</span></td>
                  <td className="num">{t.shards_failed > 0 ? <span className="badge badge-red">{num.format(t.shards_failed)}</span> : '0'}</td>
                  <td className="num"><strong>{num.format(t.shards_total)}</strong></td>
                  <td className="num">{(t.shards_superseded || 0) > 0 ? <span className="badge badge-purple">{num.format(t.shards_superseded)}</span> : '0'}</td>
                  <td className="num"><strong>{num.format(t.rows_written)}</strong></td>
                  <td className="num">
                    <span className="badge badge-green">{num.format(t.passed_rows || 0)}</span>{' '}
                    <span className="badge badge-red">{num.format(t.failed_rows || 0)}</span>{' '}
                    <span className="badge badge-gray">{num.format(t.ungraded_rows || 0)}</span>
                  </td>
                  <td className="num">{t.pass_rate != null ? <strong>{pct(t.pass_rate)}</strong> : '—'}</td>
                  <td className="num">{t.completion_tok_per_s != null ? num.format(t.completion_tok_per_s) : '—'}</td>
                  <td className="num">{num.format(t.length_stops)}</td>
                  <td className="num">{pct(t.length_stop_rate)}</td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <td>Total</td>
                <td className="num">{num.format(totals.shards_complete)}</td>
                <td className="num">{num.format(totals.shards_running)}</td>
                <td className="num">{num.format(totals.shards_partial)}</td>
                <td className="num">{num.format(totals.shards_not_started || 0)}</td>
                <td className="num">{num.format(totals.shards_failed)}</td>
                <td className="num">{num.format(totals.shards_total)}</td>
                <td className="num">{num.format(totals.shards_superseded || 0)}</td>
                <td className="num">{num.format(totals.rows_written)}</td>
                <td className="num">
                  {num.format(totals.passed_rows || 0)} / {num.format(totals.failed_rows || 0)} / {num.format(totals.ungraded_rows || 0)}
                </td>
                <td className="num">{totals.pass_rate != null ? pct(totals.pass_rate) : '—'}</td>
                <td className="num">{totals.completion_tok_per_s != null ? num.format(totals.completion_tok_per_s) : '—'}</td>
                <td className="num">{num.format(totals.length_stops)}</td>
                <td className="num">{pct(totals.length_stop_rate)}</td>
              </tr>
            </tfoot>
          </table>
        </div>
      </div>

      {Array.isArray(production_roots) && production_roots.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h2>Production roots &amp; queue manifests</h2>
            <span className="muted" style={{ fontSize: 12 }}>All #155 chat and agentic (v7–v35+) drivers write under these two cw-rno2a roots</span>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Mode</th>
                  <th>Production root</th>
                  <th>Queue manifest</th>
                  <th className="num">Queued shards</th>
                  <th className="num">Queued task-teacher rows</th>
                </tr>
              </thead>
              <tbody>
                {production_roots.map((pr) => (
                  <tr key={pr.mode}>
                    <td><span className={`badge ${pr.mode === 'agentic' ? 'badge-purple' : 'badge-blue'}`}>{pr.mode}</span></td>
                    <td>
                      <span className="code-chip">{pr.root}</span>{' '}
                      <a href={`https://filer.marina.oa.dev/#${encodeURIComponent(pr.root)}`} target="_blank" rel="noreferrer" style={{ fontSize: 11.5 }}>
                        Filer
                      </a>
                    </td>
                    <td>
                      {pr.manifest ? (
                        <>
                          <span className="code-chip">{pr.manifest.split('/').pop()}</span>{' '}
                          <a href={`https://filer.marina.oa.dev/#${encodeURIComponent(pr.manifest)}`} target="_blank" rel="noreferrer" style={{ fontSize: 11.5 }}>
                            Filer
                          </a>
                        </>
                      ) : <span className="muted">—</span>}
                    </td>
                    <td className="num"><strong>{num.format(pr.manifest_shards || 0)}</strong></td>
                    <td className="num">{num.format(pr.manifest_tasks || 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h2>Per-source planned vs. done ({sources.length} queued/active sources)</h2>
          <span className="muted" style={{ fontSize: 12 }}>
            {data.fixed_summary && (
              <>
                <span className="badge badge-green">FIXED: {data.fixed_summary.FIXED || 0}</span>{' '}
                {(data.fixed_summary['FIXED (SFT)'] || 0) > 0 && (
                  <><span className="badge badge-green">FIXED (SFT): {data.fixed_summary['FIXED (SFT)']}</span>{' '}</>
                )}
                <span className="badge badge-red">SAMPLE-FAIL: {data.fixed_summary['VOLUME-OK-SAMPLE-FAIL'] || 0}</span>{' '}
                <span className="badge badge-amber">TEACHER-GAP: {data.fixed_summary['TEACHER-GAP'] || 0}</span>{' '}
                <span className="badge badge-blue">LOW-VOLUME: {data.fixed_summary['LOW-VOLUME'] || 0}</span>{' '}
                <span className="badge badge-gray">NO-GRADES: {data.fixed_summary['NO-GRADES'] || 0}</span>
                {(data.fixed_summary['TOOL-USE-LOW'] || 0) > 0 && (
                  <>{' '}<span className="badge badge-amber">TOOL-USE-LOW: {data.fixed_summary['TOOL-USE-LOW']}</span></>
                )}
              </>
            )}
          </span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Source</th>
                <th>FIXED</th>
                <th>Modes</th>
                <th className="num">Tool-use %</th>
                <th className="num">Queue</th>
                <th className="num">Shards (done / started / planned)</th>
                <th className="num">Teachers (graded / rep / plan)</th>
                <th className="num">Rows (written / planned)</th>
                <th className="num">Pass / Fail / Ungraded</th>
                <th className="num">Pass rate</th>
                <th className="num">Length-stop rate</th>
              </tr>
            </thead>
            <tbody>
              {sources.map((s) => (
                <tr
                  key={s.source}
                  className="clickable"
                  onClick={() => navigate({ view: 'tasks', source: s.source, mode }, ['page', 'task'])}
                >
                  <td><strong>{s.source}</strong></td>
                  <td onClick={(e) => e.stopPropagation()} style={{ maxWidth: 260 }}>
                    <div><FixedBadge status={s.fixed_status} /></div>
                    {s.fixed_reason && (
                      <div className="muted" style={{ fontSize: 11, marginTop: 2, lineHeight: 1.3 }}>
                        {s.fixed_reason}
                      </div>
                    )}
                    {Array.isArray(s.sample_check?.samples) && s.sample_check.samples.length > 0 && (
                      <div style={{ marginTop: 3, display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                        {s.sample_check.samples.map((sm, idx) => (
                          <a
                            key={idx}
                            href={`?view=task&task=${encodeURIComponent(sm.pool_task_key)}`}
                            onClick={(e) => {
                              e.preventDefault();
                              navigate({ view: 'task', task: sm.pool_task_key });
                            }}
                            title={sm.clean ? `Clean (${sm.teacher}, grade=${sm.grade}${sm.has_tool_use ? `, ${sm.tool_results} tool results` : ''})` : `${sm.teacher}: ${(sm.issues || []).join('; ')}`}
                            className={`badge ${sm.clean ? 'badge-green' : 'badge-red'}`}
                            style={{ textDecoration: 'none', fontSize: 10.5 }}
                          >
                            #{idx + 1} {sm.clean ? 'ok' : 'fail'}
                          </a>
                        ))}
                        {s.sample_check?.tool_proof && (
                          <a
                            href={`?view=task&task=${encodeURIComponent(s.sample_check.tool_proof.pool_task_key)}`}
                            onClick={(e) => {
                              e.preventDefault();
                              navigate({ view: 'task', task: s.sample_check.tool_proof.pool_task_key });
                            }}
                            title={`Verified tool execution (${s.sample_check.tool_proof.teacher}, grade=${s.sample_check.tool_proof.grade}, ${s.sample_check.tool_proof.tool_calls} calls / ${s.sample_check.tool_proof.tool_results} results)`}
                            className="badge badge-purple"
                            style={{ textDecoration: 'none', fontSize: 10.5 }}
                          >
                            tool ok
                          </a>
                        )}
                      </div>
                    )}
                  </td>
                  <td>
                    {s.modes.map((m) => (
                      <span key={m} className={`badge ${m === 'agentic' ? 'badge-purple' : 'badge-blue'}`} style={{ marginRight: 4 }}>
                        {m}
                      </span>
                    ))}
                  </td>
                  <td className="num">
                    {s.tool_use_rate != null ? (
                      <>
                        <strong>{pct(s.tool_use_rate)}</strong>
                        <div className="muted" style={{ fontSize: 10.5 }}>
                          {num.format(s.agentic_tool_rows || 0)}/{num.format(s.agentic_graded_rows || 0)}
                        </div>
                        {s.tool_use_low && <span className="badge badge-amber">TOOL-USE-LOW</span>}
                      </>
                    ) : <span className="muted">—</span>}
                  </td>
                  <td className="num">
                    {s.min_pass != null ? (
                      <span className="code-chip">p{s.min_pass}{s.min_queue_pos != null ? ` #${s.min_queue_pos}` : ''}</span>
                    ) : '—'}
                  </td>
                  <td className="num">
                    <span className={`badge ${s.shards_complete > 0 ? 'badge-green' : 'badge-gray'}`}>{num.format(s.shards_complete || 0)}</span>
                    {' / '}
                    <span className={`badge ${s.shards_started > 0 ? 'badge-blue' : 'badge-gray'}`}>{num.format(s.shards_started || 0)}</span>
                    {' / '}
                    <strong>{num.format(s.shards_planned || 0)}</strong>
                    {(s.shards_failed || 0) > 0 && <> <span className="badge badge-red">{s.shards_failed} fail</span></>}
                  </td>
                  <td className="num">
                    {s.graded_teachers ?? 0} / {s.teachers} / {s.planned_teachers}
                  </td>
                  <td className="num">
                    <strong>{num.format(s.rows_written)}</strong>
                    {s.tasks_planned > 0 && <span className="muted"> / {num.format(s.tasks_planned)}</span>}
                  </td>
                  <td className="num">
                    {s.rows_written > 0 ? (
                      <>
                        <span className="badge badge-green">{num.format(s.passed_rows || 0)}</span>{' '}
                        <span className="badge badge-red">{num.format(s.failed_rows || 0)}</span>{' '}
                        <span className="badge badge-gray">{num.format(s.ungraded_rows || 0)}</span>
                      </>
                    ) : <span className="muted">—</span>}
                  </td>
                  <td className="num">{s.pass_rate != null ? <strong>{pct(s.pass_rate)}</strong> : '—'}</td>
                  <td className="num">{s.rows_written > 0 ? pct(s.length_stop_rate) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

function TaskBrowserPage({ params, navigate }) {
  const q = params.get('q') || '';
  const teacher = params.get('teacher') || 'all';
  const source = params.get('source') || 'all';
  const mode = params.get('mode') || 'all';
  const passFail = params.get('pass_fail') || 'all';
  const lengthStop = params.get('length_stop') || 'all';
  const sort = params.get('sort') || 'teachers';
  const order = params.get('order') || 'desc';
  const page = Math.max(1, Number(params.get('page')) || 1);
  const limit = 50;

  const [searchInput, setSearchInput] = useState(q);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => { setSearchInput(q); }, [q]);

  useEffect(() => {
    const ctrl = new AbortController();
    setError(null);
    apiGet(
      'tasks',
      { q, teacher, source, mode, pass_fail: passFail, length_stop: lengthStop, sort, order, offset: (page - 1) * limit, limit },
      ctrl.signal
    )
      .then(setData)
      .catch((err) => { if (!ctrl.signal.aborted) setError(err.message); });
    return () => ctrl.abort();
  }, [q, teacher, source, mode, passFail, lengthStop, sort, order, page]);

  const totalPages = data ? Math.max(1, Math.ceil(data.total_tasks / limit)) : 1;

  return (
    <div className="card">
      <div className="card-header">
        <h2>Tasks &amp; Rollouts {data ? `(${num.format(data.total_tasks)} matching tasks)` : ''}</h2>
        <form
          className="filter-bar"
          style={{ marginBottom: 0 }}
          onSubmit={(e) => {
            e.preventDefault();
            navigate({ view: 'tasks', q: searchInput.trim() }, ['page']);
          }}
        >
          <input
            type="search"
            placeholder="Search by task ID or source…"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
          />
          <button type="submit" className="nav-btn active">Search</button>
          {q && <button type="button" className="nav-btn" onClick={() => navigate({ view: 'tasks' }, ['q', 'page'])}>Clear</button>}
        </form>
      </div>

      <div className="filter-bar">
        <label>
          Teacher:
          <select value={teacher} onChange={(e) => navigate({ view: 'tasks', teacher: e.target.value }, ['page'])}>
            <option value="all">All teachers</option>
            {data?.facets?.teachers?.map((t) => (
              <option key={t.teacher} value={t.teacher}>{t.display_name} ({num.format(t.count)})</option>
            ))}
          </select>
        </label>
        <label>
          Source:
          <select value={source} onChange={(e) => navigate({ view: 'tasks', source: e.target.value }, ['page'])} style={{ maxWidth: 260 }}>
            <option value="all">All sources</option>
            {data?.facets?.sources?.map((s) => (
              <option key={s.source} value={s.source}>{s.source} ({num.format(s.count)})</option>
            ))}
          </select>
        </label>
        <label>
          Mode:
          <select value={mode} onChange={(e) => navigate({ view: 'tasks', mode: e.target.value }, ['page'])}>
            <option value="all">All modes</option>
            <option value="chat">Non-agentic (chat)</option>
            <option value="agentic">Agentic (pi / opencode)</option>
          </select>
        </label>
        <label>
          Pass/Fail:
          <select value={passFail} onChange={(e) => navigate({ view: 'tasks', pass_fail: e.target.value }, ['page'])}>
            <option value="all">All</option>
            <option value="pass">Pass</option>
            <option value="fail">Fail / Error</option>
            <option value="ungraded">Ungraded</option>
            <option value="error">Error only</option>
          </select>
        </label>
        <label>
          Length stop:
          <select value={lengthStop} onChange={(e) => navigate({ view: 'tasks', length_stop: e.target.value }, ['page'])}>
            <option value="all">All</option>
            <option value="yes">Length stop only</option>
            <option value="no">No length stop</option>
          </select>
        </label>
        <label>
          Sort:
          <select value={sort} onChange={(e) => navigate({ view: 'tasks', sort: e.target.value }, ['page'])}>
            <option value="teachers">Teachers covered</option>
            <option value="completion_tokens">Avg completion tokens</option>
            <option value="turns">Max turns</option>
            <option value="length_stops">Length stops</option>
            <option value="task_id">Task ID</option>
            <option value="source">Source</option>
          </select>
        </label>
      </div>

      {error && <div className="error-banner">{error}</div>}
      {!data && !error && <p className="muted">Loading tasks…</p>}

      {data && (
        <>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Task ID</th>
                  <th>Source</th>
                  <th>Mode / Harness</th>
                  <th className="num">Teachers</th>
                  <th className="num">Avg comp tok</th>
                  <th className="num">Max turns</th>
                  <th className="num">Length stops</th>
                  <th className="num">Grade</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((row) => (
                  <tr
                    key={row.pool_task_key}
                    className="clickable"
                    onClick={() => navigate({ view: 'task', task: row.pool_task_key })}
                  >
                    <td>
                      <span className="code-chip">{row.task_id}</span>
                    </td>
                    <td>{row.source}</td>
                    <td>
                      {row.harnesses.map((h) => (
                        <span key={h} className={`badge ${h === 'chat' ? 'badge-blue' : 'badge-purple'}`} style={{ marginRight: 4 }}>
                          {h}
                        </span>
                      ))}
                    </td>
                    <td className="num"><strong>{row.teacher_count}</strong></td>
                    <td className="num">{num.format(Math.round(row.avg_completion_tokens))}</td>
                    <td className="num">{row.max_turns}</td>
                    <td className="num">
                      {row.length_stops > 0 ? <span className="badge badge-amber">{row.length_stops}</span> : '0'}
                    </td>
                    <td className="num">
                      {row.graded_count > 0
                        ? `${row.passed_count}/${row.graded_count}`
                        : row.error_count > 0
                          ? <span className="badge badge-red">{row.error_count} err</span>
                          : <span className="muted">ungraded</span>}
                    </td>
                  </tr>
                ))}
                {data.rows.length === 0 && (
                  <tr>
                    <td colSpan={8} className="muted" style={{ textAlign: 'center', padding: 24 }}>
                      No matching tasks found.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <div className="pager">
            <span>Page {page} of {num.format(totalPages)} ({num.format(data.total_tasks)} tasks)</span>
            <div style={{ display: 'flex', gap: 6 }}>
              <button className="nav-btn" disabled={page <= 1} onClick={() => navigate({ view: 'tasks', page: page - 1 })}>
                ← Prev
              </button>
              <button className="nav-btn" disabled={page >= totalPages} onClick={() => navigate({ view: 'tasks', page: page + 1 })}>
                Next →
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function TaskDetailPage({ params, navigate }) {
  const taskKey = params.get('task') || '';
  const layout = params.get('layout') || 'tabs';
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [activeIdx, setActiveIdx] = useState(0);
  const [rawPrompt, setRawPrompt] = useState(false);
  const [promptCollapsed, setPromptCollapsed] = useState(false);

  useEffect(() => {
    if (!taskKey) return;
    const ctrl = new AbortController();
    setData(null);
    setError(null);
    setActiveIdx(0);
    setPromptCollapsed(false);
    apiGet('task', { task: taskKey }, ctrl.signal)
      .then((d) => {
        setData(d);
        if (d?.prompt && d.prompt.length > AUTO_COLLAPSE_CHARS) setPromptCollapsed(true);
      })
      .catch((err) => { if (!ctrl.signal.aborted) setError(err.message); });
    return () => ctrl.abort();
  }, [taskKey]);

  if (!taskKey) return <div className="card">No task selected.</div>;
  if (error) return <div className="error-banner">{error}</div>;
  if (!data) return <div className="card">Loading task rollouts from S3…</div>;

  const activeRollout = data.rollouts[activeIdx] || data.rollouts[0];

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <button className="nav-btn" onClick={() => navigate({ view: 'tasks' }, ['task', 'layout'])} style={{ marginRight: 10 }}>
              ← Back to tasks
            </button>
            <strong className="code-chip" style={{ fontSize: 13 }}>{data.task_id}</strong>{' '}
            <span className="badge badge-blue">{data.source}</span>{' '}
            {data.task_license && <span className="badge badge-gray">{data.task_license}</span>}
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              className={`nav-btn ${layout === 'tabs' ? 'active' : ''}`}
              onClick={() => navigate({ view: 'task', task: taskKey, layout: 'tabs' })}
            >
              Tabs ({data.rollouts.length})
            </button>
            <button
              className={`nav-btn ${layout === 'side' ? 'active' : ''}`}
              onClick={() => navigate({ view: 'task', task: taskKey, layout: 'side' })}
            >
              Side-by-side
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
          <span style={{ fontWeight: 600, fontSize: 13 }}>
            Task Prompt {data.prompt ? <span className="muted" style={{ fontWeight: 400 }}>({num.format(data.prompt.length)} chars)</span> : null}
          </span>
          {data.prompt && data.prompt.length > 1200 && (
            <button type="button" className="raw-toggle" style={{ marginLeft: 'auto' }} onClick={() => setPromptCollapsed((c) => !c)}>
              {promptCollapsed ? 'Expand full prompt' : 'Collapse prompt'}
            </button>
          )}
          <button
            type="button"
            className={`raw-toggle ${rawPrompt ? 'active' : ''}`}
            style={{ marginLeft: data.prompt && data.prompt.length > 1200 ? 0 : 'auto' }}
            onClick={() => setRawPrompt((r) => !r)}
          >
            {rawPrompt ? 'Markdown' : 'Raw'}
          </button>
        </div>
        <div className={`prompt-box ${promptCollapsed ? 'prompt-collapsed' : ''}`}>
          {data.prompt
            ? <MarkdownView text={data.prompt} raw={rawPrompt} />
            : <span className="muted">(No user prompt message recorded)</span>}
        </div>
      </div>

      {layout === 'tabs' ? (
        <>
          <div className="teacher-tabs">
            {data.rollouts.map((r, i) => (
              <button
                key={`${r.teacher}-${r.mode}-${i}`}
                className={`teacher-tab ${i === activeIdx ? 'active' : ''}`}
                onClick={() => setActiveIdx(i)}
              >
                <span>{r.display_name}</span>
                <span className="badge badge-gray">{r.harness}</span>
                <PassBadge status={r.pass_status} grade={r.grade} />
                {r.is_length_stop && <span className="badge badge-amber">length</span>}
                <span className="muted">{r.completion_tokens != null ? `${num.format(r.completion_tokens)} tok` : ''}</span>
              </button>
            ))}
          </div>
          {activeRollout && <RolloutPanel rollout={activeRollout} />}
        </>
      ) : (
        <div className="side-by-side">
          {data.rollouts.map((r, i) => (
            <RolloutPanel key={`${r.teacher}-${r.mode}-${i}`} rollout={r} />
          ))}
        </div>
      )}
    </>
  );
}

function App() {
  const [params, navigate] = useQueryParams();
  const view = params.get('view') || (params.get('task') ? 'task' : 'overview');
  const [health, setHealth] = useState(null);
  const [refreshing, setRefreshing] = useState(false);

  const loadHealth = () => {
    apiGet('health').then(setHealth).catch(() => {});
  };

  useEffect(() => {
    loadHealth();
    const id = setInterval(loadHealth, 30000);
    return () => clearInterval(id);
  }, []);

  const triggerRefresh = async () => {
    setRefreshing(true);
    try {
      await apiPost('refresh');
      setTimeout(loadHealth, 2500);
    } finally {
      setTimeout(() => setRefreshing(false), 2500);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-brand">
          <h1 onClick={() => navigate({ view: 'overview' }, ['task', 'page'])}>Hublot #155 — Seed-Task Rollouts</h1>
          <nav className="topbar-nav">
            <button
              className={`nav-btn ${view === 'overview' ? 'active' : ''}`}
              onClick={() => navigate({ view: 'overview' }, ['task', 'page'])}
            >
              Overview
            </button>
            <button
              className={`nav-btn ${view === 'matrix' ? 'active' : ''}`}
              onClick={() => navigate({ view: 'matrix' }, ['task', 'page'])}
            >
              Teacher Matrix
            </button>
            <button
              className={`nav-btn ${view === 'tasks' ? 'active' : ''}`}
              onClick={() => navigate({ view: 'tasks' }, ['task'])}
            >
              Tasks &amp; Rollouts
            </button>
          </nav>
        </div>

        <div className="topbar-status">
          {health && (
            <>
              <span>{num.format(health.total_rollouts)} rollouts · {num.format(health.unique_tasks)} tasks</span>
              <span>
                {health.refresh?.indexing
                  ? 'Indexing S3…'
                  : health.refresh?.last_refresh_at
                    ? `Updated ${health.refresh.last_refresh_at.replace('T', ' ').slice(0, 19)} UTC`
                    : 'Waiting for initial index…'}
              </span>
            </>
          )}
          <button className="nav-btn" disabled={refreshing || health?.refresh?.indexing} onClick={triggerRefresh}>
            {refreshing || health?.refresh?.indexing ? 'Refreshing…' : 'Refresh S3'}
          </button>
        </div>
      </header>

      {view === 'overview' && <OverviewPage params={params} navigate={navigate} />}
      {view === 'matrix' && <TeacherMatrixView apiGet={apiGet} navigate={navigate} />}
      {view === 'tasks' && <TaskBrowserPage params={params} navigate={navigate} />}
      {view === 'task' && <TaskDetailPage params={params} navigate={navigate} />}
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
