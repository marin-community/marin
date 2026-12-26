import { useMemo, useState } from 'react';
import AnsiToHtml from 'ansi-to-html';
import hljs from 'highlight.js/lib/common';

const CHUNK_CHARS = 25_000;

const ansiConverter = new AnsiToHtml({
  fg: '#1e293b',
  bg: 'transparent',
  newline: false,
  escapeXML: true, // Sanitize HTML entities; never execute raw HTML/scripts.
});

const ANSI_RE = /\x1b\[[0-9;]*[A-Za-z]/;

const EXT_TO_LANG = {
  py: 'python',
  sh: 'bash',
  bash: 'bash',
  zsh: 'bash',
  js: 'javascript',
  mjs: 'javascript',
  cjs: 'javascript',
  jsx: 'javascript',
  ts: 'typescript',
  tsx: 'typescript',
  json: 'json',
  yaml: 'yaml',
  yml: 'yaml',
  toml: 'ini',
  sql: 'sql',
  c: 'c',
  h: 'c',
  cpp: 'cpp',
  cc: 'cpp',
  hpp: 'cpp',
  rs: 'rust',
  go: 'go',
  java: 'java',
  rb: 'ruby',
  php: 'php',
  html: 'xml',
  xml: 'xml',
  css: 'css',
  md: 'markdown',
  diff: 'diff',
  patch: 'diff',
};

const CODE_ARG_KEYS = new Set([
  'command',
  'cmd',
  'bash',
  'script',
  'code',
  'python',
  'content',
  'file_text',
  'new_string',
  'old_string',
  'newString',
  'oldString',
  'patch',
  'diff',
  'source',
  'query',
]);

function inferLang(toolName, argKey, obj) {
  const pathVal = obj?.path || obj?.file_path || obj?.filePath || obj?.filename || '';
  if (typeof pathVal === 'string' && pathVal.includes('.')) {
    const ext = pathVal.split('.').pop().toLowerCase();
    if (EXT_TO_LANG[ext]) return EXT_TO_LANG[ext];
  }
  const keyLow = (argKey || '').toLowerCase();
  const toolLow = (toolName || '').toLowerCase();
  if (keyLow === 'command' || keyLow === 'cmd' || keyLow === 'bash' || toolLow.includes('bash') || toolLow.includes('shell')) {
    return 'bash';
  }
  if (keyLow === 'python' || toolLow.includes('python') || toolLow.includes('py')) {
    return 'python';
  }
  if (keyLow === 'sql' || keyLow === 'query' || toolLow.includes('sql')) {
    return 'sql';
  }
  if (keyLow === 'patch' || keyLow === 'diff') return 'diff';
  return 'plaintext';
}

function highlightCode(text, lang) {
  if (!text) return '';
  try {
    if (lang && lang !== 'plaintext' && hljs.getLanguage(lang)) {
      return hljs.highlight(text, { language: lang, ignoreIllegals: true }).value;
    }
    return hljs.highlightAuto(text).value;
  } catch {
    return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }
}

function HighlightedPre({ code, lang, label, className = '' }) {
  const html = useMemo(() => highlightCode(code, lang), [code, lang]);
  return (
    <div className={`tool-code-wrap ${className}`}>
      {label && (
        <div className="tool-code-label">
          <span>{label}</span>
          {lang && lang !== 'plaintext' && <span className="tool-lang-chip">{lang}</span>}
        </div>
      )}
      <pre className="tool-code-pre">
        <code className="hljs" dangerouslySetInnerHTML={{ __html: html }} />
      </pre>
    </div>
  );
}

export function ToolCallView({ call }) {
  const parsed = useMemo(() => {
    const raw = call.arguments || '';
    if (!raw.trim()) return { ok: false, raw: '{}' };
    try {
      const obj = JSON.parse(raw);
      if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
        const codeBlocks = [];
        const rest = {};
        for (const [k, v] of Object.entries(obj)) {
          if (typeof v === 'string' && (CODE_ARG_KEYS.has(k) || (v.includes('\n') && v.length > 60))) {
            codeBlocks.push({ key: k, value: v, lang: inferLang(call.name, k, obj) });
          } else {
            rest[k] = v;
          }
        }
        return { ok: true, obj, codeBlocks, rest, pretty: JSON.stringify(obj, null, 2) };
      }
      return { ok: true, obj, codeBlocks: [], rest: null, pretty: JSON.stringify(obj, null, 2) };
    } catch {
      return { ok: false, raw };
    }
  }, [call.arguments, call.name]);

  return (
    <details className="tool-call-details" open>
      <summary>
        <span className="tool-name-chip">{call.name}</span>
        {call.id && <span className="code-chip">{call.id}</span>}
      </summary>
      <div className="tool-call-body">
        {parsed.ok ? (
          <>
            {parsed.codeBlocks.map((cb, idx) => (
              <HighlightedPre key={idx} code={cb.value} lang={cb.lang} label={cb.key} />
            ))}
            {parsed.codeBlocks.length > 0 ? (
              Object.keys(parsed.rest || {}).length > 0 && (
                <HighlightedPre
                  code={JSON.stringify(parsed.rest, null, 2)}
                  lang="json"
                  label="arguments (other)"
                />
              )
            ) : (
              <HighlightedPre code={parsed.pretty} lang="json" label="arguments (json)" />
            )}
          </>
        ) : (
          <HighlightedPre code={parsed.raw} lang="json" label="arguments (raw)" />
        )}
      </div>
    </details>
  );
}

function AnsiPre({ text, className = '' }) {
  const full = text || '';
  const [shown, setShown] = useState(CHUNK_CHARS);
  const visible = full.length > shown ? full.slice(0, shown) : full;
  const remaining = full.length - visible.length;
  const hasAnsi = ANSI_RE.test(visible);
  const html = useMemo(() => (hasAnsi ? ansiConverter.toHtml(visible) : null), [visible, hasAnsi]);
  return (
    <div>
      {hasAnsi ? (
        <pre className={`tool-out-pre ${className}`} dangerouslySetInnerHTML={{ __html: html }} />
      ) : (
        <pre className={`tool-out-pre ${className}`}>{visible}</pre>
      )}
      {remaining > 0 && (
        <div style={{ marginTop: 6, display: 'flex', gap: 6, alignItems: 'center' }}>
          <button type="button" className="raw-toggle" onClick={() => setShown((s) => s + CHUNK_CHARS)}>
            Show next {Math.min(remaining, CHUNK_CHARS).toLocaleString()} chars ({remaining.toLocaleString()} remaining)
          </button>
          <button type="button" className="raw-toggle" onClick={() => setShown(full.length)}>
            Show all
          </button>
        </div>
      )}
    </div>
  );
}

export function ToolResponseView({ content, raw = false }) {
  const text = content || '';

  const structured = useMemo(() => {
    if (raw || !text) return null;
    const trimmed = text.trim();

    // 1. JSON tool response (possibly structured shell/exec result with stdout/stderr/exit_code)
    if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
      try {
        const obj = JSON.parse(trimmed);
        if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
          const hasShellFields =
            'stdout' in obj || 'stderr' in obj || 'exit_code' in obj || 'returncode' in obj || 'exitCode' in obj;
          if (hasShellFields) {
            return {
              kind: 'shell_json',
              exitCode: obj.exit_code ?? obj.returncode ?? obj.exitCode ?? null,
              stdout: typeof obj.stdout === 'string' ? obj.stdout : '',
              stderr: typeof obj.stderr === 'string' ? obj.stderr : '',
              extra: Object.fromEntries(
                Object.entries(obj).filter(
                  ([k]) => !['stdout', 'stderr', 'exit_code', 'returncode', 'exitCode'].includes(k)
                )
              ),
            };
          }
        }
        return { kind: 'json', pretty: JSON.stringify(obj, null, 2) };
      } catch {
        // Not valid JSON; fall through.
      }
    }

    // 2. OpenCode file read format: <path>...</path>\n<type>file</type>\n<content>...</content>
    const pathMatch = trimmed.match(/^<path>([^<\n]+)<\/path>[\s\S]*?<content>\n?([\s\S]*?)<\/content>/);
    if (pathMatch) {
      const filePath = pathMatch[1].trim();
      const body = pathMatch[2];
      const ext = filePath.includes('.') ? filePath.split('.').pop().toLowerCase() : '';
      return { kind: 'file_read', filePath, body, lang: EXT_TO_LANG[ext] || 'plaintext' };
    }

    // 3. Plain terminal output with optional exit code and/or explicit stderr section
    const exitMatch = trimmed.match(/(?:^|\n)(?:Exit code|exit_code|Return code|Process exited with code):\s*(-?\d+)\b/i);
    const stderrSplit = text.match(/^([\s\S]*?)(?:\n|^)(?:STDERR|stderr):\s*\n([\s\S]+)$/);
    return {
      kind: 'terminal',
      exitCode: exitMatch ? Number(exitMatch[1]) : null,
      stdout: stderrSplit ? stderrSplit[1].trimEnd() : text,
      stderr: stderrSplit ? stderrSplit[2] : '',
    };
  }, [text, raw]);

  if (!text) return <span className="muted">(empty tool response)</span>;
  if (raw || !structured) {
    return <pre className="tool-out-pre">{text}</pre>;
  }

  if (structured.kind === 'shell_json') {
    const ec = structured.exitCode;
    return (
      <div className="tool-resp-stack">
        {ec !== null && (
          <div className="tool-exit-row">
            <span className={`badge ${Number(ec) === 0 ? 'badge-green' : 'badge-red'}`}>exit {ec}</span>
          </div>
        )}
        {structured.stdout && (
          <div>
            <div className="tool-code-label"><span>stdout</span></div>
            <AnsiPre text={structured.stdout} />
          </div>
        )}
        {structured.stderr && (
          <div>
            <div className="tool-code-label tool-stderr-label"><span>stderr</span></div>
            <AnsiPre text={structured.stderr} className="tool-stderr-pre" />
          </div>
        )}
        {Object.keys(structured.extra).length > 0 && (
          <HighlightedPre code={JSON.stringify(structured.extra, null, 2)} lang="json" label="metadata" />
        )}
      </div>
    );
  }

  if (structured.kind === 'json') {
    return <HighlightedPre code={structured.pretty} lang="json" label="response (json)" />;
  }

  if (structured.kind === 'file_read') {
    return <HighlightedPre code={structured.body} lang={structured.lang} label={structured.filePath} />;
  }

  return (
    <div className="tool-resp-stack">
      {structured.exitCode !== null && (
        <div className="tool-exit-row">
          <span className={`badge ${structured.exitCode === 0 ? 'badge-green' : 'badge-red'}`}>
            exit {structured.exitCode}
          </span>
        </div>
      )}
      {structured.stdout && <AnsiPre text={structured.stdout} />}
      {structured.stderr && (
        <div>
          <div className="tool-code-label tool-stderr-label"><span>stderr</span></div>
          <AnsiPre text={structured.stderr} className="tool-stderr-pre" />
        </div>
      )}
    </div>
  );
}
