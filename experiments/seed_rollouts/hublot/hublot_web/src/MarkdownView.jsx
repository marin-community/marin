import { useEffect, useMemo, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeHighlight from 'rehype-highlight';
import 'katex/dist/katex.min.css';
import 'highlight.js/styles/github.min.css';

const BARE_LATEX_CMD_RE =
  /\\(?:boxed|d?t?frac|sqrt|text|mathrm|mathbf|mathbb|mathcal|left|right|sum|prod|int|lim|cdot|times|div|pm|mp|leq?|geq?|neq|approx|equiv|sim|infty|rightarrow|Rightarrow|leftrightarrow|to|in|notin|subset|subseteq|cup|cap|forall|exists|partial|nabla|alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)\b/;

/** Read a balanced {...} group starting at index `pos` (pointing at '{'). Returns end index exclusive, or -1. */
function readBalancedBraces(str, pos) {
  if (str[pos] !== '{') return -1;
  let depth = 0;
  for (let i = pos; i < str.length; i++) {
    if (str[i] === '\\' && i + 1 < str.length) {
      i++;
      continue;
    }
    if (str[i] === '{') depth++;
    else if (str[i] === '}') {
      depth--;
      if (depth === 0) return i + 1;
    }
  }
  return -1;
}

/**
 * Detect undelimited LaTeX expressions (e.g. \boxed{2\cdot3^{2017}-2^{2018}}, \frac{a}{b}, \sqrt{x})
 * inside a plain-text segment (already outside code blocks and already outside $...$ / $$...$$)
 * and wrap them in $...$ so remark-math + KaTeX render them cleanly.
 */
export function wrapBareLatexInPlainText(text) {
  if (!text || !text.includes('\\') || !BARE_LATEX_CMD_RE.test(text)) return text;

  let out = '';
  let i = 0;
  const n = text.length;

  while (i < n) {
    const m = BARE_LATEX_CMD_RE.exec(text.slice(i));
    if (!m) {
      out += text.slice(i);
      break;
    }
    const start = i + m.index;
    // Expand slightly left if immediately preceded by a math token like digits/vars/sign/open-paren (e.g. "2\cdot 3" or "8\sqrt{17}")
    let exprStart = start;
    while (exprStart > i && /[0-9A-Za-z_^{}()+\-=]/.test(text[exprStart - 1])) {
      // Stop before a plain English word (>=2 letters followed by space wouldn't match here, but avoid eating words like "is\alpha")
      if (/[A-Za-z]{2}/.test(text.slice(Math.max(i, exprStart - 2), exprStart))) break;
      exprStart--;
    }

    out += text.slice(i, exprStart);

    // Scan forward from `start` through chained LaTeX commands, balanced {...}, [...], subscripts/superscripts, and math operators.
    let j = start;
    while (j < n) {
      const ch = text[j];
      if (ch === '\\') {
        j++;
        if (j < n && /[A-Za-z]/.test(text[j])) {
          while (j < n && /[A-Za-z]/.test(text[j])) j++;
        } else if (j < n) {
          j++; // escaped symbol like \, \; \! \{ \}
        }
        continue;
      }
      if (ch === '{') {
        const end = readBalancedBraces(text, j);
        if (end < 0) break;
        j = end;
        continue;
      }
      if (ch === '[') {
        const close = text.indexOf(']', j + 1);
        if (close > j && close - j < 32) {
          j = close + 1;
          continue;
        }
        break;
      }
      if (ch === '^' || ch === '_') {
        j++;
        if (j < n && text[j] === '{') {
          const end = readBalancedBraces(text, j);
          if (end > 0) j = end;
        } else if (j < n && /[0-9A-Za-z]/.test(text[j])) {
          j++;
        }
        continue;
      }
      if (/[0-9+\-*/=<>|().,]/.test(ch)) {
        // Don't consume trailing sentence punctuation (period/comma followed by space or end-of-line)
        if ((ch === '.' || ch === ',') && (j + 1 >= n || /\s/.test(text[j + 1]))) break;
        j++;
        continue;
      }
      if (ch === ' ') {
        // Only bridge a single space if followed by another LaTeX command or math operator/number
        const rest = text.slice(j + 1);
        if (/^(?:\\[A-Za-z]+|[+\-*/=<>^_]|[0-9]+(?:\^|_|\s*\\))/.test(rest)) {
          j++;
          continue;
        }
        break;
      }
      if (/[A-Za-z]/.test(ch)) {
        // Single math variable followed by math operator/subscript/superscript/command, not an English word
        if (j + 1 < n && /[A-Za-z]/.test(text[j + 1])) break;
        j++;
        continue;
      }
      break;
    }

    const expr = text.slice(exprStart, j).trim();
    if (expr) {
      out += `$${expr}$`;
    } else {
      out += text.slice(exprStart, j);
    }
    i = j;
  }

  return out;
}

/**
 * Convert \( ... \) and \[ ... \] LaTeX delimiters to $...$ and $$...$$,
 * and wrap bare LaTeX commands like \boxed{...}, while leaving fenced code blocks,
 * inline code spans, and already-delimited $...$/$$...$$ math untouched.
 */
export function preprocessMarkdownMath(text) {
  if (!text) return '';
  // Step 1: split out code blocks & inline code.
  const codeParts = text.split(/(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)/g);
  return codeParts
    .map((part, idx) => {
      if (idx % 2 === 1) return part; // code block or inline code
      // Step 2: convert \[...\] and \(...\) to $$...$$ and $...$
      let converted = part.replace(/\\\[([\s\S]*?)\\\]/g, (_m, inner) => `\n$$\n${inner.trim()}\n$$\n`);
      converted = converted.replace(/\\\(([\s\S]*?)\\\)/g, (_m, inner) => `$${inner.trim()}$`);
      // Step 3: split out already-delimited $$...$$ and $...$ math so we only wrap bare LaTeX outside them.
      const mathParts = converted.split(/(\$\$[\s\S]*?\$\$|\$(?!\s)[^$\n]+?(?<!\s)\$)/g);
      return mathParts
        .map((mp, j) => (j % 2 === 1 ? mp : wrapBareLatexInPlainText(mp)))
        .join('');
    })
    .join('');
}

const REMARK_PLUGINS = [remarkGfm, remarkMath];
const REHYPE_PLUGINS = [
  [rehypeKatex, { strict: false, throwOnError: false }],
  [rehypeHighlight, { detect: false, ignoreMissing: true }],
];

const CHUNK_THRESHOLD = 25000;
const CHUNK_TARGET = 12000;

/** Split a long markdown document into ~12k-char chunks at paragraph boundaries outside fenced code blocks. */
function splitMarkdownChunks(text) {
  if (!text || text.length <= CHUNK_THRESHOLD) return [text || ''];
  const lines = text.split('\n');
  const chunks = [];
  let buf = [];
  let bufLen = 0;
  let inFence = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (/^\s*(```|~~~)/.test(line)) inFence = !inFence;
    buf.push(line);
    bufLen += line.length + 1;
    if (!inFence && bufLen >= CHUNK_TARGET && line.trim() === '') {
      chunks.push(buf.join('\n'));
      buf = [];
      bufLen = 0;
    }
  }
  if (buf.length) chunks.push(buf.join('\n'));
  return chunks;
}

export default function MarkdownView({ text, raw = false, className = '' }) {
  const chunks = useMemo(() => (raw ? [] : splitMarkdownChunks(text)), [text, raw]);
  const [visibleCount, setVisibleCount] = useState(2);
  const sentinelRef = useRef(null);

  useEffect(() => {
    setVisibleCount(2);
  }, [text, raw]);

  // Progressively mount remaining chunks via idle ticks and IntersectionObserver so very long
  // messages (up to 1,000,000 chars) render fully expanded without freezing the UI thread.
  useEffect(() => {
    if (raw || visibleCount >= chunks.length) return undefined;
    const step = () => setVisibleCount((n) => Math.min(chunks.length, n + 2));
    const timer = setTimeout(step, 30);
    let observer;
    if (sentinelRef.current && typeof IntersectionObserver !== 'undefined') {
      observer = new IntersectionObserver(
        (entries) => {
          if (entries.some((e) => e.isIntersecting)) step();
        },
        { rootMargin: '600px' }
      );
      observer.observe(sentinelRef.current);
    }
    return () => {
      clearTimeout(timer);
      if (observer) observer.disconnect();
    };
  }, [raw, visibleCount, chunks.length]);

  if (!text) return null;
  if (raw) {
    return <pre className={`msg-pre ${className}`}>{text}</pre>;
  }

  if (chunks.length === 1) {
    const normalized = preprocessMarkdownMath(chunks[0]);
    return (
      <div className={`md-body ${className}`}>
        <ReactMarkdown remarkPlugins={REMARK_PLUGINS} rehypePlugins={REHYPE_PLUGINS}>
          {normalized}
        </ReactMarkdown>
      </div>
    );
  }

  const shown = chunks.slice(0, visibleCount);
  return (
    <div className={`md-body ${className}`}>
      {shown.map((chunk, idx) => (
        <ReactMarkdown key={idx} remarkPlugins={REMARK_PLUGINS} rehypePlugins={REHYPE_PLUGINS}>
          {preprocessMarkdownMath(chunk)}
        </ReactMarkdown>
      ))}
      {visibleCount < chunks.length && (
        <div ref={sentinelRef} className="muted" style={{ fontSize: 12, padding: '6px 0' }}>
          Rendering remaining {chunks.length - visibleCount} sections…
        </div>
      )}
    </div>
  );
}
