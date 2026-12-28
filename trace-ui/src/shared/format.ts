import type { SourceLocation } from "./types";

const ACTION_LABELS: Record<string, string> = {
  click: "Click",
  double_click: "Double click",
  right_click: "Right click",
  move: "Move cursor",
  drag: "Drag",
  scroll: "Scroll",
  type_text: "Type text",
  press: "Press key",
  wait: "Wait",
  wait_for: "Wait for",
  see: "See",
  extract: "Extract",
  expect: "Expect",
  ground: "Ground",
  finish: "Finish",
  fail: "Fail",
};

const PY_KEYWORDS =
  /\b(async|await|def|class|return|from|import|as|with|if|elif|else|for|in|try|except|finally|raise|pass|True|False|None|and|or|not|assert)\b/g;

const HTML_ESCAPE_MAP: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function esc(s: unknown): string {
  return String(s ?? "").replace(/[&<>"']/g, (c) => HTML_ESCAPE_MAP[c] ?? c);
}

export function humanAction(kind: string | null | undefined): string {
  if (!kind) return "Action";
  if (ACTION_LABELS[kind]) return ACTION_LABELS[kind];
  const spaced = String(kind).replace(/[_-]+/g, " ").trim();
  return spaced ? spaced.charAt(0).toUpperCase() + spaced.slice(1) : "Action";
}

export function fmtMs(v: number | string | null | undefined): string {
  if (v == null || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  return n >= 1000 ? `${(n / 1000).toFixed(2)}s` : `${Math.round(n)}ms`;
}

export function fmtInt(v: number | string | null | undefined): string {
  return Math.round(Number(v || 0)).toLocaleString();
}

export function fmtPct(part: number, total: number): string {
  if (!total || total <= 0) return "0%";
  const pct = (part / total) * 100;
  return pct >= 10 ? `${Math.round(pct)}%` : `${pct.toFixed(1)}%`;
}

export function fmtTimestamp(iso: string | null | undefined): string {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    return `${d.toISOString().replace("T", " ").slice(0, 19)} UTC`;
  } catch {
    return "";
  }
}

export function fmtShortTime(iso: string | null | undefined, mtimeSec?: number | null): string {
  const src = iso || (mtimeSec ? mtimeSec * 1000 : null);
  if (!src) return "—";
  try {
    const d = new Date(src);
    if (Number.isNaN(d.getTime())) return "—";
    return `${d.toISOString().replace("T", " ").slice(0, 16)} UTC`;
  } catch {
    return "—";
  }
}

export function shortSource(src: SourceLocation | null | undefined): string {
  if (!src || !src.file) return "";
  const parts = String(src.file).split(/[\\/]/);
  const base = parts[parts.length - 1] || src.file;
  return src.line ? `${base}:${src.line}` : base;
}

export function highlightPythonLine(rawLine: string | null | undefined): string {
  const line = String(rawLine ?? "");
  const hashIdx = line.indexOf("#");
  let code = line;
  let comment = "";
  if (hashIdx >= 0) {
    const prefix = line.slice(0, hashIdx);
    const singles = (prefix.match(/'/g) || []).length;
    const doubles = (prefix.match(/"/g) || []).length;
    if (singles % 2 === 0 && doubles % 2 === 0) {
      code = prefix;
      comment = line.slice(hashIdx);
    }
  }
  const tokens: string[] = [];
  const escaped = esc(code).replace(/(&quot;.*?&quot;|&#39;.*?&#39;)/g, (m) => {
    const idx = tokens.length;
    tokens.push(`<span class="code-str">${m}</span>`);
    return `__TOK_${idx}__`;
  });
  let hl = escaped.replace(PY_KEYWORDS, '<span class="code-kw">$1</span>');
  hl = hl.replace(/__TOK_(\d+)__/g, (_, i: string) => tokens[Number(i)] ?? "");
  if (comment) hl += `<span class="code-cmt">${esc(comment)}</span>`;
  return hl;
}
