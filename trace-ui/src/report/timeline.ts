import { esc, fmtInt, fmtMs, humanAction, shortSource } from "../shared/format";
import type { TraceEvent } from "../shared/types";
import { store } from "./state";

interface IndexedEvent {
  ev: TraceEvent;
  idx: number;
}

function stepParamPreview(ev: TraceEvent): string {
  const args = ev.action_args || {};
  if (typeof args.text === "string" && args.text.length > 0) {
    const shown = args.text.length > 28 ? `${args.text.slice(0, 27)}…` : args.text;
    return `"${shown}"`;
  }
  if (typeof args.keys === "string" && args.keys.length > 0) return args.keys;
  if (Array.isArray(args.keys) && args.keys.length > 0) return args.keys.join("+");
  if (typeof args.delta_y === "number" && args.delta_y !== 0) return `Δy ${args.delta_y}`;
  return "";
}

function buildStepRowHtml(ev: TraceEvent, idx: number, isStandalone: boolean): string {
  const active = idx === store.currentIdx ? " active" : "";
  const fail = ev.succeeded ? "" : " fail";
  const t = ev.timings;
  const durMs = t?.total_ms ? t.total_ms : ev.latency_ms;
  const param = stepParamPreview(ev);
  const descText = ev.target || ev.reasoning || "(no target)";
  const descHtml = param
    ? `<span class="step-param mono">${esc(param)}</span> · ${esc(descText)}`
    : esc(descText);

  const metaParts: string[] = [];
  if (isStandalone && ev.api) metaParts.push(`<span class="mono">${esc(ev.api)}</span>`);
  if (isStandalone && ev.source) {
    metaParts.push(`<span class="mono">${esc(shortSource(ev.source))}</span>`);
  }
  if (ev.usage) {
    metaParts.push(`${fmtInt(ev.usage.input_tokens + ev.usage.output_tokens)} tok`);
  } else if (ev.batch && ev.batch.index > 0) {
    metaParts.push("queued · 0ms plan");
  }
  if (ev.planner_grounder_delta_px != null) {
    const d = Number(ev.planner_grounder_delta_px);
    metaParts.push(
      d >= 15 ? `<span class="warn-text">Δ ${d.toFixed(1)}px</span>` : `Δ ${d.toFixed(1)}px`,
    );
  }
  if (!ev.succeeded) metaParts.push('<span class="fail-text">Failed</span>');
  else if (ev.verified === false) metaParts.push('<span class="fail-text">Verify fail</span>');

  const batchBadge = ev.batch
    ? `<span class="batch-pill" title="Planned together (${ev.batch.index + 1} of ${ev.batch.size})">${ev.batch.index + 1}/${ev.batch.size}</span>`
    : "";
  const rowTitle = `#${ev.step} ${humanAction(ev.kind)}${ev.batch ? ` [Batch ${ev.batch.index + 1}/${ev.batch.size}]` : ""}${param ? ` · ${param}` : ""} · ${fmtMs(durMs)}`;

  return `
    <div class="step-item${active}${fail}" id="step-row-${idx}" data-idx="${idx}" title="${esc(rowTitle)}" role="option" aria-selected="${idx === store.currentIdx ? "true" : "false"}" tabindex="${idx === store.currentIdx ? "0" : "-1"}">
      <div class="step-top">
        <div class="step-id">
          <span class="step-index">${ev.step}</span>
          <span class="step-kind">${esc(humanAction(ev.kind))}</span>
          ${batchBadge}
        </div>
        <span class="step-dur">${fmtMs(durMs)}</span>
      </div>
      <div class="step-desc">${descHtml}</div>
      ${metaParts.length ? `<div class="step-foot">${metaParts.join(" · ")}</div>` : ""}
    </div>
  `;
}

function renderGroupedStepsHtml(items: IndexedEvent[], isStandalone: boolean): string {
  const blocks: Array<{ batchId: string | null; items: IndexedEvent[] }> = [];
  for (const it of items) {
    const bid = it.ev.batch?.id ?? null;
    const prev = blocks.length ? blocks[blocks.length - 1] : null;
    if (bid && prev && prev.batchId === bid) prev.items.push(it);
    else blocks.push({ batchId: bid, items: [it] });
  }
  return blocks
    .map((b) => {
      if (!b.batchId) {
        return b.items.map((it) => buildStepRowHtml(it.ev, it.idx, isStandalone)).join("");
      }
      const plannedSize = b.items[0].ev.batch?.size || b.items.length;
      const execCount = b.items.length;
      const label =
        execCount < plannedSize
          ? `Action Sequence · ${execCount}/${plannedSize} executed`
          : `Action Sequence · ${plannedSize} actions`;
      const batchMs = b.items.reduce((acc, it) => {
        const t = it.ev.timings;
        return acc + Number(t?.total_ms ? t.total_ms : it.ev.latency_ms || 0);
      }, 0);
      const inner = b.items.map((it) => buildStepRowHtml(it.ev, it.idx, isStandalone)).join("");
      return `
      <div class="batch-cluster">
        <div class="batch-cluster-head">
          <span>${label}</span>
          <span class="tnum">${fmtMs(batchMs)}</span>
        </div>
        ${inner}
      </div>
    `;
    })
    .join("");
}

export function toggleCallGroup(gIdx: number): void {
  const grp = document.getElementById(`call-group-${gIdx}`);
  if (!grp) return;
  const collapsed = grp.classList.toggle("collapsed");
  const hdr = grp.querySelector(".call-header");
  if (hdr) hdr.setAttribute("aria-expanded", collapsed ? "false" : "true");
}

export function buildTimelineDOM(onSelectStep: (idx: number) => void): void {
  const events = store.report.events || [];
  const countEl = document.getElementById("timelineCount");
  if (countEl) countEl.textContent = String(events.length);
  const list = document.getElementById("timelineList");
  if (!list) return;

  if (!events.length) {
    list.innerHTML =
      '<div class="empty-state" style="margin-top:24px"><span class="metric-sub">No events recorded.</span></div>';
    return;
  }

  const groups: Array<{ invocation_id: string | null; items: IndexedEvent[] }> = [];
  for (let i = 0; i < events.length; i++) {
    const ev = events[i];
    const inv = ev.invocation_id ?? null;
    const prev = groups.length ? groups[groups.length - 1] : null;
    if (inv && prev && prev.invocation_id === inv) prev.items.push({ ev, idx: i });
    else groups.push({ invocation_id: inv, items: [{ ev, idx: i }] });
  }

  const chevronSvg =
    '<svg class="call-chevron" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="4 6 8 10 12 6"/></svg>';

  list.innerHTML = groups
    .map((g, gIdx) => {
      const first = g.items[0].ev;
      const shouldNest = g.invocation_id && (first.api === "agent.act" || g.items.length > 1);
      if (!shouldNest) return renderGroupedStepsHtml(g.items, true);
      const groupMs = g.items.reduce((acc, it) => {
        const t = it.ev.timings;
        return acc + Number(t?.total_ms ? t.total_ms : it.ev.latency_ms || 0);
      }, 0);
      const stepLabel = g.items.length === 1 ? "1 step" : `${g.items.length} steps`;
      const loc = shortSource(first.source);
      const childrenHtml = renderGroupedStepsHtml(g.items, false);
      return `
      <div class="call-group" id="call-group-${gIdx}">
        <div class="call-header" data-group-idx="${gIdx}" role="button" tabindex="0" aria-expanded="true">
          <div class="call-head-top">
            <span class="call-head-left">${chevronSvg}<span class="call-api mono">${esc(first.api || "call")}</span></span>
            <span class="call-meta">${stepLabel} · ${fmtMs(groupMs)}</span>
          </div>
          ${first.goal ? `<div class="call-goal" title="${esc(first.goal)}">${esc(first.goal)}</div>` : ""}
          ${loc ? `<div class="call-loc mono">${esc(loc)}</div>` : ""}
        </div>
        <div class="call-children">${childrenHtml}</div>
      </div>
    `;
    })
    .join("");

  list.querySelectorAll<HTMLElement>(".call-header[data-group-idx]").forEach((hdr) => {
    const gIdx = Number(hdr.dataset.groupIdx);
    hdr.addEventListener("click", () => toggleCallGroup(gIdx));
    hdr.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleCallGroup(gIdx);
      }
    });
  });

  list.querySelectorAll<HTMLElement>(".step-item[data-idx]").forEach((row) => {
    const idx = Number(row.dataset.idx);
    row.addEventListener("click", () => onSelectStep(idx));
    row.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        onSelectStep(idx);
      }
    });
  });
}

export function updateActiveTimelineRow(prevIdx: number, nextIdx: number): void {
  if (prevIdx !== nextIdx) {
    const prevEl = document.getElementById(`step-row-${prevIdx}`);
    if (prevEl) {
      prevEl.classList.remove("active");
      prevEl.setAttribute("aria-selected", "false");
      prevEl.setAttribute("tabindex", "-1");
    }
  }
  const nextEl = document.getElementById(`step-row-${nextIdx}`);
  if (nextEl) {
    const parentGrp = nextEl.closest(".call-group");
    if (parentGrp?.classList.contains("collapsed")) {
      parentGrp.classList.remove("collapsed");
      const hdr = parentGrp.querySelector(".call-header");
      if (hdr) hdr.setAttribute("aria-expanded", "true");
    }
    nextEl.classList.add("active");
    nextEl.setAttribute("aria-selected", "true");
    nextEl.setAttribute("tabindex", "0");
    if (nextEl.scrollIntoView) nextEl.scrollIntoView({ block: "nearest" });
  }
}
