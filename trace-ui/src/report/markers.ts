import { esc, humanAction } from "../shared/format";
import type { NormalizedPoint, TraceEvent, ViewMode } from "../shared/types";
import { artifactUrl, store } from "./state";

export const PLANNER_RING_SVG =
  '<svg viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="8" cy="8" r="5.2" stroke="rgba(255,255,255,0.92)" stroke-width="3"/><circle cx="8" cy="8" r="5.2" stroke="var(--planner)" stroke-width="1.6" stroke-dasharray="3 2"/></svg>';

export function executedBeaconSvg(succeeded: boolean): string {
  const fill = succeeded ? "var(--beacon)" : "var(--danger)";
  const halo = succeeded ? "var(--beacon-halo)" : "var(--danger-halo)";
  const ring = succeeded ? "var(--beacon-ring)" : "var(--danger-ring)";
  return `
    <svg viewBox="0 0 26 26" fill="none" aria-hidden="true">
      <circle cx="13" cy="13" r="11.5" fill="${halo}" stroke="${ring}" stroke-width="1.25"/>
      <circle cx="13" cy="13.6" r="6.8" fill="rgba(0,0,0,0.20)"/>
      <circle cx="13" cy="13" r="6.6" fill="#FFFFFF"/>
      <circle cx="13" cy="13" r="4.8" fill="${fill}"/>
    </svg>`;
}

export interface StepArtifactUrls {
  raw: string;
  annotated: string;
  after: string;
}

export function getStepArtifacts(ev: TraceEvent | undefined): StepArtifactUrls {
  const arts = ev?.metadata?.artifacts ?? {};
  return {
    raw: arts.raw_screenshot ? artifactUrl(arts.raw_screenshot) : "",
    annotated: arts.annotated_screenshot ? artifactUrl(arts.annotated_screenshot) : "",
    after: arts.after_screenshot ? artifactUrl(arts.after_screenshot) : "",
  };
}

export function getBeforeSource(ev: TraceEvent | undefined): { url: string; isRaw: boolean } {
  const arts = getStepArtifacts(ev);
  if (arts.raw) return { url: arts.raw, isRaw: true };
  if (arts.annotated) return { url: arts.annotated, isRaw: false };
  return { url: "", isRaw: false };
}

export function resolveEffectiveView(ev: TraceEvent | undefined): ViewMode {
  const arts = getStepArtifacts(ev);
  const before = getBeforeSource(ev);
  const canBefore = Boolean(before.url);
  const canAfter = Boolean(arts.after);
  const canCompare = Boolean(before.url && canAfter);
  const pref = store.prefs.preferredTab || "before";
  if (pref === "compare" && canCompare) return "compare";
  if (pref === "after" && canAfter) return "after";
  if (pref === "before" && canBefore) return "before";
  return canBefore ? "before" : canAfter ? "after" : "before";
}

export function shouldShowLiveMarkers(ev: TraceEvent | undefined, isRaw: boolean): boolean {
  if (!ev || !(ev.point || ev.planner_point || ev.box)) return false;
  if (store.prefs.preferredMarkers !== null) return Boolean(store.prefs.preferredMarkers);
  return Boolean(isRaw);
}

export interface BatchSibling {
  ev: TraceEvent;
  idx: number;
}

export function getBatchSiblings(ev: TraceEvent | undefined): BatchSibling[] {
  if (!ev?.batch?.id) return [];
  const events = store.report.events || [];
  const res: BatchSibling[] = [];
  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (e.batch && e.batch.id === ev.batch.id) res.push({ ev: e, idx: i });
  }
  return res;
}

export function buildScreenSpaceMarkerLayer(
  ev: TraceEvent | undefined,
  includePulse: boolean,
): string {
  if (!ev) return "";
  const parts: string[] = [];

  if (ev.batch?.id) {
    const siblings = getBatchSiblings(ev);
    const located: Array<{ ev: TraceEvent; idx: number; pt: NormalizedPoint }> = [];
    for (const s of siblings) {
      const pt = s.ev.point || s.ev.planner_point;
      if (pt) located.push({ ev: s.ev, idx: s.idx, pt });
    }
    if (located.length >= 2) {
      const polyPts = located
        .map((item) => `${(item.pt.x * 100).toFixed(3)},${(item.pt.y * 100).toFixed(3)}`)
        .join(" ");
      parts.push(
        `<svg class="drift-svg" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><polyline points="${polyPts}" fill="none" stroke="rgba(255,255,255,0.82)" stroke-width="3" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/><polyline points="${polyPts}" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.72" vector-effect="non-scaling-stroke"/></svg>`,
      );
      for (const item of located) {
        const batch = item.ev.batch!;
        const seqNum = batch.index + 1;
        const isCur = item.idx === store.currentIdx;
        const failCls = item.ev.succeeded ? "" : " is-fail";
        const curCls = isCur ? " is-current" : "";
        const l = (item.pt.x * 100).toFixed(4);
        const t = (item.pt.y * 100).toFixed(4);
        const title = `Batch ${seqNum}/${batch.size}: ${humanAction(item.ev.kind)}${item.ev.target ? ` — ${item.ev.target}` : ""}`;
        parts.push(
          `<div class="pin-batch-seq${curCls}${failCls}" style="left:${l}%;top:${t}%" title="${esc(title)}">${seqNum}</div>`,
        );
      }
    }
  }

  if (ev.box) {
    const l = (ev.box.x1 * 100).toFixed(4);
    const t = (ev.box.y1 * 100).toFixed(4);
    const w = ((ev.box.x2 - ev.box.x1) * 100).toFixed(4);
    const h = ((ev.box.y2 - ev.box.y1) * 100).toFixed(4);
    parts.push(`<div class="pin-box" style="left:${l}%;top:${t}%;width:${w}%;height:${h}%"></div>`);
  }

  if (ev.planner_point && ev.point) {
    const x1 = (ev.planner_point.x * 100).toFixed(3);
    const y1 = (ev.planner_point.y * 100).toFixed(3);
    const x2 = (ev.point.x * 100).toFixed(3);
    const y2 = (ev.point.y * 100).toFixed(3);
    const tip =
      ev.planner_grounder_delta_px != null
        ? `<title>Drift Δ ${Number(ev.planner_grounder_delta_px).toFixed(1)} px</title>`
        : "";
    parts.push(
      `<svg class="drift-svg" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><g><line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="rgba(255,255,255,0.85)" stroke-width="2.4" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/><line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#5F6368" stroke-width="1.25" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>${tip}</g></svg>`,
    );
  }

  if (ev.planner_point) {
    const l = (ev.planner_point.x * 100).toFixed(4);
    const t = (ev.planner_point.y * 100).toFixed(4);
    parts.push(
      `<div class="pin-planner" style="left:${l}%;top:${t}%" title="Planner estimate">${PLANNER_RING_SVG}</div>`,
    );
  }

  if (ev.point) {
    const l = (ev.point.x * 100).toFixed(4);
    const t = (ev.point.y * 100).toFixed(4);
    const failCls = ev.succeeded ? "" : " is-fail";
    const ripple = includePulse
      ? `<span class="pin-ripple" data-pulse="${store.pulseSeq}"></span>`
      : "";
    parts.push(
      `<div class="pin-executed${failCls}" style="left:${l}%;top:${t}%" title="${ev.succeeded ? "Executed point" : "Failed point"}">${ripple}${executedBeaconSvg(ev.succeeded)}</div>`,
    );
  }

  return `<div class="marker-layer">${parts.join("")}</div>`;
}
