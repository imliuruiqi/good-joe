import { esc, fmtInt, fmtMs, fmtPct, fmtTimestamp } from "../shared/format";
import type { TraceSummary } from "../shared/types";
import { store } from "./state";

export function computeSummaryFallback(s: TraceSummary): TraceSummary {
  const inTok = Number(s.input_tokens || 0);
  const outTok = Number(s.output_tokens || 0);
  const thinkTok = Number(s.thoughts_tokens || 0);
  const imgTok = Number(s.image_tokens || 0);
  const txtTok = s.text_tokens != null ? Number(s.text_tokens) : Math.max(0, inTok - imgTok);
  const ansTok = s.answer_tokens != null ? Number(s.answer_tokens) : Math.max(0, outTok - thinkTok);
  const meanDrift = s.mean_drift_px;
  let driftStatus = s.drift_status;
  let driftRec = s.drift_recommendation;
  if (!driftStatus) {
    if (meanDrift == null) {
      driftStatus = "single_model";
      driftRec = "Single-Model";
    } else if (meanDrift < 15) {
      driftStatus = "accurate";
      driftRec = "Planner accurate — Single-Model viable";
    } else {
      driftStatus = "grounder_recommended";
      driftRec = "Grounder recommended";
    }
  }
  return {
    ...s,
    text_tokens: txtTok,
    answer_tokens: ansTok,
    drift_status: driftStatus,
    drift_recommendation: driftRec,
  };
}

export function renderKPIs(): void {
  const s = computeSummaryFallback(store.report.summary || {});
  const tsEl = document.getElementById("runTimestamp");
  if (tsEl) tsEl.textContent = fmtTimestamp(s.started_at);

  const totalSteps = Number(s.step_count || 0);
  const okSteps = Number(s.succeeded_count || 0);
  const planTurns = Number(s.plan_turns || 0);
  const savedPlans = Number(s.saved_plans || 0);
  const allOk = totalSteps > 0 && okSteps === totalSteps;
  const dotCls = totalSteps === 0 ? "neutral" : allOk ? "" : "fail";
  const statusText =
    totalSteps === 0 ? "Empty" : allOk ? "Passed" : `${totalSteps - okSteps} failed`;
  const stepsSub =
    savedPlans > 0
      ? `${totalSteps} actions · ${planTurns} plans (−${savedPlans})`
      : totalSteps === 1
        ? "1 step"
        : `${totalSteps} steps`;

  const planMs = Number(s.plan_ms || 0);
  const groundMs = Number(s.ground_ms || 0);
  const actMs = Number(s.act_ms || 0);
  const verifyMs = Number(s.verify_ms || 0);
  const phaseSum = planMs + groundMs + actMs + verifyMs;
  const denom = phaseSum > 0 ? phaseSum : 1;

  const phaseParts: string[] = [];
  if (planMs > 0) phaseParts.push(`Plan ${fmtPct(planMs, phaseSum)}`);
  if (groundMs > 0) phaseParts.push(`Ground ${fmtPct(groundMs, phaseSum)}`);
  if (actMs > 0) phaseParts.push(`Act ${fmtPct(actMs, phaseSum)}`);
  if (verifyMs > 0) phaseParts.push(`Verify ${fmtPct(verifyMs, phaseSum)}`);
  const phaseSub = phaseSum > 0 ? phaseParts.join(" · ") : "No phase breakdown";
  const phaseTitle =
    phaseSum > 0
      ? `Plan ${fmtMs(planMs)} (${fmtPct(planMs, phaseSum)}) · Ground ${fmtMs(groundMs)} (${fmtPct(groundMs, phaseSum)}) · Act ${fmtMs(actMs)} (${fmtPct(actMs, phaseSum)}) · Verify ${fmtMs(verifyMs)} (${fmtPct(verifyMs, phaseSum)})`
      : "";

  const totalTok = Number(s.total_tokens || 0);
  const inTok = Number(s.input_tokens || 0);
  const outTok = Number(s.output_tokens || 0);
  const thinkTok = Number(s.thoughts_tokens || 0);
  const thoughtsHigh = outTok > 0 && thinkTok > outTok * 0.5;
  const thoughtsNote = thoughtsHigh
    ? ` · <span class="metric-warn">${Math.round((thinkTok / outTok) * 100)}% thoughts</span>`
    : "";
  const tokenSub =
    totalTok > 0 ? `In ${fmtInt(inTok)} · Out ${fmtInt(outTok)}${thoughtsNote}` : "No token usage";

  const hasDrift = s.mean_drift_px != null;
  const driftVal = hasDrift ? `${Number(s.mean_drift_px).toFixed(1)} px` : "N/A";
  const recShort =
    s.drift_status === "accurate"
      ? "Single-Model viable"
      : s.drift_status === "grounder_recommended"
        ? "Grounder recommended"
        : "No pairs";
  const driftSub = hasDrift
    ? `max ${Number(s.max_drift_px).toFixed(1)} px · ${s.drift_status === "grounder_recommended" ? `<span class="metric-warn">${recShort}</span>` : recShort}`
    : "Single-Model";

  const hasCache = s.cache_hit_rate != null;
  const cacheVal = hasCache ? `${Math.round(Number(s.cache_hit_rate) * 100)}%` : "N/A";
  const cacheSub = s.grounded_count ? `${s.cache_hits}/${s.grounded_count} hits` : "No grounder";

  const stripEl = document.getElementById("kpiStrip");
  if (stripEl) {
    stripEl.innerHTML = `
      <div class="metric-col">
        <span class="metric-label">Status</span>
        <div class="metric-val-row">
          <span class="metric-val">${okSteps}/${totalSteps}</span>
          <span class="metric-status${!allOk && totalSteps > 0 ? " is-fail" : ""}"><span class="status-dot ${dotCls}"></span>${statusText}</span>
        </div>
        <span class="metric-sub">${stepsSub}</span>
      </div>
      <div class="metric-col" title="${esc(phaseTitle)}">
        <span class="metric-label">Total Time</span>
        <div class="metric-val-row">
          <span class="metric-val">${fmtMs(s.total_ms)}</span>
          ${totalSteps ? `<span class="metric-sub tnum">${fmtMs(Number(s.total_ms || 0) / totalSteps)}/step</span>` : ""}
        </div>
        ${phaseSum > 0 ? `<div class="stacked-bar"><div class="seg-1" style="width:${(planMs / denom) * 100}%"></div><div class="seg-2" style="width:${(groundMs / denom) * 100}%"></div><div class="seg-3" style="width:${(actMs / denom) * 100}%"></div><div class="seg-4" style="width:${(verifyMs / denom) * 100}%"></div></div>` : ""}
        <span class="metric-sub tnum">${phaseSub}</span>
      </div>
      <div class="metric-col">
        <span class="metric-label">Tokens</span>
        <div class="metric-val-row"><span class="metric-val">${fmtInt(totalTok)}</span></div>
        <span class="metric-sub tnum">${tokenSub}</span>
      </div>
      <div class="metric-col" title="${esc(s.drift_recommendation)}">
        <span class="metric-label">LLM ↔ Grounder Drift</span>
        <div class="metric-val-row"><span class="metric-val">${driftVal}</span></div>
        <span class="metric-sub tnum">${driftSub}</span>
      </div>
      <div class="metric-col">
        <span class="metric-label">Cache Hits</span>
        <div class="metric-val-row"><span class="metric-val">${cacheVal}</span></div>
        <span class="metric-sub tnum">${cacheSub}</span>
      </div>
    `;
  }

  const compactEl = document.getElementById("kpiCompact");
  if (compactEl) {
    compactEl.innerHTML = `
      <span class="metric-status${!allOk && totalSteps > 0 ? " is-fail" : ""}"><span class="status-dot ${dotCls}"></span><strong>${okSteps}/${totalSteps}</strong> ${statusText}</span>
      ${savedPlans > 0 ? `<span class="compact-sep">·</span><span><strong>${planTurns}</strong> plans (−${savedPlans})</span>` : ""}
      <span class="compact-sep">·</span>
      <span><strong>${fmtMs(s.total_ms)}</strong></span>
      <span class="compact-sep">·</span>
      <span><strong>${fmtInt(totalTok)}</strong> tok${thoughtsHigh ? ` <span class="metric-warn">(${Math.round((thinkTok / outTok) * 100)}% thoughts)</span>` : ""}</span>
      <span class="compact-sep">·</span>
      <span>Δ <strong>${driftVal}</strong></span>
      <span class="compact-sep">·</span>
      <span><strong>${cacheVal}</strong> cache</span>
    `;
  }
}
