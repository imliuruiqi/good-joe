import type { TraceEvent, TraceSummary } from "../shared/types";

export function summarizeClientEvents(events: TraceEvent[]): TraceSummary {
  let totalMs = 0;
  let planMs = 0;
  let groundMs = 0;
  let actMs = 0;
  let verifyMs = 0;
  let inTok = 0;
  let outTok = 0;
  let thTok = 0;
  let imgTok = 0;
  let txtTok = 0;
  const deltas: number[] = [];
  let groundedCount = 0;
  let cacheHits = 0;
  let okCount = 0;
  let primaryApi: string | null = null;
  let primaryGoal: string | null = null;
  let primarySource: string | null = null;

  for (const ev of events) {
    if (ev.succeeded !== false) okCount++;
    if (!primaryApi && ev.api) primaryApi = ev.api;
    if (!primaryGoal && ev.goal) primaryGoal = ev.goal;
    if (!primarySource && ev.source && ev.source.file) {
      primarySource = `${ev.source.file}:${ev.source.line}`;
    }
    if (ev.timings) {
      planMs += Number(ev.timings.plan_ms || 0);
      groundMs += Number(ev.timings.ground_ms || 0);
      actMs += Number(ev.timings.act_ms || 0);
      verifyMs += Number(ev.timings.verify_ms || 0);
      totalMs += Number(ev.timings.total_ms || 0);
    } else {
      totalMs += Number(ev.latency_ms || 0);
    }
    if (ev.usage) {
      inTok += Number(ev.usage.input_tokens || 0);
      outTok += Number(ev.usage.output_tokens || 0);
      thTok += Number(ev.usage.thoughts_tokens || 0);
      imgTok += Number(ev.usage.image_tokens || 0);
      txtTok += Number(ev.usage.text_tokens || 0);
    }
    if (ev.planner_grounder_delta_px != null) deltas.push(Number(ev.planner_grounder_delta_px));
    if (ev.grounding_source === "model" || ev.grounding_source === "cache") {
      groundedCount++;
      if (ev.grounding_source === "cache") cacheHits++;
    }
  }

  const meanDrift = deltas.length
    ? Number((deltas.reduce((a, b) => a + b, 0) / deltas.length).toFixed(1))
    : null;
  const maxDrift = deltas.length ? Number(Math.max(...deltas).toFixed(1)) : null;
  const driftStatus =
    meanDrift == null ? "single_model" : meanDrift < 15 ? "accurate" : "grounder_recommended";
  const driftRec =
    meanDrift == null
      ? "Single-Model"
      : meanDrift < 15
        ? "Planner accurate — Single-Model viable"
        : "Grounder recommended";

  return {
    step_count: events.length,
    succeeded_count: okCount,
    failed_count: events.length - okCount,
    total_ms: Number(totalMs.toFixed(1)),
    plan_ms: Number(planMs.toFixed(1)),
    ground_ms: Number(groundMs.toFixed(1)),
    act_ms: Number(actMs.toFixed(1)),
    verify_ms: Number(verifyMs.toFixed(1)),
    input_tokens: inTok,
    output_tokens: outTok,
    thoughts_tokens: thTok,
    answer_tokens: Math.max(0, outTok - thTok),
    image_tokens: imgTok,
    text_tokens: txtTok,
    total_tokens: inTok + outTok,
    thoughts_ratio: outTok > 0 ? Number((thTok / outTok).toFixed(3)) : null,
    drift_samples: deltas.length,
    mean_drift_px: meanDrift,
    max_drift_px: maxDrift,
    drift_status: driftStatus,
    drift_recommendation: driftRec,
    grounded_count: groundedCount,
    cache_hits: cacheHits,
    cache_hit_rate: groundedCount ? Number((cacheHits / groundedCount).toFixed(3)) : null,
    started_at: events.length ? (events[0].timestamp ?? null) : null,
    ended_at: events.length ? (events[events.length - 1].timestamp ?? null) : null,
    primary_api: primaryApi,
    primary_goal: primaryGoal,
    primary_source: primarySource,
  };
}
