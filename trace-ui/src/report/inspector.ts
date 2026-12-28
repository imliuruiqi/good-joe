import {
  esc,
  fmtInt,
  fmtMs,
  fmtPct,
  highlightPythonLine,
  humanAction,
  shortSource,
} from "../shared/format";
import { getBatchSiblings, getBeforeSource } from "./markers";
import { positionLoupe } from "./stage";
import { currentEvent, savePrefs, store } from "./state";

export interface InspectorCallbacks {
  onSelectStep: (idx: number) => void;
  onToggleSmartFocus: () => void;
}

export function renderInspector(callbacks: InspectorCallbacks): void {
  const ev = currentEvent();
  const badge = document.getElementById("inspectorStepBadge");
  const body = document.getElementById("inspectorBody");
  if (!badge || !body) return;

  if (!ev) {
    badge.textContent = "—";
    body.innerHTML =
      '<div class="empty-state"><span class="metric-sub">Select a step to inspect.</span></div>';
    return;
  }

  badge.textContent = `${ev.step} · ${humanAction(ev.kind)}`;
  const chevronSvg =
    '<svg class="sum-chevron" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 4 10 8 6 12"/></svg>';
  const htmlParts: string[] = [];
  const od = store.prefs.openDetails || {};

  // 0. Target Focus Loupe
  const before = getBeforeSource(ev);
  if ((ev.point || ev.planner_point) && before.url) {
    htmlParts.push(`
      <div class="insp-section">
        <div class="insp-head">
          <span class="insp-title">Target Focus</span>
          <span class="insp-head-val" id="loupeMagLabel">Zoom preview</span>
        </div>
        <div class="loupe-box" id="loupeBox" role="button" tabindex="0" title="Click to toggle Smart Focus (F)">
          <img class="loupe-img" id="loupeImg" decoding="async" src="${esc(before.url)}" alt="Magnified target crop" draggable="false" />
          <div class="loupe-overlay" id="loupeOverlay"></div>
        </div>
      </div>
    `);
  }

  // 1. Action & Params
  const args = ev.action_args || {};
  const extraKv: string[] = [];
  if (typeof args.text === "string" && args.text.length > 0) {
    extraKv.push(
      `<span class="kv-k">Text</span><span class="kv-v mono">"${esc(args.text)}"</span>`,
    );
  }
  if (args.keys != null) {
    const keysStr = Array.isArray(args.keys) ? args.keys.join("+") : String(args.keys);
    if (keysStr) {
      extraKv.push(`<span class="kv-k">Keys</span><span class="kv-v mono">${esc(keysStr)}</span>`);
    }
  }
  if (typeof args.delta_y === "number" && args.delta_y !== 0) {
    extraKv.push(
      `<span class="kv-k">Scroll</span><span class="kv-v mono">Δy ${args.delta_y}${args.delta_x ? `, Δx ${args.delta_x}` : ""}</span>`,
    );
  }
  if (typeof args.seconds === "number" || typeof args.wait_seconds === "number") {
    extraKv.push(
      `<span class="kv-k">Wait</span><span class="kv-v mono">${args.seconds != null ? args.seconds : args.wait_seconds}s</span>`,
    );
  }
  if (ev.batch) {
    extraKv.push(
      `<span class="kv-k">Batch</span><span class="kv-v mono">${ev.batch.index + 1} / ${ev.batch.size}${ev.batch.index > 0 ? " (queued)" : " (lead)"}</span>`,
    );
  }
  if (ev.api)
    extraKv.push(`<span class="kv-k">API</span><span class="kv-v mono">${esc(ev.api)}</span>`);
  if (ev.grounding_source) {
    extraKv.push(
      `<span class="kv-k">Source</span><span class="kv-v">${esc(ev.grounding_source)}</span>`,
    );
  }
  if (ev.point) {
    extraKv.push(
      `<span class="kv-k">Executed</span><span class="kv-v mono">(${ev.point.x.toFixed(4)}, ${ev.point.y.toFixed(4)})</span>`,
    );
  }
  if (ev.planner_point) {
    extraKv.push(
      `<span class="kv-k">Planner</span><span class="kv-v mono">(${ev.planner_point.x.toFixed(4)}, ${ev.planner_point.y.toFixed(4)})</span>`,
    );
  }
  if (ev.diff_ratio != null) {
    extraKv.push(
      `<span class="kv-k">Diff</span><span class="kv-v mono">${(Number(ev.diff_ratio) * 100).toFixed(2)}%</span>`,
    );
  } else if (ev.metadata && ev.metadata.screen_changed != null) {
    extraKv.push(
      `<span class="kv-k">Screen</span><span class="kv-v">${ev.metadata.screen_changed ? "Changed" : "No change"}</span>`,
    );
  }

  let driftBlock = "";
  if (ev.planner_grounder_delta_px != null) {
    const dpx = Number(ev.planner_grounder_delta_px);
    const barPct = Math.min(100, (dpx / 30) * 100);
    const highDrift = dpx >= 15;
    driftBlock = `
      <div class="drift-meter">
        <div class="insp-head"><span class="kv-k">Drift (LLM ↔ Grounder)</span><span class="insp-head-val${highDrift ? " is-warn" : ""} tnum">Δ ${dpx.toFixed(1)} px</span></div>
        <div class="drift-track" title="15 px threshold marker"><div class="drift-fill" style="width:${barPct}%;background:${highDrift ? "var(--warn)" : "var(--bar-1)"}"></div><div class="drift-threshold"></div></div>
        <div class="drift-scale"><span>0 px</span><span>15 px</span><span>30+ px</span></div>
      </div>`;
  }

  let batchSeqHtml = "";
  if (ev.batch?.id) {
    const siblings = getBatchSiblings(ev);
    const byBatchIdx: Record<number, (typeof siblings)[number]> = {};
    for (const s of siblings) {
      if (s.ev.batch) byBatchIdx[s.ev.batch.index] = s;
    }
    const totalInBatch = Math.max(
      ev.batch.size || 0,
      (ev.batch.planned_actions || []).length,
      siblings.length,
    );
    const seqRows: string[] = [];
    for (let bi = 0; bi < totalInBatch; bi++) {
      const sib = byBatchIdx[bi];
      const plannedLabel =
        ev.batch.planned_actions?.[bi] ||
        (sib
          ? `${humanAction(sib.ev.kind)}${sib.ev.target ? `: ${sib.ev.target}` : ""}`
          : `Action ${bi + 1}`);
      if (sib) {
        const isCur = sib.idx === store.currentIdx;
        const dotHtml = `<span class="status-dot ${sib.ev.succeeded ? "" : "fail"}" style="width:6px;height:6px;flex-shrink:0"></span>`;
        const tag = isCur ? "Current" : `#${sib.ev.step}`;
        seqRows.push(
          `<button type="button" class="batch-seq-item${isCur ? " is-current" : ""}" data-select-step="${sib.idx}" title="${esc(plannedLabel)}"><span class="batch-seq-num">${bi + 1}</span><span class="batch-seq-label">${esc(plannedLabel)}</span>${dotHtml}<span class="batch-seq-tag mono">${tag}</span></button>`,
        );
      } else {
        seqRows.push(
          `<button type="button" class="batch-seq-item is-skipped" disabled title="Skipped after earlier step failed"><span class="batch-seq-num">${bi + 1}</span><span class="batch-seq-label">${esc(plannedLabel)}</span><span class="batch-seq-tag">Skipped</span></button>`,
        );
      }
    }
    batchSeqHtml = `
      <div class="insp-section">
        <div class="insp-head">
          <span class="insp-title">Action Sequence</span>
          <span class="insp-head-val">${siblings.length}/${totalInBatch} executed</span>
        </div>
        <div class="batch-seq-list">${seqRows.join("")}</div>
      </div>`;
  }

  htmlParts.push(`
    <div class="insp-section">
      <div class="insp-head"><span class="insp-title">Action &amp; Params</span><span class="insp-head-val${ev.succeeded ? "" : " is-fail"}">${ev.succeeded ? "Succeeded" : "Failed"}</span></div>
      <div class="kv-grid"><span class="kv-k">Action</span><span class="kv-v">${esc(humanAction(ev.kind))}</span>${extraKv.join("")}</div>
      ${driftBlock}
    </div>
  `);
  if (batchSeqHtml) htmlParts.push(batchSeqHtml);

  // 2. Timing
  const t = ev.timings;
  if (t) {
    const pSum = t.plan_ms + t.ground_ms + t.act_ms + t.verify_ms;
    const otherMs = Math.max(0, Number(t.total_ms || 0) - pSum);
    const hasOther = otherMs > 100;
    const displayTotal = hasOther ? Number(t.total_ms || pSum) : pSum;
    const tDenom = displayTotal > 0 ? displayTotal : 1;
    const phaseRows: Array<[string, number, string]> = [
      ["Plan", t.plan_ms, "var(--bar-1)"],
      ["Ground", t.ground_ms, "var(--bar-2)"],
      ["Act", t.act_ms, "var(--bar-3)"],
      ["Verify", t.verify_ms, "var(--bar-4)"],
    ];
    if (hasOther) phaseRows.push(["Other", otherMs, "var(--bar-5)"]);
    const rows = phaseRows
      .map(
        (r) =>
          `<div class="bar-row"><span class="bar-label">${r[0]}</span><div class="bar-track"><div class="bar-fill" style="width:${(r[1] / tDenom) * 100}%;background:${r[2]}"></div></div><span class="bar-val">${fmtMs(r[1])}<span>${fmtPct(r[1], displayTotal)}</span></span></div>`,
      )
      .join("");
    htmlParts.push(
      `<div class="insp-section"><div class="insp-head"><span class="insp-title">Timing</span><span class="insp-head-val">${fmtMs(t.total_ms)}</span></div><div class="bar-rows">${rows}</div></div>`,
    );
  }

  // 3. Tokens (text_tokens null-safe)
  const u = ev.usage;
  if (u) {
    const inTot = Number(u.input_tokens || 0);
    const outTot = Number(u.output_tokens || 0);
    const imgTok = Number(u.image_tokens || 0);
    const txtTok = u.text_tokens != null ? Number(u.text_tokens) : Math.max(0, inTot - imgTok);
    const thTok = Number(u.thoughts_tokens || 0);
    const ansTok = Math.max(0, outTot - thTok);
    const inDen = inTot > 0 ? inTot : 1;
    const outDen = outTot > 0 ? outTot : 1;
    const highThoughts = outTot > 0 && thTok > outTot * 0.5;
    htmlParts.push(`
      <div class="insp-section">
        <div class="insp-head"><span class="insp-title">Tokens</span><span class="insp-head-val">${fmtInt(inTot + outTot)} total</span></div>
        <div class="tok-group-head"><span>Input</span><span class="tnum">${fmtInt(inTot)}</span></div>
        <div class="bar-rows">
          <div class="bar-row"><span class="bar-label">Image</span><div class="bar-track"><div class="bar-fill" style="width:${(imgTok / inDen) * 100}%;background:var(--bar-1)"></div></div><span class="bar-val">${fmtInt(imgTok)}<span>${fmtPct(imgTok, inTot)}</span></span></div>
          <div class="bar-row"><span class="bar-label">Text</span><div class="bar-track"><div class="bar-fill" style="width:${(txtTok / inDen) * 100}%;background:var(--bar-3)"></div></div><span class="bar-val">${fmtInt(txtTok)}<span>${fmtPct(txtTok, inTot)}</span></span></div>
        </div>
        <div class="tok-group-head"><span>Output${highThoughts ? ` · <span class="metric-warn">${Math.round((thTok / outTot) * 100)}% thoughts</span>` : ""}</span><span class="tnum">${fmtInt(outTot)}</span></div>
        <div class="bar-rows">
          <div class="bar-row"><span class="bar-label">Answer</span><div class="bar-track"><div class="bar-fill" style="width:${(ansTok / outDen) * 100}%;background:var(--bar-2)"></div></div><span class="bar-val">${fmtInt(ansTok)}<span>${fmtPct(ansTok, outTot)}</span></span></div>
          <div class="bar-row"><span class="bar-label">Thoughts</span><div class="bar-track"><div class="bar-fill" style="width:${(thTok / outDen) * 100}%;background:${highThoughts ? "var(--warn)" : "var(--bar-4)"}"></div></div><span class="bar-val">${fmtInt(thTok)}<span>${fmtPct(thTok, outTot)}</span></span></div>
        </div>
      </div>
    `);
  }

  if (ev.error) {
    htmlParts.push(
      `<div class="insp-section is-error"><span class="insp-title">Error</span><div class="prose mono">${esc(ev.error)}</div></div>`,
    );
  }

  // Collapsible 1: Call & Source
  const pc = ev.prompt_context || {};
  const src = ev.source;
  if (ev.api || ev.goal || src || Object.keys(pc).length) {
    const srcBadge = src ? shortSource(src) : ev.api || "";
    const callKv: string[] = [];
    if (ev.api)
      callKv.push(`<span class="kv-k">API</span><span class="kv-v mono">${esc(ev.api)}</span>`);
    if (ev.invocation_id) {
      callKv.push(
        `<span class="kv-k">Call ID</span><span class="kv-v mono">${esc(ev.invocation_id)}</span>`,
      );
    }
    if (pc.mode)
      callKv.push(`<span class="kv-k">Mode</span><span class="kv-v mono">${esc(pc.mode)}</span>`);
    if (pc.vision_model) {
      callKv.push(
        `<span class="kv-k">Planner</span><span class="kv-v mono">${esc(pc.vision_model)}</span>`,
      );
    }
    if (pc.grounder) {
      callKv.push(
        `<span class="kv-k">Grounder</span><span class="kv-v mono">${esc(pc.grounder)}</span>`,
      );
    }
    if (pc.max_steps != null) {
      callKv.push(
        `<span class="kv-k">Max steps</span><span class="kv-v mono">${esc(pc.max_steps)}</span>`,
      );
    }
    if (src?.file) {
      callKv.push(
        `<span class="kv-k">Location</span><span class="kv-v mono">${esc(src.file)}:${esc(src.line)}</span>`,
      );
    }
    let snippetHtml = "";
    if (src && Array.isArray(src.snippet) && src.snippet.length) {
      snippetHtml = `<div class="code-snippet">${src.snippet.map((sl) => `<div class="code-line${sl.current ? " current" : ""}"><span class="code-ln mono">${esc(sl.line)}</span><span class="mono">${highlightPythonLine(sl.text)}</span></div>`).join("")}</div>`;
    }
    htmlParts.push(`
      <details class="insp-details" data-section="callSource"${od.callSource ? " open" : ""}>
        <summary><span class="sum-left">${chevronSvg}<span class="insp-title">Call &amp; Source</span></span><span class="sum-preview mono">${esc(srcBadge)}</span></summary>
        <div class="details-body">
          ${ev.goal ? `<div class="ctx-block"><span class="ctx-label">Goal</span><div class="prose">${esc(ev.goal)}</div></div>` : ""}
          ${callKv.length ? `<div class="kv-grid">${callKv.join("")}</div>` : ""}
          ${snippetHtml}
        </div>
      </details>
    `);
  }

  // Collapsible 2: Context & Reasoning
  if (
    ev.target ||
    ev.reasoning ||
    ev.expected_outcome ||
    ev.verification_reason ||
    ev.verified !== null
  ) {
    const preview = ev.reasoning || ev.target || ev.verification_reason || "";
    const vFail = ev.verified === false;
    htmlParts.push(`
      <details class="insp-details" data-section="context"${od.context ? " open" : ""}>
        <summary><span class="sum-left">${chevronSvg}<span class="insp-title">Context &amp; Reasoning</span></span><span class="sum-preview">${esc(preview)}</span></summary>
        <div class="details-body">
          ${ev.target ? `<div class="ctx-block"><span class="ctx-label">Target</span><div class="prose">${esc(ev.target)}</div></div>` : ""}
          ${ev.reasoning ? `<div class="ctx-block"><span class="ctx-label">Reasoning</span><div class="prose">${esc(ev.reasoning)}</div></div>` : ""}
          ${ev.expected_outcome ? `<div class="ctx-block"><span class="ctx-label">Expected</span><div class="prose">${esc(ev.expected_outcome)}</div></div>` : ""}
          ${ev.verification_reason || ev.verified !== null ? `<div class="ctx-block"><span class="ctx-label">Verification · <span style="${vFail ? "color:var(--danger);font-weight:500" : ""}">${ev.verified === true ? "Pass" : vFail ? "Fail" : "N/A"}</span></span>${ev.verification_reason ? `<div class="prose">${esc(ev.verification_reason)}</div>` : ""}</div>` : ""}
        </div>
      </details>
    `);
  }

  // Collapsible 3: Diagnostics & Raw
  const diagKv: string[] = [];
  if (pc.history_steps != null) {
    diagKv.push(
      `<span class="kv-k">History</span><span class="kv-v mono">${esc(pc.history_steps)} steps</span>`,
    );
  }
  if (pc.recent_screenshots != null) {
    diagKv.push(
      `<span class="kv-k">Screenshots</span><span class="kv-v mono">${esc(pc.recent_screenshots)} recent</span>`,
    );
  }
  if (ev.diff_ratio != null) {
    diagKv.push(
      `<span class="kv-k">Diff ratio</span><span class="kv-v mono">${esc(ev.diff_ratio)}</span>`,
    );
  }
  if (pc.grounder_raw_text) {
    diagKv.push(
      `<span class="kv-k">Grounder raw</span><span class="kv-v mono">${esc(pc.grounder_raw_text)}</span>`,
    );
  }
  if (ev.box) {
    diagKv.push(
      `<span class="kv-k">Box</span><span class="kv-v mono">[${ev.box.x1.toFixed(4)}, ${ev.box.y1.toFixed(4)}, ${ev.box.x2.toFixed(4)}, ${ev.box.y2.toFixed(4)}]</span>`,
    );
  }
  htmlParts.push(`
    <details class="insp-details" data-section="diagnostics"${od.diagnostics ? " open" : ""}>
      <summary><span class="sum-left">${chevronSvg}<span class="insp-title">Diagnostics &amp; Raw</span></span><span class="sum-preview mono">JSON</span></summary>
      <div class="details-body">
        ${diagKv.length ? `<div class="kv-grid">${diagKv.join("")}</div>` : ""}
        <pre class="raw-json mono">${esc(JSON.stringify(ev, null, 2))}</pre>
      </div>
    </details>
  `);

  body.innerHTML = htmlParts.join("");

  const loupeBox = document.getElementById("loupeBox");
  if (loupeBox) {
    loupeBox.addEventListener("click", callbacks.onToggleSmartFocus);
    loupeBox.addEventListener("keydown", (e: KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        callbacks.onToggleSmartFocus();
      }
    });
  }

  body.querySelectorAll<HTMLButtonElement>("[data-select-step]").forEach((btn) => {
    const idx = Number(btn.dataset.selectStep);
    btn.addEventListener("click", () => callbacks.onSelectStep(idx));
  });

  body.querySelectorAll<HTMLDetailsElement>("details.insp-details[data-section]").forEach((el) => {
    el.addEventListener("toggle", () => {
      const sec = el.getAttribute("data-section");
      if (sec) {
        store.prefs.openDetails[sec] = el.open;
        savePrefs();
      }
    });
  });

  const loupeImg = document.getElementById("loupeImg") as HTMLImageElement | null;
  if (loupeImg) {
    if (loupeImg.complete && loupeImg.naturalWidth > 0) positionLoupe();
    else loupeImg.addEventListener("load", positionLoupe, { once: true });
  }
}
