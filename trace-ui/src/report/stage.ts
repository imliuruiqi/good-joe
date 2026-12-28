import { esc } from "../shared/format";
import { imageCache, preloadImage, scheduleNextStepPrefetch } from "./cache";
import {
  PLANNER_RING_SVG,
  buildScreenSpaceMarkerLayer,
  executedBeaconSvg,
  getBeforeSource,
  getStepArtifacts,
  resolveEffectiveView,
  shouldShowLiveMarkers,
} from "./markers";
import { currentEvent, store } from "./state";
import { sizeAndScrollStage, syncCameraFromViewport, updateZoomButtons } from "./zoom";

export function bindStageInteract(
  imgEl: HTMLImageElement,
  viewport: HTMLElement,
  onToggleZoom: () => void,
): void {
  let dragging = false;
  let moved = false;
  let startX = 0;
  let startY = 0;
  let scrollLeft0 = 0;
  let scrollTop0 = 0;

  imgEl.addEventListener("pointerdown", (e: PointerEvent) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (!viewport.classList.contains("is-zoomed")) return;
    dragging = true;
    moved = false;
    startX = e.clientX;
    startY = e.clientY;
    scrollLeft0 = viewport.scrollLeft;
    scrollTop0 = viewport.scrollTop;
    imgEl.classList.add("is-panning");
    try {
      imgEl.setPointerCapture(e.pointerId);
    } catch {
      // Ignore capture errors.
    }
  });
  imgEl.addEventListener("pointermove", (e: PointerEvent) => {
    if (!dragging) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) moved = true;
    viewport.scrollLeft = scrollLeft0 - dx;
    viewport.scrollTop = scrollTop0 - dy;
  });
  function endPan(e: PointerEvent): void {
    if (!dragging) return;
    dragging = false;
    imgEl.classList.remove("is-panning");
    try {
      imgEl.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore release errors.
    }
    if (!moved) onToggleZoom();
    else syncCameraFromViewport(viewport);
  }
  imgEl.addEventListener("pointerup", endPan);
  imgEl.addEventListener("pointercancel", () => {
    dragging = false;
    imgEl.classList.remove("is-panning");
  });
  imgEl.addEventListener("click", () => {
    if (!viewport.classList.contains("is-zoomed")) onToggleZoom();
  });
}

export function bindCompareSlider(): void {
  const box = document.getElementById("compareBox");
  const handle = document.getElementById("compareHandle");
  const tagLeft = document.getElementById("compareTagLeft");
  const tagRight = document.getElementById("compareTagRight");
  if (!box || !handle) return;

  function setSplit(pct: number): void {
    store.compareSplitPct = Math.max(2, Math.min(98, pct));
    box?.style.setProperty("--split", `${store.compareSplitPct.toFixed(2)}%`);
    handle?.setAttribute("aria-valuenow", String(Math.round(store.compareSplitPct)));
    tagLeft?.classList.toggle("is-faded", store.compareSplitPct < 18);
    tagRight?.classList.toggle("is-faded", store.compareSplitPct > 82);
    const statusEl = document.getElementById("stageStatus");
    if (statusEl) {
      statusEl.textContent = `Step ${store.currentIdx + 1}/${store.report.events.length} · Compare ${Math.round(store.compareSplitPct)}%`;
    }
  }

  function updateFromPointer(clientX: number): void {
    const rect = box!.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplit(((clientX - rect.left) / rect.width) * 100);
  }

  let dragging = false;
  box.addEventListener("pointerdown", (e: PointerEvent) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    dragging = true;
    try {
      box.setPointerCapture(e.pointerId);
    } catch {
      // Ignore capture errors.
    }
    updateFromPointer(e.clientX);
  });
  box.addEventListener("pointermove", (e: PointerEvent) => {
    if (dragging) updateFromPointer(e.clientX);
  });
  box.addEventListener("pointerup", (e: PointerEvent) => {
    dragging = false;
    try {
      box.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore release errors.
    }
  });
  box.addEventListener("pointercancel", () => {
    dragging = false;
  });

  handle.addEventListener("dblclick", (e: MouseEvent) => {
    e.stopPropagation();
    setSplit(50);
  });
  handle.addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      setSplit(store.compareSplitPct - 4);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setSplit(store.compareSplitPct + 4);
    } else if (e.key === "Home") {
      e.preventDefault();
      setSplit(5);
    } else if (e.key === "End") {
      e.preventDefault();
      setSplit(95);
    }
  });
}

export function positionLoupe(): void {
  const box = document.getElementById("loupeBox");
  const img = document.getElementById("loupeImg") as HTMLImageElement | null;
  const overlay = document.getElementById("loupeOverlay");
  const magLabel = document.getElementById("loupeMagLabel");
  const ev = currentEvent();
  if (!box || !img || !overlay || !ev || !img.naturalWidth || !img.naturalHeight) return;

  const bw = box.clientWidth || 260;
  const bh = box.clientHeight || 126;
  const nw = img.naturalWidth;
  const nh = img.naturalHeight;
  const focal = ev.point || ev.planner_point;
  if (!focal) return;

  const coverScale = Math.max(bw / nw, bh / nh);
  let scale = coverScale * 2.5;
  if (ev.box) {
    const boxPxW = Math.max(1, (ev.box.x2 - ev.box.x1) * nw);
    const boxPxH = Math.max(1, (ev.box.y2 - ev.box.y1) * nh);
    const fitBoxScale = Math.min((bw * 0.56) / boxPxW, (bh * 0.56) / boxPxH);
    scale = Math.max(coverScale * 2.5, Math.min(0.85, fitBoxScale));
  } else {
    scale = Math.max(coverScale * 2.5, Math.min(0.65, coverScale * 4.0));
  }

  const imgW = nw * scale;
  const imgH = nh * scale;
  const left = Math.min(0, Math.max(bw - imgW, bw / 2 - focal.x * imgW));
  const top = Math.min(0, Math.max(bh - imgH, bh / 2 - focal.y * imgH));

  img.style.width = `${imgW.toFixed(1)}px`;
  img.style.height = `${imgH.toFixed(1)}px`;
  img.style.transform = `translate(${left.toFixed(1)}px, ${top.toFixed(1)}px)`;

  if (magLabel) {
    const deltaPart =
      ev.planner_grounder_delta_px != null
        ? ` · Δ ${Number(ev.planner_grounder_delta_px).toFixed(1)} px`
        : "";
    magLabel.textContent = `${(scale / coverScale).toFixed(1)}×${deltaPart}`;
  }

  const parts: string[] = [];
  if (ev.box) {
    parts.push(
      `<div class="pin-box" style="left:${(left + ev.box.x1 * imgW).toFixed(1)}px;top:${(top + ev.box.y1 * imgH).toFixed(1)}px;width:${((ev.box.x2 - ev.box.x1) * imgW).toFixed(1)}px;height:${((ev.box.y2 - ev.box.y1) * imgH).toFixed(1)}px"></div>`,
    );
  }
  if (ev.planner_point && ev.point) {
    const x1 = (left + ev.planner_point.x * imgW).toFixed(1);
    const y1 = (top + ev.planner_point.y * imgH).toFixed(1);
    const x2 = (left + ev.point.x * imgW).toFixed(1);
    const y2 = (top + ev.point.y * imgH).toFixed(1);
    parts.push(
      `<svg class="drift-svg" viewBox="0 0 ${bw} ${bh}" aria-hidden="true"><line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="rgba(255,255,255,0.88)" stroke-width="2.4" stroke-dasharray="4 3"/><line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#5F6368" stroke-width="1.2" stroke-dasharray="4 3"/></svg>`,
    );
  }
  if (ev.planner_point) {
    parts.push(
      `<div class="pin-planner" style="left:${(left + ev.planner_point.x * imgW).toFixed(1)}px;top:${(top + ev.planner_point.y * imgH).toFixed(1)}px">${PLANNER_RING_SVG}</div>`,
    );
  }
  if (ev.point) {
    const failCls = ev.succeeded ? "" : " is-fail";
    parts.push(
      `<div class="pin-executed${failCls}" style="left:${(left + ev.point.x * imgW).toFixed(1)}px;top:${(top + ev.point.y * imgH).toFixed(1)}px">${executedBeaconSvg(ev.succeeded)}</div>`,
    );
  }
  overlay.innerHTML = parts.join("");
}

export function renderStage(onToggleZoom: () => void): void {
  const ev = currentEvent();
  const viewport = document.getElementById("canvasViewport");
  const statusEl = document.getElementById("stageStatus");
  const markersBtn = document.getElementById("markersToggle") as HTMLButtonElement | null;
  const smartBtn = document.getElementById("zoomSmart") as HTMLButtonElement | null;
  if (!viewport || !statusEl || !markersBtn || !smartBtn) return;

  if (!ev) {
    markersBtn.disabled = true;
    markersBtn.classList.remove("active");
    smartBtn.disabled = true;
    viewport.innerHTML = `
      <div class="empty-state">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="9" cy="9" r="1.4"/><path d="M21 15l-5-5L5 21"/></svg>
        <span>No trace events recorded for this run.</span>
        <code class="empty-hint-cmd mono">iris act "your goal" --trace-dir .iris_traces</code>
        <span class="metric-sub">or <code class="mono">iris ground "element" --trace-dir .iris_traces</code></span>
      </div>`;
    statusEl.textContent = "";
    return;
  }

  const arts = getStepArtifacts(ev);
  const before = getBeforeSource(ev);
  const canBefore = Boolean(before.url);
  const canAfter = Boolean(arts.after);
  const canCompare = Boolean(before.url && canAfter);

  const tabBefore = document.getElementById("tabBefore") as HTMLButtonElement;
  const tabAfter = document.getElementById("tabAfter") as HTMLButtonElement;
  const tabCompare = document.getElementById("tabCompare") as HTMLButtonElement;

  tabBefore.disabled = !canBefore;
  tabBefore.title = canBefore
    ? before.isRaw
      ? "Clean before screenshot with live markers (1)"
      : "Before screenshot (1)"
    : "No before screenshot captured";
  tabAfter.disabled = !canAfter;
  tabAfter.title = canAfter
    ? "After action screenshot (2)"
    : "No after screenshot captured for this step";
  tabCompare.disabled = !canCompare;
  tabCompare.title = canCompare
    ? "Before / After split-curtain slider (3)"
    : "Requires both before and after screenshots";

  const effectiveView = resolveEffectiveView(ev);

  const tabPairs: Array<[string, string]> = [
    ["tabBefore", "before"],
    ["tabAfter", "after"],
    ["tabCompare", "compare"],
  ];
  for (const [btnId, viewName] of tabPairs) {
    const btn = document.getElementById(btnId);
    const isAct = effectiveView === viewName;
    btn?.classList.toggle("active", isAct);
    btn?.setAttribute("aria-selected", isAct ? "true" : "false");
  }

  const hasMarkers = Boolean(ev.point || ev.planner_point || ev.box);
  smartBtn.disabled = store.prefs.preferredZoomMode !== "smart" && !(ev.point || ev.planner_point);

  const showLive = effectiveView === "after" ? false : shouldShowLiveMarkers(ev, before.isRaw);
  markersBtn.disabled = !hasMarkers || effectiveView === "after";
  markersBtn.classList.toggle("active", showLive);
  markersBtn.setAttribute("aria-pressed", showLive ? "true" : "false");
  markersBtn.title = !hasMarkers
    ? "No coordinates recorded for this step"
    : before.isRaw
      ? "Toggle interactive markers (M)"
      : "Legacy baked markers PNG — toggle extra vector markers (M)";

  updateZoomButtons();

  if (effectiveView === "compare" && canCompare) {
    const fadeLeft = store.compareSplitPct < 18 ? " is-faded" : "";
    const fadeRight = store.compareSplitPct > 82 ? " is-faded" : "";
    const leftMarkers = showLive ? buildScreenSpaceMarkerLayer(ev, false) : "";
    viewport.innerHTML = `
      <div class="stage-pad" id="stagePad">
        <div class="compare-container" id="compareBox" style="--split:${store.compareSplitPct}%">
          <img class="compare-img-base" id="compareAfterImg" decoding="async" src="${esc(arts.after)}" alt="After action screenshot" draggable="false" />
          <div class="compare-overlay">
            <img decoding="async" src="${esc(before.url)}" alt="Before action screenshot" draggable="false" />
            ${leftMarkers}
          </div>
          <span class="compare-tag left${fadeLeft}" id="compareTagLeft">Before</span>
          <span class="compare-tag right${fadeRight}" id="compareTagRight">After</span>
          <div class="compare-divider" aria-hidden="true"></div>
          <button type="button" class="compare-handle" id="compareHandle" role="slider"
                  aria-label="Before and After comparison slider"
                  aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(store.compareSplitPct)}"
                  title="Drag to compare · Double-click to reset">
            <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polyline points="6 12 2.5 8 6 4"/><polyline points="10 4 13.5 8 10 12"/>
            </svg>
          </button>
        </div>
      </div>
    `;
    const loadToken = ++store.stageLoadSeq;
    const afterImg = document.getElementById("compareAfterImg") as HTMLImageElement | null;
    const compareBox = document.getElementById("compareBox");
    const onReady = () => {
      if (loadToken !== store.stageLoadSeq) return;
      sizeAndScrollStage(afterImg, viewport, compareBox, ev, true);
    };
    if (afterImg?.complete && afterImg.naturalWidth > 0) onReady();
    else afterImg?.addEventListener("load", onReady, { once: true });
    bindCompareSlider();
    statusEl.textContent = `Step ${store.currentIdx + 1}/${store.report.events.length} · Compare ${Math.round(store.compareSplitPct)}%`;
    scheduleNextStepPrefetch();
    return;
  }

  const imgSrc = effectiveView === "after" ? arts.after : before.url;
  if (!imgSrc) {
    viewport.innerHTML =
      '<div class="empty-state"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4"><rect x="3" y="3" width="18" height="18" rx="3"/><line x1="3" y1="3" x2="21" y2="21"/></svg><span>No screenshot captured for this step.</span></div>';
    statusEl.textContent = `Step ${store.currentIdx + 1}/${store.report.events.length}`;
    return;
  }

  const liveOverlay = showLive ? buildScreenSpaceMarkerLayer(ev, true) : "";
  let imgEl = document.getElementById("stageImg") as HTMLImageElement | null;
  let frameEl = document.getElementById("stageFrame");
  const padEl = document.getElementById("stagePad");
  const canReuseStage = Boolean(imgEl && frameEl && padEl && viewport.contains(padEl));

  const loadToken = ++store.stageLoadSeq;

  function applyStageState(): void {
    if (loadToken !== store.stageLoadSeq) return;
    const curImg = document.getElementById("stageImg") as HTMLImageElement | null;
    const curFrame = document.getElementById("stageFrame");
    if (!curImg || !curFrame) return;
    const plan = sizeAndScrollStage(curImg, viewport, curFrame, ev, true);
    const zoomNote = plan?.isZoomed ? ` · ${Math.round(plan.scale * 100)}%` : "";
    statusEl!.textContent = `Step ${store.currentIdx + 1}/${store.report.events.length} · ${curImg.naturalWidth}×${curImg.naturalHeight}${zoomNote}`;
  }

  if (canReuseStage && imgEl && frameEl) {
    const reuseImg = imgEl;
    const reuseFrame = frameEl;
    const commitReuse = () => {
      if (loadToken !== store.stageLoadSeq) return;
      if (reuseImg.getAttribute("src") !== imgSrc) {
        reuseImg.setAttribute("src", imgSrc);
      }
      const oldMarkers = reuseFrame.querySelector(".marker-layer");
      if (oldMarkers) oldMarkers.remove();
      if (liveOverlay) reuseFrame.insertAdjacentHTML("beforeend", liveOverlay);
      reuseImg.alt = `Step ${ev.step} ${effectiveView} screenshot`;
      if (reuseImg.complete && reuseImg.naturalWidth > 0) applyStageState();
      else reuseImg.addEventListener("load", applyStageState, { once: true });
    };

    const cached = imageCache.get(imgSrc);
    if (reuseImg.getAttribute("src") === imgSrc || cached?.ready) {
      commitReuse();
    } else {
      statusEl.textContent = `Step ${store.currentIdx + 1}/${store.report.events.length} · Loading…`;
      void preloadImage(imgSrc).then(commitReuse);
    }
  } else {
    viewport.innerHTML = `
      <div class="stage-pad" id="stagePad">
        <div class="stage-frame" id="stageFrame">
          <img id="stageImg" class="stage-img" decoding="sync" src="${esc(imgSrc)}" alt="Step ${ev.step} ${effectiveView} screenshot" draggable="false" />
          ${liveOverlay}
        </div>
      </div>`;
    imgEl = document.getElementById("stageImg") as HTMLImageElement | null;
    frameEl = document.getElementById("stageFrame");
    if (imgEl) {
      bindStageInteract(imgEl, viewport, onToggleZoom);
      void preloadImage(imgSrc);
      if (imgEl.complete && imgEl.naturalWidth > 0) applyStageState();
      else {
        statusEl.textContent = `Step ${store.currentIdx + 1}/${store.report.events.length}`;
        imgEl.addEventListener("load", applyStageState, { once: true });
      }
    }
  }
  scheduleNextStepPrefetch();
}
