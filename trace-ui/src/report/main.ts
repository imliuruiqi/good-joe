import "./styles/tokens.css";
import "./styles/layout.css";
import "./styles/timeline.css";
import "./styles/stage.css";
import "./styles/inspector.css";

import { applyTheme, toggleTheme } from "../shared/theme";
import type { ReportPayload, ViewMode, ZoomMode } from "../shared/types";
import { clearImageCache } from "./cache";
import { renderInspector } from "./inspector";
import { getBeforeSource, resolveEffectiveView, shouldShowLiveMarkers } from "./markers";
import {
  applyPanelStates,
  closeNarrowDrawers,
  initRunSwitcher,
  onBackToHub,
  renderRunSwitcher,
  switchRun,
  toggleInspector,
  toggleSidebar,
  toggleTelemetry,
} from "./panels";
import { positionLoupe, renderStage } from "./stage";
import { currentEvent, savePrefs, store } from "./state";
import { renderKPIs } from "./telemetry";
import { buildTimelineDOM, updateActiveTimelineRow } from "./timeline";
import { scheduleStageRefit, syncCameraFromViewport } from "./zoom";

const refit = () => scheduleStageRefit(positionLoupe);

function renderAll(): void {
  applyPanelStates();
  renderRunSwitcher(handleSwitchRun);
  renderKPIs();
  buildTimelineDOM(selectStep);
  renderStage(toggleZoom);
  renderInspector({ onSelectStep: selectStep, onToggleSmartFocus: toggleSmartFocus });
}

function handleSwitchRun(runName: string): void {
  void switchRun(runName, renderAll);
}

function selectStep(idx: number): void {
  const len = (store.report.events || []).length;
  if (idx < 0 || idx >= len) return;
  syncCameraFromViewport(document.getElementById("canvasViewport"));
  const prevIdx = store.currentIdx;
  store.currentIdx = idx;
  store.manualZoomScale = null;
  store.pulseSeq++;
  updateActiveTimelineRow(prevIdx, store.currentIdx);
  renderStage(toggleZoom);
  renderInspector({ onSelectStep: selectStep, onToggleSmartFocus: toggleSmartFocus });
}

function setView(v: ViewMode): void {
  syncCameraFromViewport(document.getElementById("canvasViewport"));
  store.prefs.preferredTab = v;
  savePrefs();
  renderStage(toggleZoom);
}

function toggleMarkers(): void {
  syncCameraFromViewport(document.getElementById("canvasViewport"));
  const ev = currentEvent();
  const before = getBeforeSource(ev);
  store.prefs.preferredMarkers = !shouldShowLiveMarkers(ev, before.isRaw);
  savePrefs();
  renderStage(toggleZoom);
}

function setZoom(z: ZoomMode | 1): void {
  store.manualZoomScale = null;
  store.prefs.preferredZoomMode = z === 1 ? "100" : z;
  store.forceCameraReset = true;
  savePrefs();
  renderStage(toggleZoom);
}

function toggleZoom(): void {
  if (store.manualZoomScale !== null) {
    store.manualZoomScale = null;
    store.prefs.preferredZoomMode = "fit";
  } else {
    store.prefs.preferredZoomMode = store.prefs.preferredZoomMode === "fit" ? "100" : "fit";
  }
  store.forceCameraReset = true;
  savePrefs();
  renderStage(toggleZoom);
}

function toggleSmartFocus(): void {
  store.manualZoomScale = null;
  if (store.prefs.preferredZoomMode === "smart") {
    store.prefs.preferredZoomMode = "fit";
  } else {
    const ev = currentEvent();
    if (resolveEffectiveView(ev) === "after") {
      store.prefs.preferredTab = "before";
    }
    store.prefs.preferredZoomMode = "smart";
    store.pulseSeq++;
  }
  store.forceCameraReset = true;
  savePrefs();
  renderStage(toggleZoom);
}

function stepZoom(delta: number): void {
  const base = typeof store.manualZoomScale === "number" ? store.manualZoomScale : 1;
  store.manualZoomScale = Math.max(0.5, Math.min(3, Math.round((base + delta) * 100) / 100));
  store.smartCamera.active = false;
  renderStage(toggleZoom);
}

function handleStageWheel(e: WheelEvent): void {
  const viewport = document.getElementById("canvasViewport");
  if (e.ctrlKey || e.metaKey) {
    e.preventDefault();
    stepZoom(e.deltaY < 0 ? 0.2 : -0.2);
    return;
  }
  if (e.shiftKey) {
    if (viewport?.classList.contains("is-zoomed")) {
      e.preventDefault();
      viewport.scrollTop += e.deltaY;
    }
    return;
  }
  const dy = Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
  if (Math.abs(dy) < 4) return;
  const now = Date.now();
  if (now - store.lastWheelStepTs < 130) {
    e.preventDefault();
    return;
  }
  store.lastWheelStepTs = now;
  e.preventDefault();
  selectStep(store.currentIdx + (dy > 0 ? 1 : -1));
}

function bootReportViewer(): void {
  document.getElementById("backToHubLink")?.addEventListener("click", onBackToHub);
  document.getElementById("themeToggle")?.addEventListener("click", toggleTheme);
  document
    .getElementById("telemetryToggle")
    ?.addEventListener("click", () => toggleTelemetry(refit));
  document
    .getElementById("drawerBackdrop")
    ?.addEventListener("click", () => closeNarrowDrawers(refit));
  document.getElementById("sidebarToggle")?.addEventListener("click", () => toggleSidebar(refit));
  document
    .getElementById("inspectorToggle")
    ?.addEventListener("click", () => toggleInspector(refit));
  document
    .getElementById("inspectorCloseBtn")
    ?.addEventListener("click", () => toggleInspector(refit));

  document.getElementById("tabBefore")?.addEventListener("click", () => setView("before"));
  document.getElementById("tabAfter")?.addEventListener("click", () => setView("after"));
  document.getElementById("tabCompare")?.addEventListener("click", () => setView("compare"));
  document.getElementById("markersToggle")?.addEventListener("click", toggleMarkers);
  document.getElementById("zoomFit")?.addEventListener("click", () => setZoom("fit"));
  document.getElementById("zoomSmart")?.addEventListener("click", toggleSmartFocus);
  document.getElementById("zoom100")?.addEventListener("click", () => setZoom(1));
  document.getElementById("zoomOut")?.addEventListener("click", () => stepZoom(-0.25));
  document.getElementById("zoomIn")?.addEventListener("click", () => stepZoom(0.25));

  for (const id of ["canvasViewport", "stageBar", "stageFooter"]) {
    document.getElementById(id)?.addEventListener("wheel", handleStageWheel, { passive: false });
  }

  const canvasViewport = document.getElementById("canvasViewport");
  if (typeof ResizeObserver !== "undefined" && canvasViewport) {
    const ro = new ResizeObserver(() => refit());
    ro.observe(canvasViewport);
  }
  window.addEventListener("resize", () => {
    applyPanelStates();
    refit();
  });

  window.addEventListener("keydown", (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const target = e.target as HTMLElement | null;
    const tag = target?.tagName ? target.tagName.toUpperCase() : "";
    const role = target?.getAttribute ? target.getAttribute("role") : "";
    if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA" || role === "slider") return;

    const tabBefore = document.getElementById("tabBefore") as HTMLButtonElement | null;
    const tabAfter = document.getElementById("tabAfter") as HTMLButtonElement | null;
    const tabCompare = document.getElementById("tabCompare") as HTMLButtonElement | null;
    const markersBtn = document.getElementById("markersToggle") as HTMLButtonElement | null;
    const smartBtn = document.getElementById("zoomSmart") as HTMLButtonElement | null;

    if (e.key === "Escape") {
      closeNarrowDrawers(refit);
    } else if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      selectStep(store.currentIdx + 1);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      selectStep(store.currentIdx - 1);
    } else if (e.key === "1" && tabBefore && !tabBefore.disabled) {
      setView("before");
    } else if (e.key === "2" && tabAfter && !tabAfter.disabled) {
      setView("after");
    } else if (e.key === "3" && tabCompare && !tabCompare.disabled) {
      setView("compare");
    } else if ((e.key === "m" || e.key === "M") && markersBtn && !markersBtn.disabled) {
      toggleMarkers();
    } else if ((e.key === "f" || e.key === "F") && smartBtn && !smartBtn.disabled) {
      e.preventDefault();
      toggleSmartFocus();
    } else if (e.key === "[") {
      e.preventDefault();
      toggleSidebar(refit);
    } else if (e.key === "]") {
      e.preventDefault();
      toggleInspector(refit);
    } else if (e.key === "t" || e.key === "T") {
      e.preventDefault();
      toggleTelemetry(refit);
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      stepZoom(0.25);
    } else if (e.key === "-") {
      e.preventDefault();
      stepZoom(-0.25);
    } else if (e.key === "0") {
      e.preventDefault();
      setZoom("fit");
    }
  });

  window.addEventListener("message", (e: MessageEvent) => {
    if (!e.data || typeof e.data !== "object") return;
    const msg = e.data as {
      type?: string;
      payload?: ReportPayload;
      blobMap?: Record<string, string>;
    };
    if (msg.type === "IRIS_LOAD_LOCAL" && msg.payload) {
      store.localMode = true;
      store.localBlobMap = msg.blobMap || {};
      store.report = msg.payload;
      store.activeRunName = store.report.run_name || "Local trace";
      store.currentIdx = 0;
      store.manualZoomScale = null;
      store.compareSplitPct = 50;
      store.smartCamera.active = false;
      store.forceCameraReset = true;
      clearImageCache();
      store.pulseSeq++;
      document.title = `Iris Trace Viewer — ${store.activeRunName}`;
      renderAll();
    }
  });

  applyTheme(document.documentElement.getAttribute("data-theme") || "light", false);
  renderAll();
  void initRunSwitcher(handleSwitchRun);
  if (store.localMode && window.parent && window.parent !== window) {
    window.parent.postMessage({ type: "IRIS_VIEWER_READY" }, window.location.origin);
  }
}

bootReportViewer();
