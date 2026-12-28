import { esc } from "../shared/format";
import type { ReportPayload, RunListItem } from "../shared/types";
import { clearImageCache } from "./cache";
import { IS_HTTP, savePrefs, store } from "./state";

export function isNarrowInspectorMode(): boolean {
  return window.innerWidth <= 900;
}

export function isNarrowSidebarAutoMode(): boolean {
  return window.innerWidth <= 760;
}

export function isNarrowSidebarDrawerMode(): boolean {
  return window.innerWidth <= 560;
}

export function isTelemetryCompactEffective(): boolean {
  if (store.prefs.telemetryCompact !== null) return Boolean(store.prefs.telemetryCompact);
  return window.innerHeight <= 740 || window.innerWidth <= 1080;
}

export function isSidebarCollapsedEffective(): boolean {
  if (isNarrowSidebarAutoMode()) return !store.narrowSidebarOpen;
  return Boolean(store.prefs.sidebarCollapsed);
}

export function isInspectorCollapsedEffective(): boolean {
  if (isNarrowInspectorMode()) return !store.narrowInspectorOpen;
  return Boolean(store.prefs.inspectorCollapsed);
}

export function applyPanelStates(): void {
  const inNarrowInsp = isNarrowInspectorMode();
  const inNarrowSide = isNarrowSidebarAutoMode();
  if (inNarrowInsp && !store.wasNarrowInspector) store.narrowInspectorOpen = false;
  if (inNarrowSide && !store.wasNarrowSidebar) store.narrowSidebarOpen = false;
  store.wasNarrowInspector = inNarrowInsp;
  store.wasNarrowSidebar = inNarrowSide;

  const sidebar = document.getElementById("sidebarPanel");
  const inspector = document.getElementById("inspectorPanel");
  const sidebarBtn = document.getElementById("sidebarToggle");
  const inspectorBtn = document.getElementById("inspectorToggle");
  const telemetryWrap = document.getElementById("telemetryWrap");
  const backdrop = document.getElementById("drawerBackdrop");

  const sideCollapsed = isSidebarCollapsedEffective();
  const inspCollapsed = isInspectorCollapsedEffective();

  sidebar?.classList.toggle("is-collapsed", sideCollapsed);
  inspector?.classList.toggle("is-collapsed", inspCollapsed);
  if (sidebarBtn) {
    sidebarBtn.classList.toggle("is-collapsed", sideCollapsed);
    sidebarBtn.title = sideCollapsed ? "Expand Calls rail ([)" : "Compact Calls rail ([)";
  }
  if (inspectorBtn) {
    inspectorBtn.classList.toggle("active", !inspCollapsed);
    inspectorBtn.setAttribute("aria-pressed", String(!inspCollapsed));
    inspectorBtn.title = inspCollapsed ? "Show Inspector (])" : "Hide Inspector (])";
  }
  telemetryWrap?.classList.toggle("is-compact", isTelemetryCompactEffective());
  if (backdrop) {
    const showBackdrop =
      (inNarrowInsp && !inspCollapsed) || (isNarrowSidebarDrawerMode() && !sideCollapsed);
    backdrop.hidden = !showBackdrop;
  }
}

export function closeNarrowDrawers(onRefit: () => void): void {
  let changed = false;
  if (isNarrowInspectorMode() && store.narrowInspectorOpen) {
    store.narrowInspectorOpen = false;
    changed = true;
  }
  if (isNarrowSidebarDrawerMode() && store.narrowSidebarOpen) {
    store.narrowSidebarOpen = false;
    changed = true;
  }
  if (changed) {
    applyPanelStates();
    onRefit();
  }
}

export function toggleSidebar(onRefit: () => void): void {
  if (isNarrowSidebarAutoMode()) {
    store.narrowSidebarOpen = !store.narrowSidebarOpen;
    if (store.narrowSidebarOpen && isNarrowSidebarDrawerMode() && store.narrowInspectorOpen) {
      store.narrowInspectorOpen = false;
    }
  } else {
    store.prefs.sidebarCollapsed = !store.prefs.sidebarCollapsed;
    savePrefs();
  }
  applyPanelStates();
  onRefit();
}

export function toggleInspector(onRefit: () => void): void {
  if (isNarrowInspectorMode()) {
    store.narrowInspectorOpen = !store.narrowInspectorOpen;
    if (store.narrowInspectorOpen && isNarrowSidebarDrawerMode() && store.narrowSidebarOpen) {
      store.narrowSidebarOpen = false;
    }
  } else {
    store.prefs.inspectorCollapsed = !store.prefs.inspectorCollapsed;
    savePrefs();
  }
  applyPanelStates();
  onRefit();
}

export function toggleTelemetry(onRefit: () => void): void {
  store.prefs.telemetryCompact = !isTelemetryCompactEffective();
  savePrefs();
  applyPanelStates();
  onRefit();
}

export function onBackToHub(e: MouseEvent): void {
  if (store.localMode && window.parent && window.parent !== window) {
    e.preventDefault();
    window.parent.postMessage({ type: "IRIS_BACK_TO_HUB" }, window.location.origin);
  }
}

export function updateTopbarLinks(): void {
  const backLink = document.getElementById("backToHubLink");
  if (backLink) backLink.hidden = !(IS_HTTP || store.localMode);

  const summaryLink = document.getElementById("summaryMdLink") as HTMLAnchorElement | null;
  if (summaryLink) {
    if (IS_HTTP && !store.localMode && store.activeRunName) {
      summaryLink.href = `/${encodeURIComponent(store.activeRunName)}/summary.md`;
      summaryLink.hidden = false;
    } else {
      summaryLink.hidden = true;
    }
  }
}

export function showRunError(msg: string): void {
  const el = document.getElementById("runErrorPill");
  if (!el) return;
  if (store.runErrorTimer) {
    clearTimeout(store.runErrorTimer);
    store.runErrorTimer = null;
  }
  if (!msg) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.title = msg;
  el.hidden = false;
  store.runErrorTimer = setTimeout(() => {
    el.hidden = true;
    el.textContent = "";
    store.runErrorTimer = null;
  }, 5000);
}

export function renderRunSwitcher(onSwitchRun: (runName: string) => void): void {
  const mount = document.getElementById("runSwitcherMount");
  const modeChip = document.getElementById("modeChip");
  if (!mount || !modeChip) return;
  updateTopbarLinks();

  if (IS_HTTP && !store.localMode && store.availableRuns.length > 0) {
    const signature = store.availableRuns
      .map((r) => {
        const s = r.summary || {};
        return `${r.run_name}|${s.succeeded_count}|${s.step_count}|${r.corrupt ? 1 : 0}`;
      })
      .join(";");
    const selectEl = document.getElementById("runSelect") as HTMLSelectElement | null;
    if (selectEl && signature === store.lastRunOptionSignature) {
      if (selectEl.value !== store.activeRunName) selectEl.value = store.activeRunName;
    } else {
      const options = store.availableRuns
        .map((r) => {
          const s = r.summary || {};
          const suffix = r.corrupt
            ? " (corrupt)"
            : s.step_count != null
              ? ` (${s.succeeded_count}/${s.step_count})`
              : "";
          const sel = r.run_name === store.activeRunName ? " selected" : "";
          return `<option value="${esc(r.run_name)}"${sel}>${esc(r.run_name + suffix)}</option>`;
        })
        .join("");
      if (selectEl) {
        selectEl.innerHTML = options;
        selectEl.value = store.activeRunName;
      } else {
        mount.innerHTML = `
          <div class="run-picker-wrap">
            <select class="run-select" id="runSelect" aria-label="Select trace run">${options}</select>
            <svg class="run-select-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
          </div>
        `;
        const newSelect = document.getElementById("runSelect") as HTMLSelectElement | null;
        newSelect?.addEventListener("change", () => onSwitchRun(newSelect.value));
      }
      store.lastRunOptionSignature = signature;
    }
    modeChip.textContent = `${store.availableRuns.length}${store.availableRuns.length === 1 ? " run" : " runs"}`;
    modeChip.hidden = false;
  } else {
    store.lastRunOptionSignature = "";
    const label = store.activeRunName || (store.localMode ? "Local trace" : "");
    mount.innerHTML = `<span class="run-pill-static mono" title="${esc(label)}">${esc(label)}</span>`;
    modeChip.hidden = true;
  }
}

export async function initRunSwitcher(onSwitchRun: (runName: string) => void): Promise<void> {
  renderRunSwitcher(onSwitchRun);
  if (!IS_HTTP || store.localMode) return;
  try {
    const res = await fetch("/api/runs", { cache: "no-store" });
    if (!res.ok) return;
    const data = (await res.json()) as { runs?: RunListItem[] };
    if (data && Array.isArray(data.runs) && data.runs.length > 0) {
      store.availableRuns = data.runs;
      renderRunSwitcher(onSwitchRun);
    }
  } catch {
    // Offline or standalone file:// view.
  }
}

export async function switchRun(runName: string, onRenderAll: () => void): Promise<void> {
  if (!runName || runName === store.activeRunName || store.localMode) return;
  const selectEl = document.getElementById("runSelect") as HTMLSelectElement | null;
  const token = ++store.runFetchToken;
  showRunError("");
  try {
    const res = await fetch(`/api/run/${encodeURIComponent(runName)}`, { cache: "no-store" });
    if (token !== store.runFetchToken) return;
    if (!res.ok) {
      if (selectEl) selectEl.value = store.activeRunName;
      showRunError(`Failed to load ${runName} (HTTP ${res.status})`);
      return;
    }
    const payload = (await res.json()) as ReportPayload;
    if (token !== store.runFetchToken) return;
    store.report = payload;
    store.activeRunName = payload.run_name || runName;
    store.useServerPaths = true;
    document.title = `Iris Trace Viewer — ${store.activeRunName}`;
    try {
      window.history.replaceState(
        null,
        "",
        `/${encodeURIComponent(store.activeRunName)}/report.html`,
      );
    } catch {
      // Ignore history API restrictions.
    }
    store.currentIdx = 0;
    store.manualZoomScale = null;
    store.compareSplitPct = 50;
    store.smartCamera.active = false;
    store.forceCameraReset = true;
    clearImageCache();
    store.pulseSeq++;
    onRenderAll();
  } catch {
    if (token !== store.runFetchToken) return;
    if (selectEl) selectEl.value = store.activeRunName;
    showRunError(`Failed to load ${runName}`);
  }
}
