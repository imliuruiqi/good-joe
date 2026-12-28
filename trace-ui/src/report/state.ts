import type { ReportPayload, RunListItem, TraceEvent, UserPrefs } from "../shared/types";

export const IS_HTTP = window.location.protocol.startsWith("http");
export const PREFS_KEY = "iris-trace-prefs-v1";

export const OVERSCROLL_RATIO = 0.35;
export const SAFE_ZONE_HALF = 0.28;
export const ADAPTIVE_TARGET_HALF = 0.34;
export const ADAPTIVE_MIN_SCALE_RATIO = 0.68;

declare global {
  interface Window {
    __IRIS_EMBEDDED_REPORT__?: ReportPayload;
  }
}

export const DEFAULT_PREFS: UserPrefs = {
  preferredTab: "before",
  preferredMarkers: null,
  preferredZoomMode: "fit",
  inspectorCollapsed: false,
  sidebarCollapsed: false,
  telemetryCompact: null,
  openDetails: { callSource: false, context: false, diagnostics: false },
};

export function loadPrefs(): UserPrefs {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return structuredClone(DEFAULT_PREFS);
    const parsed = JSON.parse(raw) as Partial<UserPrefs>;
    return {
      ...DEFAULT_PREFS,
      ...parsed,
      openDetails: {
        ...DEFAULT_PREFS.openDetails,
        ...(parsed?.openDetails ?? {}),
      },
    };
  } catch {
    return structuredClone(DEFAULT_PREFS);
  }
}

export interface SmartCameraState {
  active: boolean;
  scale: number;
  centerX: number;
  centerY: number;
  natW: number;
  natH: number;
  padX: number;
  padY: number;
}

export interface ReportStore {
  prefs: UserPrefs;
  report: ReportPayload;
  availableRuns: RunListItem[];
  activeRunName: string;
  useServerPaths: boolean;
  localMode: boolean;
  localBlobMap: Record<string, string>;
  runFetchToken: number;
  currentIdx: number;
  manualZoomScale: number | null;
  compareSplitPct: number;
  lastRunOptionSignature: string;
  runErrorTimer: ReturnType<typeof setTimeout> | null;
  pulseSeq: number;
  stageLoadSeq: number;
  lastWheelStepTs: number;
  prefetchTimer: ReturnType<typeof setTimeout> | null;
  resizeRaf: number;
  smartCamera: SmartCameraState;
  forceCameraReset: boolean;
  narrowInspectorOpen: boolean;
  narrowSidebarOpen: boolean;
  wasNarrowInspector: boolean;
  wasNarrowSidebar: boolean;
}

const initialReport: ReportPayload = window.__IRIS_EMBEDDED_REPORT__ ?? {
  run_name: "",
  summary: {},
  events: [],
};

export const store: ReportStore = {
  prefs: loadPrefs(),
  report: initialReport,
  availableRuns: [],
  activeRunName: initialReport.run_name || "",
  useServerPaths: false,
  localMode: Boolean(initialReport.local_mode),
  localBlobMap: {},
  runFetchToken: 0,
  currentIdx: 0,
  manualZoomScale: null,
  compareSplitPct: 50,
  lastRunOptionSignature: "",
  runErrorTimer: null,
  pulseSeq: 0,
  stageLoadSeq: 0,
  lastWheelStepTs: 0,
  prefetchTimer: null,
  resizeRaf: 0,
  smartCamera: {
    active: false,
    scale: 0,
    centerX: 0,
    centerY: 0,
    natW: 0,
    natH: 0,
    padX: 0,
    padY: 0,
  },
  forceCameraReset: true,
  narrowInspectorOpen: false,
  narrowSidebarOpen: false,
  wasNarrowInspector: window.innerWidth <= 900,
  wasNarrowSidebar: window.innerWidth <= 760,
};

export function savePrefs(): void {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(store.prefs));
  } catch {
    // Ignore storage failures in restricted contexts.
  }
}

export function currentEvent(): TraceEvent | undefined {
  return (store.report.events || [])[store.currentIdx];
}

export function artifactUrl(filename: string | undefined): string {
  if (!filename) return "";
  if (store.localMode) return store.localBlobMap[filename] || "";
  if (store.useServerPaths && IS_HTTP && store.activeRunName) {
    return `/${encodeURIComponent(store.activeRunName)}/${encodeURIComponent(filename)}`;
  }
  return encodeURIComponent(filename);
}
