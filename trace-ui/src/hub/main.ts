import "./hub.css";
import { esc, fmtInt, fmtMs, fmtShortTime } from "../shared/format";
import { applyTheme, toggleTheme } from "../shared/theme";
import type { HubConfig, ReportPayload, RunListItem, TraceEvent } from "../shared/types";
import { summarizeClientEvents } from "./summarize";

interface LocalViewerMessage {
  type: "IRIS_LOAD_LOCAL";
  payload: ReportPayload;
  blobMap: Record<string, string>;
}

declare global {
  interface Window {
    __IRIS_HUB_CONFIG__?: HubConfig;
  }
}

const HUB_CONFIG: HubConfig = window.__IRIS_HUB_CONFIG__ ?? {
  trace_root: "",
  root_name: "",
  allow_index: true,
};

let activeBlobUrls: string[] = [];
let pendingLocalMessage: LocalViewerMessage | null = null;

function showError(msg: string): void {
  const el = document.getElementById("errorBanner");
  if (!el) return;
  if (!msg) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.hidden = false;
}

async function loadRuns(): Promise<void> {
  const mount = document.getElementById("runsMount");
  const meta = document.getElementById("runCountMeta");
  if (!mount || !meta) return;

  if (!HUB_CONFIG.allow_index) {
    meta.textContent = "Indexing disabled";
    mount.innerHTML =
      '<div class="empty-box">Directory listing is disabled (<code class="mono">--no-allow-index</code>). Open a direct report URL or load a local folder/file above.</div>';
    return;
  }

  try {
    const res = await fetch("/api/runs", { cache: "no-store" });
    if (!res.ok) {
      meta.textContent = "";
      mount.innerHTML = `<div class="empty-box">Could not list runs (HTTP ${res.status}).</div>`;
      return;
    }
    const data = (await res.json()) as { runs?: RunListItem[] };
    const runs = Array.isArray(data.runs) ? data.runs : [];
    meta.textContent = `${runs.length}${runs.length === 1 ? " run" : " runs"}`;
    if (!runs.length) {
      mount.innerHTML =
        '<div class="empty-box">No trace runs found under this directory.<br/><code class="mono">iris act "your goal" --trace-dir .iris_traces</code></div>';
      return;
    }

    const rows = runs
      .map((r) => {
        const s = r.summary || {};
        const corrupt = Boolean(r.corrupt);
        const count = Number(s.step_count || 0);
        const ok = Number(s.succeeded_count || 0);
        const dotCls = corrupt || (count > 0 && ok < count) ? "fail" : count === 0 ? "empty" : "";
        const reportUrl = `/${encodeURIComponent(r.run_name)}/report.html`;
        const summaryUrl = `/${encodeURIComponent(r.run_name)}/summary.md`;
        const previewBits: string[] = [];
        if (corrupt) {
          previewBits.push('<span class="fail-text">Malformed trace.jsonl</span>');
        } else {
          if (s.primary_api) {
            previewBits.push(`<span class="api-tag mono">${esc(s.primary_api)}</span>`);
          }
          if (s.primary_goal) previewBits.push(esc(s.primary_goal));
          else if (!s.primary_api) previewBits.push("—");
        }
        const driftTxt =
          s.mean_drift_px != null
            ? s.mean_drift_px >= 15
              ? `<span class="warn-text">Δ ${Number(s.mean_drift_px).toFixed(1)}px</span>`
              : `Δ ${Number(s.mean_drift_px).toFixed(1)}px`
            : "—";
        return `
        <tr>
          <td>
            <a class="run-link mono" href="${reportUrl}">
              <span class="status-dot ${dotCls}"></span>
              <span>${esc(r.run_name)}</span>
            </a>
            ${s.primary_source ? `<div class="source-hint mono" style="padding-left:15px">${esc(s.primary_source)}</div>` : ""}
          </td>
          <td class="goal-cell col-goal" title="${esc(s.primary_goal || "")}">${previewBits.join(" ")}</td>
          <td class="num tnum">${corrupt ? "—" : `${ok}/${count}`}</td>
          <td class="num tnum">${corrupt ? "—" : fmtMs(s.total_ms)}</td>
          <td class="num tnum col-tokens">${corrupt ? "—" : s.total_tokens ? fmtInt(s.total_tokens) : "—"}</td>
          <td class="num tnum col-drift">${corrupt ? "—" : driftTxt}</td>
          <td class="num tnum col-started" style="color:var(--text-3);white-space:nowrap">${fmtShortTime(s.started_at, r.mtime)}</td>
          <td class="num">
            <span class="row-actions">
              <a href="${reportUrl}">Open</a>
              ${r.has_summary ? `<a class="muted" href="${summaryUrl}" target="_blank" rel="noopener">summary.md</a>` : ""}
            </span>
          </td>
        </tr>`;
      })
      .join("");

    mount.innerHTML = `
      <table class="runs-table">
        <thead>
          <tr>
            <th>Run</th>
            <th class="col-goal">API / Goal</th>
            <th class="num">Steps</th>
            <th class="num">Time</th>
            <th class="num col-tokens">Tokens</th>
            <th class="num col-drift">Drift</th>
            <th class="num col-started">Started</th>
            <th class="num">Links</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  } catch {
    mount.innerHTML = '<div class="empty-box">Failed to fetch runs from server.</div>';
  }
}

function revokeBlobs(): void {
  for (const u of activeBlobUrls) {
    try {
      URL.revokeObjectURL(u);
    } catch {
      // Ignore revoke failures.
    }
  }
  activeBlobUrls = [];
}

async function handleFileList(fileList: FileList | File[] | null): Promise<void> {
  showError("");
  const files = Array.from(fileList || []);
  if (!files.length) return;

  const jsonlFile =
    files.find((f) => f.name === "trace.jsonl") ||
    files.find((f) => f.name.toLowerCase().endsWith(".jsonl"));
  if (!jsonlFile) {
    showError("No trace.jsonl file found in the selected folder or files.");
    return;
  }

  let events: TraceEvent[] = [];
  try {
    const raw = await jsonlFile.text();
    events = raw
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean)
      .map((l) => JSON.parse(l) as TraceEvent);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    showError(`Failed to parse trace.jsonl: ${msg}`);
    return;
  }

  revokeBlobs();
  const blobMap: Record<string, string> = {};
  for (const f of files) {
    if (/\.(png|jpe?g|webp)$/i.test(f.name)) {
      const url = URL.createObjectURL(f);
      activeBlobUrls.push(url);
      blobMap[f.name] = url;
    }
  }

  const rel = jsonlFile.webkitRelativePath || "";
  const folderName = rel
    ? rel.split("/")[0]
    : jsonlFile.name.replace(/\.jsonl$/i, "") || "local_trace";
  const payload: ReportPayload = {
    run_name: folderName,
    summary: summarizeClientEvents(events),
    events,
    local_mode: true,
  };
  pendingLocalMessage = { type: "IRIS_LOAD_LOCAL", payload, blobMap };

  const frame = document.getElementById("localViewerFrame") as HTMLIFrameElement | null;
  if (frame) {
    frame.hidden = false;
    frame.src = `/_viewer?t=${Date.now()}`;
  }
}

async function readEntryFiles(entry: FileSystemEntry, out: File[]): Promise<void> {
  if (entry.isFile) {
    const fileEntry = entry as FileSystemFileEntry;
    await new Promise<void>((resolve) => {
      fileEntry.file(
        (file) => {
          out.push(file);
          resolve();
        },
        () => resolve(),
      );
    });
  } else if (entry.isDirectory) {
    const dirEntry = entry as FileSystemDirectoryEntry;
    const reader = dirEntry.createReader();
    await new Promise<void>((resolve) => {
      const readBatch = () => {
        reader.readEntries(
          async (entries) => {
            if (!entries || !entries.length) {
              resolve();
              return;
            }
            for (const child of entries) await readEntryFiles(child, out);
            readBatch();
          },
          () => resolve(),
        );
      };
      readBatch();
    });
  }
}

function bootHub(): void {
  document.getElementById("refreshBtn")?.addEventListener("click", () => {
    void loadRuns();
  });
  document.getElementById("themeToggle")?.addEventListener("click", toggleTheme);

  const folderInput = document.getElementById("folderInput") as HTMLInputElement | null;
  const fileInput = document.getElementById("fileInput") as HTMLInputElement | null;
  document.getElementById("openFolderBtn")?.addEventListener("click", () => folderInput?.click());
  document.getElementById("openFileBtn")?.addEventListener("click", () => fileInput?.click());
  folderInput?.addEventListener("change", () => void handleFileList(folderInput.files));
  fileInput?.addEventListener("change", () => void handleFileList(fileInput.files));

  window.addEventListener("message", (e: MessageEvent) => {
    if (!e.data || typeof e.data !== "object") return;
    const msg = e.data as { type?: string };
    const frame = document.getElementById("localViewerFrame") as HTMLIFrameElement | null;
    if (msg.type === "IRIS_VIEWER_READY" && pendingLocalMessage && frame?.contentWindow) {
      frame.contentWindow.postMessage(pendingLocalMessage, window.location.origin);
    } else if (msg.type === "IRIS_BACK_TO_HUB" && frame) {
      frame.hidden = true;
      frame.src = "about:blank";
      pendingLocalMessage = null;
      revokeBlobs();
    }
  });

  const dropzone = document.getElementById("dropzone");
  if (dropzone) {
    for (const evtName of ["dragenter", "dragover"]) {
      dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
      });
    }
    for (const evtName of ["dragleave", "drop"]) {
      dropzone.addEventListener(evtName, (e) => {
        e.preventDefault();
        dropzone.classList.remove("is-dragover");
      });
    }
    dropzone.addEventListener("drop", async (e: DragEvent) => {
      const items = e.dataTransfer?.items ? Array.from(e.dataTransfer.items) : [];
      const entries = items
        .map((i) => (i.webkitGetAsEntry ? i.webkitGetAsEntry() : null))
        .filter((ent): ent is FileSystemEntry => ent !== null);
      if (entries.length) {
        const collected: File[] = [];
        for (const ent of entries) await readEntryFiles(ent, collected);
        await handleFileList(collected);
      } else if (e.dataTransfer?.files) {
        await handleFileList(e.dataTransfer.files);
      }
    });
  }

  const rootPath = document.getElementById("rootPath");
  if (rootPath) rootPath.textContent = HUB_CONFIG.trace_root || "";
  const refreshBtn = document.getElementById("refreshBtn");
  if (refreshBtn) refreshBtn.hidden = !HUB_CONFIG.allow_index;
  applyTheme(document.documentElement.getAttribute("data-theme") || "light", false);
  void loadRuns();
}

bootHub();
