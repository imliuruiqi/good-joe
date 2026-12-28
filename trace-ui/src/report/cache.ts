import { getBeforeSource, getStepArtifacts } from "./markers";
import { store } from "./state";

export interface CachedImageEntry {
  img: HTMLImageElement;
  ready: boolean;
  failed: boolean;
  promise: Promise<CachedImageEntry>;
}

const IMAGE_CACHE_MAX = 18;
export const imageCache = new Map<string, CachedImageEntry>();
let prefetchSeq = 0;

export function clearImageCache(): void {
  imageCache.clear();
  prefetchSeq++;
}

export function preloadImage(url: string): Promise<CachedImageEntry | null> {
  if (!url) return Promise.resolve(null);
  const existing = imageCache.get(url);
  if (existing) {
    imageCache.delete(url);
    imageCache.set(url, existing);
    return existing.promise;
  }
  const img = new Image();
  img.decoding = "async";
  const entry = { img, ready: false, failed: false } as CachedImageEntry;
  entry.promise = new Promise<CachedImageEntry>((resolve) => {
    let settled = false;
    function finish(ok: boolean): void {
      if (settled) return;
      settled = true;
      entry.ready = ok && img.naturalWidth > 0;
      entry.failed = !entry.ready;
      resolve(entry);
    }
    function decodeAndFinish(): void {
      if (typeof img.decode === "function") {
        img.decode().then(
          () => finish(true),
          () => finish(true),
        );
      } else {
        finish(true);
      }
    }
    img.onload = decodeAndFinish;
    img.onerror = () => finish(false);
    img.src = url;
    if (img.complete && img.naturalWidth > 0) decodeAndFinish();
  });
  imageCache.set(url, entry);
  while (imageCache.size > IMAGE_CACHE_MAX) {
    const oldestKey = imageCache.keys().next().value;
    if (oldestKey !== undefined) imageCache.delete(oldestKey);
  }
  return entry.promise;
}

export function scheduleNextStepPrefetch(): void {
  if (store.prefetchTimer) {
    clearTimeout(store.prefetchTimer);
    store.prefetchTimer = null;
  }
  const events = store.report.events || [];
  if (!events.length) return;
  const seq = ++prefetchSeq;
  const prefTab = store.prefs.preferredTab || "before";

  const urls: string[] = [];
  const seen = new Set<string>();
  function enqueue(u: string): void {
    if (u && !seen.has(u)) {
      seen.add(u);
      urls.push(u);
    }
  }
  function enqueueStep(idx: number, includeBoth: boolean): void {
    const stepEv = events[idx];
    if (!stepEv) return;
    const b = getBeforeSource(stepEv).url;
    const a = getStepArtifacts(stepEv).after;
    if (includeBoth || prefTab === "compare") {
      enqueue(b);
      enqueue(a);
    } else if (prefTab === "after") {
      enqueue(a || b);
    } else {
      enqueue(b);
    }
  }

  enqueueStep(store.currentIdx + 1, false);
  enqueueStep(store.currentIdx - 1, false);
  enqueueStep(store.currentIdx, true);
  enqueueStep(store.currentIdx + 2, false);
  enqueueStep(store.currentIdx + 3, false);
  enqueueStep(store.currentIdx - 2, false);

  if (!urls.length) return;
  store.prefetchTimer = setTimeout(() => {
    let i = 0;
    function next(): void {
      if (seq !== prefetchSeq || i >= urls.length) return;
      const u = urls[i++];
      const cached = imageCache.get(u);
      if (cached?.ready) {
        next();
        return;
      }
      void preloadImage(u).then(next);
    }
    next();
    next();
  }, 40);
}
