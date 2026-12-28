import type { TraceEvent } from "../shared/types";
import {
  ADAPTIVE_MIN_SCALE_RATIO,
  ADAPTIVE_TARGET_HALF,
  OVERSCROLL_RATIO,
  SAFE_ZONE_HALF,
  currentEvent,
  store,
} from "./state";

export interface DisplayPlan {
  scale: number;
  isZoomed: boolean;
  centered: boolean;
  centerX?: number;
  centerY?: number;
  animate: boolean;
  persistSmart?: boolean;
}

export function syncCameraFromViewport(viewport: HTMLElement | null): void {
  if (!store.smartCamera.active || !viewport || store.smartCamera.scale <= 0) return;
  if (!viewport.classList.contains("is-zoomed")) return;
  const vpW = viewport.clientWidth;
  const vpH = viewport.clientHeight;
  if (vpW <= 0 || vpH <= 0) return;
  store.smartCamera.centerX =
    (viewport.scrollLeft + vpW / 2 - store.smartCamera.padX) / store.smartCamera.scale;
  store.smartCamera.centerY =
    (viewport.scrollTop + vpH / 2 - store.smartCamera.padY) / store.smartCamera.scale;
}

export function computeBaseSmartScale(
  natW: number,
  natH: number,
  rawVpW: number,
  rawVpH: number,
  fitScale: number,
  ev: TraceEvent | undefined,
): number {
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  const maxScale = natW >= 2400 && dpr > 1 ? Math.min(1.0, 0.92 / dpr) : 1.0;
  const isPortrait = natH > natW * 1.15;
  let scale: number;

  if (isPortrait) {
    const maxWidthScale = (rawVpW * 0.82) / natW;
    const readingScale = 0.55 / Math.max(1.0, Math.min(2.0, natW / 1080));
    scale = Math.min(maxScale, maxWidthScale, Math.max(fitScale * 1.25, readingScale));
  } else {
    const shortSide = Math.min(natW, natH);
    const estDpi = Math.max(1.0, Math.min(1.85, shortSide / 1080));
    const readingScale = 0.64 / estDpi;
    scale = Math.min(maxScale, Math.max(fitScale * 1.22, readingScale));
  }

  if (ev?.box) {
    const boxNatW = Math.max(1, (ev.box.x2 - ev.box.x1) * natW);
    const boxNatH = Math.max(1, (ev.box.y2 - ev.box.y1) * natH);
    const boxCap = Math.min((rawVpW * 0.68) / boxNatW, (rawVpH * 0.68) / boxNatH);
    if (boxCap < scale) {
      scale = Math.max(fitScale * 1.12, boxCap);
    }
  }
  return scale;
}

export function computeDisplayPlan(
  natW: number,
  natH: number,
  rawVpW: number,
  rawVpH: number,
  ev: TraceEvent | undefined,
  smoothScroll: boolean,
): DisplayPlan {
  const fitVpW = Math.max(240, rawVpW - 32);
  const fitVpH = Math.max(180, rawVpH - 32);
  const fitScale = Math.min(1, fitVpW / natW, fitVpH / natH);

  if (typeof store.manualZoomScale === "number") {
    store.smartCamera.active = false;
    return {
      scale: store.manualZoomScale,
      isZoomed: store.manualZoomScale > fitScale * 1.02,
      centered: false,
      animate: false,
    };
  }

  const mode = store.prefs.preferredZoomMode || "fit";
  if (mode === "100") {
    store.smartCamera.active = false;
    const isZoomed = 1.0 > fitScale * 1.02;
    const pt = ev && (ev.point || ev.planner_point);
    return {
      scale: 1.0,
      isZoomed,
      centered: Boolean(isZoomed && pt),
      centerX: pt ? pt.x * natW : natW / 2,
      centerY: pt ? pt.y * natH : natH / 2,
      animate: Boolean(smoothScroll),
    };
  }

  if (mode === "smart") {
    const isLarge = natW > fitVpW * 1.15 || natH > fitVpH * 1.15;
    if (!isLarge) {
      store.smartCamera.active = false;
      return { scale: fitScale, isZoomed: false, centered: false, animate: false };
    }

    const baseScale = computeBaseSmartScale(natW, natH, rawVpW, rawVpH, fitScale, ev);
    const pt = ev && (ev.point || ev.planner_point);
    const canReuse =
      !store.forceCameraReset &&
      store.smartCamera.active &&
      store.smartCamera.natW === natW &&
      store.smartCamera.natH === natH &&
      store.smartCamera.scale > 0;

    if (!pt) {
      if (canReuse) {
        return {
          scale: store.smartCamera.scale,
          isZoomed: store.smartCamera.scale > fitScale * 1.02,
          centered: true,
          centerX: store.smartCamera.centerX,
          centerY: store.smartCamera.centerY,
          animate: false,
          persistSmart: true,
        };
      }
      store.smartCamera.active = false;
      return { scale: fitScale, isZoomed: false, centered: false, animate: false };
    }

    const ptX = pt.x * natW;
    const ptY = pt.y * natH;

    if (!canReuse) {
      store.forceCameraReset = false;
      return {
        scale: baseScale,
        isZoomed: baseScale > fitScale * 1.02,
        centered: true,
        centerX: ptX,
        centerY: ptY,
        animate: Boolean(smoothScroll),
        persistSmart: true,
      };
    }

    const dxNat = Math.abs(ptX - store.smartCamera.centerX);
    const dyNat = Math.abs(ptY - store.smartCamera.centerY);
    if (
      dxNat * store.smartCamera.scale <= rawVpW * SAFE_ZONE_HALF &&
      dyNat * store.smartCamera.scale <= rawVpH * SAFE_ZONE_HALF
    ) {
      return {
        scale: store.smartCamera.scale,
        isZoomed: store.smartCamera.scale > fitScale * 1.02,
        centered: true,
        centerX: store.smartCamera.centerX,
        centerY: store.smartCamera.centerY,
        animate: false,
        persistSmart: true,
      };
    }

    const reqScaleX =
      dxNat > 1 ? (rawVpW * ADAPTIVE_TARGET_HALF) / dxNat : Number.POSITIVE_INFINITY;
    const reqScaleY =
      dyNat > 1 ? (rawVpH * ADAPTIVE_TARGET_HALF) / dyNat : Number.POSITIVE_INFINITY;
    const neededScale = Math.min(store.smartCamera.scale, reqScaleX, reqScaleY);
    const minAdaptiveScale = Math.max(fitScale * 1.05, baseScale * ADAPTIVE_MIN_SCALE_RATIO);

    if (neededScale >= minAdaptiveScale) {
      return {
        scale: neededScale,
        isZoomed: neededScale > fitScale * 1.02,
        centered: true,
        centerX: store.smartCamera.centerX,
        centerY: store.smartCamera.centerY,
        animate: false,
        persistSmart: true,
      };
    }

    return {
      scale: baseScale,
      isZoomed: baseScale > fitScale * 1.02,
      centered: true,
      centerX: ptX,
      centerY: ptY,
      animate: Boolean(smoothScroll),
      persistSmart: true,
    };
  }

  store.smartCamera.active = false;
  return { scale: fitScale, isZoomed: false, centered: false, animate: false };
}

export function updateZoomButtons(): void {
  const isManual = typeof store.manualZoomScale === "number";
  document
    .getElementById("zoomFit")
    ?.classList.toggle("active", !isManual && store.prefs.preferredZoomMode === "fit");
  document
    .getElementById("zoomSmart")
    ?.classList.toggle("active", !isManual && store.prefs.preferredZoomMode === "smart");
  const z100 = document.getElementById("zoom100");
  if (!z100) return;
  if (isManual && store.manualZoomScale !== null) {
    z100.classList.add("active");
    z100.textContent = `${Math.round(store.manualZoomScale * 100)}%`;
  } else {
    z100.classList.toggle("active", store.prefs.preferredZoomMode === "100");
    z100.textContent = "100%";
  }
}

export function sizeAndScrollStage(
  imgEl: HTMLImageElement | null,
  viewport: HTMLElement | null,
  containerEl: HTMLElement | null,
  ev: TraceEvent | undefined,
  smoothScroll: boolean,
): DisplayPlan | null {
  if (!imgEl || !viewport || !imgEl.naturalWidth || !imgEl.naturalHeight) return null;
  const rawVpW = Math.max(240, viewport.clientWidth);
  const rawVpH = Math.max(180, viewport.clientHeight);
  const natW = imgEl.naturalWidth;
  const natH = imgEl.naturalHeight;

  const plan = computeDisplayPlan(natW, natH, rawVpW, rawVpH, ev, smoothScroll);
  const targetW = Math.round(natW * plan.scale);
  const targetH = Math.round(natH * plan.scale);
  const padX = plan.isZoomed ? Math.round(rawVpW * OVERSCROLL_RATIO) : 0;
  const padY = plan.isZoomed ? Math.round(rawVpH * OVERSCROLL_RATIO) : 0;

  const padEl = document.getElementById("stagePad");
  if (padEl) {
    padEl.style.padding = plan.isZoomed ? `${padY}px ${padX}px` : "0";
  }

  imgEl.style.width = `${targetW}px`;
  imgEl.style.height = `${targetH}px`;
  if (containerEl) {
    containerEl.style.width = `${targetW}px`;
    containerEl.style.height = `${targetH}px`;
  }
  viewport.classList.toggle("is-zoomed", plan.isZoomed);
  imgEl.classList.toggle("is-zoomed", plan.isZoomed);

  if (plan.centered && plan.isZoomed && plan.centerX !== undefined && plan.centerY !== undefined) {
    const targetX = padX + plan.centerX * plan.scale;
    const targetY = padY + plan.centerY * plan.scale;
    const maxLeft = Math.max(0, targetW + padX * 2 - rawVpW);
    const maxTop = Math.max(0, targetH + padY * 2 - rawVpH);
    const nextLeft = Math.min(maxLeft, Math.max(0, Math.round(targetX - rawVpW / 2)));
    const nextTop = Math.min(maxTop, Math.max(0, Math.round(targetY - rawVpH / 2)));

    if (viewport.scrollTo && plan.animate) {
      viewport.scrollTo({ left: nextLeft, top: nextTop, behavior: "smooth" });
    } else {
      viewport.scrollLeft = nextLeft;
      viewport.scrollTop = nextTop;
    }

    if (plan.persistSmart) {
      store.smartCamera = {
        active: true,
        scale: plan.scale,
        centerX: (nextLeft + rawVpW / 2 - padX) / plan.scale,
        centerY: (nextTop + rawVpH / 2 - padY) / plan.scale,
        natW,
        natH,
        padX,
        padY,
      };
    }
  } else if (plan.persistSmart) {
    store.smartCamera.active = false;
  }

  return plan;
}

export function scheduleStageRefit(onAfterRefit?: () => void): void {
  if (store.resizeRaf) cancelAnimationFrame(store.resizeRaf);
  store.resizeRaf = requestAnimationFrame(() => {
    store.resizeRaf = 0;
    const viewport = document.getElementById("canvasViewport");
    const ev = currentEvent();
    const imgEl = document.getElementById("stageImg") as HTMLImageElement | null;
    const frameEl = document.getElementById("stageFrame");
    if (imgEl && frameEl && viewport) sizeAndScrollStage(imgEl, viewport, frameEl, ev, false);
    const afterImg = document.getElementById("compareAfterImg") as HTMLImageElement | null;
    const compareBox = document.getElementById("compareBox");
    if (afterImg && compareBox && viewport) {
      sizeAndScrollStage(afterImg, viewport, compareBox, ev, false);
    }
    onAfterRefit?.();
  });
}
