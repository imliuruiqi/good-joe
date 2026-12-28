export const THEME_KEY = "iris-trace-theme";

export const SUN_SVG =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32l1.41-1.41"/></svg>';

export const MOON_SVG =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

export function applyTheme(theme: string | null | undefined, persist: boolean): void {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  const icon = document.getElementById("themeIcon");
  if (icon) icon.innerHTML = next === "dark" ? SUN_SVG : MOON_SVG;
  const btn = document.getElementById("themeToggle");
  if (btn) btn.title = next === "dark" ? "Switch to Light theme" : "Switch to Dark theme";
  if (persist) {
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      // Ignore storage failures in restricted contexts.
    }
  }
}

export function toggleTheme(): void {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark", true);
}
