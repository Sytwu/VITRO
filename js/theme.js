// light/dark toggle in the top nav. The inline script in <head> picks the first theme; a click stores the choice,
// and while nothing is stored the page follows the system setting live.
const root = document.documentElement, dark = matchMedia("(prefers-color-scheme: dark)");
const stored = () => { try { return localStorage.getItem("theme"); } catch { return null; } };
const btn = document.createElement("button");
btn.className = "theme";
btn.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path class="moon" d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5Z"/><g class="sun"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></g></svg>`;
const set = t => {
  root.dataset.theme = t;
  btn.setAttribute("aria-label", t === "dark" ? "Switch to light mode" : "Switch to dark mode");
};
btn.onclick = () => {
  const t = root.dataset.theme === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", t); } catch {}
  set(t);
};
dark.addEventListener("change", e => stored() || set(e.matches ? "dark" : "light"));
document.querySelector("nav.top .links").after(btn);
set(root.dataset.theme || (dark.matches ? "dark" : "light"));
