// Shared helpers for all pages.
const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => (v === null || v === undefined ? "n/a" : (v * 100).toFixed(1) + "%");
const num = (v, d = 3) => (v === null || v === undefined ? "n/a" : Number(v).toFixed(d));
const badge = (text, cls) => `<span class="badge b-${cls || text}">${esc(text)}</span>`;

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.text();
}

function renderHeader(active) {
  const links = [["/", "Presentation"], ["/playground", "Playground"], ["/evaluation", "Evaluation"]];
  const el = document.createElement("header");
  el.className = "top";
  el.innerHTML = `<div class="inner">
      <div class="logo">Northstar <span>Guarded RAG</span></div>
      <nav>${links.map(([h, t]) => `<a href="${h}" class="${active === h ? "active" : ""}">${t}</a>`).join("")}</nav>
      <div class="mode" id="mode-badge">${badge("starting…", "skipped")}</div></div>`;
  document.body.prepend(el);
  pollStatus();
}

async function pollStatus() {
  try {
    const s = await api("/api/status");
    window.STATUS = s;
    const b = $("#mode-badge");
    if (!s.ready) {
      b.innerHTML = s.error ? badge("error: " + s.error, "bad") : badge("loading models…", "skipped");
      setTimeout(pollStatus, 1500);
      return;
    }
    b.innerHTML = s.mode === "live"
      ? badge(`LIVE · ${s.settings.llm_model} · effort ${s.settings.llm_effort}`, "ok")
      : badge("DRY MODE · no API key · deterministic", "warn");
    document.dispatchEvent(new CustomEvent("status", { detail: s }));
  } catch (e) {
    setTimeout(pollStatus, 1500);
  }
}
