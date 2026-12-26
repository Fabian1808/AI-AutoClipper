"""Estilos del dashboard: modo oscuro, minimalista, responsive, sin recursos externos."""
from __future__ import annotations

import gradio as gr

CSS = r"""
:root, .dark {
  --ac-bg: #070a11;
  --ac-bg-soft: #0b101b;
  --ac-panel: #101725;
  --ac-panel-2: #141d2f;
  --ac-border: #22304a;
  --ac-border-soft: rgba(148, 163, 184, .16);
  --ac-text: #eef2fb;
  --ac-muted: #93a1ba;
  --ac-accent: #7c5cff;
  --ac-accent-2: #2dd4bf;
  --ac-accent-3: #ffd166;
  --ac-danger: #ff5d73;
  --ac-ok: #3ddc97;
  color-scheme: dark !important;
}
html, body {
  background: var(--ac-bg) !important;
  color: var(--ac-text) !important;
  font-family: "Inter", "Ubuntu", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}
body {
  background:
    radial-gradient(1100px 520px at 8% -10%, rgba(124, 92, 255, .22), transparent 60%),
    radial-gradient(900px 500px at 100% 0%, rgba(45, 212, 191, .12), transparent 55%),
    var(--ac-bg) !important;
  background-attachment: fixed !important;
}
.gradio-container {
  max-width: 1480px !important;
  margin: 0 auto !important;
  padding: 0 22px 48px !important;
  background: transparent !important;
  color: var(--ac-text) !important;
}
footer, .footer { display: none !important; }
.gradio-container *, .gradio-container *::before, .gradio-container *::after { box-sizing: border-box; }

/* ------------------------------------------------------------------ topbar */
.ac-topbar {
  align-items: center !important;
  gap: 18px !important;
  margin: 0 0 10px !important;
  padding: 18px 0 10px !important;
  background: transparent !important;
  border: none !important;
}
.ac-brand { flex: 1 1 420px; min-width: 280px; }
.ac-brand-inner { display: flex; align-items: center; gap: 14px; }
.ac-logo {
  width: 46px; height: 46px; border-radius: 14px; flex: 0 0 46px;
  display: grid; place-items: center;
  background: linear-gradient(135deg, #7c5cff 0%, #2dd4bf 100%);
  box-shadow: 0 10px 30px rgba(124, 92, 255, .35);
}
.ac-logo svg { width: 26px; height: 26px; }
.ac-brand h1 {
  margin: 0; font-size: 22px; line-height: 1.1; font-weight: 800; letter-spacing: -.02em; color: #fff;
}
.ac-brand h1 span { background: linear-gradient(90deg, #b9a8ff, #5eead4); -webkit-background-clip: text; background-clip: text; color: transparent; }
.ac-brand p { margin: 3px 0 0; font-size: 12.5px; color: var(--ac-muted); }
.ac-project-picker {
  flex: 0 1 520px !important; min-width: 300px; max-width: 620px;
  background: rgba(16, 23, 37, .72) !important; border: 1px solid var(--ac-border) !important;
  border-radius: 16px !important; padding: 8px 10px !important; backdrop-filter: blur(10px);
}
.ac-project-picker label span { font-size: 12px !important; color: var(--ac-muted) !important; }
.ac-hardware-chip { margin: 0 0 8px !important; }
.ac-chip-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
  padding: 8px 12px; border-radius: 12px; border: 1px solid var(--ac-border-soft);
  background: rgba(11, 16, 27, .65); font-size: 12px; color: var(--ac-muted);
}
.ac-chip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--ac-border); background: rgba(20, 29, 47, .9); color: #dbe5f7; white-space: nowrap; }
.ac-chip.ok { border-color: rgba(61, 220, 151, .35); color: #9af3cb; }
.ac-chip.warn { border-color: rgba(255, 209, 102, .35); color: #ffe0a3; }
.ac-chip.bad { border-color: rgba(255, 93, 115, .4); color: #ffb3bf; }
.ac-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; box-shadow: 0 0 10px currentColor; }

/* -------------------------------------------------------------------- tabs */
#ac-tabs { margin-top: 4px !important; }
#ac-tabs .tab-nav, #ac-tabs > div:first-child > div[role="tablist"], #ac-tabs [role="tablist"] {
  display: flex !important; flex-wrap: wrap !important; gap: 6px !important;
  border-bottom: 1px solid var(--ac-border-soft) !important;
  background: transparent !important; padding: 4px 0 10px !important;
  margin-bottom: 18px !important;
}
#ac-tabs button[role="tab"] {
  border: 1px solid transparent !important; border-radius: 11px !important;
  padding: 9px 15px !important; font-size: 13.5px !important; font-weight: 650 !important;
  color: var(--ac-muted) !important; background: transparent !important;
  transition: all .18s ease !important; min-height: 0 !important; height: auto !important;
}
#ac-tabs button[role="tab"]:hover { color: #fff !important; background: rgba(124, 92, 255, .1) !important; }
#ac-tabs button[role="tab"].selected, #ac-tabs button[role="tab"][aria-selected="true"] {
  color: #fff !important;
  background: linear-gradient(135deg, rgba(124, 92, 255, .3), rgba(45, 212, 191, .18)) !important;
  border-color: rgba(124, 92, 255, .45) !important;
  box-shadow: 0 6px 22px rgba(124, 92, 255, .18);
}

/* ------------------------------------------------------------------- cards */
.ac-card {
  background: linear-gradient(180deg, rgba(20, 29, 47, .88), rgba(13, 19, 32, .92)) !important;
  border: 1px solid var(--ac-border) !important;
  border-radius: 18px !important;
  padding: 18px !important;
  box-shadow: 0 18px 40px rgba(0, 0, 0, .22);
  animation: ac-fade .25s ease both;
}
.ac-card-flat {
  background: rgba(16, 23, 37, .65) !important;
  border: 1px solid var(--ac-border-soft) !important;
  border-radius: 16px !important;
  padding: 14px !important;
}
.ac-section-title { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 0 0 12px; }
.ac-section-title h3 { margin: 0; font-size: 15px; font-weight: 750; color: #fff; letter-spacing: -.01em; }
.ac-section-title p { margin: 2px 0 0; font-size: 12.5px; color: var(--ac-muted); }
.ac-kicker { font-size: 11px; text-transform: uppercase; letter-spacing: .12em; color: #8f7cff; font-weight: 750; margin-bottom: 5px; }
.ac-hint { font-size: 12.5px; color: var(--ac-muted); line-height: 1.5; margin: 4px 0 0; }
.ac-muted { color: var(--ac-muted); }
.ac-mono { font-family: "JetBrains Mono", "DejaVu Sans Mono", ui-monospace, monospace; font-size: 12px; }

@keyframes ac-fade { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
@keyframes ac-pulse { 0%, 100% { opacity: .55; } 50% { opacity: 1; } }
@keyframes ac-shimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }

/* ------------------------------------------------------------- dashboard */
.ac-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 16px; }
.ac-stat {
  position: relative; overflow: hidden; padding: 17px 18px; border-radius: 17px;
  background: linear-gradient(155deg, rgba(23, 33, 54, .95), rgba(12, 18, 30, .95));
  border: 1px solid var(--ac-border); box-shadow: 0 14px 32px rgba(0, 0, 0, .18);
  transition: transform .18s ease, border-color .18s ease;
}
.ac-stat:hover { transform: translateY(-2px); border-color: rgba(124, 92, 255, .45); }
.ac-stat::after { content: ""; position: absolute; right: -30px; top: -40px; width: 120px; height: 120px; border-radius: 50%; background: radial-gradient(circle, var(--glow, rgba(124, 92, 255, .28)), transparent 68%); }
.ac-stat-icon { width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center; margin-bottom: 13px; background: rgba(124, 92, 255, .14); color: #b7a6ff; }
.ac-stat.green .ac-stat-icon { background: rgba(45, 212, 191, .13); color: #6ee7d4; }
.ac-stat.amber .ac-stat-icon { background: rgba(255, 209, 102, .13); color: #ffd978; }
.ac-stat.pink .ac-stat-icon { background: rgba(255, 93, 115, .13); color: #ff98a8; }
.ac-stat-label { font-size: 12px; color: var(--ac-muted); font-weight: 600; }
.ac-stat-value { font-size: 32px; font-weight: 800; letter-spacing: -.03em; line-height: 1.1; margin-top: 3px; color: #fff; }
.ac-stat-sub { font-size: 11.5px; color: var(--ac-muted); margin-top: 5px; }
.ac-recent { display: grid; grid-template-columns: 1fr; gap: 9px; }
.ac-recent-row {
  display: grid; grid-template-columns: 92px minmax(0, 1fr) auto; gap: 13px; align-items: center;
  padding: 9px; border-radius: 13px; border: 1px solid var(--ac-border-soft);
  background: rgba(11, 16, 27, .55); text-align: left;
}
.ac-thumb { width: 92px; height: 58px; border-radius: 9px; object-fit: cover; background: linear-gradient(135deg, #1e293b, #312e81); display: grid; place-items: center; color: #a5b4fc; overflow: hidden; }
.ac-thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
.ac-recent-title { font-size: 13.5px; font-weight: 700; color: #fff; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ac-recent-meta { font-size: 11.5px; color: var(--ac-muted); margin-top: 4px; display: flex; flex-wrap: wrap; gap: 5px 10px; }
.ac-recent-side { text-align: right; display: flex; flex-direction: column; align-items: flex-end; gap: 5px; }
.ac-date { font-size: 11px; color: var(--ac-muted); white-space: nowrap; }
.ac-empty {
  text-align: center; padding: 34px 20px; border: 1px dashed var(--ac-border); border-radius: 16px;
  color: var(--ac-muted); background: rgba(11, 16, 27, .45);
}
.ac-empty-icon { font-size: 28px; margin-bottom: 8px; opacity: .8; }
.ac-empty strong { display: block; color: #dce5f5; font-size: 14px; margin-bottom: 5px; }
.ac-empty p { margin: 0 auto; max-width: 520px; font-size: 12.5px; line-height: 1.55; }

/* ------------------------------------------------------------------ badges */
.ac-badge { display: inline-flex; align-items: center; gap: 5px; font-size: 10.5px; font-weight: 750; letter-spacing: .02em; padding: 3px 8px; border-radius: 999px; white-space: nowrap; border: 1px solid transparent; }
.ac-badge.blue { background: rgba(96, 165, 250, .12); color: #9ecbff; border-color: rgba(96, 165, 250, .25); }
.ac-badge.purple { background: rgba(124, 92, 255, .15); color: #c0b2ff; border-color: rgba(124, 92, 255, .3); }
.ac-badge.green { background: rgba(61, 220, 151, .12); color: #8ff0c5; border-color: rgba(61, 220, 151, .25); }
.ac-badge.amber { background: rgba(255, 209, 102, .12); color: #ffe0a3; border-color: rgba(255, 209, 102, .25); }
.ac-badge.red { background: rgba(255, 93, 115, .13); color: #ffb0bd; border-color: rgba(255, 93, 115, .28); }
.ac-badge.gray { background: rgba(148, 163, 184, .1); color: #b8c4d9; border-color: rgba(148, 163, 184, .2); }
.ac-badge.teal { background: rgba(45, 212, 191, .12); color: #8be9dd; border-color: rgba(45, 212, 191, .25); }

/* ---------------------------------------------------------------- progress */
.ac-progress-wrap { padding: 2px 0 4px; }
.ac-progress-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 7px; }
.ac-progress-phase { font-size: 13px; font-weight: 700; color: #fff; }
.ac-progress-pct { font-size: 12.5px; font-weight: 750; color: #c0b2ff; }
.ac-progress-bar { height: 10px; border-radius: 999px; background: rgba(148, 163, 184, .12); overflow: hidden; border: 1px solid rgba(148, 163, 184, .1); }
.ac-progress-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #7c5cff, #2dd4bf); transition: width .5s ease; }
.ac-progress-fill.active { background-image: linear-gradient(90deg, #7c5cff, #2dd4bf, #7c5cff); background-size: 200% 100%; animation: ac-shimmer 2.2s linear infinite; }
.ac-progress-msg { margin-top: 8px; font-size: 12.5px; color: var(--ac-muted); line-height: 1.5; whitespace: pre-wrap; }
.ac-banner { display: flex; gap: 12px; align-items: flex-start; padding: 13px 15px; border-radius: 13px; border: 1px solid var(--ac-border); background: rgba(16, 23, 37, .7); margin-top: 11px; font-size: 12.8px; line-height: 1.55; }
.ac-banner strong { color: #fff; }
.ac-banner.ok { border-color: rgba(61, 220, 151, .28); background: rgba(61, 220, 151, .07); }
.ac-banner.warn { border-color: rgba(255, 209, 102, .3); background: rgba(255, 209, 102, .07); }
.ac-banner.err { border-color: rgba(255, 93, 115, .32); background: rgba(255, 93, 115, .08); }
.ac-banner.info { border-color: rgba(124, 92, 255, .3); background: rgba(124, 92, 255, .08); }
.ac-banner-icon { font-size: 17px; line-height: 1.2; }
.ac-pipe { display: flex; flex-wrap: wrap; gap: 7px; margin: 12px 0 2px; }
.ac-step { display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 9px; font-size: 11.5px; font-weight: 650; border: 1px solid var(--ac-border-soft); color: var(--ac-muted); background: rgba(11, 16, 27, .5); }
.ac-step.done { color: #9af3cb; border-color: rgba(61, 220, 151, .25); background: rgba(61, 220, 151, .07); }
.ac-step.active { color: #fff; border-color: rgba(124, 92, 255, .45); background: rgba(124, 92, 255, .15); animation: ac-pulse 1.8s ease-in-out infinite; }

/* -------------------------------------------------------------- transcript */
.ac-transcript-meta { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 10px; }
.ac-scroll { max-height: 430px; overflow-y: auto; padding-right: 6px; scrollbar-width: thin; scrollbar-color: #334155 transparent; }
.ac-scroll::-webkit-scrollbar { width: 7px; }
.ac-scroll::-webkit-scrollbar-thumb { background: #334155; border-radius: 99px; }
.ac-seg { display: grid; grid-template-columns: 88px minmax(0, 1fr); gap: 10px; padding: 7px 9px; border-radius: 9px; }
.ac-seg:nth-child(odd) { background: rgba(148, 163, 184, .045); }
.ac-seg-time { font-family: "DejaVu Sans Mono", ui-monospace, monospace; font-size: 11px; color: #8be9dd; padding-top: 2px; }
.ac-seg-text { font-size: 13px; color: #dbe5f5; line-height: 1.55; }

/* -------------------------------------------------------------- candidates */
.ac-candidates { display: grid; grid-template-columns: 1fr; gap: 12px; }
.ac-cand {
  position: relative; padding: 15px 16px 14px; border-radius: 15px;
  border: 1px solid var(--ac-border); background: rgba(11, 16, 27, .62);
  transition: border-color .18s ease, transform .18s ease;
}
.ac-cand:hover { border-color: rgba(124, 92, 255, .42); transform: translateY(-1px); }
.ac-cand.dim { opacity: .62; }
.ac-cand-head { display: flex; align-items: flex-start; gap: 12px; }
.ac-cand-index { width: 30px; height: 30px; border-radius: 9px; flex: 0 0 30px; display: grid; place-items: center; font-weight: 800; font-size: 13px; color: #0b1020; background: linear-gradient(135deg, #b9a8ff, #5eead4); }
.ac-cand-title { flex: 1; min-width: 0; margin: 0; font-size: 14.5px; line-height: 1.3; color: #fff; font-weight: 750; }
.ac-score { flex: 0 0 auto; text-align: right; }
.ac-score-num { font-size: 22px; font-weight: 850; letter-spacing: -.03em; color: #fff; line-height: 1; }
.ac-score-num small { font-size: 11px; color: var(--ac-muted); font-weight: 600; }
.ac-score-label { font-size: 10px; color: var(--ac-muted); text-transform: uppercase; letter-spacing: .08em; margin-top: 3px; }
.ac-cand-meta { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 9px; }
.ac-cand-summary { font-size: 12.8px; color: #c5d0e4; line-height: 1.55; margin: 0 0 11px; }
.ac-scores { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 6px; margin-bottom: 10px; }
.ac-score-cell { padding: 6px 7px; border-radius: 8px; background: rgba(148, 163, 184, .06); border: 1px solid rgba(148, 163, 184, .08); }
.ac-score-cell span { display: block; font-size: 9.5px; color: var(--ac-muted); text-transform: uppercase; letter-spacing: .04em; }
.ac-score-cell b { display: block; font-size: 13px; color: #e8edf9; margin-top: 2px; }
.ac-tags { display: flex; flex-wrap: wrap; gap: 5px; }
.ac-tag { font-size: 10.5px; color: #c7d2e6; background: rgba(124, 92, 255, .1); border: 1px solid rgba(124, 92, 255, .2); padding: 2px 7px; border-radius: 6px; }
.ac-tag.kw { background: rgba(255, 209, 102, .08); border-color: rgba(255, 209, 102, .2); color: #ffe1a6; }

/* ------------------------------------------------------------------ editor */
.ac-editor-grid { align-items: flex-start !important; gap: 16px !important; }
.ac-video-shell { background: #05070c; border: 1px solid var(--ac-border); border-radius: 16px; padding: 8px; }
.ac-video-shell video { border-radius: 12px; max-height: 520px; background: #000; }
.ac-kv { display: grid; grid-template-columns: 122px minmax(0, 1fr); gap: 6px 10px; font-size: 12.5px; line-height: 1.5; }
.ac-kv dt { color: var(--ac-muted); }
.ac-kv dd { margin: 0; color: #dbe5f5; overflow-wrap: anywhere; }
.ac-desc-box { margin-top: 12px; padding: 11px 12px; border-radius: 11px; background: rgba(148, 163, 184, .055); border: 1px solid var(--ac-border-soft); font-size: 12.5px; color: #cbd6e8; line-height: 1.55; white-space: pre-wrap; }
.ac-desc-box strong { display: block; color: #fff; margin-bottom: 3px; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; }
.ac-notes { margin: 10px 0 0; padding-left: 17px; font-size: 12px; color: #ffe0a3; line-height: 1.5; }
.ac-path { font-family: "DejaVu Sans Mono", ui-monospace, monospace; font-size: 11px; color: #9fb0ca; overflow-wrap: anywhere; }

/* ----------------------------------------------------------------- exports */
.ac-exports { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 11px; }
.ac-export {
  display: grid; grid-template-columns: 86px minmax(0, 1fr); gap: 11px; padding: 10px;
  border-radius: 13px; border: 1px solid var(--ac-border-soft); background: rgba(11, 16, 27, .6);
}
.ac-export .ac-thumb { width: 86px; height: 112px; border-radius: 9px; }
.ac-export-title { font-size: 13px; font-weight: 750; color: #fff; line-height: 1.35; margin-bottom: 4px; }
.ac-export-meta { font-size: 11.5px; color: var(--ac-muted); line-height: 1.5; }
.ac-export-file { font-size: 10.5px; color: #8be9dd; margin-top: 5px; overflow-wrap: anywhere; }

/* ---------------------------------------------------------- project picker */
#ac-project-open { flex: 0 0 auto !important; min-width: 76px !important; }

/* ----------------------------------------------------- gradio refinements */
.gradio-container button.ac-primary, button.ac-primary, .ac-primary button {
  background: linear-gradient(135deg, #7c5cff 0%, #5b8cff 55%, #2dd4bf 100%) !important;
  border: none !important; color: #fff !important; font-weight: 750 !important;
  box-shadow: 0 10px 26px rgba(91, 108, 255, .3) !important;
  border-radius: 11px !important; transition: transform .15s ease, box-shadow .15s ease, filter .15s ease !important;
}
.gradio-container button.ac-primary:hover, button.ac-primary:hover, .ac-primary button:hover { transform: translateY(-1px); filter: brightness(1.06); box-shadow: 0 14px 30px rgba(91, 108, 255, .38) !important; }
.gradio-container button.ac-danger, button.ac-danger, .ac-danger button {
  border: 1px solid rgba(255, 93, 115, .35) !important; color: #ffb3bf !important; background: rgba(255, 93, 115, .08) !important; border-radius: 11px !important;
}
.gradio-container button.ac-ghost, button.ac-ghost, .ac-ghost button {
  background: rgba(148, 163, 184, .07) !important; border: 1px solid var(--ac-border) !important; color: #dbe5f5 !important; border-radius: 11px !important;
}
.gradio-container .block, .gradio-container .form, .gradio-container .panel {
  border-color: var(--ac-border-soft) !important;
}
.gradio-container label span, .gradio-container .label-wrap span { color: #cbd6e8; }
.gradio-container input[type="text"], .gradio-container input[type="number"], .gradio-container textarea, .gradio-container select {
  background: rgba(8, 12, 21, .85) !important; border-color: var(--ac-border) !important; color: #eef2fb !important; border-radius: 10px !important;
}
.gradio-container input:focus, .gradio-container textarea:focus { border-color: rgba(124, 92, 255, .65) !important; box-shadow: 0 0 0 3px rgba(124, 92, 255, .12) !important; }
.gradio-container .wrap.svelte-1ipelgc, .gradio-container [data-testid="block-info"] { color: var(--ac-muted) !important; }
.gradio-container .accordion { border: 1px solid var(--ac-border-soft) !important; border-radius: 13px !important; background: rgba(11, 16, 27, .45) !important; margin-top: 6px !important; }
.gradio-container .toast-body { background: #141d2f !important; color: #eef2fb !important; border: 1px solid var(--ac-border) !important; }
#ac-upload { border-radius: 16px !important; }
#ac-upload .wrap, #ac-upload [data-testid="file-upload"] { border-color: var(--ac-border) !important; background: rgba(11, 16, 27, .55) !important; border-radius: 14px !important; }
.ac-export-player video, .ac-preview-video video { border-radius: 12px; background: #000; }
.ac-check-list label { background: rgba(11, 16, 27, .55) !important; border: 1px solid var(--ac-border-soft) !important; border-radius: 10px !important; margin-bottom: 5px !important; padding: 8px 10px !important; }
.ac-check-list label:has(input:checked) { border-color: rgba(124, 92, 255, .45) !important; background: rgba(124, 92, 255, .1) !important; }

@media (max-width: 980px) {
  .ac-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ac-exports { grid-template-columns: 1fr; }
  .ac-scores { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .gradio-container { padding: 0 12px 36px !important; }
  .ac-project-picker { max-width: none; flex-basis: 100%; }
}
@media (max-width: 620px) {
  .ac-stats { grid-template-columns: 1fr 1fr; gap: 9px; }
  .ac-stat { padding: 13px; }
  .ac-stat-value { font-size: 26px; }
  .ac-recent-row { grid-template-columns: 70px minmax(0, 1fr); }
  .ac-recent-side { display: none; }
  .ac-thumb { width: 70px; height: 46px; }
  .ac-scores { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ac-brand h1 { font-size: 19px; }
}
"""

FORCE_DARK_JS = """
() => {
  try {
    const url = new URL(window.location.href);
    if (url.searchParams.get('__theme') !== 'dark') {
      url.searchParams.set('__theme', 'dark');
      window.location.replace(url.toString());
    }
  } catch (e) {}
}
"""


def build_theme():
    return gr.themes.Base(
        primary_hue="violet",
        secondary_hue="teal",
        neutral_hue="slate",
        radius_size="lg",
        font=["Ubuntu", "Segoe UI", "system-ui", "sans-serif"],
        font_mono=["DejaVu Sans Mono", "ui-monospace", "monospace"],
    ).set(
        body_background_fill="#070a11",
        body_background_fill_dark="#070a11",
        body_text_color="#eef2fb",
        body_text_color_dark="#eef2fb",
        block_background_fill="#101725",
        block_background_fill_dark="#101725",
        block_border_color="#22304a",
        block_border_color_dark="#22304a",
        block_label_text_color="#cbd6e8",
        block_label_text_color_dark="#cbd6e8",
        block_title_text_color="#eef2fb",
        block_title_text_color_dark="#eef2fb",
        input_background_fill="#0b101b",
        input_background_fill_dark="#0b101b",
        input_border_color="#22304a",
        input_border_color_dark="#22304a",
        button_secondary_background_fill="#141d2f",
        button_secondary_background_fill_dark="#141d2f",
        button_secondary_text_color="#eef2fb",
        button_secondary_text_color_dark="#eef2fb",
        border_color_primary="#22304a",
        border_color_primary_dark="#22304a",
    )
