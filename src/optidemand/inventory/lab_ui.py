"""Self-contained responsive HTML/CSS/Plotly frontend for Manual Checkpoint 3C Inventory Lab.

Phase 6E design principles:
  - ZERO raw JSON dumps, Python identifiers, or developer-console output visible by default
    across Sections A–G. Every original payload stays accessible via collapsible
    "Technical Details / View Raw JSON" panels and allowlisted JSON download endpoints.
  - Friendly display names everywhere; exact technical keys preserved in tooltips/advanced drawers.
  - Responsive zero-overflow layout with opaque sticky table headers and @container card records.
"""

from __future__ import annotations


def render_inventory_lab_html() -> str:
    return r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>OptiDemand — Checkpoint 3C Inventory Optimization Lab</title>
<link rel="icon" href="data:,"/>
<script>
(function(){try{if(localStorage.getItem("optidemand-lab-theme")==="dark"){document.documentElement.setAttribute("data-theme","dark");}}catch(_){}})();
</script>
<script src="/static/plotly.min.js"></script>
<style>
:root{
  --bg:#f4f7fa;--surface:#ffffff;--surface2:#f5f8fb;--surface3:#f9fbfd;
  --border:#d4dee8;--text:#17283c;--muted:#50657a;--accent:#036a91;--accent-fg:#ffffff;
  --good:#087955;--warn:#a45107;--bad:#b52d3c;--violet:#7043b5;
  --header-bg:linear-gradient(135deg,#ffffff 0%,#eff6fa 100%);--nav-bg:#ffffff;
  --banner-fg:#854609;--info-fg:#125778;--winner-fg:#11603c;--stale-fg:#884009;
  --ref-bg:#eff7ff;--hero-bg:linear-gradient(135deg,#e7f8fa,#f5fbff);--hero-val:#16364d;--hero-sub:#334b62;
  --seg-bg:#eff7ff;--seg-fg:#334b62;--seg-border:#cbd9e4;--seg-hover-fg:#16364d;
  --th-bg:rgb(237,243,248);--th-fg:#334b62;--th-border:#94a3b8;--row-even:#f6f9fc;
  --summary-fg:#174d89;--code-bg:#f2f6fa;--code-fg:#2a4055;--eq-fg:#075985;--h4-fg:#334b62;
  --b-good-fg:#11603c;--b-warn-fg:#854609;--b-bad-fg:#aa2030;--b-info-fg:#075985;--b-muted-fg:#334b62;
  --help-fg:#53677d;--caption-fg:#50657a;--scores-fg:#324d62;--hover-link-fg:#075985;
  --prog-grad:linear-gradient(90deg,#036a91,#087955);--txt-warn:#854609;--txt-bad:#aa2030;
}
:root[data-theme="dark"]{
  --bg:#0b1220;--surface:#162033;--surface2:#1f2d47;--surface3:#0f172a;
  --border:#2d3d59;--text:#e6edf7;--muted:#93a4bd;--accent:#38bdf8;--accent-fg:#09101d;
  --good:#22c55e;--warn:#f59e0b;--bad:#ef4444;--violet:#a78bfa;
  --header-bg:linear-gradient(135deg,#09101d 0%,#132346 100%);--nav-bg:#080e1a;
  --banner-fg:#fde68a;--info-fg:#bae6fd;--winner-fg:#dcfce7;--stale-fg:#fef3c7;
  --ref-bg:#122038;--hero-bg:linear-gradient(135deg,#0f2942,#133c55);--hero-val:#f8fafc;--hero-sub:#cbd5e1;
  --seg-bg:#122038;--seg-fg:#cbd5e1;--seg-border:#354b6e;--seg-hover-fg:#f8fafc;
  --th-bg:rgb(22,33,52);--th-fg:#cbd5e1;--th-border:#475569;--row-even:rgba(15,23,42,0.28);
  --summary-fg:#93c5fd;--code-bg:#070c16;--code-fg:#e2e8f0;--eq-fg:#7dd3fc;--h4-fg:#cbd5e1;
  --b-good-fg:#86efac;--b-warn-fg:#fde68a;--b-bad-fg:#fca5a5;--b-info-fg:#7dd3fc;--b-muted-fg:#cbd5e1;
  --help-fg:#7c93b0;--caption-fg:#93a7c2;--scores-fg:#cbd5e1;--hover-link-fg:#e6edf7;
  --prog-grad:linear-gradient(90deg,#38bdf8,#22c55e);--txt-warn:#fde68a;--txt-bad:#fca5a5;
}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);font-size:14px;line-height:1.5;transition:background-color 0.15s,color 0.15s}
header{background:var(--header-bg);border-bottom:1px solid var(--border);padding:16px 22px}
.hdr-top{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap}
.theme-toggle{display:inline-flex;align-items:center;gap:6px;background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:999px;padding:6px 12px;cursor:pointer;font-size:12px;font-weight:600;white-space:nowrap}
.theme-toggle:hover{border-color:var(--accent);color:var(--accent)}
.theme-toggle svg{width:15px;height:15px;flex:0 0 auto}
header h1{margin:0;font-size:clamp(18px,2.2vw,23px);font-weight:750;letter-spacing:-0.015em}
.sub{color:var(--muted);font-size:12px;margin-top:3px}
.banner{background:rgba(245,158,11,0.11);border:1px solid rgba(245,158,11,0.42);color:var(--banner-fg);padding:9px 14px;border-radius:8px;margin-top:10px;font-size:12px}
.info-banner{background:rgba(56,189,248,0.10);border:1px solid rgba(56,189,248,0.40);color:var(--info-fg);padding:10px 14px;border-radius:9px;margin-bottom:14px;font-size:12.5px}
.winner-banner{background:rgba(34,197,94,0.10);border:1px solid rgba(34,197,94,0.45);color:var(--winner-fg);padding:12px 15px;border-radius:10px;margin-bottom:14px;font-size:13px}
.stale-banner{background:rgba(245,158,11,0.18);border:1px solid rgba(245,158,11,0.6);color:var(--stale-fg);padding:9px 14px;border-radius:8px;margin:10px 0;font-size:12px;font-weight:600;display:none}
.ref-card{background:var(--ref-bg);border:1px solid #3b82f6;border-radius:10px;padding:12px 15px;margin-bottom:14px;font-size:13px}
.diag-card{background:rgba(239,68,68,0.10);border:1px solid rgba(239,68,68,0.55);border-radius:10px;padding:12px 15px;margin-bottom:14px;font-size:13px;display:none}
.txt-warn{color:var(--txt-warn)}
.txt-bad{color:var(--txt-bad)}
nav.tabs{display:flex;gap:6px;flex-wrap:wrap;background:var(--nav-bg);padding:10px 22px;border-bottom:1px solid var(--border);position:sticky;top:0;z-index:30}
nav.tabs button{background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 13px;cursor:pointer;font-size:13px;font-weight:600;transition:border-color 0.15s,background 0.15s}
nav.tabs button:hover{border-color:var(--accent)}
nav.tabs button.active{background:var(--accent);color:var(--accent-fg);border-color:var(--accent)}
main{max-width:1480px;margin:0 auto;padding:18px 22px 48px}
section.tab{display:none}
section.tab.active{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,185px),1fr));gap:12px;margin-bottom:14px}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px 14px;min-width:0}
.kpi .label{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:0.045em;font-weight:600}
.kpi .val{font-size:clamp(18px,2vw,23px);font-weight:750;margin-top:4px;overflow-wrap:anywhere}
.kpi .hint{color:var(--muted);font-size:11.5px;margin-top:3px;overflow-wrap:anywhere}
.hero-grid{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,2fr);gap:14px;margin-bottom:14px}
@media (max-width:860px){.hero-grid{grid-template-columns:minmax(0,1fr)}}
.hero-order{background:var(--hero-bg);border:1px solid rgba(56,189,248,0.55);border-radius:12px;padding:18px;display:flex;flex-direction:column;justify-content:center}
.hero-order .hl{color:var(--info-fg);font-size:11px;text-transform:uppercase;letter-spacing:0.06em;font-weight:700}
.hero-order .hv{font-size:clamp(32px,4vw,44px);font-weight:800;line-height:1.1;margin:6px 0;color:var(--hero-val)}
.hero-order .hs{color:var(--hero-sub);font-size:12.5px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px 18px;margin-bottom:16px;min-width:0}
.card h2,.card h3{margin:0 0 6px 0;font-size:15.5px;font-weight:700}
.card h4{margin:10px 0 5px 0;font-size:13.5px;color:var(--h4-fg)}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:16px}
.grid2>*{min-width:0}
.grid2:has(table){grid-template-columns:minmax(0,1fr)}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:12px}
.stack1{display:grid;grid-template-columns:minmax(0,1fr);gap:16px}
.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,155px),1fr));gap:10px;margin-bottom:12px}
.ctrl label{display:block;font-size:11px;color:var(--muted);margin-bottom:3px;font-weight:600}
.ctrl .help{display:block;font-size:10px;color:var(--help-fg);margin-top:2px}
.ctrl input,.ctrl select{width:100%;min-width:0;background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:13px}
.seg-bar,.preset-bar{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 12px}
.seg-btn,.preset-btn{background:var(--seg-bg);color:var(--seg-fg);border:1px solid var(--seg-border);border-radius:7px;padding:5px 11px;font-size:12px;font-weight:600;cursor:pointer}
.seg-btn:hover,.preset-btn:hover{border-color:var(--accent);color:var(--seg-hover-fg)}
.seg-btn.active{background:var(--accent);color:var(--accent-fg);border-color:var(--accent)}
.btn{background:var(--accent);color:var(--accent-fg);border:none;border-radius:8px;padding:8px 16px;font-weight:700;cursor:pointer;font-size:13px}
.btn-ghost{background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:7px;padding:5px 10px;font-size:12px;font-weight:600;cursor:pointer}
.btn-ghost:hover{border-color:var(--accent)}
.btn:disabled{opacity:0.6;cursor:wait}
.stale-dim{opacity:0.45;transition:opacity 0.2s}
.table-wrap{container-type:inline-size;width:100%;max-height:460px;overflow-y:auto;border:1px solid var(--border);border-radius:8px;background:var(--surface)}
table{width:100%;border-collapse:separate;border-spacing:0;font-size:12px;table-layout:auto}
th,td{padding:8px 9px;border-bottom:1px solid var(--border);text-align:right;vertical-align:top;white-space:normal;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
thead th{color:var(--th-fg);font-weight:700;background:var(--th-bg);position:sticky;top:0;z-index:5;border-bottom:2px solid var(--th-border);box-shadow:0 1px 0 var(--th-border)}
tbody tr:nth-child(even) td{background:var(--row-even)}
tbody tr:nth-child(odd) td{background:var(--surface)}
@container (max-width:980px){
  table,tbody,tr{display:block;width:100%}
  thead{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}
  tbody tr{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(140px,100%),1fr));gap:6px 10px;padding:10px 12px;border-bottom:2px solid var(--th-border);background:var(--surface)}
  tbody td,tbody td:first-child{text-align:left;border-bottom:none;padding:2px 0;background:transparent !important}
  tbody td::before{content:attr(data-caption);display:block;color:var(--caption-fg);font-size:10px;text-transform:uppercase;letter-spacing:0.03em;margin-bottom:2px}
}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;white-space:normal}
.b-good{background:rgba(34,197,94,0.18);color:var(--b-good-fg)}
.b-warn{background:rgba(245,158,11,0.18);color:var(--b-warn-fg)}
.b-bad{background:rgba(239,68,68,0.18);color:var(--b-bad-fg)}
.b-info{background:rgba(56,189,248,0.18);color:var(--b-info-fg)}
.b-muted{background:rgba(148,163,184,0.18);color:var(--b-muted-fg)}
.chart{width:100%;min-height:330px;min-width:0}
.adj-flow{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px}
.adj-step{background:var(--surface3);border:1px solid var(--border);border-radius:8px;padding:7px 11px;font-size:12px;min-width:125px}
.adj-step.changed{border-color:var(--warn);background:rgba(245,158,11,0.10)}
.adj-arrow{color:var(--muted);font-weight:700}
details.tech-details{margin-top:12px;border:1px solid var(--border);border-radius:8px;background:var(--surface3);padding:8px 12px}
details.tech-details>summary{cursor:pointer;color:var(--summary-fg);font-size:12px;font-weight:600;user-select:none;list-style:none}
details.tech-details>summary::-webkit-details-marker{display:none}
details.tech-details>summary::before{content:"▸ ";color:var(--accent)}
details.tech-details[open]>summary::before{content:"▾ "}
.tech-actions{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.json-box{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:11.5px;background:var(--code-bg);padding:10px 12px;border-radius:6px;border:1px solid var(--border);white-space:pre-wrap;overflow-wrap:anywhere;max-height:340px;overflow-y:auto;margin:6px 0 0 0;color:var(--code-fg)}
.math-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:12px}
.math-box{background:var(--surface3);border:1px solid var(--border);border-radius:9px;padding:12px 14px}
.math-eq{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12.5px;color:var(--eq-fg);background:var(--code-bg);padding:7px 10px;border-radius:6px;margin:6px 0;overflow-wrap:anywhere}
.timeline-bar{display:flex;width:100%;border-radius:10px;overflow:hidden;border:1px solid var(--border);margin:10px 0}
.tl-seg{padding:10px 10px;text-align:center;font-size:11.5px;font-weight:600;color:#ffffff;min-width:0;overflow-wrap:break-word;display:flex;flex-direction:column;justify-content:center;gap:2px}
.tl-seg+.tl-seg{border-left:1px solid rgba(15,23,42,0.55)}
@media (max-width:820px){
  .timeline-bar{flex-direction:column}
  .tl-seg{flex:none !important;width:100%;flex-direction:row;justify-content:space-between;align-items:center;text-align:left;padding:10px 14px;gap:10px}
  .tl-seg br{display:none}
  .tl-seg+.tl-seg{border-left:none;border-top:1px solid rgba(15,23,42,0.65)}
  .tl-seg small{font-size:11px;opacity:0.92;white-space:nowrap}
}
.event-flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr));gap:8px;margin-top:10px}
.ev-node{background:var(--surface3);border:1px solid var(--border);border-left:3px solid var(--accent);border-radius:7px;padding:8px 10px;font-size:12px}
.ev-num{color:var(--accent);font-weight:800;margin-right:4px}
.prog-track{width:100%;height:14px;background:var(--code-bg);border:1px solid var(--border);border-radius:999px;overflow:hidden;margin:6px 0}
.prog-fill{height:100%;background:var(--prog-grad);transition:width 0.3s}
.cmd-row{display:flex;gap:8px;align-items:center;background:var(--code-bg);border:1px solid var(--border);border-radius:7px;padding:7px 10px;margin:6px 0}
.cmd-row code{flex:1;min-width:0;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;color:var(--code-fg);overflow-wrap:anywhere}
ul.clean{margin:6px 0;padding-left:18px}
ul.clean li{margin-bottom:4px;font-size:12.5px}
.dl-link{display:inline-block;text-decoration:none;background:var(--surface2);color:var(--text);border:1px solid var(--border);border-radius:7px;padding:5px 10px;font-size:12px;font-weight:600}
.dl-link:hover{border-color:var(--accent);color:var(--hover-link-fg)}
@media (max-width:480px){
  header,nav.tabs,main{padding-left:12px;padding-right:12px}
  .card{padding:12px}
  nav.tabs button{font-size:12px;padding:6px 9px}
}
#fcControls[hidden]{display:none}
#fcScores{font-variant-numeric:tabular-nums;color:var(--scores-fg)}
</style>
</head>
<body>
<header>
  <div class="hdr-top">
    <div>
      <h1>OptiDemand — Checkpoint 3C Inventory Optimization Lab</h1>
      <div class="sub">Chronological Simulation • Monte Carlo Risk &amp; Calibration • HiGHS MILP Budget Optimizer • Policy Attribution &amp; Methodology</div>
    </div>
    <button type="button" id="themeToggle" class="theme-toggle" aria-label="Toggle color theme" aria-pressed="false"></button>
  </div>
  <div class="banner"><strong>Simulation Disclosure:</strong> Official M5 provides recorded sales and retail selling prices only — not wholesale cost, on-hand inventory, supplier lead times, or confirmed stockouts. Recorded zero sales are <strong>not</strong> confirmed stockouts, and all costs are simulated under explicit assumptions. Final holdout boundaries remain locked.</div>
  <div class="banner" style="background:rgba(220,38,38,0.09);border-color:rgba(220,38,38,0.42)"><strong>Timing Correction (RC2-C34):</strong> Frozen Phase 6 M5 tables preserved in this lab used <code>weekly[t // 7]</code> (7 days early: <code>d_1802..d_1814</code> instead of <code>d_1809..d_1821</code> at review <code>d_1808</code>; <strong>no</strong> future-target leakage). In the separately versioned corrected EOD <code>(t+1)//7</code> recomputation (<code>rc2_c34_full30k_112d.json</code> / <code>rc2_c34_attribution.json</code>, conserved): 10-store SN7 (R,S) <strong>$854,902.55</strong> (−10.90%), SN7 (R,s,S)+EOQ <strong>$457,680.69</strong> (−8.37%), STSB7 (R,s,S)+EOQ <strong>$477,866.82</strong> (−7.05%), LGBM (R,S) <strong>$1,048,976.60</strong> (−6.23%), LGBM (R,s,S)+EOQ <strong>$484,673.72</strong> (−5.37%; +$26,993.02 / +5.90% vs SN7); 3-store Shapley headline <strong>−41.80%</strong> (Policy+EOQ 79.26%).</div>
</header>

<nav class="tabs" id="tabBar" role="tablist" aria-label="Inventory Lab Sections">
  <button role="tab" aria-selected="true" data-tab="secA" class="active">A. Overview</button>
  <button role="tab" aria-selected="false" data-tab="secB">B. Product Planner</button>
  <button role="tab" aria-selected="false" data-tab="secC">C. Timeline &amp; Ledger</button>
  <button role="tab" aria-selected="false" data-tab="secD">D. Policy &amp; Attribution</button>
  <button role="tab" aria-selected="false" data-tab="secE">E. Monte Carlo Lab</button>
  <button role="tab" aria-selected="false" data-tab="secF">F. Budget Optimizer</button>
  <button role="tab" aria-selected="false" data-tab="secG">G. Methodology</button>
</nav>

<main>
  <!-- SECTION A: OVERVIEW -->
  <section id="secA" class="tab active">
    <div id="winnerBanner" class="winner-banner"></div>
    <div id="ovKpis" class="kpis"></div>
    <div class="grid2">
      <div class="card">
        <h3>Multi-Cycle Relevant Cost Breakdown ($, Lower is Better)</h3>
        <div class="sub">9,147 products across 3 stores (CA_1, TX_2, WI_2) • 112-day pre-holdout evaluation • 56-day warm-up • Lost sales • $2.00 fixed order fee</div>
        <div id="ovCostChart" class="chart"></div>
      </div>
      <div class="card">
        <h3>Service Level Metrics (%, Higher is Better) — Independent Axis</h3>
        <div class="sub">Unit fill rate vs complete 7-day cycle service level (no stockout during cycle)</div>
        <div id="ovServiceChart" class="chart"></div>
      </div>
    </div>
    <div class="card">
      <h3>Primary Policy Comparison (112-Day Pre-Holdout, 9,147 Store-SKU Series)</h3>
      <div class="table-wrap"><table id="ovTable"></table></div>
      <div id="ovTechWrap"></div>
    </div>
    <div class="card" id="ovFull10Card" style="display:none">
      <h3>Full-Scale 30,490-SKU 112-Day Comparison (All 10 Stores — 3,414,880 SKU-Days)</h3>
      <div class="sub" id="ovFull10Sub"></div>
      <div class="table-wrap"><table id="ovFull10Table"></table></div>
      <h4 style="margin-top:14px">3-Store vs 10-Store Replication (Paired 7-Day Overlapping Moving-Block Bootstrap)</h4>
      <div class="sub">Matched policy definitions across both populations — every forecaster uses its own expanding out-of-fold empirical block residual pool ($2.00 fixed order fee).</div>
      <div class="table-wrap"><table id="ovFull10CmpTable"></table></div>
      <div id="ovFull10TechWrap"></div>
    </div>
    <div class="stack1">
      <div class="card">
        <h3>Single-Cycle 30,490-SKU Fold 4 Scale Check (28 Days, Pre-Holdout)</h3>
        <div class="sub">Single-cycle check using preserved Fold 4 predictions (normal safety-stock fallback). Kept distinct from the 112-day study.</div>
        <div class="table-wrap"><table id="ov30kTable"></table></div>
      </div>
      <div class="card">
        <h3>Holdout Continuity Reference <span class="badge b-warn">Already Examined — Not Unseen</span></h3>
        <div class="sub">Days 1914–1941 (30,490 series, 28 days). Shown strictly for continuity with Phase 5 — never used for tuning.</div>
        <div class="table-wrap"><table id="ovHoTable"></table></div>
      </div>
    </div>
  </section>

  <!-- SECTION B: PRODUCT PLANNER -->
  <section id="secB" class="tab">
    <div class="card">
      <h2>Live Individual Product Replenishment Planner</h2>
      <div class="controls">
        <div class="ctrl"><label for="bStore">Store</label><select id="bStore"><option>CA_1</option><option>TX_2</option><option>WI_2</option></select></div>
        <div class="ctrl"><label for="bCat">Category</label><select id="bCat"><option value="ALL">All Categories</option><option>FOODS</option><option>HOBBIES</option><option>HOUSEHOLD</option></select></div>
        <div class="ctrl"><label for="bSearch">Search Product</label><input id="bSearch" placeholder="e.g. FOODS_1_012"/></div>
        <div class="ctrl"><label for="bItem">Product</label><select id="bItem"></select></div>
        <div class="ctrl"><label for="bPolicy">Replenishment Policy</label><select id="bPolicy"></select></div>
        <div class="ctrl"><label for="bMode">Shortage Mode</label><select id="bMode"><option value="lost_sales">Lost Sales</option><option value="backorder">Backorder</option></select></div>
      </div>
      <div class="controls">
        <div class="ctrl"><label for="bOh">Current On-Hand</label><input id="bOh" type="number" step="1" min="0" value="25"/></div>
        <div class="ctrl"><label for="bOo">Outstanding Orders</label><input id="bOo" type="number" step="1" min="0" value="0"/></div>
        <div class="ctrl"><label for="bL">Lead Time (days)</label><input id="bL" type="number" step="1" min="0" max="21" value="7"/></div>
        <div class="ctrl"><label for="bR">Review Period (days)</label><input id="bR" type="number" step="1" min="1" max="14" value="7"/></div>
        <div class="ctrl"><label for="bSLPct">Target Cycle SL (%)</label><input id="bSLPct" type="number" step="1" min="50" max="99" value="90"/></div>
        <div class="ctrl"><label for="bFRPct">Target Fill Rate (%)</label><input id="bFRPct" type="number" step="1" min="50" max="99" value="95"/></div>
        <div class="ctrl"><label for="bMarginPct">Gross Margin (%)</label><input id="bMarginPct" type="number" step="5" min="5" max="85" value="30"/></div>
        <div class="ctrl"><label for="bHoldPct">Annual Holding Rate (%)</label><input id="bHoldPct" type="number" step="5" min="0" max="150" value="25"/></div>
        <div class="ctrl"><label for="bFix">Fixed Order Fee ($)</label><input id="bFix" type="number" step="0.5" min="0" value="2.0"/></div>
        <div class="ctrl"><label for="bMoq">Minimum Order Qty</label><input id="bMoq" type="number" step="1" min="0" value="0"/></div>
        <div class="ctrl"><label for="bPack">Case Pack Size</label><input id="bPack" type="number" step="1" min="1" value="1"/></div>
        <div class="ctrl"><label for="bCap">Storage Cap (units)</label><input id="bCap" type="number" step="1" min="0" placeholder="Optional"/></div>
      </div>
      <button class="btn" id="bRun">Recalculate Live Plan &amp; Timeline</button>
      <span id="bStatus" class="sub" style="margin-left:10px"></span>
    </div>

    <div id="bHeroWrap" class="hero-grid">
      <div class="hero-order">
        <div class="hl">Recommended Order Quantity</div>
        <div class="hv" id="bHeroQty">—</div>
        <div class="hs" id="bHeroSub">Select a product to compute a live replenishment plan.</div>
        <div id="bBindingBadge" style="margin-top:10px"></div>
      </div>
      <div id="bKpis" class="kpis" style="margin-bottom:0"></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>Inventory Composition vs Target Order-Up-To Level</h3>
        <div class="sub">Compares current inventory position + recommended order against expected protection-period demand + safety stock.</div>
        <div id="bCompChart" class="chart"></div>
        <h4>Order Constraint Adjustments (MOQ, Case Pack &amp; Capacity)</h4>
        <div id="bAdjFlow" class="adj-flow"></div>
      </div>
      <div class="card">
        <h3>Empirical Protection-Period Demand Distribution</h3>
        <div class="sub">1,000 moving-block bootstrap demand paths over the active protection period.</div>
        <div id="bLtdChart" class="chart"></div>
      </div>
    </div>

    <div class="card">
      <h3 id="fcHeading">Demand and forecast comparison</h3>
      <div class="controls" id="fcControls">
        <div class="ctrl"><label for="fcMain">Primary model</label><select id="fcMain"></select></div>
        <div class="ctrl"><label for="fcOther">Compare with</label><select id="fcOther"></select></div>
        <div class="ctrl"><label for="fcDays">Forecast horizon</label><select id="fcDays">
          <option value="7">7 days</option><option value="14">14 days</option><option value="28" selected>28 days</option>
        </select></div>
        <div class="ctrl"><label for="fcPast">History</label><select id="fcPast">
          <option value="14">14 days</option><option value="28">28 days</option><option value="56" selected>56 days</option>
        </select></div>
      </div>
      <div class="sub" id="fcScores" aria-live="polite"></div>
      <div id="bFcChart" class="chart"></div>
      <div class="info-banner" id="bProtExplain" style="margin-top:12px;margin-bottom:0"></div>
      <details class="tech-details" id="bMathDetails">
        <summary>Expand Step-by-Step Mathematical Calculations &amp; Raw API Response</summary>
        <div id="bStepMath" class="math-grid" style="margin-top:10px"></div>
        <details class="tech-details" style="margin-top:10px">
          <summary>View Raw JSON Response</summary>
          <pre id="bRawJson" class="json-box"></pre>
        </details>
      </details>
    </div>
  </section>

  <!-- SECTION C: TIMELINE & LEDGER -->
  <section id="secC" class="tab">
    <div class="card">
      <h2>SKU Inventory Timeline (Days 1858–1913, Live from Product Planner)</h2>
      <div class="sub">Tracks physical closing stock, inventory position, daily demand, receipts, purchase orders placed, and stockouts/backorders.</div>
      <div id="cTimelineChart" class="chart" style="min-height:400px"></div>
    </div>
    <div class="card">
      <h3>Complete 56-Day Transaction Ledger</h3>
      <div class="table-wrap"><table id="cLedgerTable"></table></div>
    </div>
  </section>

  <!-- SECTION D: POLICY & ATTRIBUTION -->
  <section id="secD" class="tab">
    <div id="dReconBanner" class="info-banner"></div>
    <div id="dHeadlineKpis" class="kpis"></div>

    <div class="grid2">
      <div class="card">
        <h3>Cost Decomposition Waterfall</h3>
        <div class="sub">Decomposes the matched baseline delta from Seasonal Naive (R, S) Normal SS to LightGBM (R, s, S) + EOQ Block SS.</div>
        <div class="seg-bar" id="dPathBar">
          <button class="seg-btn active" data-path="shapley">Order-Independent Shapley (2³ Cube)</button>
          <button class="seg-btn" data-path="forward">Forward: Policy/EOQ → SS → Forecast</button>
          <button class="seg-btn" data-path="reverse">Reverse: Forecast → Policy/EOQ → SS</button>
        </div>
        <div id="dWaterfallChart" class="chart" style="min-height:360px"></div>
        <div id="dPathExplain" class="sub" style="margin-top:6px"></div>
      </div>
      <div class="card">
        <h3>Paired 7-Day Moving-Block Bootstrap Effects (95% CI)</h3>
        <div class="sub">106 overlapping 7-day calendar windows × 1,000 replicates. Intervals crossing $0 are statistically indistinguishable.</div>
        <div id="dForestChart" class="chart" style="min-height:390px"></div>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>Order-Independent Shapley Attribution Across 3 Complete Cubes</h3>
        <div class="sub">Exact 3-player Shapley values computed strictly from measured 2×2×2 factorial combinations — no missing cells fabricated.</div>
        <div class="seg-bar" id="dCubeBar">
          <button class="seg-btn active" data-cube="headline_cube">Headline Cube ($2 Fee)</button>
          <button class="seg-btn" data-cube="eoq_cube_within_rss">EOQ Cube inside (R, s, S)</button>
          <button class="seg-btn" data-cube="order_fee_interaction_cube">Order-Fee Interaction ($0 vs $2)</button>
        </div>
        <div id="dShapleyChart" class="chart" style="min-height:280px"></div>
        <div id="dShapleyPills" class="kpis" style="margin-top:8px;margin-bottom:0"></div>
      </div>
      <div class="card">
        <h3>Ordering-Fee Sensitivity Curves ($0.00 / $0.25 / $2.00 per Order Line)</h3>
        <div class="sub">Shows how high per-line ordering fees penalize weekly (R, S) ordering and elevate EOQ batching benefits.</div>
        <div id="dFeeChart" class="chart" style="min-height:345px"></div>
      </div>
    </div>

    <div class="card">
      <h3>Interactive Matched Experiment Matrix (9,147 Series, 112 Days)</h3>
      <div class="sub">Every forecaster uses its own strictly causal expanding out-of-fold residual pool under identical costs and opening stock.</div>
      <div class="controls" style="margin-top:8px">
        <div class="ctrl"><label for="dFiltFc">Forecast Model</label><select id="dFiltFc"><option value="ALL">All Forecasts</option></select></div>
        <div class="ctrl"><label for="dFiltPol">Replenishment Policy</label><select id="dFiltPol"><option value="ALL">All Policies</option></select></div>
        <div class="ctrl"><label for="dFiltEoq">EOQ Lot Sizing</label><select id="dFiltEoq"><option value="ALL">All</option><option value="on">EOQ Enabled</option><option value="off">EOQ Disabled</option></select></div>
        <div class="ctrl"><label for="dFiltSs">Safety Stock Method</label><select id="dFiltSs"><option value="ALL">All Methods</option></select></div>
      </div>
      <div id="dMatrixCount" class="sub" style="margin-bottom:6px"></div>
      <div class="table-wrap"><table id="dMatrixTable"></table></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>Cost–Service Trade-off Sweep (★ = Nondominated Pareto Point)</h3>
        <div class="sub">Target service level 75% → 98%, lost-sales mode, 9,147 SKUs. Lower cost &amp; higher fill rate = bottom-right.</div>
        <div id="dParetoChart" class="chart" style="min-height:370px"></div>
      </div>
      <div class="card">
        <h3>Gross Margin Sensitivity (15% / 30% / 45% Retail-to-Wholesale Proxy)</h3>
        <div id="dMarginChart" class="chart" style="min-height:370px"></div>
      </div>
    </div>

    <div class="card">
      <h3>Store-Level Relevant Cost Breakdown (Lost-Sales Mode)</h3>
      <div id="dStoreChart" class="chart"></div>
    </div>

    <div class="card">
      <h3>Backorder Mode Comparison (Full Width — Separate Cost Definition)</h3>
      <div class="sub">Includes backorder event penalty + daily backlog carrying + terminal unresolved backlog continuation liability.</div>
      <div class="table-wrap"><table id="dBoTable"></table></div>
    </div>

    <div class="card">
      <h3>Plain-Language Findings &amp; Statistical Limitations</h3>
      <div id="dFindingsText"></div>
      <div id="dTechWrap"></div>
    </div>
  </section>

  <!-- SECTION E: MONTE CARLO & FOLD 4 VALIDATION -->
  <section id="secE" class="tab">
    <div class="card">
      <h2>Live Monte Carlo Scenario Lab (Selected SKU, Frozen Origin Day 1885 CRN)</h2>
      <div class="controls">
        <div class="ctrl"><label for="eDMult">Demand Multiplier</label><input id="eDMult" type="number" step="0.05" min="0.2" max="2.5" value="1.0"/></div>
        <div class="ctrl"><label for="eLtDelta">Lead-Time Delta (days)</label><input id="eLtDelta" type="number" step="1" min="-5" max="10" value="0"/></div>
        <div class="ctrl"><label for="eVarDelay">Variable Supplier Delay</label><select id="eVarDelay"><option value="false">Fixed Lead Time</option><option value="true">Stochastic (+0 to +3 days)</option></select></div>
        <div class="ctrl"><label for="eHMult">Holding Multiplier</label><input id="eHMult" type="number" step="0.1" min="0.2" max="4" value="1.0"/></div>
        <div class="ctrl"><label for="eSMult">Shortage Multiplier</label><input id="eSMult" type="number" step="0.2" min="0.2" max="4" value="1.0"/></div>
        <div class="ctrl"><label for="ePaths">Simulation Paths (CRN)</label><select id="ePaths"><option value="100">100</option><option value="200" selected>200</option><option value="500">500</option><option value="1000">1000</option></select></div>
      </div>
      <button class="btn" id="eRun">Run Live Monte Carlo CRN Simulation</button>
      <span id="eStatus" class="sub" style="margin-left:10px"></span>
    </div>
    <div class="grid2">
      <div class="card"><h3>On-Hand Inventory Trajectory Fan Chart (P10–P95)</h3><div id="eFanChart" class="chart"><div class="sub" style="padding:24px 0;text-align:center">Click <strong>Run Live Monte Carlo CRN Simulation</strong> above to render the trajectory fan chart.</div></div></div>
      <div class="card"><h3>Total Relevant Cost Distribution Across CRN Paths</h3><div id="eCostHist" class="chart"><div class="sub" style="padding:24px 0;text-align:center">Click <strong>Run Live Monte Carlo CRN Simulation</strong> above to render the cost distribution histogram.</div></div></div>
    </div>

    <div class="card">
      <h3>Held-Out Fold 4 Protection-Period Distribution Validation &amp; Calibration (Phase 6E)</h3>
      <div id="eCalDisclosure" class="banner" style="margin-top:4px;margin-bottom:12px"></div>
      <div id="eLtdKpis" class="kpis"></div>
      <div class="grid2">
        <div>
          <h4>Nominal vs Empirical Coverage (%) Across Methods</h4>
          <div class="sub">Dashed reference lines show nominal targets: 80% (P10–P90), 90% (P90), and 95% (P95).</div>
          <div id="eCovChart" class="chart" style="min-height:340px"></div>
        </div>
        <div>
          <h4>Mean Upper Bound (P90) &amp; Interval Width Comparison (Units)</h4>
          <div class="sub">Demonstrates ~50% conservatism bloat from naively summing daily P90 forecasts vs calibrated cumulative distributions.</div>
          <div id="eWidthChart" class="chart" style="min-height:340px"></div>
        </div>
      </div>
      <div class="card" style="margin-top:12px;background:var(--surface3)">
        <h4>Calibration Method Comparison, Winkler Score &amp; Downstream Fold 4 Inventory Cost</h4>
        <div class="table-wrap"><table id="eCalTable"></table></div>
        <div id="eCalConclusion" class="sub" style="margin-top:8px;color:var(--h4-fg)"></div>
      </div>
      <div style="margin-top:14px">
        <h4>Baseline Block-Bootstrap Undercoverage Segmentation</h4>
        <div class="seg-bar" id="eSegBar">
          <button class="seg-btn active" data-seg="by_regime">By Demand Regime</button>
          <button class="seg-btn" data-seg="by_store">By Store</button>
          <button class="seg-btn" data-seg="by_category">By Category</button>
        </div>
        <div id="eSegChart" class="chart" style="min-height:300px"></div>
        <div class="table-wrap" style="margin-top:10px"><table id="eSegTable"></table></div>
      </div>
      <div id="eLtdTechWrap"></div>
    </div>

    <div class="card">
      <h3>Precomputed 300-SKU Portfolio Stress Scenarios (Synthetic Tagged)</h3>
      <div class="table-wrap"><table id="eStressTable"></table></div>
    </div>
    <div class="card" id="eAuditCard" style="display:none">
      <h3>Extended Robustness Audit: Tail Risk (CVaR95), Cross-SKU Dependence &amp; Disruptions</h3>
      <div class="table-wrap"><table id="eAuditTable"></table></div>
      <div id="eAuditTechWrap"></div>
    </div>
  </section>

  <!-- SECTION F: BUDGET OPTIMIZER -->
  <section id="secF" class="tab">
    <div class="card">
      <h2>Live Budget-Constrained Optimizer (SciPy HiGHS MILP — Discrete Candidate Grid)</h2>
      <div class="sub">Quick Scenarios (Presets):</div>
      <div id="fPresets" class="preset-bar"></div>
      <div class="controls">
        <div class="ctrl"><label for="fBudget">Procurement Budget ($)</label><input id="fBudget" type="number" step="50" min="0" value="1500"/></div>
        <div class="ctrl"><label for="fN">SKU Population</label><select id="fN"><option value="25" selected>25</option><option value="100">100</option><option value="250">250</option><option value="500">500</option><option value="1000">1000</option></select></div>
        <div class="ctrl"><label for="fStore">Store Filter</label><select id="fStore"><option value="ALL">All 3 Stores</option><option value="CA_1" selected>CA_1</option><option>TX_2</option><option>WI_2</option></select></div>
        <div class="ctrl"><label for="fFillPct">Min Fill Rate (%)</label><input id="fFillPct" type="number" step="1" min="0" max="100" placeholder="Optional"/><span class="help">e.g. 95 = 95% fill rate, blank = none</span></div>
        <div class="ctrl"><label for="fCap">Total Capacity (units)</label><input id="fCap" type="number" step="50" min="0" placeholder="Optional"/><span class="help">on-hand + on-order + new order</span></div>
        <div class="ctrl"><label for="fPack">Case Pack</label><input id="fPack" type="number" step="1" min="1" value="2"/></div>
        <div class="ctrl"><label for="fMoq">Minimum Order Qty</label><input id="fMoq" type="number" step="1" min="0" value="2"/></div>
      </div>
      <button class="btn" id="fRun">Solve Live MILP &amp; Compare Heuristics</button>
      <span id="fStatus" class="sub" style="margin-left:10px"></span>
      <div id="fStaleBanner" class="stale-banner">Inputs modified since last solve — click <strong>Solve Live MILP &amp; Compare Heuristics</strong> to refresh recommendations.</div>
    </div>

    <div id="fResultsWrap">
      <div id="fRefCard" class="ref-card"></div>
      <div id="fZeroNote" class="banner" style="display:none;margin-bottom:14px"></div>
      <div id="fDiagCard" class="diag-card"></div>
      <div id="fKpis" class="kpis"></div>

      <div class="grid2">
        <div class="card"><h3>Constrained Methods — Expected Relevant Cost ($)</h3><div class="sub">Unconstrained reference shown separately above. Red = violates requested limits.</div><div id="fCostChart" class="chart"></div></div>
        <div class="card"><h3>Incremental Cost vs Best Feasible Solution ($)</h3><div class="sub">$0 = best feasible (ties preserved honestly).</div><div id="fDeltaChart" class="chart"></div></div>
      </div>
      <div class="grid2">
        <div class="card"><h3>Budget Utilization vs Procurement Limit ($)</h3><div class="sub">Actual spend separated strictly from expected relevant cost.</div><div id="fBudgetChart" class="chart"></div></div>
        <div class="card"><h3>Expected Portfolio Fill Rate (%)</h3><div class="sub">Higher is better; dashed line marks requested floor (if set).</div><div id="fFillChart" class="chart"></div></div>
      </div>
      <div class="card" id="fTradeoffCard">
        <h3>Same-Grid Budget vs Expected Cost &amp; Fill-Rate Trade-off Frontier</h3>
        <div class="grid2">
          <div><div class="sub">Expected Relevant Cost ($) vs Budget ($)</div><div id="fTradeCostChart" class="chart"></div></div>
          <div><div class="sub">Expected Fill Rate (%) vs Budget ($)</div><div id="fTradeFillChart" class="chart"></div></div>
        </div>
      </div>

      <div class="card">
        <h3>Full Solver Diagnostics &amp; Constraint Audit (Full Width)</h3>
        <div class="table-wrap"><table id="fMethodTable"></table></div>
        <div id="fTechWrap"></div>
      </div>

      <div class="stack1">
        <div class="card">
          <h3>Top Recommended Orders (MILP)</h3>
          <div class="table-wrap"><table id="fRecTable"></table></div>
        </div>
        <div class="card">
          <h3>Top Deferred SKUs (Order Qty = 0)</h3>
          <div class="table-wrap"><table id="fDefTable"></table></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h3>Precomputed Scaling Benchmark (10 / 100 / 1,000 / 9,147 SKUs, 60% Budget)</h3>
      <div class="table-wrap"><table id="fScaleTable"></table></div>
      <div id="fScaleTechWrap"></div>
    </div>
  </section>

  <!-- SECTION G: METHODOLOGY & REPRODUCIBILITY -->
  <section id="secG" class="tab">
    <div class="card" id="gProgressCard">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
        <h2 style="margin:0">Full-Scale 30,490-SKU × 112-Day Experiment Progress</h2>
        <button class="btn-ghost" id="gRefreshProg">Refresh Live Status</button>
      </div>
      <div id="gProgressBody" style="margin-top:8px"></div>
    </div>

    <div class="card">
      <h2>Chronological Timeline &amp; Leakage Protection</h2>
      <div class="sub">Strict separation of training, warm-up, rolling-origin evaluation, and locked holdout periods — zero future data enters earlier origins.</div>
      <div class="timeline-bar">
        <div class="tl-seg" style="flex:5;background:#1e3a5f">History / Training<br/><small>Days 1–1745</small></div>
        <div class="tl-seg" style="flex:1.1;background:#374151">Warm-Up<br/><small>1746–1801 (56d)</small></div>
        <div class="tl-seg" style="flex:2.2;background:#0e7490">4 Rolling Folds<br/><small>1802–1913 (112d)</small></div>
        <div class="tl-seg" style="flex:0.8;background:#9a3412">Locked Holdout<br/><small>1914–1941 (28d)</small></div>
      </div>
      <div class="sub">6 monthly LightGBM retrains (Origins 1745, 1773, 1801, 1829, 1857, 1885) • 24 weekly forecast refreshes • Rolling shards verified 100% finite for target day ≤ 1913 and 100% masked NaN beyond day 1913.</div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>Dataset Scope &amp; Observation Reconciliation (M5 Official)</h3>
        <div class="table-wrap"><table id="gReconTable"></table></div>
      </div>
      <div class="card">
        <h3>Forecasting Architecture &amp; Frozen Holdout Baseline</h3>
        <div id="gForecastBody"></div>
      </div>
    </div>

    <div class="card">
      <h3>Inventory Simulation Daily Event Sequence (Exact Ordering)</h3>
      <div class="sub">Every day runs this deterministic 10-step transition; orders placed at Step 9 cannot arrive before Step 1 of day <em>t + L</em>.</div>
      <div class="event-flow">
        <div class="ev-node"><span class="ev-num">1.</span>Receive due shipments scheduled for day <em>t</em></div>
        <div class="ev-node"><span class="ev-num">2.</span>Clear opening backorders FIFO (backorder mode only)</div>
        <div class="ev-node"><span class="ev-num">3.</span>Compute available on-hand inventory</div>
        <div class="ev-node"><span class="ev-num">4.</span>Observe daily demand realization</div>
        <div class="ev-node"><span class="ev-num">5.</span>Fulfill demand immediately up to available stock</div>
        <div class="ev-node"><span class="ev-num">6.</span>Record lost sales or new backorder units</div>
        <div class="ev-node"><span class="ev-num">7.</span>Compute closing on-hand &amp; pipeline</div>
        <div class="ev-node"><span class="ev-num">8.</span>Charge holding, shortage/backorder &amp; order costs</div>
        <div class="ev-node"><span class="ev-num">9.</span>Make review-day order decision from known state</div>
        <div class="ev-node"><span class="ev-num">10.</span>Schedule delivery for day <em>t + L</em> (L = 0 settles same day)</div>
      </div>
    </div>

    <div class="card">
      <h3>Mathematical Formulations &amp; Variable Definitions</h3>
      <div class="math-grid">
        <div class="math-box">
          <strong>Protection Period</strong>
          <div class="math-eq">P = R + max(L − 1, 0)</div>
          <div class="sub"><em>L</em>: supplier lead time (days). <em>R</em>: review period (days). Exact under end-of-day ordering &amp; start-of-day receipt (L=7, R=7 ⇒ P=13; L=1, R=1 ⇒ P=1).</div>
        </div>
        <div class="math-box">
          <strong>Relevant Economic Cost</strong>
          <div class="math-eq">C = Holding + Ordering + Shortage/Backorder (+ Terminal Backlog)</div>
          <div class="sub">Never mixes fulfilled COGS with forgone margin without revenue. Default retail-to-wholesale proxy: unit cost = 0.70 × retail price.</div>
        </div>
        <div class="math-box">
          <strong>Periodic (R, s, S) with EOQ</strong>
          <div class="math-eq">s = μ_P + SS_P ;  S = s + EOQ ;  EOQ = √(2·d·K / h)</div>
          <div class="sub">Orders only when inventory position IP ≤ s, batching up to S to curb fixed per-line ordering fees K across intermittent SKUs.</div>
        </div>
        <div class="math-box">
          <strong>Service Level Metrics</strong>
          <div class="math-eq">Fill Rate = Fulfilled / Demand ;  CSL = Zero-Stockout Cycles / Complete Cycles</div>
          <div class="sub">Fill rate measures unit volume fulfilled; complete cycle service level measures probability of zero stockout across an entire R-day cycle.</div>
        </div>
        <div class="math-box">
          <strong>Winkler Interval Score (α = 0.20)</strong>
          <div class="math-eq">W = (U − L) + (2/α)·max(L − y, 0) + (2/α)·max(y − U, 0)</div>
          <div class="sub">Rewards sharp intervals while penalizing undercoverage proportionally to miss magnitude. Lower is better.</div>
        </div>
        <div class="math-box">
          <strong>HiGHS Multiple-Choice Knapsack MILP</strong>
          <div class="math-eq">min Σᵢ,ₖ cᵢ,ₖ·xᵢ,ₖ  s.t. Σₖ xᵢ,ₖ = 1, Σ spend ≤ B, Σ (OH+OO+q) ≤ Cap, E[Fill] ≥ F</div>
          <div class="sub"><em>xᵢ,ₖ ∈ {0,1}</em> selects one discrete MOQ/case-pack-aligned order level per SKU. Discrete grid optimality ≠ continuous optimum.</div>
        </div>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>Simulation Assumptions &amp; Monte Carlo Sampling</h3>
        <ul class="clean">
          <li><strong>Wholesale cost proxy:</strong> 30% assumed gross margin (unit cost = 0.70 × observed retail price); tested at 15% / 30% / 45%.</li>
          <li><strong>Holding &amp; ordering costs:</strong> 25% annual carrying rate on closing stock; $2.00 fixed fee per purchase order line (sensitivity: $0.00 / $0.25 / $2.00).</li>
          <li><strong>Lead time &amp; review:</strong> L = 7 days, R = 7 days (P = 13 days); opening inventory = 14 days of pre-evaluation historical mean.</li>
          <li><strong>Monte Carlo uncertainty:</strong> Uncentered moving-block bootstrap over strictly historical out-of-fold cumulative residuals with synchronized store-level shocks (common random numbers across competing policies).</li>
          <li><strong>Tail risk:</strong> Empirical CVaR95 computed with exact fractional boundary weighting over the worst 5% probability mass.</li>
        </ul>
      </div>
      <div class="card">
        <h3>Known Limitations</h3>
        <ul class="clean">
          <li>M5 records sales only — no true inventory positions, lost demand, supplier delays, wholesale costs, or confirmed stockout labels.</li>
          <li>First observed selling price is a listing-availability proxy, not a confirmed product launch or continuous shelf availability date.</li>
          <li>All cost savings are simulated under stated assumptions — never claimed as realized commercial savings.</li>
          <li>Fold 4 and the final holdout were previously inspected in earlier checkpoints; new research candidates are explicitly labeled retrospective.</li>
          <li>Discrete candidate-grid MILP proves optimality on the constructed grid, not necessarily over continuous quantities.</li>
        </ul>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <h3>Environment, Commit Provenance &amp; Measured Resource Metrics</h3>
        <div class="table-wrap"><table id="gEnvTable"></table></div>
        <div class="sub" style="margin-top:6px">Unmeasured counters (zero placeholder fields in legacy resource logs) are explicitly reported as <strong>Not measured</strong> rather than genuine zero values.</div>
      </div>
      <div class="card">
        <h3>Reproducible Commands (PowerShell 5.1)</h3>
        <div id="gCmds"></div>
      </div>
    </div>

    <div class="card">
      <h3>Advanced Details &amp; Artifact Downloads</h3>
      <div id="gTechWrap"></div>
    </div>
  </section>
</main>

<script>
let OV = null;
let CURRENT_ATTR_PATH = "shapley";
let CURRENT_CUBE = "headline_cube";
let CURRENT_SEG = "by_regime";

const POLICIES = [
  ["fixed_rop_q","Fixed (ROP, Q)"],
  ["moving_average_28","Moving Avg 28"],
  ["seasonal_naive_7","Seasonal Naive 7"],
  ["periodic_order_up_to_rs","Periodic (R, S) STSB-7"],
  ["lgbm_forecast_driven","LightGBM (R, S) Normal SS"],
  ["lgbm_uncertainty_aware","LightGBM (R, S) Block SS"],
  ["ss_policy","Periodic (R, s, S) LightGBM"]
];
const PLAB = Object.fromEntries(POLICIES);
PLAB["lgbm_shrinkage_calibrated_sensitivity"] = "LightGBM (R, S) Shrinkage Sens.";
PLAB["snaive7_rs"] = "Seasonal Naive 7 (R, S) Block SS";
PLAB["snaive7_rss_eoq"] = "Seasonal Naive 7 (R, s, S) + EOQ";
PLAB["stsb7_rss_eoq"] = "Seasonal TSB-7 (R, s, S) + EOQ";
PLAB["lgbm_rs_block"] = "LightGBM (R, S) Block SS";
PLAB["lgbm_rss_eoq_block"] = "LightGBM (R, s, S) + EOQ Block SS";

const FC_LAB = {
  seasonal_naive_7: "Seasonal Naive 7",
  moving_average_28: "Moving Avg 28",
  seasonal_tsb_7: "Seasonal TSB-7",
  lgbm_direct_3bucket: "LightGBM (Direct 3-Bucket)",
  static_hist_mean: "Static Historical Mean"
};
const POL_LAB = {
  rs: "Periodic (R, S)",
  rss_no_eoq: "Periodic (R, s, S) — No EOQ",
  rss_eoq: "Periodic (R, s, S) + EOQ",
  fixed_rop_eoq: "Fixed (ROP, EOQ)"
};
const SS_LAB = {
  none: "No Safety Stock",
  normal: "Normal Approximation",
  empirical_block: "Empirical Block Residual"
};
const MLAB = {
  unconstrained: "Unconstrained Reference",
  proportional: "Proportional Scaling",
  highest_demand_first: "Highest Demand First",
  greedy_marginal_benefit: "Greedy Marginal Benefit",
  milp_highs: "MILP Optimal (HiGHS)"
};
const STATUS_LAB = {
  reference_unconstrained: "Reference Only (Relaxed)",
  optimal_on_grid: "Proven Optimal (Grid)",
  tolerance_optimal_on_grid: "Optimal Within Gap",
  heuristic_feasible: "Heuristic Feasible",
  heuristic_feasible_constraint_violated: "Constraint Violated",
  infeasible: "Infeasible",
  grid_limited_infeasible: "Grid-Limited Infeasible",
  time_limit_feasible: "Time-Limit Feasible",
  time_limit_no_solution: "Timeout (No Solution)",
  solved_exact_on_grid: "Exact on Grid",
  solved_within_tolerance_on_grid: "Within Tolerance",
  time_limit_estimate: "Time-Limit Estimate",
  infeasible_under_capacity_or_category: "Blocked by Capacity/Category",
  proven_infeasible_on_grid: "Proven Infeasible on Grid",
  existing_stock_exceeds_capacity: "Opening Stock > Total Cap",
  existing_sku_stock_exceeds_capacity: "Opening Stock > SKU Cap",
  feasible_deferred_pending_runtime_budget: "Pending Full Run",
  running: "Running Live",
  complete: "Complete",
  paused_low_ram: "Paused (Low RAM)",
  failed: "Failed"
};
const SCEN_LAB = {
  baseline: "Baseline (Historical Residuals)",
  demand_plus_10: "Demand +10%",
  demand_plus_10pct: "Demand +10%",
  demand_plus_25: "Demand +25%",
  demand_plus_25pct: "Demand +25%",
  demand_plus_50: "Demand +50%",
  demand_plus_50pct: "Demand +50%",
  demand_minus_15: "Demand −15%",
  demand_minus_15pct: "Demand −15%",
  seasonal_spike_40: "Seasonal Spike +40%",
  seasonal_spike_50pct: "Seasonal Spike +50%",
  lead_time_plus_2: "Lead Time +2 Days",
  lead_time_plus_2d: "Lead Time +2 Days",
  lead_time_plus_4: "Lead Time +4 Days",
  variable_delay: "Variable Supplier Delay (+0..3d)",
  holding_plus_50: "Holding Cost +50%",
  holding_cost_2x: "Holding Cost 2×",
  shortage_2x: "Shortage Penalty 2×",
  shortage_penalty_2x: "Shortage Penalty 2×",
  tight_capacity: "Tight Storage Capacity",
  common_store_shocks_true: "Correlated Store Shocks",
  common_store_shocks_false: "Independent SKU Shocks",
  demand_plus_100pct: "Demand +100% Shock",
  lead_time_plus_7d: "Supplier Outage (+7 Days)",
  combo_demand50_and_delay: "Demand +50% + Variable Delay"
};
const EFFECT_LAB = {
  forecast_effect_under_rs_normal_lgbm_minus_sn7: "LGBM − SN7 (R, S)",
  forecast_effect_under_rss_eoq_block_lgbm_minus_sn7: "LGBM − SN7 (R, s, S)",
  forecast_effect_under_rss_eoq_block_lgbm_minus_ma28: "LGBM − MA28 (R, s, S)",
  forecast_effect_under_rss_eoq_block_lgbm_minus_stsb7: "LGBM − STSB-7 (R, s, S)",
  policy_batching_effect_lgbm_rss_eoq_minus_rs_block: "(R, s, S)+EOQ − (R, S)",
  eoq_effect_lgbm_rss_eoq_minus_rss_no_eoq_block: "EOQ On − Off (R, s, S)",
  safety_stock_effect_lgbm_rss_eoq_block_minus_none: "Block SS − None",
  safety_stock_effect_lgbm_rss_eoq_block_minus_normal: "Block SS − Normal SS",
  total_combined_lgbm_rss_eoq_block_minus_sn7_rs_normal: "Combined Total Delta"
};
const PLAYER_LAB = {
  forecast_lgbm_vs_sn7: "Forecast",
  policy_rss_eoq_vs_rs: "Policy + EOQ",
  ss_block_vs_normal: "Safety Stock",
  eoq_on_vs_off: "EOQ Sizing",
  order_fee_2_vs_0: "Order Fee ($2)"
};
const BIND_LAB = {
  fill_rate: "Target Fill Rate",
  cycle_service_level: "Target Cycle Service Level",
  tied: "Cycle SL & Fill Rate (Tied)",
  cycle_service_level_only: "Target Cycle SL Only"
};

const THEME_KEY = "optidemand-lab-theme";
function currentTheme(){ return document.documentElement.getAttribute("data-theme")==="dark" ? "dark" : "light"; }
const THEME_LAYOUTS = {
  light: {
    paper_bgcolor:"#ffffff", plot_bgcolor:"#f9fbfd",
    font:{color:"#17283c",size:11},
    margin:{l:62,r:28,t:44,b:52},
    legend:{orientation:"h",y:1.03,yanchor:"bottom",x:0,xanchor:"left"},
    xaxis:{automargin:true,gridcolor:"#e1e9ef"}, yaxis:{automargin:true,gridcolor:"#e1e9ef"}
  },
  dark: {
    paper_bgcolor:"#162033", plot_bgcolor:"#0f172a",
    font:{color:"#e6edf7",size:11},
    margin:{l:62,r:28,t:44,b:52},
    legend:{orientation:"h",y:1.03,yanchor:"bottom",x:0,xanchor:"left"},
    xaxis:{automargin:true,gridcolor:"#1e2d45"}, yaxis:{automargin:true,gridcolor:"#1e2d45"}
  }
};
const LAYOUT = {...THEME_LAYOUTS[currentTheme()]};
let LAST_FC_DATA = null;
const SUN_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
const MOON_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
function updateThemeButton(){
  const btn = document.getElementById("themeToggle");
  if(!btn) return;
  const dark = currentTheme()==="dark";
  btn.innerHTML = (dark ? SUN_SVG : MOON_SVG) + (dark ? "<span>Light</span>" : "<span>Dark</span>");
  btn.setAttribute("aria-pressed", dark ? "true" : "false");
  btn.title = dark ? "Switch to Light theme" : "Switch to Dark theme";
}
function applyTheme(mode){
  if(mode==="dark") document.documentElement.setAttribute("data-theme","dark");
  else document.documentElement.removeAttribute("data-theme");
  try{ localStorage.setItem(THEME_KEY, mode); }catch(_){}
  Object.assign(LAYOUT, THEME_LAYOUTS[mode]);
  updateThemeButton();
  document.querySelectorAll(".js-plotly-plot").forEach(el=>{
    try{
      Plotly.relayout(el, {
        paper_bgcolor: LAYOUT.paper_bgcolor,
        plot_bgcolor: LAYOUT.plot_bgcolor,
        "font.color": LAYOUT.font.color,
        "xaxis.gridcolor": LAYOUT.xaxis.gridcolor,
        "yaxis.gridcolor": LAYOUT.yaxis.gridcolor,
      });
    }catch(_){}
  });
  if(LAST_FC_DATA && document.getElementById("bFcChart")?.classList.contains("js-plotly-plot")){
    setupForecastComparison(LAST_FC_DATA);
  }
}
function setupForecastComparison(d){
  LAST_FC_DATA = d;
  const el=id=>document.getElementById(id);
  const main=el("fcMain"), other=el("fcOther"), days=el("fcDays"), past=el("fcPast");
  const f=d.forecasts_28d, h=d.history_56d;
  const dark=currentTheme()==="dark";
  const names={lgbm:"LightGBM Tweedie",snaive7:"Seasonal Naive 7",stsb7:"Seasonal TSB-7",ma28:"Moving Average 28",tsb:"TSB Intermittent"};
  const palette=dark
    ? ["#38bdf8","#fbbf24","#a78bfa","#34d399","#f472b6"]
    : ["#00796b","#b45309","#7343b8","#0369a1","#be185d"];
  const dashes=["solid","dash","dot","dashdot","longdash"];
  const keys=Object.keys(names).filter(k=>Array.isArray(f[k]) && f[k].length===f.days.length);
  const previous=main.value, compare=other.value||"snaive7";
  main.replaceChildren(...keys.map(k=>new Option(names[k],k)));
  if(keys.includes(previous)) main.value=previous;
  function choices(wanted){
    other.replaceChildren(
      new Option("None","none"),
      ...keys.filter(k=>k!==main.value).map(k=>new Option(names[k],k)),
      new Option("All available models","all")
    );
    other.value=Array.from(other.options).some(o=>o.value===wanted)?wanted:"none";
  }
  choices(compare);
  function draw(){
    const n=Number(days.value), m=Number(past.value), x=f.days.slice(0,n), y=f.actual.slice(0,n);
    const origin=h.days.at(-1), split=(origin+x[0])/2;
    const selected=other.value==="all"?[main.value,...keys.filter(k=>k!==main.value)]:
      [main.value,...(other.value==="none"?[]:[other.value])];
    const lines=[{type:"scatter",mode:"lines",name:"Actual sales",x:h.days.slice(-m).concat(x),
      y:h.actual.slice(-m).concat(y),connectgaps:false,line:{color:dark?"#e2e8f0":"#18263b",width:2}}];
    const scores=[];
    selected.forEach((k,i)=>{
      const values=f[k].slice(0,n);
      const pairs=values.map((v,j)=>Number.isFinite(v)&&Number.isFinite(y[j])?v-y[j]:null).filter(Number.isFinite);
      const mae=pairs.length?pairs.reduce((t,e)=>t+Math.abs(e),0)/pairs.length:null;
      const rmse=pairs.length?Math.sqrt(pairs.reduce((t,e)=>t+e*e,0)/pairs.length):null;
      const bias=pairs.length?pairs.reduce((t,e)=>t+e,0)/pairs.length:null;
      scores.push(
        names[k]+": MAE "+(mae===null?"n/a":mae.toFixed(2))+
        " · RMSE "+(rmse===null?"n/a":rmse.toFixed(2))+
        " · Bias "+(bias===null?"n/a":(bias>=0?"+":"")+bias.toFixed(2))+
        (pairs.length===n?"":" ("+pairs.length+"/"+n+"d)")
      );
      lines.push({type:"scatter",mode:"lines",name:names[k],x,y:values,connectgaps:false,
        line:{color:palette[i%palette.length],width:i?2:2.6,dash:dashes[i%dashes.length]}});
    });
    el("fcHeading").textContent=d.sku.store_id+" / "+d.sku.item_id+" · "+n+"-day forecast";
    el("fcScores").textContent=scores.join("   |   ");
    Plotly.newPlot("bFcChart",lines,{...LAYOUT,height:window.innerWidth<600?440:390,hovermode:"x unified",
      margin:{l:52,r:16,t:68,b:56},legend:{orientation:"h",y:-0.22,x:0,yanchor:"top"},
      xaxis:{...LAYOUT.xaxis,title:"M5 day",nticks:window.innerWidth<600?5:12},
      yaxis:{...LAYOUT.yaxis,title:"Units / day",rangemode:"tozero"},
      shapes:[{type:"rect",layer:"below",xref:"x",yref:"paper",x0:split,x1:x.at(-1)+0.5,y0:0,y1:1,
        fillcolor:dark?"rgba(56,189,248,0.10)":"rgba(13,148,136,0.07)",line:{width:0}},
        {type:"line",xref:"x",yref:"paper",x0:split,x1:split,y0:0,y1:1,line:{color:dark?"#f87171":"#be3540",dash:"dash",width:1.5}}],
      annotations:[{xref:"x",yref:"paper",x:split,y:1.04,xanchor:"right",yanchor:"bottom",showarrow:false,
        text:"Forecast starts · day "+x[0],font:{color:dark?"#fca5a5":"#9f2539",size:11}}]},PLOT_CFG);
  }
  main.onchange=()=>{choices(other.value===main.value?main.dataset.last:other.value);main.dataset.last=main.value;draw()};
  main.dataset.last=main.value;
  days.onchange=past.onchange=other.onchange=draw;
  el("fcControls").hidden=false;
  draw();
}
const PLOT_CFG = {responsive:true,displaylogo:false};
const fmt$ = v => v==null?"—":"$"+Number(v).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
const fmtP = v => v==null?"—":(Number(v)*100).toFixed(2)+"%";
const fmtN = v => v==null?"—":Number(v).toLocaleString(undefined,{maximumFractionDigits:2});
const fmtMeas = (v, suffix="") => (v==null || Number(v)===0) ? "Not measured" : `${Number(v).toLocaleString()}${suffix}`;
const esc = s => String(s??"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");

function labelCells(table){
  const labels = Array.from(table.querySelectorAll("thead th"), el => el.textContent.trim());
  for(const row of table.querySelectorAll("tbody tr")){
    Array.from(row.cells).forEach((cell, i) => { cell.dataset.caption = labels[i] || ""; });
  }
}
function setTableHtml(id, html){
  const el = document.getElementById(id);
  if(!el) return;
  el.innerHTML = html;
  labelCells(el);
}
function renderTechDrawer(targetId, items){
  const el = document.getElementById(targetId);
  if(!el) return;
  el.innerHTML = items.map(it => {
    const dl = it.dl ? `<a class="dl-link" href="/api/download/${encodeURIComponent(it.dl)}">Download ${esc(it.label)} JSON</a>` : "";
    const jsonTxt = esc(JSON.stringify(it.data, null, 2));
    return `<details class="tech-details"><summary>Technical Details / View Raw JSON — ${esc(it.label)}</summary>` +
      `<div class="tech-actions">${dl}</div><pre class="json-box">${jsonTxt}</pre></details>`;
  }).join("");
}
function fmtApiError(d){
  if(!d) return "Unexpected error.";
  if(typeof d.detail === "string") return d.detail;
  if(Array.isArray(d.detail)) return d.detail.map(e => `${(e.loc||[]).slice(-1)[0]||"input"}: ${e.msg}`).join(" • ");
  return "Request validation failed — please check input bounds.";
}
function resizeVisibleCharts(){
  document.querySelectorAll("section.tab.active .chart").forEach(el => {
    if(el.data && window.Plotly) Plotly.Plots.resize(el);
  });
}
window.addEventListener("resize", () => { requestAnimationFrame(resizeVisibleCharts); });

const tabButtons = Array.from(document.querySelectorAll("#tabBar button"));
function activateTab(btn){
  tabButtons.forEach(b=>{ b.classList.remove("active"); b.setAttribute("aria-selected","false"); });
  document.querySelectorAll("section.tab").forEach(s=>s.classList.remove("active"));
  btn.classList.add("active");
  btn.setAttribute("aria-selected","true");
  document.getElementById(btn.dataset.tab).classList.add("active");
  requestAnimationFrame(resizeVisibleCharts);
  setTimeout(resizeVisibleCharts, 60);
}
tabButtons.forEach((btn, idx)=>{
  btn.onclick = ()=>activateTab(btn);
  btn.onkeydown = (e)=>{
    if(e.key==="ArrowRight"){ e.preventDefault(); const nx = tabButtons[(idx+1)%tabButtons.length]; nx.focus(); activateTab(nx); }
    if(e.key==="ArrowLeft"){ e.preventDefault(); const pv = tabButtons[(idx-1+tabButtons.length)%tabButtons.length]; pv.focus(); activateTab(pv); }
  };
});

const polSel = document.getElementById("bPolicy");
POLICIES.forEach(([k,v])=>{const o=document.createElement("option");o.value=k;o.textContent=v;if(k==="ss_policy")o.selected=true;polSel.appendChild(o);});

function renderPolicyTable(elId, dict, cmp=null){
  const keys = Object.keys(dict);
  let html = "<thead><tr><th>Policy</th><th>Relevant Cost</th><th>Holding</th><th>Ordering</th><th>Shortage / BO</th><th>Fill Rate</th><th>Cycle SL (complete)</th><th>Avg On-Hand</th><th>Units Short</th>" + (cmp?"<th>vs SN7</th>":"") + "</tr></thead><tbody>";
  keys.forEach(k=>{
    const m = dict[k];
    const vs = cmp && cmp[k] ? (cmp[k].vs_seasonal_naive_7_pct!=null ? `${cmp[k].vs_seasonal_naive_7_pct>0?"+":""}${cmp[k].vs_seasonal_naive_7_pct}%` : "—") : "";
    const sc = (m.stockout_cost||0)+(m.backorder_cost||0)+(m.terminal_backlog_liability||0);
    html += `<tr><td>${esc(PLAB[k]||k)}</td><td><strong>${fmt$(m.total_relevant_cost)}</strong></td><td>${fmt$(m.holding_cost)}</td><td>${fmt$(m.ordering_cost)}</td><td>${fmt$(sc)}</td><td>${fmtP(m.fill_rate)}</td><td>${fmtP(m.cycle_service_level)}</td><td>${fmtN(m.avg_on_hand_inventory)}</td><td>${fmtN(m.units_short)}</td>${cmp?`<td>${esc(vs)}</td>`:""}</tr>`;
  });
  setTableHtml(elId, html + "</tbody>");
}

function renderAttributionSection(){
  const at = OV.phase6d_attribution;
  if(!at){
    document.getElementById("dReconBanner").textContent = "Run scripts/run_phase6d_attribution.py to populate attribution analysis.";
    return;
  }
  const dc = at.headline_decomposition, br = at.baseline_reconciliation;
  document.getElementById("dReconBanner").innerHTML = br
    ? `<strong>Important Baseline Comparison:</strong> The matched attribution delta below is <strong>${br.phase6d_reduction_pct}%</strong> (${fmt$(br.phase6d_matched_sn7_cost)} → ${fmt$(br.phase6d_ss_policy_cost)}): Seasonal Naive uses its own expanding out-of-fold residual std (Normal SS), while the final LightGBM (R, s, S) + EOQ endpoint uses its own expanding out-of-fold empirical block residual quantiles. ` +
      `The original Phase 6A headline figure of <strong>${br.phase6a_reduction_pct}%</strong> (${fmt$(br.phase6a_sn7_cost)} → ${fmt$(br.phase6a_ss_policy_cost)}) used historical sales std for Seasonal Naive. <strong>LightGBM did not independently produce these savings</strong> — EOQ batching drives the majority at a $2.00 fixed order fee.`
    : `<strong>Attribution Note:</strong> LightGBM did not independently produce these savings — policy structure and EOQ batching dominate under a $2.00 per-line fixed order fee.`;

  document.getElementById("dHeadlineKpis").innerHTML = [
    ["Matched Starting Cost", fmt$(dc.start_cost), "Seasonal Naive (R, S), Normal SS"],
    ["Final Policy Cost", fmt$(dc.end_cost), "LightGBM (R, s, S) + EOQ, Block SS"],
    ["Signed Cost Delta", fmt$(dc.total_delta_dollars), "Simulated over 112 days (9,147 SKUs); negative = lower cost"],
    ["Matched % Reduction", `${dc.total_delta_pct}%`, br?`vs ${br.phase6a_reduction_pct}% original Phase 6A ref`:""],
    ["Policy/EOQ Shapley Share", at.shapley_attribution?`${at.shapley_attribution.headline_cube.shapley_share_of_abs_sum_pct.policy_rss_eoq_vs_rs}%`:"—", at.shapley_attribution?fmt$(at.shapley_attribution.headline_cube.shapley_values_dollars.policy_rss_eoq_vs_rs):""],
    ["Forecast Shapley Impact", at.shapley_attribution?fmt$(at.shapley_attribution.headline_cube.shapley_values_dollars.forecast_lgbm_vs_sn7):"—", "At $2.00/line fixed fee"],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  drawWaterfall();
  drawShapleyCube();

  // Horizontal forest plot of paired overlapping 7d MBB effects
  const ef = at.paired_block_bootstrap_effects || {};
  const eKeys = Object.keys(ef);
  const eNames = eKeys.map(k => EFFECT_LAB[k] || k);
  const eObs = eKeys.map(k => ef[k].observed_diff_dollars);
  const eErrP = eKeys.map(k => ef[k].ci95_high_dollars - ef[k].observed_diff_dollars);
  const eErrM = eKeys.map(k => ef[k].observed_diff_dollars - ef[k].ci95_low_dollars);
  const eCols = eKeys.map(k => ef[k].ci95_high_dollars < 0 ? "#087955" : (ef[k].ci95_low_dollars > 0 ? "#b52d3c" : "#54677a"));
  Plotly.newPlot("dForestChart",[{
    type:"scatter",mode:"markers",y:eNames,x:eObs,
    marker:{color:eCols,size:10},
    error_x:{type:"data",symmetric:false,array:eErrP,arrayminus:eErrM,color:currentTheme()==="dark"?"#cbd5e1":"#334b62",thickness:2},
    customdata:eKeys.map(k => [ef[k].ci95_low_dollars, ef[k].ci95_high_dollars, (ef[k].prob_a_cheaper*100).toFixed(1)]),
    hovertemplate:"%{y}<br>Delta: $%{x:,.2f}<br>95% MBB CI: [$%{customdata[0]:,.2f}, $%{customdata[1]:,.2f}]<br>P(cheaper): %{customdata[2]}%<extra></extra>"
  }],{...LAYOUT,height:390,xaxis:{title:"Paired Relevant Cost Difference ($) — Negative = Cheaper",automargin:true},yaxis:{automargin:true,autorange:"reversed"},
    shapes:[{type:"line",x0:0,x1:0,y0:0,y1:1,yref:"paper",line:{color:"#a45107",width:2,dash:"dash"}}]},PLOT_CFG);

  // Ordering-fee sensitivity curves
  const fs = at.fixed_order_fee_sensitivity || [];
  const fGroups = {};
  fs.forEach(r => {
    const gk = `${FC_LAB[r.forecast]||r.forecast} • ${POL_LAB[r.policy_type]||r.policy_type}`;
    (fGroups[gk] = fGroups[gk] || []).push(r);
  });
  Plotly.newPlot("dFeeChart", Object.entries(fGroups).map(([nm, arr]) => {
    arr.sort((a,b)=>a.fixed_order_fee - b.fixed_order_fee);
    return {
      type:"scatter",mode:"lines+markers",name:nm,
      x:arr.map(r=>r.fixed_order_fee),y:arr.map(r=>r.total_relevant_cost),
      marker:{size:8},
      hovertemplate:"%{fullData.name}<br>Order Fee: $%{x:.2f}<br>Relevant Cost: $%{y:,.2f}<extra></extra>"
    };
  }),{...LAYOUT,height:345,xaxis:{title:"Fixed Order Fee per Line ($)",tickvals:[0,0.25,2.0],ticktext:["$0.00","$0.25","$2.00"],automargin:true},yaxis:{title:"Total Relevant Cost ($)",automargin:true}},PLOT_CFG);

  // Populate interactive matched matrix filter options
  const mat = at.factorial_matrix || [];
  const fillSel = (id, vals, mapFn) => {
    const s = document.getElementById(id);
    const keep = s.value;
    s.innerHTML = `<option value="ALL">All</option>` + [...new Set(vals)].map(v=>`<option value="${v}">${mapFn(v)}</option>`).join("");
    if([...s.options].some(o=>o.value===keep)) s.value = keep;
  };
  fillSel("dFiltFc", mat.map(r=>r.forecast), v=>FC_LAB[v]||v);
  fillSel("dFiltPol", mat.map(r=>r.policy_type), v=>POL_LAB[v]||v);
  fillSel("dFiltSs", mat.map(r=>r.safety_stock), v=>SS_LAB[v]||v);
  ["dFiltFc","dFiltPol","dFiltEoq","dFiltSs"].forEach(id=>{ document.getElementById(id).onchange = filterAttrMatrix; });
  filterAttrMatrix();

  const cis = at.fee_sensitivity_paired_cis || {};
  const c000 = cis["fee_0.00|rss_eoq|lgbm_minus_seasonal_naive_7"];
  const c025 = cis["fee_0.25|rss_eoq|lgbm_minus_seasonal_naive_7"];
  const c200 = cis["fee_2.00|rss_eoq|lgbm_minus_seasonal_naive_7"];
  document.getElementById("dFindingsText").innerHTML = `<ul class="clean">
    <li><strong>Primary Driver ($2.00 fee):</strong> Inventory policy and EOQ batching account for <strong>${fmt$(dc.path_policy_then_ss_then_forecast.step1_policy_eoq_batching)}</strong> on the forward path and <strong>${fmt$(dc.path_forecast_then_policy_then_ss.step2_policy_eoq_batching)}</strong> on the reverse path (${at.shapley_attribution?`Shapley: ${fmt$(at.shapley_attribution.headline_cube.shapley_values_dollars.policy_rss_eoq_vs_rs)}`:""}).</li>
    <li><strong>Path Dependence:</strong> Moving to LightGBM under weekly (R, S) increases $2.00 fixed ordering fees (+${fmt$(dc.path_forecast_then_policy_then_ss.step1_lgbm_forecast)}) because LightGBM predicts non-zero demand more often than Seasonal Naive. Under (R, s, S) + EOQ, that gap shrinks to ${fmt$(c200?.observed_diff_dollars)} (95% CI [${fmt$(c200?.ci95_low_dollars)}, ${fmt$(c200?.ci95_high_dollars)}], statistically indistinguishable).</li>
    <li><strong>Lower Order Fees ($0.00–$0.25):</strong> Point estimates favor LightGBM under (R, s, S) + EOQ (${c000?.observed_diff_pct}% at $0.00, ${c025?.observed_diff_pct}% at $0.25 vs Seasonal Naive), though 112-day 95% moving-block bootstrap CIs still cross zero (P&lt;0 = ${c000?(c000.prob_a_cheaper*100).toFixed(1):"—"}% / ${c025?(c025.prob_a_cheaper*100).toFixed(1):"—"}%).</li>
    <li><strong>Statistical Limitation:</strong> Results cover one 112-day pre-holdout window across 3 stores (9,147 SKUs) under simulated costs. Check the full 10-store comparison once the 30,490-SKU run finishes.</li>
  </ul>`;

  renderTechDrawer("dTechWrap", [
    {label:"Policy Attribution & Shapley Study", dl:"phase6d_attribution", data:at},
  ]);
}

function drawWaterfall(){
  const at = OV.phase6d_attribution;
  if(!at) return;
  const dc = at.headline_decomposition;
  let labels, vals, meas, note;
  if(CURRENT_ATTR_PATH === "shapley" && at.shapley_attribution){
    const sh = at.shapley_attribution.headline_cube.shapley_values_dollars;
    labels = ["Start: SN7 (R, S)","Policy/EOQ (Shapley)","Safety Stock (Shapley)","Forecast (Shapley)","End: LGBM (R, s, S)"];
    vals = [dc.start_cost, sh.policy_rss_eoq_vs_rs, sh.ss_block_vs_normal, sh.forecast_lgbm_vs_sn7, dc.end_cost];
    meas = ["absolute","relative","relative","relative","total"];
    note = "Order-independent 3-player Shapley averages marginal contributions over all 6 permutations of the complete 2³ = 8 cell matrix (efficiency verified).";
  } else if(CURRENT_ATTR_PATH === "forward"){
    const f = dc.path_policy_then_ss_then_forecast;
    labels = ["Start: SN7 (R, S)","1. Policy + EOQ","2. Block Safety Stock","3. LightGBM Forecast","End: LGBM (R, s, S)"];
    vals = [dc.start_cost, f.step1_policy_eoq_batching, f.step2_empirical_block_ss, f.step3_lgbm_forecast, dc.end_cost];
    meas = ["absolute","relative","relative","relative","total"];
    note = "Forward path applies policy/EOQ batching first, then residual-based safety stock, then LightGBM forecasting.";
  } else {
    const r = dc.path_forecast_then_policy_then_ss;
    labels = ["Start: SN7 (R, S)","1. LightGBM Forecast","2. Policy + EOQ","3. Block Safety Stock","End: LGBM (R, s, S)"];
    vals = [dc.start_cost, r.step1_lgbm_forecast, r.step2_policy_eoq_batching, r.step3_empirical_block_ss, dc.end_cost];
    meas = ["absolute","relative","relative","relative","total"];
    note = "Reverse path swaps in LightGBM first (revealing the strong fee-forecast interaction under weekly ordering) before EOQ batching resolves it.";
  }
  Plotly.newPlot("dWaterfallChart",[{
    type:"waterfall",x:labels,y:vals,measure:meas,
    decreasing:{marker:{color:"#087955"}},increasing:{marker:{color:"#b52d3c"}},totals:{marker:{color:"#036a91"}},
    connector:{line:{color:"#64748b"}},
    text:vals.map((v,i)=>i===0||i===vals.length-1?fmt$(v):(v>=0?"+":"")+fmt$(v)),
    textposition:"outside"
  }],{...LAYOUT,height:360,yaxis:{title:"Simulated Relevant Cost ($)",automargin:true},xaxis:{automargin:true}},PLOT_CFG);
  document.getElementById("dPathExplain").textContent = note;
}

function drawShapleyCube(){
  const at = OV.phase6d_attribution;
  if(!at || !at.shapley_attribution) return;
  const cube = at.shapley_attribution[CURRENT_CUBE];
  const ks = Object.keys(cube.shapley_values_dollars);
  const vs = ks.map(k => cube.shapley_values_dollars[k]);
  Plotly.newPlot("dShapleyChart",[{
    type:"bar",orientation:"h",y:ks.map(k=>PLAYER_LAB[k]||k),x:vs,
    marker:{color:vs.map(v=>v<0?"#087955":"#b52d3c")},
    customdata:ks.map(k=>cube.shapley_share_of_abs_sum_pct[k]),
    hovertemplate:"%{y}<br>Shapley Value: $%{x:,.2f}<br>Share of |sum|: %{customdata}%<extra></extra>"
  }],{...LAYOUT,height:270,margin:{l:62,r:24,t:34,b:48},
    xaxis:{title:"Shapley Contribution ($) — Negative Reduces Cost",automargin:true},
    yaxis:{automargin:true,autorange:"reversed"},
    shapes:[{type:"line",x0:0,x1:0,y0:0,y1:1,yref:"paper",line:{color:"#a45107",width:2,dash:"dash"}}]},PLOT_CFG);
  document.getElementById("dShapleyPills").innerHTML = ks.map(k => {
    const val = cube.shapley_values_dollars[k];
    const col = val < 0 ? "var(--b-good-fg)" : "var(--b-bad-fg)";
    return `<div class="kpi" style="padding:8px 10px"><div class="label">${esc(PLAYER_LAB[k]||k)}</div><div class="val" style="font-size:16px;color:${col}">${val>=0?"+":""}${fmt$(val)}</div><div class="hint">${cube.shapley_share_of_abs_sum_pct[k]}% of Σ|φ|</div></div>`;
  }).join("");
}

function filterAttrMatrix(){
  const at = OV.phase6d_attribution;
  if(!at) return;
  const fFc = document.getElementById("dFiltFc").value;
  const fPol = document.getElementById("dFiltPol").value;
  const fEoq = document.getElementById("dFiltEoq").value;
  const fSs = document.getElementById("dFiltSs").value;
  const rows = (at.factorial_matrix || []).filter(r=>{
    const hasEoq = r.policy_type === "rss_eoq" || r.policy_type === "fixed_rop_eoq";
    if(fFc!=="ALL" && r.forecast!==fFc) return false;
    if(fPol!=="ALL" && r.policy_type!==fPol) return false;
    if(fEoq==="on" && !hasEoq) return false;
    if(fEoq==="off" && hasEoq) return false;
    if(fSs!=="ALL" && r.safety_stock!==fSs) return false;
    return true;
  }).sort((a,b)=>a.total_relevant_cost - b.total_relevant_cost);
  document.getElementById("dMatrixCount").textContent = `Showing ${rows.length} of ${(at.factorial_matrix||[]).length} measured experiment configurations ($2.00 fixed order fee).`;
  let html = "<thead><tr><th>Forecast</th><th>Policy</th><th>Safety Stock</th><th>Relevant Cost</th><th>Holding</th><th>Ordering</th><th>Shortage</th><th>Fill Rate</th><th>Cycle SL</th><th>Orders</th><th>Avg On-Hand</th></tr></thead><tbody>";
  rows.forEach(r=>{
    html += `<tr><td>${esc(FC_LAB[r.forecast]||r.forecast)}</td><td>${esc(POL_LAB[r.policy_type]||r.policy_type)}</td><td>${esc(SS_LAB[r.safety_stock]||r.safety_stock)}</td><td><strong>${fmt$(r.total_relevant_cost)}</strong></td><td>${fmt$(r.holding_cost)}</td><td>${fmt$(r.ordering_cost)}</td><td>${fmt$(r.stockout_cost)}</td><td>${fmtP(r.fill_rate)}</td><td>${fmtP(r.cycle_service_level)}</td><td>${r.order_count.toLocaleString()}</td><td>${fmtN(r.avg_on_hand_inventory)}</td></tr>`;
  });
  setTableHtml("dMatrixTable", html + "</tbody>");
}

function renderFold4Validation(){
  const cal = OV.phase6e_ltd_calibration;
  if(!cal){
    document.getElementById("eCalDisclosure").textContent = "Run scripts/run_phase6e_ltd_calibration.py to populate Fold 4 distribution calibration.";
    return;
  }
  document.getElementById("eCalDisclosure").innerHTML = `<strong>Retrospective Calibration Disclosure:</strong> ${esc(cal.disclosure)}`;
  const raw = cal.method_comparison.find(r=>r.key==="block_bootstrap_raw");
  document.getElementById("eLtdKpis").innerHTML = [
    ["P10–P90 Coverage (Raw)", fmtP(raw.p10_p90_coverage), `${raw.p10_p90_gap_pp>0?"+":""}${raw.p10_p90_gap_pp} pp vs 80% target`],
    ["P90 Coverage (Raw)", fmtP(raw.p90_coverage), `${raw.p90_gap_pp>0?"+":""}${raw.p90_gap_pp} pp vs 90% target`],
    ["P95 Coverage (Raw)", fmtP(raw.p95_coverage), `${raw.p95_gap_pp>0?"+":""}${raw.p95_gap_pp} pp vs 95% target`],
    ["Mean Width (P10–P90)", `${raw.mean_p10_p90_width.toFixed(2)} units`, `Winkler Score: ${raw.winkler_score_80.toFixed(2)}`],
    ["Median Bias (P50)", `${raw.p50_bias>=0?"+":""}${raw.p50_bias.toFixed(2)} units`, "Mild negative cumulative bias"],
    ["Pre-F4 CQR 80% Cov", fmtP(cal.method_comparison.find(r=>r.key==="conformal_additive_cqr")?.p10_p90_coverage), `Winkler: ${cal.method_comparison.find(r=>r.key==="conformal_additive_cqr")?.winkler_score_80.toFixed(2)}`],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  const fullRows = cal.method_comparison.filter(r=>r.p10_p90_coverage!=null);
  const mNames = cal.method_comparison.map(r=>r.method);
  Plotly.newPlot("eCovChart",[
    {type:"bar",name:"P10–P90 (80% target)",x:mNames,y:cal.method_comparison.map(r=>r.p10_p90_coverage!=null?r.p10_p90_coverage*100:null),marker:{color:"#036a91"}},
    {type:"bar",name:"P90 (90% target)",x:mNames,y:cal.method_comparison.map(r=>r.p90_coverage!=null?r.p90_coverage*100:null),marker:{color:"#087955"}},
    {type:"bar",name:"P95 (95% target)",x:mNames,y:cal.method_comparison.map(r=>r.p95_coverage!=null?r.p95_coverage*100:null),marker:{color:"#7043b5"}},
  ],{...LAYOUT,barmode:"group",height:340,yaxis:{title:"Empirical Coverage (%)",range:[0,105],automargin:true},xaxis:{automargin:true},
    shapes:[
      {type:"line",x0:0,x1:1,xref:"paper",y0:80,y1:80,line:{color:"#036a91",dash:"dot",width:1.5}},
      {type:"line",x0:0,x1:1,xref:"paper",y0:90,y1:90,line:{color:"#087955",dash:"dot",width:1.5}},
      {type:"line",x0:0,x1:1,xref:"paper",y0:95,y1:95,line:{color:"#7043b5",dash:"dot",width:1.5}},
    ]},PLOT_CFG);

  Plotly.newPlot("eWidthChart",[
    {type:"bar",orientation:"h",name:"Mean P90 Level (units)",y:mNames,x:cal.method_comparison.map(r=>r.mean_p90),marker:{color:"#a45107"}},
    {type:"bar",orientation:"h",name:"Mean P10–P90 Width (units)",y:mNames,x:cal.method_comparison.map(r=>r.mean_p10_p90_width),marker:{color:"#036a91"}},
  ],{...LAYOUT,barmode:"group",height:340,xaxis:{title:"Cumulative 13-Day Units",automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);

  let ch = "<thead><tr><th>Method</th><th>P10–P90 Cov</th><th>Gap (pp)</th><th>P90 Cov</th><th>P95 Cov</th><th>Width</th><th>Winkler</th><th>Pinball Avg</th><th>P50 Bias</th><th>Fold 4 (R, S) Cost</th><th>Fold 4 (R, s, S) Cost</th></tr></thead><tbody>";
  cal.method_comparison.forEach(r=>{
    ch += `<tr><td>${esc(r.method)}</td><td>${fmtP(r.p10_p90_coverage)}</td><td>${r.p10_p90_gap_pp!=null?(r.p10_p90_gap_pp>0?"+":"")+r.p10_p90_gap_pp:"—"}</td><td>${fmtP(r.p90_coverage)}</td><td>${fmtP(r.p95_coverage)}</td><td>${r.mean_p10_p90_width!=null?r.mean_p10_p90_width.toFixed(2):"—"}</td><td>${r.winkler_score_80!=null?r.winkler_score_80.toFixed(2):"—"}</td><td>${r.pinball_avg!=null?r.pinball_avg.toFixed(3):"—"}</td><td>${r.p50_bias!=null?(r.p50_bias>=0?"+":"")+r.p50_bias.toFixed(2):"—"}</td><td>${r.downstream_fold4_rs?fmt$(r.downstream_fold4_rs.total_relevant_cost):"—"}</td><td>${r.downstream_fold4_rss_eoq?fmt$(r.downstream_fold4_rss_eoq.total_relevant_cost):"—"}</td></tr>`;
  });
  setTableHtml("eCalTable", ch + "</tbody>");
  document.getElementById("eCalConclusion").textContent = cal.conclusion;

  drawSegValidation();
  renderTechDrawer("eLtdTechWrap", [
    {label:"Fold 4 Calibration Study (Phase 6E)", dl:"phase6e_ltd_calibration", data:cal},
    {label:"Original Immutable Phase 6B MC Report", dl:"phase6b", data:{ltd_validation_held_out_fold4: OV.phase6b.ltd_validation_held_out_fold4}},
  ]);
  void fullRows;
}

function drawSegValidation(){
  const cal = OV.phase6e_ltd_calibration;
  if(!cal) return;
  const rows = cal.segmentation_block_bootstrap_raw[CURRENT_SEG] || [];
  const gs = rows.map(r=>r.group);
  Plotly.newPlot("eSegChart",[
    {type:"bar",name:"P10–P90 (80% target)",x:gs,y:rows.map(r=>r.p10_p90_coverage*100),marker:{color:"#036a91"}},
    {type:"bar",name:"P90 (90% target)",x:gs,y:rows.map(r=>r.p90_coverage*100),marker:{color:"#087955"}},
    {type:"bar",name:"P95 (95% target)",x:gs,y:rows.map(r=>r.p95_coverage*100),marker:{color:"#7043b5"}},
  ],{...LAYOUT,barmode:"group",height:300,yaxis:{title:"Empirical Coverage (%)",range:[0,105],automargin:true},xaxis:{automargin:true},
    shapes:[{type:"line",x0:0,x1:1,xref:"paper",y0:80,y1:80,line:{color:"#036a91",dash:"dot",width:1.5}},{type:"line",x0:0,x1:1,xref:"paper",y0:90,y1:90,line:{color:"#087955",dash:"dot",width:1.5}}]},PLOT_CFG);

  let sh = "<thead><tr><th>Segment</th><th>SKUs</th><th>P10–P90 Cov</th><th>Gap (pp)</th><th>P90 Cov</th><th>P95 Cov</th><th>Width</th><th>Winkler</th><th>P50 Bias</th></tr></thead><tbody>";
  rows.forEach(r=>{
    sh += `<tr><td>${esc(r.group)}</td><td>${r.n_series.toLocaleString()}</td><td>${fmtP(r.p10_p90_coverage)}</td><td>${r.p10_p90_gap_pp>0?"+":""}${r.p10_p90_gap_pp}</td><td>${fmtP(r.p90_coverage)}</td><td>${fmtP(r.p95_coverage)}</td><td>${r.mean_p10_p90_width.toFixed(2)}</td><td>${r.winkler_score_80.toFixed(2)}</td><td>${r.p50_bias>=0?"+":""}${r.p50_bias.toFixed(2)}</td></tr>`;
  });
  setTableHtml("eSegTable", sh + "</tbody>");
}

function renderFullScaleProgress(){
  const f = OV.phase6d_full30k, pg = OV.phase6d_full30k_progress, rd = OV.phase6d_full30k_readiness;
  const stObj = (f && f.status === "complete") ? f : (pg || f || rd);
  const body = document.getElementById("gProgressBody");
  if(!stObj){
    body.innerHTML = `<div class="sub">No full-scale run metadata available yet.</div>`;
    return;
  }
  const doneSh = stObj.completed_forecast_shards ?? 0, totSh = stObj.total_forecast_shards ?? 30;
  const doneEv = stObj.completed_eval_stores_count ?? (Array.isArray(stObj.completed_eval_stores) ? stObj.completed_eval_stores.length : (typeof stObj.completed_eval_stores === "number" ? stObj.completed_eval_stores : 0));
  const pct = Math.round(((doneSh + doneEv * 0.5) / (totSh + 5)) * 100);
  const stLabel = STATUS_LAB[stObj.status] || stObj.status;
  const badgeCls = stObj.status==="complete"?"b-good":(stObj.status==="running"?"b-info":(stObj.status==="failed"?"b-bad":"b-warn"));
  const ramFree = stObj.available_ram_gb ?? pg?.available_ram_gb ?? rd?.available_ram_gb_now;
  const diskFree = stObj.disk_free_gb ?? pg?.disk_free_gb ?? rd?.disk_free_gb_now;
  const peakMb = stObj.max_shard_peak_rss_mb ?? pg?.max_shard_peak_rss_mb ?? stObj.shard_resource_summary?.max_worker_peak_rss_mb;
  const elapsedSec = stObj.elapsed_sec ?? pg?.elapsed_sec ?? stObj.duration_sec;
  const etaTxt = stObj.status === "complete" ? "" : (stObj.eta_sec!=null ? `ETA: ${(stObj.eta_sec/60).toFixed(1)} min` : (stObj.estimated_remaining_minutes!=null ? `Est. Remaining: ${stObj.estimated_remaining_minutes} min` : ""));
  body.innerHTML =
    `<div><span class="badge ${badgeCls}">${esc(stLabel)}</span> ` +
    `<strong>${doneSh} / ${totSh}</strong> forecast shards • <strong>${doneEv} / 10</strong> store evaluations (target: 3,414,880 SKU-days) ` +
    (stObj.current_item && stObj.status!=="complete"?`• Current: <strong>${esc(stObj.current_item)}</strong> `:"") +
    (etaTxt?`• ${etaTxt}`:"") + `</div>` +
    `<div class="prog-track"><div class="prog-fill" style="width:${pct}%"></div></div>` +
    `<div class="sub">RAM free: ${ramFree!=null?ramFree+" GB":"Not measured"} • ` +
    `Disk free: ${diskFree!=null?diskFree+" GB":"Not measured"}` +
    (peakMb ? ` • Peak worker RSS: ${(peakMb/1024).toFixed(2)} GB` : "") +
    (elapsedSec ? ` • Elapsed: ${(elapsedSec/60).toFixed(1)} min` : "") +
    (stObj.blocker ? ` • <span class="txt-bad">${esc(stObj.blocker)}</span>` : "") +
    `</div>`;

  // Also show full 10-store comparison card on Overview once complete!
  const card = document.getElementById("ovFull10Card");
  if(f && f.status === "complete" && f.aggregated_lost_sales_112d){
    card.style.display = "block";
    const c310 = f.comparison_3store_vs_10store;
    document.getElementById("ovFull10Sub").textContent =
      `30,490 series × 112 days (${f.eval_sku_days.toLocaleString()} SKU-days, $2.00 fixed order fee, L=7, R=7). ` +
      `Baseline SN7 (R, S) here uses expanding out-of-fold empirical block SS — distinct from Phase 6D (-44.52%, SN7 Normal SS) and Phase 6A (-47.15%, SN7 historical sales std). ` +
      `Headline (R, s, S) + EOQ vs SN7 (R, S): 10-store ${c310?.full10_headline_rss_eoq_vs_sn7_rs_pct}% vs 3-store ${c310?.sub3_headline_rss_eoq_vs_sn7_rs_pct}%.`;
    renderPolicyTable("ovFull10Table", f.aggregated_lost_sales_112d);
    const PAIR_LAB = {
      lgbm_rss_eoq_minus_snaive7_rs: "LGBM (R, s, S)+EOQ − SN7 (R, S) Block",
      lgbm_rss_eoq_minus_snaive7_rss_eoq: "LGBM (R, s, S)+EOQ − SN7 (R, s, S)+EOQ",
      lgbm_rss_eoq_minus_stsb7_rss_eoq: "LGBM (R, s, S)+EOQ − STSB-7 (R, s, S)+EOQ",
      lgbm_rss_eoq_minus_lgbm_rs: "LGBM (R, s, S)+EOQ − LGBM (R, S) Block",
      lgbm_rs_minus_snaive7_rs: "LGBM (R, S) Block − SN7 (R, S) Block",
    };
    const p10 = f.paired_block_cis_10store || {}, p3 = c310?.sub3_paired_block_cis || {};
    let ch = "<thead><tr><th>Paired Comparison</th><th>3-Store Δ (9,147 SKUs)</th><th>3-Store 95% MBB CI</th><th>10-Store Δ (30,490 SKUs)</th><th>10-Store 95% MBB CI</th><th>10-Store P(cheaper)</th></tr></thead><tbody>";
    Object.keys(PAIR_LAB).forEach(pk => {
      const a = p3[pk], b = p10[pk];
      if(!a && !b) return;
      ch += `<tr><td>${esc(PAIR_LAB[pk])}</td>` +
        `<td>${a?`<strong>${a.observed_diff_pct>0?"+":""}${a.observed_diff_pct}%</strong> (${fmt$(a.observed_diff_dollars)})`:"—"}</td>` +
        `<td>${a?`[${fmt$(a.ci95_low_dollars)}, ${fmt$(a.ci95_high_dollars)}]`:"—"}</td>` +
        `<td>${b?`<strong>${b.observed_diff_pct>0?"+":""}${b.observed_diff_pct}%</strong> (${fmt$(b.observed_diff_dollars)})`:"—"}</td>` +
        `<td>${b?`[${fmt$(b.ci95_low_dollars)}, ${fmt$(b.ci95_high_dollars)}]`:"—"}</td>` +
        `<td>${b?(b.prob_a_cheaper*100).toFixed(1)+"%":"—"}</td></tr>`;
    });
    setTableHtml("ovFull10CmpTable", ch + "</tbody>");
    renderTechDrawer("ovFull10TechWrap", [{label:"Full 10-Store 112d Study", dl:"phase6d_full30k", data:c310 || f}]);
  } else {
    card.style.display = "none";
  }
}

function renderMethodology(){
  renderFullScaleProgress();
  const rec = OV.dataset_reconciliation;
  if(rec){
    const rows = [
      ["Source Store-Product-Day Records", rec.source_observations, "All 30,490 series × 1,941 days"],
      ["Null / Negative Sales", `${rec.null_sales} / ${rec.negative_sales}`, "Zero anomalies detected"],
      ["Pre-Launch (First Price Proxy)", rec.pre_launch_by_first_price, "Listing proxy, not confirmed launch"],
      ["Active Post-Launch Records", rec.active_post_launch_by_first_price, "Used for modeling eligibility checks"],
      ["Active Training Period (Days 1–1913)", rec.active_train_period_d1_1913, "Strict pre-holdout window"],
      ["Strict Lag-56 Mature Training Rows", rec.strict_lag56_train_only_d1_1913, "≥ 56 days usable history at origin"],
      ["Short-History / Cold-Start Rows", `${Number(rec.short_history_7_55_train).toLocaleString()} / ${Number(rec.cold_start_lt7_train).toLocaleString()}`, "7–55d / < 7d history at origin"],
      ["Final Holdout (Days 1914–1941)", rec.source_holdout_d1914_1941, "Locked during all training & tuning"],
      ["Zero-Sales Rows (Active Period)", rec.active_zero_sales, "Recorded zeros — NOT confirmed stockouts"],
      ["Daily Continuity Violations", rec.per_series_daily_continuity_violations, "Asserted across all 30,490 series"],
    ];
    let rh = "<thead><tr><th>Observation Metric</th><th>Count</th><th>Notes</th></tr></thead><tbody>";
    rows.forEach(([m,c,n])=>{
      const fmtC = typeof c === "number" ? c.toLocaleString() : esc(c);
      rh += `<tr><td>${esc(m)}</td><td><strong>${fmtC}</strong></td><td>${esc(n)}</td></tr>`;
    });
    setTableHtml("gReconTable", rh + "</tbody>");
  }

  const p5 = OV.phase5_holdout_summary, rm = OV.rolling_manifest_summary;
  const champ = p5?.leaderboard_top?.[0];
  document.getElementById("gForecastBody").innerHTML = `<ul class="clean">
    <li><strong>Primary Model:</strong> Store-specific LightGBM Tweedie (p = 1.2), 10 stores × 3 direct horizon buckets (1–7, 8–14, 15–28 days), 31 leaves, 63 histogram bins.</li>
    <li><strong>Frozen Phase 5 Holdout (commit ${esc(p5?.frozen_manifest_commit||"505ba99")}):</strong> ${champ ? `WRMSSE <strong>${champ.wrmsse}</strong>, WMAPE <strong>${(champ.wmape*100).toFixed(2)}%</strong>, RMSE <strong>${champ.rmse}</strong>, Bias <strong>${(champ.pct_bias*100).toFixed(2)}%</strong>, Inference <strong>${p5.inference_time_sec_all30_models}s</strong> across 30 models.` : "Preserved externally."}</li>
    <li><strong>Rolling Phase 6 Forecasts (3-store panel):</strong> ${rm ? `${rm.n_skus.toLocaleString()} SKUs, ${rm.weekly_origins_count} weekly refreshes, max worker peak RSS <strong>${(rm.max_shard_peak_rss_mb/1024).toFixed(2)} GB</strong>, 168d OOF WMAPE <strong>${(rm.oof_168_metrics.lgbm_direct_3bucket.wmape*100).toFixed(2)}%</strong>.` : "See Technical Details."}</li>
    <li><strong>Comparators Retained:</strong> Seasonal Naive 7, Moving Average 28, and Seasonal TSB-7 evaluated under matched causal origins.</li>
  </ul>`;

  const res = OV.resources?.monitor || {};
  const envRows = [
    ["Current Application Commit", OV.app_meta?.current_app_commit || "Unknown", "Serving UI & API code"],
    ["Frozen Phase 5 Model Commit", OV.phase5_holdout_summary?.frozen_manifest_commit || "Unknown", "Immutable holdout artifact"],
    ["Phase 6A Artifact Commit", OV.phase6a?.git_commit || "Unknown", "Inventory simulation report"],
    ["Phase 6B Artifact Commit", OV.phase6b?.git_commit || "Unknown", "Monte Carlo report"],
    ["Phase 6C Artifact Commit", OV.phase6c?.git_commit || "Unknown", "HiGHS optimizer report"],
    ["Phase 6D Attribution Commit", OV.phase6d_attribution?.git_commit || "Unknown", "Attribution & Shapley JSON"],
    ["Phase 6E Calibration Commit", OV.phase6e_ltd_calibration?.git_commit || "Unknown", "Fold 4 calibration JSON"],
    ["Phase 6E Full 10-Store Commit", OV.phase6d_full30k?.git_commit || "Unknown", "30,490-SKU 112d study JSON"],
    ["Python / Logical CPUs", `${OV.app_meta?.python_version||"?"} / ${OV.app_meta?.cpu_count_logical||"?"} threads`, OV.app_meta?.platform||""],
    ["Experiment Runner Duration", res.duration_sec!=null?`${res.duration_sec.toFixed(1)} s`:"Not measured", "Phase 6A–6C suite wall time"],
    ["Experiment Peak Process RSS", res.process_rss_peak_mb!=null?`${(res.process_rss_peak_mb/1024).toFixed(2)} GB`:"Not measured", `Min free RAM: ${res.available_ram_min_gb??"Not measured"} GB`],
    ["Full 10-Store Run Duration / Peak Worker", OV.phase6d_full30k?.duration_sec!=null?`${(OV.phase6d_full30k.duration_sec/60).toFixed(1)} min / ${(OV.phase6d_full30k.shard_resource_summary.max_worker_peak_rss_mb/1024).toFixed(2)} GB`:"Not measured", OV.phase6d_full30k?.monitor?.available_ram_min_gb!=null?`Min free RAM: ${OV.phase6d_full30k.monitor.available_ram_min_gb} GB (${OV.phase6d_full30k.shard_resource_summary.measured_shards_count}/30 shards had RSS sidecars)`:"—"],
    ["Rolling Shard Peak RSS", rm?.max_shard_peak_rss_mb?`${(rm.max_shard_peak_rss_mb/1024).toFixed(2)} GB`:"Not measured", "Isolated per-store worker"],
    ["Rows Processed (Legacy Monitor)", fmtMeas(res.processed_rows), "Unmeasured placeholder avoided"],
    ["Throughput (Legacy Monitor)", fmtMeas(res.rows_per_sec, " rows/s"), "Unmeasured placeholder avoided"],
    ["Temp Disk Peak / Compression", `${fmtMeas(res.temp_disk_peak_mb, " MB")} / ${fmtMeas(res.compression_ratio)}`, "Not logged in Phase 6A wrapper"],
  ];
  let eh = "<thead><tr><th>Field</th><th>Value</th><th>Provenance / Note</th></tr></thead><tbody>";
  envRows.forEach(([k,v,n])=>{ eh += `<tr><td>${esc(k)}</td><td><strong>${esc(v)}</strong></td><td>${esc(n)}</td></tr>`; });
  setTableHtml("gEnvTable", eh + "</tbody>");

  const cmds = [
    ".venv\\Scripts\\ruff.exe check src tests scripts",
    ".venv\\Scripts\\pytest.exe -v",
    ".venv\\Scripts\\python.exe scripts\\run_phase6d_attribution.py",
    ".venv\\Scripts\\python.exe scripts\\run_phase6e_ltd_calibration.py",
    ".venv\\Scripts\\python.exe scripts\\run_phase6d_full30k_112d.py --check-only",
    ".venv\\Scripts\\python.exe scripts\\run_phase6d_full30k_112d.py --run",
    ".venv\\Scripts\\python.exe -m uvicorn optidemand.inventory.lab_server:app --host 127.0.0.1 --port 8768",
    ".venv\\Scripts\\python.exe scripts\\e2e_phase6e_chrome.py",
  ];
  document.getElementById("gCmds").innerHTML = cmds.map(c =>
    `<div class="cmd-row"><code>${esc(c)}</code><button class="btn-ghost" data-copy="${esc(c)}">Copy</button></div>`
  ).join("");
  document.querySelectorAll("#gCmds button[data-copy]").forEach(btn => {
    btn.onclick = async () => {
      try { await navigator.clipboard.writeText(btn.dataset.copy); btn.textContent = "Copied!"; setTimeout(()=>btn.textContent="Copy",1200); }
      catch { btn.textContent = "Select text"; }
    };
  });

  renderTechDrawer("gTechWrap", [
    {label:"Dataset Reconciliation Manifest", dl:"dataset_reconciliation", data:OV.dataset_reconciliation},
    {label:"Resource Monitor Log", dl:"resources", data:OV.resources},
    {label:"Full-Scale 30k Readiness / Status", dl:"phase6d_full30k_readiness", data:OV.phase6d_full30k_readiness || OV.phase6d_full30k},
    {label:"Phase 5 Frozen Holdout Summary", dl:"phase5_holdout", data:OV.phase5_holdout_summary},
  ]);
}

function renderOverview(){
  const p6a = OV.phase6a, mc = p6a.primary_multi_cycle_pre_holdout, ls = mc.lost_sales, cmp = mc.comparisons_vs_baselines_lost_sales;
  const entries = Object.entries(ls).sort((a,b)=>a[1].total_relevant_cost - b[1].total_relevant_cost);
  const [winKey, win] = entries[0];
  const sn = ls.seasonal_naive_7, fx = ls.fixed_rop_q;
  const winVsSn = cmp[winKey]?.vs_seasonal_naive_7_pct;
  const winVsFx = cmp[winKey]?.vs_fixed_rop_q_pct;
  const ordersPerSku = (win.order_count / mc.n_skus).toFixed(2);

  document.getElementById("winnerBanner").innerHTML =
    `<strong>Lowest-Cost Policy (112-Day Multi-Cycle Lost Sales): ${PLAB[winKey]||winKey}</strong> — ` +
    `${fmt$(win.total_relevant_cost)} (${winVsSn}% vs Seasonal Naive 7, ${winVsFx}% vs Fixed ROP/Q) • ` +
    `Fill Rate ${fmtP(win.fill_rate)} • Complete Cycle SL ${fmtP(win.cycle_service_level)} • ` +
    `${win.order_count.toLocaleString()} orders (${ordersPerSku}/SKU over 16 weeks). ` +
    `<span class="badge b-info">Assumptions: L=7, R=7 (P=13), 30% margin, 25%/yr holding, $2.00 fixed fee</span>`;

  const lgbmHs = ls.lgbm_uncertainty_aware.holding_cost + ls.lgbm_uncertainty_aware.stockout_cost;
  const sn7Hs = sn.holding_cost + sn.stockout_cost;
  const hsPct = sn7Hs > 0 ? ((lgbmHs - sn7Hs) / sn7Hs * 100).toFixed(1) : "—";
  document.getElementById("ovKpis").innerHTML = [
    ["Winning Policy Cost", fmt$(win.total_relevant_cost), `${PLAB[winKey]||winKey} (${winVsSn}% vs SN7)`],
    ["Holding / Ordering", `${fmt$(win.holding_cost)} / ${fmt$(win.ordering_cost)}`, `Shortage: ${fmt$(win.stockout_cost)}`],
    ["Fill Rate (Winner)", fmtP(win.fill_rate), `SN7: ${fmtP(sn.fill_rate)} | Fixed: ${fmtP(fx.fill_rate)}`],
    ["Complete Cycle SL", fmtP(win.cycle_service_level), `${win.eval_cycles_count.toLocaleString()} complete 7d cycles`],
    ["Ordering Frequency", `${ordersPerSku}/SKU`, `${win.order_count.toLocaleString()} total POs`],
    ["LightGBM (R, S) Note", fmt$(ls.lgbm_uncertainty_aware.total_relevant_cost), `Hold+Short: ${fmt$(lgbmHs)} (${hsPct}% vs SN7)`],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${esc(l)}</div><div class="val">${esc(v)}</div><div class="hint">${esc(h)}</div></div>`).join("");

  const pKeys = entries.map(e=>e[0]);
  const pNames = pKeys.map(k=>PLAB[k]||k);
  Plotly.newPlot("ovCostChart",[
    {type:"bar",orientation:"h",name:"Holding ($)",y:pNames,x:pKeys.map(k=>ls[k].holding_cost),marker:{color:"#036a91"}},
    {type:"bar",orientation:"h",name:"Ordering ($)",y:pNames,x:pKeys.map(k=>ls[k].ordering_cost),marker:{color:"#5046be"}},
    {type:"bar",orientation:"h",name:"Shortage ($)",y:pNames,x:pKeys.map(k=>ls[k].stockout_cost),marker:{color:"#b83244"}},
  ],{...LAYOUT,barmode:"stack",height:420,xaxis:{title:"Simulated Cost ($)",automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);

  Plotly.newPlot("ovServiceChart",[
    {type:"bar",orientation:"h",name:"Fill Rate (%)",y:pNames,x:pKeys.map(k=>ls[k].fill_rate*100),marker:{color:"#087955"}},
    {type:"bar",orientation:"h",name:"Cycle SL (%)",y:pNames,x:pKeys.map(k=>ls[k].cycle_service_level*100),marker:{color:"#b45309"}},
  ],{...LAYOUT,barmode:"group",height:420,xaxis:{title:"Service Level (%)",range:[0,105],automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);

  renderPolicyTable("ovTable", ls, cmp);
  renderTechDrawer("ovTechWrap", [{label:"Phase 6A Inventory Simulation", dl:"phase6a", data:{primary_summary: mc.comparisons_vs_baselines_lost_sales, params: mc.params}}]);
  renderPolicyTable("ov30kTable", p6a.full_30490_fold4_pre_holdout.policies_lost_sales);
  renderPolicyTable("ovHoTable", p6a.holdout_continuity_reference.policies_lost_sales);
  renderPolicyTable("dBoTable", mc.backorder);

  const pts = p6a.pareto_frontier_lost_sales;
  const grp = {};
  pts.forEach(p=>{(grp[p.policy]=grp[p.policy]||[]).push(p);});
  Plotly.newPlot("dParetoChart", Object.keys(grp).map(pol=>({
    type:"scatter",mode:"lines+markers",name:PLAB[pol]||pol,
    x:grp[pol].map(p=>p.fill_rate*100),
    y:grp[pol].map(p=>p.total_relevant_cost),
    marker:{size:grp[pol].map(p=>p.is_pareto_nondominated?12:6),symbol:grp[pol].map(p=>p.is_pareto_nondominated?"star":"circle")},
    text:grp[pol].map(p=>`Target SL=${(p.target_service_level*100).toFixed(0)}% | CSL=${fmtP(p.cycle_service_level)} | ${p.is_pareto_nondominated?"Nondominated Pareto":"Dominated"}`),
    hovertemplate:"%{fullData.name}<br>Fill: %{x:.2f}%<br>Cost: $%{y:,.2f}<br>%{text}<extra></extra>"
  })),{...LAYOUT,height:370,xaxis:{title:"Unit Fill Rate (%) — higher is better",automargin:true},yaxis:{title:"Relevant Cost ($)",automargin:true}},PLOT_CFG);

  const ms = p6a.margin_sensitivity_lost_sales, mKeys = Object.keys(ms);
  const mPols = Object.keys(ms[mKeys[0]]);
  Plotly.newPlot("dMarginChart", mPols.map(pol=>({
    type:"bar",orientation:"h",name:PLAB[pol]||pol,
    y:mKeys.map(m=>m.replace("margin_","Margin ").replace("pct","%")),
    x:mKeys.map(m=>ms[m][pol].total_relevant_cost)
  })),{...LAYOUT,barmode:"group",height:370,xaxis:{title:"Relevant Cost ($)",automargin:true},yaxis:{automargin:true}},PLOT_CFG);

  const ps = mc.per_store_lost_sales, sKeys = Object.keys(ps);
  Plotly.newPlot("dStoreChart", ["ss_policy","fixed_rop_q","seasonal_naive_7","lgbm_uncertainty_aware","lgbm_forecast_driven"].map(pol=>({
    type:"bar",orientation:"h",name:PLAB[pol]||pol,y:sKeys,x:sKeys.map(s=>ps[s][pol].total_relevant_cost)
  })),{...LAYOUT,barmode:"group",height:350,xaxis:{title:"Relevant Cost ($)",automargin:true},yaxis:{automargin:true}},PLOT_CFG);

  renderAttributionSection();

  const st = OV.phase6b.stress_scenarios_crn_300paths;
  let shtml = "<thead><tr><th>Scenario</th><th>Type</th><th>Seasonal Naive 7</th><th>LGBM Normal</th><th>LGBM Block</th><th>P95 Cost</th><th>MC SE</th><th>Block Fill</th><th>Block − SN7 (CRN)</th></tr></thead><tbody>";
  Object.keys(st).forEach(sk=>{
    const o = st[sk], p = o.policies, d = o.paired_crn_diffs.lgbm_uncertainty_aware_minus_seasonal_naive_7;
    const tag = o.scenario.synthetic_stress ? '<span class="badge b-warn">Synthetic</span>' : '<span class="badge b-good">Baseline</span>';
    shtml += `<tr><td>${esc(SCEN_LAB[sk]||sk)}</td><td>${tag}</td><td>${fmt$(p.seasonal_naive_7.mean_relevant_cost)}</td><td>${fmt$(p.lgbm_forecast_driven.mean_relevant_cost)}</td><td><strong>${fmt$(p.lgbm_uncertainty_aware.mean_relevant_cost)}</strong></td><td>${fmt$(p.lgbm_uncertainty_aware.p95_cost)}</td><td>${fmt$(p.lgbm_uncertainty_aware.mc_standard_error)}</td><td>${fmtP(p.lgbm_uncertainty_aware.mean_fill_rate)}</td><td>${d?fmt$(d.mean_diff)+" (±"+fmt$(d.mc_se_diff)+")":"—"}</td></tr>`;
  });
  setTableHtml("eStressTable", shtml + "</tbody>");

  renderFold4Validation();

  if(OV.phase6d_mc_audit){
    document.getElementById("eAuditCard").style.display = "block";
    const au = OV.phase6d_mc_audit;
    const rows = [];
    Object.entries(au.dependence_audit||{}).forEach(([k,v])=>rows.push([SCEN_LAB[k]||k, "Dependence", v.policies.ss_policy, v.policies.lgbm_uncertainty_aware, v.synthetic_stress]));
    Object.entries(au.extreme_disruptions||{}).forEach(([k,v])=>rows.push([SCEN_LAB[k]||k, "Disruption", v.policies.ss_policy, v.policies.lgbm_uncertainty_aware, v.synthetic_stress]));
    let ah = "<thead><tr><th>Case</th><th>Group</th><th>Tag</th><th>(R, s, S) Mean</th><th>(R, s, S) P95</th><th>(R, s, S) CVaR95</th><th>(R, s, S) Fill</th><th>LGBM (R, S) Mean</th><th>LGBM (R, S) CVaR95</th></tr></thead><tbody>";
    rows.forEach(([nm, gp, ss, rs, syn])=>{
      ah += `<tr><td>${esc(nm)}</td><td>${gp}</td><td>${syn?'<span class="badge b-warn">Synthetic</span>':'<span class="badge b-good">Baseline</span>'}</td><td>${fmt$(ss.mean_cost)}</td><td>${fmt$(ss.p95_cost)}</td><td>${fmt$(ss.cvar95_cost)}</td><td>${fmtP(ss.mean_fill_rate)}</td><td>${fmt$(rs.mean_cost)}</td><td>${fmt$(rs.cvar95_cost)}</td></tr>`;
    });
    setTableHtml("eAuditTable", ah + "</tbody>");
    renderTechDrawer("eAuditTechWrap", [{label:"Extended MC Robustness Audit", dl:"phase6d_mc_audit", data:au}]);
  }

  const sc = OV.phase6c.scaling_benchmarks;
  let fhtml = "<thead><tr><th>Population</th><th>Budget</th><th>Greedy Cost</th><th>Greedy Time</th><th>MILP Cost</th><th>MILP Status</th><th>MIP Gap</th><th>MILP Time</th></tr></thead><tbody>";
  Object.keys(sc).forEach(k=>{
    const o = sc[k], grd = o.methods?o.methods.greedy_marginal_benefit:o.greedy_marginal_benefit, mh = o.methods?o.methods.milp_highs:o.milp_highs;
    fhtml += `<tr><td>${o.n_skus.toLocaleString()} SKUs</td><td>${fmt$(o.budget_60pct)}</td><td>${fmt$(grd.expected_relevant_cost)}</td><td>${grd.solve_time_sec}s</td><td><strong>${fmt$(mh.expected_relevant_cost)}</strong></td><td>${STATUS_LAB[mh.status]||mh.status}</td><td>${mh.mip_gap==null?"—":mh.mip_gap}</td><td>${mh.solve_time_sec}s</td></tr>`;
  });
  setTableHtml("fScaleTable", fhtml + "</tbody>");
  renderTechDrawer("fScaleTechWrap", [{label:"Phase 6C Scaling Benchmarks", dl:"phase6c", data:sc}]);

  renderMethodology();
}

let skuReqSeq = 0, planReqSeq = 0, mcReqSeq = 0, optReqSeq = 0;

async function loadSkus(){
  const seq = ++skuReqSeq;
  const s = document.getElementById("bStore").value;
  const c = document.getElementById("bCat").value;
  const q = document.getElementById("bSearch").value;
  const r = await fetch(`/api/skus?store=${encodeURIComponent(s)}&cat=${encodeURIComponent(c)}&q=${encodeURIComponent(q)}&limit=150`);
  if(seq !== skuReqSeq) return;
  const d = await r.json();
  const sel = document.getElementById("bItem");
  sel.innerHTML = "";
  d.items.forEach(it=>{
    const o = document.createElement("option");
    o.value = it.item_id;
    o.textContent = `${it.item_id} (${it.regime}, avg ${it.mean_daily_90d}/day, $${it.retail_price})`;
    sel.appendChild(o);
  });
  if(d.items.length>0){
    runSkuPlan();
  } else {
    document.getElementById("bStatus").textContent = "No matching products — clear the search filter.";
    document.getElementById("bHeroQty").textContent = "—";
    document.getElementById("bKpis").innerHTML = "";
    document.getElementById("fcControls").hidden=true;
    document.getElementById("fcScores").textContent="";
    document.getElementById("fcHeading").textContent="Demand and forecast comparison";
    ["bCompChart","bFcChart","bLtdChart","cTimelineChart"].forEach(id=>Plotly.purge(id));
    setTableHtml("cLedgerTable", "");
  }
}

async function runSkuPlan(){
  const itemVal = document.getElementById("bItem").value;
  if(!itemVal) return;
  const seq = ++planReqSeq;
  const st = document.getElementById("bStatus");
  st.textContent = "Computing live plan...";
  const body = {
    store_id: document.getElementById("bStore").value,
    item_id: itemVal,
    policy_name: document.getElementById("bPolicy").value,
    mode: document.getElementById("bMode").value,
    current_inventory: Number(document.getElementById("bOh").value||0),
    outstanding_orders: Number(document.getElementById("bOo").value||0),
    lead_time_days: Number(document.getElementById("bL").value||7),
    review_period_days: Number(document.getElementById("bR").value||7),
    target_service_level: Number(document.getElementById("bSLPct").value||90) / 100.0,
    target_fill_rate: Number(document.getElementById("bFRPct").value||95) / 100.0,
    assumed_gross_margin: Number(document.getElementById("bMarginPct").value||30) / 100.0,
    annual_holding_rate: Number(document.getElementById("bHoldPct").value||25) / 100.0,
    fixed_ordering_cost: Number(document.getElementById("bFix").value||2.0),
    min_order_qty: Number(document.getElementById("bMoq").value||0),
    case_pack_size: Number(document.getElementById("bPack").value||1),
    max_storage_capacity: document.getElementById("bCap").value===""?null:Number(document.getElementById("bCap").value),
  };
  const resp = await fetch("/api/sku-plan",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(seq !== planReqSeq) return;
  const d = await resp.json();
  if(!resp.ok){
    st.textContent = "Invalid input: " + fmtApiError(d);
    document.getElementById("bHeroQty").textContent = "—";
    document.getElementById("bHeroSub").textContent = st.textContent;
    document.getElementById("bKpis").innerHTML = "";
    document.getElementById("fcControls").hidden=true;
    document.getElementById("fcScores").textContent="";
    document.getElementById("fcHeading").textContent="Demand and forecast comparison";
    ["bCompChart","bFcChart","bLtdChart","cTimelineChart"].forEach(id=>Plotly.purge(id));
    return;
  }
  st.textContent = `Updated live (${body.store_id} • ${body.item_id})`;
  const pl = d.plan, sku = d.sku, adj = pl.adjustments || {};

  document.getElementById("bHeroQty").textContent = `${fmtN(pl.recommended_order_qty)} units`;
  document.getElementById("bHeroSub").textContent = `${sku.store_id} • ${sku.item_id} (${sku.regime}) • ${PLAB[body.policy_name]||body.policy_name}`;
  const bindText = BIND_LAB[pl.binding_service_constraint] || "Target Service Level";
  document.getElementById("bBindingBadge").innerHTML =
    `<span class="badge b-info">Binding Target: ${esc(bindText)}</span> ` +
    (pl.capacity_clamped ? `<span class="badge b-warn">Storage Cap Applied</span>` : "");

  document.getElementById("bKpis").innerHTML = [
    ["Expected Demand (P)", `${fmtN(pl.expected_protection_demand)} u`, `Over ${d.protection_period_days}-day protection period`],
    ["Safety Stock", `${fmtN(pl.safety_stock)} u`, `Target S = ${fmtN(pl.order_up_to_selected)} units`],
    ["Inventory Position", `${fmtN(pl.inventory_position)} u`, `On-hand ${body.current_inventory} + On-order ${body.outstanding_orders}`],
    ["Shortage Prob (No Order)", fmtP(pl.shortage_prob_without_order), `After order: ${fmtP(pl.shortage_prob_after_order)}`],
    ["Assumed Unit Cost", fmt$(sku.assumed_unit_cost), `Retail ${fmt$(sku.retail_price)} • Pen ${fmt$(sku.lost_sale_penalty)}`],
    ["56d Sim Relevant Cost", fmt$(d.sim_metrics.total_relevant_cost), `Fill Rate: ${fmtP(d.sim_metrics.fill_rate)}`],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  // Interactive Inventory Composition chart
  Plotly.newPlot("bCompChart",[
    {type:"bar",name:"On-Hand Stock",x:["Current + Order","Target Requirement"],y:[body.current_inventory,0],marker:{color:"#036a91"}},
    {type:"bar",name:"On-Order Pipeline",x:["Current + Order","Target Requirement"],y:[body.outstanding_orders,0],marker:{color:"#5046be"}},
    {type:"bar",name:"Recommended Order",x:["Current + Order","Target Requirement"],y:[pl.recommended_order_qty,0],marker:{color:"#087955"}},
    {type:"bar",name:"Expected Demand (P)",x:["Current + Order","Target Requirement"],y:[0,pl.expected_protection_demand],marker:{color:"#a45107"}},
    {type:"bar",name:"Safety Stock Buffer",x:["Current + Order","Target Requirement"],y:[0,pl.safety_stock],marker:{color:"#b52d3c"}},
  ],{...LAYOUT,barmode:"stack",height:290,yaxis:{title:"Units",automargin:true},xaxis:{automargin:true}},PLOT_CFG);

  // Step-by-step constraint adjustments flow
  document.getElementById("bAdjFlow").innerHTML = [
    ["Raw Order", `${fmtN(adj.raw_order_qty??pl.raw_recommended_order_qty)} u`, false, "max(S − IP, 0)"],
    ["After MOQ", `${fmtN(adj.after_moq_qty??pl.raw_recommended_order_qty)} u`, !!adj.moq_applied, `MOQ = ${adj.min_order_qty??0}`],
    ["After Case Pack", `${fmtN(adj.after_case_pack_qty??pl.recommended_order_qty)} u`, !!adj.case_pack_applied, `Pack = ${adj.case_pack_size??1}`],
    ["Final (After Cap)", `${fmtN(adj.after_capacity_qty??pl.recommended_order_qty)} u`, !!adj.capacity_applied, adj.max_storage_capacity!=null?`Headroom ${adj.available_capacity_headroom} u`:"No cap set"],
  ].map(([lbl,val,chg,note],i)=>(i>0?`<span class="adj-arrow">→</span>`:"") +
    `<div class="adj-step ${chg?"changed":""}"><div class="sub" style="margin:0">${lbl}</div><strong>${val}</strong><div class="sub" style="font-size:10.5px">${note}${chg?" • adjusted":""}</div></div>`).join("");

  const h = d.ltd_histogram, mids = h.counts.map((_,i)=>(h.edges[i]+h.edges[i+1])/2);
  Plotly.newPlot("bLtdChart",[
    {type:"bar",name:"Bootstrap Frequency",x:mids,y:h.counts,marker:{color:"#036a91"}},
  ],{...LAYOUT,height:345,xaxis:{title:`Cumulative ${d.protection_period_days}-day Demand (units)`,automargin:true},yaxis:{title:"Paths (of 1,000)",automargin:true},
    shapes:[
      {type:"line",x0:pl.inventory_position,x1:pl.inventory_position,y0:0,y1:1,yref:"paper",line:{color:currentTheme()==="dark"?"#f87171":"#b83244",width:2,dash:"dash"}},
      {type:"line",x0:pl.order_up_to_selected,x1:pl.order_up_to_selected,y0:0,y1:1,yref:"paper",line:{color:currentTheme()==="dark"?"#4ade80":"#087955",width:2}},
    ],
    annotations:[
      {x:pl.inventory_position,y:0.95,yref:"paper",text:"IP",showarrow:false,font:{color:currentTheme()==="dark"?"#fca5a5":"#b83244"}},
      {x:pl.order_up_to_selected,y:0.85,yref:"paper",text:"Target S",showarrow:false,font:{color:currentTheme()==="dark"?"#86efac":"#087955"}},
    ]
  },PLOT_CFG);

  setupForecastComparison(d);

  document.getElementById("bProtExplain").innerHTML =
    `<strong>Protection Period (${d.protection_period_days} days):</strong> ${esc(d.protection_formula)}. ` +
    `An order placed at the end of a review day arrives at the start of day <em>t + L</em>; skipping the next review leaves inventory exposed through the following replenishment arrival, so safety stock covers all <strong>${d.protection_period_days}</strong> cumulative days.`;

  document.getElementById("bStepMath").innerHTML = [
    ["1. Wholesale Cost Proxy", `Unit Cost = $${sku.retail_price} × (1 − ${(body.assumed_gross_margin*100).toFixed(0)}%) = $${sku.assumed_unit_cost}`, `Holding: $${sku.holding_per_unit_day}/unit/day • Lost-sale penalty: $${sku.lost_sale_penalty}/unit`],
    ["2. Protection Demand Distribution", `Mean = ${pl.expected_protection_demand}, SD = ${pl.std_protection_demand}`, `P50 = ${pl.p50_demand} • P90 = ${pl.p90_demand} • P95 = ${pl.p95_demand} units`],
    ["3. Service Constraint Selection", `S_CSL = ${pl.order_up_to_cycle_sl} | S_Fill = ${pl.order_up_to_fill_rate??"n/a"} → S = ${pl.order_up_to_selected}`, `Determined by: ${bindText} • Safety Stock = ${pl.safety_stock} units`],
    ["4. Final Order Calculation", `IP = ${body.current_inventory} + ${body.outstanding_orders} = ${pl.inventory_position} → Raw = ${pl.raw_recommended_order_qty}`, `MOQ/Pack/Cap Adjusted = ${pl.recommended_order_qty} units (${pl.capacity_note})`],
  ].map(([t,eq,desc])=>`<div class="math-box"><strong>${t}</strong><div class="math-eq">${esc(eq)}</div><div class="sub">${esc(desc)}</div></div>`).join("");
  document.getElementById("bRawJson").textContent = JSON.stringify(d, null, 2);

  const led = d.ledger_56d, days = led.map(x=>x.day);
  Plotly.newPlot("cTimelineChart",[
    {type:"scatter",mode:"lines",name:"Closing On-Hand",x:days,y:led.map(x=>x.close_oh),line:{color:"#036a91",width:2.5}},
    {type:"scatter",mode:"lines",name:"Inventory Position",x:days,y:led.map(x=>x.inv_pos),line:{color:"#087955",dash:"dot"}},
    {type:"bar",name:"Demand",x:days,y:led.map(x=>x.demand),marker:{color:"rgba(148,163,184,0.45)"}},
    {type:"scatter",mode:"markers",name:"PO Placed",x:days.filter((_,i)=>led[i].order_qty>0),y:led.filter(x=>x.order_qty>0).map(x=>x.order_qty),marker:{color:"#b45309",size:9,symbol:"triangle-up"}},
    {type:"scatter",mode:"markers",name:"Receipts",x:days.filter((_,i)=>led[i].receipts>0),y:led.filter(x=>x.receipts>0).map(x=>x.receipts),marker:{color:"#7043b5",size:8,symbol:"diamond"}},
    {type:"scatter",mode:"markers",name:"Stockout / New BO",x:days.filter((_,i)=>led[i].lost_sales+led[i].new_bo>0),y:led.filter(x=>x.lost_sales+x.new_bo>0).map(x=>x.lost_sales+x.new_bo),marker:{color:"#b52d3c",size:9,symbol:"x"}},
  ],{...LAYOUT,height:400,yaxis:{title:"Units",automargin:true},xaxis:{title:"M5 Day Index",automargin:true}},PLOT_CFG);

  let lhtml = "<thead><tr><th>Day</th><th>Open OH</th><th>Receipts</th><th>Demand</th><th>Fulfilled Imm</th><th>Fulfilled BO</th><th>Lost</th><th>New BO</th><th>Order</th><th>Close OH</th><th>Close OO</th><th>Inv Pos</th><th>Hold</th><th>Order Fee</th><th>Shortage</th></tr></thead><tbody>";
  led.forEach(r=>{
    lhtml += `<tr><td>Day ${r.day}</td><td>${r.open_oh}</td><td>${r.receipts}</td><td>${r.demand}</td><td>${r.fulfilled_imm}</td><td>${r.fulfilled_bo}</td><td>${r.lost_sales}</td><td>${r.new_bo}</td><td>${r.order_qty}</td><td>${r.close_oh}</td><td>${r.close_oo}</td><td>${r.inv_pos}</td><td>${r.hold_cost}</td><td>${r.ord_cost}</td><td>${r.short_cost}</td></tr>`;
  });
  setTableHtml("cLedgerTable", lhtml + "</tbody>");
}

async function runMc(){
  const itemVal = document.getElementById("bItem").value;
  if(!itemVal) return;
  const seq = ++mcReqSeq;
  const st = document.getElementById("eStatus");
  st.textContent = "Running CRN Monte Carlo...";
  const body = {
    store_id: document.getElementById("bStore").value,
    item_id: itemVal,
    mode: document.getElementById("bMode").value,
    current_inventory: Number(document.getElementById("bOh").value||25),
    lead_time_days: Number(document.getElementById("bL").value||7),
    review_period_days: Number(document.getElementById("bR").value||7),
    target_service_level: Number(document.getElementById("bSLPct").value||90) / 100.0,
    demand_multiplier: Number(document.getElementById("eDMult").value||1),
    lead_time_delta_days: Number(document.getElementById("eLtDelta").value||0),
    variable_delay: document.getElementById("eVarDelay").value==="true",
    holding_cost_multiplier: Number(document.getElementById("eHMult").value||1),
    shortage_penalty_multiplier: Number(document.getElementById("eSMult").value||1),
    n_paths: Number(document.getElementById("ePaths").value||200),
  };
  const resp = await fetch("/api/monte-carlo",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(seq !== mcReqSeq) return;
  const d = await resp.json();
  if(!resp.ok){
    st.textContent = "Invalid scenario: " + fmtApiError(d);
    ["eFanChart","eCostHist"].forEach(id=>Plotly.purge(id));
    return;
  }
  st.textContent = `${body.store_id} • ${body.item_id}: ${d.n_paths} CRN paths` + (d.scenario.synthetic_stress?" (Synthetic Stress)":" (Baseline)");

  const fan = d.fan_chart_on_hand, xs = fan.p50.map((_,i)=>"D"+(i+1));
  Plotly.newPlot("eFanChart",[
    {type:"scatter",mode:"lines",name:"P95",x:xs,y:fan.p95,line:{width:0},showlegend:false},
    {type:"scatter",mode:"lines",name:"P10–P95",x:xs,y:fan.p10,fill:"tonexty",fillcolor:"rgba(56,189,248,0.16)",line:{width:0}},
    {type:"scatter",mode:"lines",name:"P75",x:xs,y:fan.p75,line:{width:0},showlegend:false},
    {type:"scatter",mode:"lines",name:"P25–P75",x:xs,y:fan.p25,fill:"tonexty",fillcolor:"rgba(56,189,248,0.30)",line:{width:0}},
    {type:"scatter",mode:"lines",name:"P50 Median",x:xs,y:fan.p50,line:{color:"#036a91",width:2.5}},
  ],{...LAYOUT,yaxis:{title:"Closing On-Hand Units",automargin:true}},PLOT_CFG);

  Plotly.newPlot("eCostHist",[
    {type:"histogram",name:"LGBM (R, S) Block",x:d.policies.lgbm_uncertainty_aware.cost_samples,opacity:0.70,marker:{color:"#036a91"}},
    {type:"histogram",name:"Periodic (R, s, S) LGBM",x:d.policies.ss_policy.cost_samples,opacity:0.65,marker:{color:"#087955"}},
    {type:"histogram",name:"Seasonal Naive 7",x:d.policies.seasonal_naive_7.cost_samples,opacity:0.45,marker:{color:"#b45309"}},
  ],{...LAYOUT,barmode:"overlay",xaxis:{title:"28-day Relevant Cost ($)",automargin:true},yaxis:{title:"Paths",automargin:true}},PLOT_CFG);
}

function markOptStale(){
  document.getElementById("fStaleBanner").style.display = "block";
  document.getElementById("fResultsWrap").classList.add("stale-dim");
}
function clearOptStale(){
  document.getElementById("fStaleBanner").style.display = "none";
  document.getElementById("fResultsWrap").classList.remove("stale-dim");
}
["fBudget","fN","fStore","fFillPct","fCap","fPack","fMoq"].forEach(id=>{
  document.getElementById(id).addEventListener("input", markOptStale);
  document.getElementById(id).addEventListener("change", markOptStale);
});

async function loadPresets(){
  const r = await fetch("/api/optimize/presets");
  const d = await r.json();
  const bar = document.getElementById("fPresets");
  bar.innerHTML = "";
  Object.entries(d.presets).forEach(([k, p])=>{
    const b = document.createElement("button");
    b.className = "preset-btn";
    b.textContent = p.label;
    b.title = p.description;
    b.dataset.preset = k;
    b.onclick = ()=>{
      const pl = p.payload;
      document.getElementById("fBudget").value = pl.budget;
      document.getElementById("fN").value = pl.n_skus;
      document.getElementById("fStore").value = pl.store_filter;
      document.getElementById("fFillPct").value = pl.min_fill_rate_pct==null?"":pl.min_fill_rate_pct;
      document.getElementById("fCap").value = pl.total_capacity==null?"":pl.total_capacity;
      document.getElementById("fPack").value = pl.case_pack_size;
      document.getElementById("fMoq").value = pl.min_order_qty;
      runOpt();
    };
    bar.appendChild(b);
  });
}

async function runOpt(){
  const seq = ++optReqSeq;
  const st = document.getElementById("fStatus");
  st.textContent = "Solving HiGHS MILP...";
  const rawFill = document.getElementById("fFillPct").value.trim();
  const rawCap = document.getElementById("fCap").value.trim();
  const body = {
    budget: Number(document.getElementById("fBudget").value),
    n_skus: Number(document.getElementById("fN").value),
    store_filter: document.getElementById("fStore").value,
    min_fill_rate_pct: rawFill===""?null:Number(rawFill),
    total_capacity: rawCap===""?null:Number(rawCap),
    case_pack_size: Number(document.getElementById("fPack").value),
    min_order_qty: Number(document.getElementById("fMoq").value),
  };
  let resp, d;
  try {
    resp = await fetch("/api/optimize",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    d = await resp.json();
  } catch (err) {
    if(seq !== optReqSeq) return;
    st.textContent = "Network error while solving optimizer.";
    ["fCostChart","fDeltaChart","fBudgetChart","fFillChart","fTradeCostChart","fTradeFillChart"].forEach(id=>Plotly.purge(id));
    ["fMethodTable","fRecTable","fDefTable"].forEach(id=>setTableHtml(id,""));
    document.getElementById("fRefCard").innerHTML = "";
    document.getElementById("fKpis").innerHTML = "";
    return;
  }
  if(seq !== optReqSeq) return;
  if(!resp.ok){
    st.textContent = "Invalid input: " + fmtApiError(d);
    ["fCostChart","fDeltaChart","fBudgetChart","fFillChart","fTradeCostChart","fTradeFillChart"].forEach(id=>Plotly.purge(id));
    ["fMethodTable","fRecTable","fDefTable"].forEach(id=>setTableHtml(id,""));
    document.getElementById("fRefCard").innerHTML = "";
    document.getElementById("fKpis").innerHTML = "";
    clearOptStale();
    return;
  }
  clearOptStale();
  const ms = d.methods, ref = ms.unconstrained, sol = ms.milp_highs, inp = d.submitted_inputs;
  st.textContent = `Evaluated ${inp.store_filter==="ALL"?"All 3 Stores":inp.store_filter}, ${d.n_skus} SKUs, Budget ${fmt$(inp.budget)} • MILP: ${STATUS_LAB[sol.status]||sol.status}`;

  const relaxes = (ref.relaxed_constraints||[]).length ? ref.relaxed_constraints.map(x=>x.replace(/_/g," ")).join(", ") : "none";
  const refBadge = ref.user_constraints_satisfied
    ? '<span class="badge b-good">Meets user limits</span>'
    : '<span class="badge b-warn">Reference Only — Violates user limits</span>';
  document.getElementById("fRefCard").innerHTML =
    `<strong>Unconstrained Reference (Per-SKU Optimum, Relaxed: ${relaxes})</strong> ${refBadge}<br/>` +
    `Expected Relevant Cost: <strong>${fmt$(ref.expected_relevant_cost)}</strong> • ` +
    `Procurement Spend: <strong>${fmt$(ref.budget_utilized)}</strong> • ` +
    `Expected Fill Rate: <strong>${fmtP(ref.expected_fill_rate)}</strong> • ` +
    `Opening Stock (OH+OO): ${fmtN(d.opening_stock_sum)} units` +
    (ref.additional_funding_required>0 ? ` • <span class="txt-warn">Additional funding required: <strong>${fmt$(ref.additional_funding_required)}</strong></span>` : "") +
    (ref.capacity_excess_units>0 ? ` • <span class="txt-bad">Capacity excess: <strong>${fmtN(ref.capacity_excess_units)} units</strong></span>` : "") +
    (ref.fill_rate_shortfall>0 ? ` • <span class="txt-bad">Fill shortfall: <strong>${fmtP(ref.fill_rate_shortfall)}</strong></span>` : "");

  const zn = document.getElementById("fZeroNote");
  if(d.zero_procurement_explanation){
    zn.style.display = "block";
    zn.textContent = d.zero_procurement_explanation;
  } else {
    zn.style.display = "none";
  }

  const dg = d.infeasibility_diagnostics;
  const dc = document.getElementById("fDiagCard");
  if(dg){
    dc.style.display = "block";
    dc.innerHTML =
      `<strong>Infeasibility Diagnostics</strong> <span class="badge b-bad">${esc(STATUS_LAB[dg.infeasibility_class]||"Infeasible Under Current Limits")}</span><br/>` +
      `Max Attainable Fill (Grid Ceiling): <strong>${fmtP(dg.max_attainable_fill_rate_on_grid)}</strong> • ` +
      `Max Attainable Fill (Within Limits): <strong>${dg.max_attainable_fill_rate_within_limits!=null?fmtP(dg.max_attainable_fill_rate_within_limits):"—"}</strong> (${esc(STATUS_LAB[dg.max_attainable_fill_status]||dg.max_attainable_fill_status||"n/a")}${dg.max_attainable_fill_certified_exact?" ✓":""}) • ` +
      `Min Required Budget: <strong>${dg.min_required_budget_for_requested_fill!=null?fmt$(dg.min_required_budget_for_requested_fill):"—"}</strong> (${esc(STATUS_LAB[dg.min_required_budget_status]||dg.min_required_budget_status||"n/a")}${dg.min_required_budget_certified_exact?" ✓":""})` +
      (dg.existing_stock_exceeds_capacity ? `<br/>Existing inventory (${fmtN(dg.existing_stock_on_hand_plus_order)} units) exceeds total capacity by <strong>${fmtN(dg.capacity_excess_units)} units</strong>.` : "") +
      ((dg.moq_case_pack_notes||[]).length ? `<br/>` + dg.moq_case_pack_notes.map(esc).join(" ") : "") +
      `<br/><span class="sub">${esc(dg.candidate_grid_note)}</span>`;
  } else {
    dc.style.display = "none";
  }

  document.getElementById("fKpis").innerHTML = [
    ["MILP Expected Cost", sol.is_feasible?fmt$(sol.expected_relevant_cost):"Infeasible", d.has_tie_for_best_feasible?"Tied for best feasible":(STATUS_LAB[sol.status]||sol.status)],
    ["Budget Utilized", sol.is_feasible?fmt$(sol.budget_utilized):"—", sol.is_feasible?`Remaining: ${fmt$(sol.budget_unallocated)} (${sol.budget_utilization_pct??0}%)`:`Limit: ${fmt$(inp.budget)}`],
    ["Expected Fill Rate", sol.is_feasible?fmtP(sol.expected_fill_rate):"—", sol.is_feasible?`Shortage: ${fmtN(sol.expected_shortage_units)} units`:`Requested: ${inp.min_fill_rate_pct!=null?inp.min_fill_rate_pct+"%":"none"}`],
    ["Deferred SKUs (q = 0)", sol.is_feasible?sol.skus_deferred_count.toLocaleString():"—", `Ordered: ${sol.skus_ordered_count??"—"} of ${d.n_skus}`],
    ["Binding Constraints", (sol.binding_constraints||[]).length?sol.binding_constraints.map(x=>x.replace(/_/g," ")).join(", "):"None", sol.mip_gap!=null?`MIP Gap: ${sol.mip_gap}`:"Scope: Discrete Grid"],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  const cKeys = Object.keys(ms).filter(k=>k!=="unconstrained" && ms[k].expected_relevant_cost!=null);
  const cNames = cKeys.map(k=>MLAB[k]||k);
  const cColors = cKeys.map(k=>!ms[k].is_feasible?"#b52d3c":(k==="milp_highs"?"#087955":"#036a91"));

  Plotly.newPlot("fCostChart", cKeys.length?[{
    type:"bar",orientation:"h",y:cNames,x:cKeys.map(k=>ms[k].expected_relevant_cost),
    marker:{color:cColors},text:cKeys.map(k=>fmt$(ms[k].expected_relevant_cost)+(ms[k].is_feasible?"":" (violates)")),textposition:"auto"
  }]:[],{...LAYOUT,height:290,xaxis:{title:"Expected Relevant Cost ($)",rangemode:"tozero",automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);

  const dKeys = cKeys.filter(k=>ms[k].is_feasible && ms[k].cost_diff_vs_best_feasible!=null);
  if(dKeys.length){
    Plotly.newPlot("fDeltaChart",[{
      type:"bar",orientation:"h",y:dKeys.map(k=>MLAB[k]||k),x:dKeys.map(k=>ms[k].cost_diff_vs_best_feasible),
      marker:{color:dKeys.map(k=>ms[k].cost_diff_vs_best_feasible<=0.01?"#087955":"#a45107")},
      text:dKeys.map(k=>`+${fmt$(ms[k].cost_diff_vs_best_feasible)} (${ms[k].cost_diff_pct_vs_best_feasible}%)`),textposition:"auto",cliponaxis:false
    }],{...LAYOUT,height:290,xaxis:{title:"Extra Cost Above Best Feasible ($)",rangemode:"tozero",automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);
  } else {
    Plotly.newPlot("fDeltaChart",[],{...LAYOUT,height:290,xaxis:{visible:false},yaxis:{visible:false},
      annotations:[{text:"No feasible solution meets all requested constraints.",x:0.5,y:0.5,xref:"paper",yref:"paper",showarrow:false,font:{color:currentTheme()==="dark"?"#fca5a5":"#aa2030",size:13}}]},PLOT_CFG);
  }

  Plotly.newPlot("fBudgetChart", cKeys.length?[{
    type:"bar",orientation:"h",y:cNames,x:cKeys.map(k=>ms[k].budget_utilized),
    marker:{color:cColors},text:cKeys.map(k=>fmt$(ms[k].budget_utilized)),textposition:"auto"
  }]:[],{...LAYOUT,height:290,xaxis:{title:"Procurement Spend ($)",rangemode:"tozero",automargin:true},yaxis:{automargin:true,autorange:"reversed"},
    shapes:[{type:"line",x0:inp.budget,x1:inp.budget,y0:0,y1:1,yref:"paper",line:{color:"#b45309",width:2,dash:"dash"}}]},PLOT_CFG);

  Plotly.newPlot("fFillChart", cKeys.length?[{
    type:"bar",orientation:"h",y:cNames,x:cKeys.map(k=>(ms[k].expected_fill_rate||0)*100),
    marker:{color:cColors},text:cKeys.map(k=>fmtP(ms[k].expected_fill_rate)),textposition:"auto"
  }]:[],{...LAYOUT,height:290,xaxis:{title:"Expected Fill Rate (%)",range:[0,105],automargin:true},yaxis:{automargin:true,autorange:"reversed"},
    shapes:inp.min_fill_rate_pct!=null?[{type:"line",x0:inp.min_fill_rate_pct,x1:inp.min_fill_rate_pct,y0:0,y1:1,yref:"paper",line:{color:"#b52d3c",width:2,dash:"dash"}}]:[]},PLOT_CFG);

  const tc = (d.budget_tradeoff_curve||[]).filter(p=>p.is_feasible);
  const tcCard = document.getElementById("fTradeoffCard");
  if(tc.length>=2){
    tcCard.style.display = "block";
    Plotly.newPlot("fTradeCostChart",[{type:"scatter",mode:"lines+markers",name:"MILP Cost",x:tc.map(p=>p.budget),y:tc.map(p=>p.expected_relevant_cost),line:{color:"#036a91",width:2.5},marker:{size:7}}],{...LAYOUT,height:270,xaxis:{title:"Budget ($)",automargin:true},yaxis:{title:"Expected Relevant Cost ($)",automargin:true}},PLOT_CFG);
    Plotly.newPlot("fTradeFillChart",[{type:"scatter",mode:"lines+markers",name:"MILP Fill",x:tc.map(p=>p.budget),y:tc.map(p=>p.expected_fill_rate*100),line:{color:"#087955",width:2.5},marker:{size:7}}],{...LAYOUT,height:270,xaxis:{title:"Budget ($)",automargin:true},yaxis:{title:"Expected Fill Rate (%)",range:[0,105],automargin:true}},PLOT_CFG);
  } else {
    tcCard.style.display = "none";
  }

  let th = "<thead><tr><th>Method</th><th>Status</th><th>Meets Limits</th><th>Relevant Cost</th><th>vs MILP</th><th>Spend</th><th>Remaining</th><th>Fill Rate</th><th>Shortage Units</th><th>Deferred</th><th>Binding</th><th>MIP Gap</th><th>Time</th></tr></thead><tbody>";
  Object.keys(ms).forEach(k=>{
    const m = ms[k];
    const fb = k==="unconstrained"
      ? (m.user_constraints_satisfied?'<span class="badge b-good">Ref (Meets)</span>':'<span class="badge b-info">Reference Only</span>')
      : (m.is_feasible ? (m.is_tied_with_best_feasible?'<span class="badge b-good">Yes (Tie)</span>':'<span class="badge b-good">Yes</span>') : '<span class="badge b-bad">No</span>');
    const vsMilp = m.cost_diff_vs_milp!=null ? `${m.cost_diff_vs_milp>=0?"+":""}${fmt$(m.cost_diff_vs_milp)} (${m.cost_diff_pct_vs_milp}%)` : "—";
    th += `<tr><td>${esc(MLAB[k]||k)}</td><td>${esc(STATUS_LAB[m.status]||"Evaluated")}</td><td>${fb}</td><td><strong>${fmt$(m.expected_relevant_cost)}</strong></td><td>${vsMilp}</td><td>${fmt$(m.budget_utilized)}</td><td>${fmt$(m.budget_unallocated)}</td><td>${fmtP(m.expected_fill_rate)}</td><td>${fmtN(m.expected_shortage_units)}</td><td>${m.skus_deferred_count??"—"}</td><td>${esc((m.binding_constraints||[]).map(x=>x.replace(/_/g," ")).join(", ")||"—")}</td><td>${m.mip_gap==null?"—":m.mip_gap}</td><td>${m.solve_time_sec}s</td></tr>`;
  });
  setTableHtml("fMethodTable", th + "</tbody>");
  renderTechDrawer("fTechWrap", [{label:"Live Optimizer Solver Response", data:d}]);

  let rh = "<thead><tr><th>SKU</th><th>Category</th><th>Expected Demand</th><th>Opening IP</th><th>Order Qty</th><th>Spend</th><th>Expected Short</th></tr></thead><tbody>";
  d.top_recommended_orders.forEach(r=>{rh += `<tr><td>${esc(r.store_id)} / ${esc(r.item_id)}</td><td>${esc(r.cat_id)}</td><td>${r.expected_demand_p}</td><td>${r.opening_ip}</td><td><strong>${r.order_qty}</strong></td><td>${fmt$(r.spend)}</td><td>${r.expected_shortage}</td></tr>`;});
  setTableHtml("fRecTable", rh + "</tbody>");

  let dh = "<thead><tr><th>SKU</th><th>Category</th><th>Expected Demand</th><th>Opening IP</th><th>Order Qty</th><th>Expected Short</th></tr></thead><tbody>";
  d.top_deferred_skus.forEach(r=>{dh += `<tr><td>${esc(r.store_id)} / ${esc(r.item_id)}</td><td>${esc(r.cat_id)}</td><td>${r.expected_demand_p}</td><td>${r.opening_ip}</td><td>0</td><td>${r.expected_shortage}</td></tr>`;});
  setTableHtml("fDefTable", dh + "</tbody>");
}

// Interactive segmented button wiring
document.querySelectorAll("#dPathBar .seg-btn").forEach(b=>{
  b.onclick = ()=>{ document.querySelectorAll("#dPathBar .seg-btn").forEach(x=>x.classList.remove("active")); b.classList.add("active"); CURRENT_ATTR_PATH = b.dataset.path; drawWaterfall(); };
});
document.querySelectorAll("#dCubeBar .seg-btn").forEach(b=>{
  b.onclick = ()=>{ document.querySelectorAll("#dCubeBar .seg-btn").forEach(x=>x.classList.remove("active")); b.classList.add("active"); CURRENT_CUBE = b.dataset.cube; drawShapleyCube(); };
});
document.querySelectorAll("#eSegBar .seg-btn").forEach(b=>{
  b.onclick = ()=>{ document.querySelectorAll("#eSegBar .seg-btn").forEach(x=>x.classList.remove("active")); b.classList.add("active"); CURRENT_SEG = b.dataset.seg; drawSegValidation(); };
});
document.getElementById("gRefreshProg").onclick = async ()=>{
  const r = await fetch("/api/full-scale-progress");
  const d = await r.json();
  OV.phase6d_full30k_progress = d.progress;
  OV.phase6d_full30k_readiness = d.readiness;
  if(d.complete){
    const o = await fetch("/api/overview");
    OV = await o.json();
  }
  renderFullScaleProgress();
};

document.getElementById("themeToggle").onclick = ()=>applyTheme(currentTheme()==="dark"?"light":"dark");
updateThemeButton();
document.getElementById("bStore").onchange = loadSkus;
document.getElementById("bCat").onchange = loadSkus;
document.getElementById("bSearch").onchange = loadSkus;
document.getElementById("bRun").onclick = runSkuPlan;
document.getElementById("eRun").onclick = runMc;
document.getElementById("fRun").onclick = runOpt;

(async ()=>{
  const r = await fetch("/api/overview");
  OV = await r.json();
  renderOverview();
  await loadPresets();
  await loadSkus();
  await runOpt();
})();
</script>
</body>
</html>
"""
