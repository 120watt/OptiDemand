"""Self-contained HTML/CSS/Plotly frontend for the Manual Checkpoint 3 Interactive Inventory Lab."""

from __future__ import annotations


def render_inventory_lab_html() -> str:
    return r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>OptiDemand — Checkpoint 3 Inventory Optimization Lab</title>
<script src="/static/plotly.min.js"></script>
<style>
:root{--bg:#0f172a;--panel:#1e293b;--panel2:#26354d;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--good:#22c55e;--warn:#f59e0b;--bad:#ef4444;}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);font-size:14px;line-height:1.45}
header{background:linear-gradient(135deg,#0b1120,#172554);border-bottom:1px solid var(--border);padding:16px 24px}
header h1{margin:0;font-size:20px;font-weight:700;letter-spacing:-0.01em}
.sub{color:var(--muted);font-size:12px;margin-top:4px}
.banner{background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.4);color:#fde68a;padding:8px 14px;border-radius:8px;margin-top:10px;font-size:12px}
nav.tabs{display:flex;gap:6px;flex-wrap:wrap;background:#0b1120;padding:10px 24px;border-bottom:1px solid var(--border);position:sticky;top:0;z-index:20}
nav.tabs button{background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 13px;cursor:pointer;font-size:13px;font-weight:600}
nav.tabs button.active{background:var(--accent);color:#0f172a;border-color:var(--accent)}
main{max-width:1440px;margin:0 auto;padding:18px 24px 40px}
section.tab{display:none}
section.tab.active{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin-bottom:16px}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi .label{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:0.04em}
.kpi .val{font-size:22px;font-weight:700;margin-top:4px}
.kpi .hint{color:var(--muted);font-size:11px;margin-top:3px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;margin-bottom:16px}
.card h2,.card h3{margin:0 0 10px 0;font-size:15px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px}
.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:10px;margin-bottom:12px}
.ctrl label{display:block;font-size:11px;color:var(--muted);margin-bottom:3px}
.ctrl input,.ctrl select{width:100%;background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:13px}
.btn{background:var(--accent);color:#0f172a;border:none;border-radius:8px;padding:8px 16px;font-weight:700;cursor:pointer;font-size:13px}
.btn:disabled{opacity:0.6;cursor:wait}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:7px 8px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600;background:rgba(15,23,42,0.45);position:sticky;top:0}
.scrollx{overflow-x:auto;max-height:420px;overflow-y:auto}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600}
.b-good{background:rgba(34,197,94,0.18);color:#86efac}
.b-warn{background:rgba(245,158,11,0.18);color:#fde68a}
.b-bad{background:rgba(239,68,68,0.18);color:#fca5a5}
.b-info{background:rgba(56,189,248,0.18);color:#7dd3fc}
.tip{border-bottom:1px dotted var(--muted);cursor:help}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;background:#0b1120;padding:10px 12px;border-radius:8px;border:1px solid var(--border);white-space:pre-wrap}
.chart{width:100%;min-height:330px}
</style>
</head>
<body>
<header>
  <h1>OptiDemand — Checkpoint 3 Interactive Inventory Lab</h1>
  <div class="sub">Phase 6A (Chronological Simulation) • Phase 6B (Monte Carlo CRN) • Phase 6C (SciPy HiGHS MILP Budget Optimizer) — Live Local FastAPI Backend</div>
  <div class="banner"><strong>Simulation Disclosure:</strong> Official M5 contains recorded unit sales and retail <code>sell_price</code> only — NOT wholesale cost, on-hand inventory, supplier lead times, or confirmed stockouts. All economic results below are <strong>simulated outcomes under explicit, editable assumptions</strong>. No final holdout tuning occurred.</div>
</header>

<nav class="tabs" id="tabBar">
  <button data-tab="secA" class="active">A. Overview</button>
  <button data-tab="secB">B. Product Planner</button>
  <button data-tab="secC">C. Timeline &amp; Ledger</button>
  <button data-tab="secD">D. Policy &amp; Pareto</button>
  <button data-tab="secE">E. Monte Carlo Lab</button>
  <button data-tab="secF">F. Budget Optimizer</button>
  <button data-tab="secG">G. Methodology</button>
</nav>

<main>
  <!-- SECTION A -->
  <section id="secA" class="tab active">
    <div id="ovKpis" class="kpis"></div>
    <div class="grid2">
      <div class="card">
        <h3>Multi-Cycle Relevant Cost Breakdown ($, Lower is Better)</h3>
        <div class="sub">9,147 SKUs (CA_1, TX_2, WI_2) • 112-day eval (d_1802–d_1913) • 56-day warm-up • Lost-Sales Mode</div>
        <div id="ovCostChart" class="chart"></div>
      </div>
      <div class="card">
        <h3>Service Level Metrics (%, Higher is Better) — Independent Axis</h3>
        <div class="sub">Fill rate (unit-weighted) vs Cycle Service Level (complete 7-day cycles with zero stockouts)</div>
        <div id="ovServiceChart" class="chart"></div>
      </div>
    </div>
    <div class="card">
      <h3>Primary Policy Comparison Summary (112-day Multi-Cycle Pre-Holdout)</h3>
      <div class="scrollx"><table id="ovTable"></table></div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>Full-Scale 30,490-SKU Fold 4 Validation (d_1886–d_1913, 28d)</h3>
        <div class="sub">Single-cycle scale check using preserved leak-free Fold 4 predictions</div>
        <div class="scrollx"><table id="ov30kTable"></table></div>
      </div>
      <div class="card">
        <h3>Holdout Continuity Reference <span class="badge b-warn">ALREADY EXAMINED — NOT UNSEEN</span></h3>
        <div class="sub">d_1914–d_1941 (30,490 SKUs, 28d). Shown strictly for continuity with Phase 5 — never used for tuning.</div>
        <div class="scrollx"><table id="ovHoTable"></table></div>
      </div>
    </div>
  </section>

  <!-- SECTION B -->
  <section id="secB" class="tab">
    <div class="card">
      <h2>Live Individual Product Replenishment Planner</h2>
      <div class="controls">
        <div class="ctrl"><label>Store</label><select id="bStore"><option>CA_1</option><option>TX_2</option><option>WI_2</option></select></div>
        <div class="ctrl"><label>Category</label><select id="bCat"><option value="ALL">ALL</option><option>FOODS</option><option>HOBBIES</option><option>HOUSEHOLD</option></select></div>
        <div class="ctrl"><label>Search SKU</label><input id="bSearch" placeholder="e.g. FOODS_3_090"/></div>
        <div class="ctrl"><label>Product</label><select id="bItem"></select></div>
        <div class="ctrl"><label>Policy</label><select id="bPolicy"></select></div>
        <div class="ctrl"><label>Mode</label><select id="bMode"><option value="lost_sales">Lost Sales</option><option value="backorder">Backorder</option></select></div>
      </div>
      <div class="controls">
        <div class="ctrl"><label>Current On-Hand</label><input id="bOh" type="number" step="1" min="0" value="25"/></div>
        <div class="ctrl"><label>Outstanding Orders</label><input id="bOo" type="number" step="1" min="0" value="0"/></div>
        <div class="ctrl"><label>Lead Time L (days)</label><input id="bL" type="number" step="1" min="0" max="21" value="7"/></div>
        <div class="ctrl"><label>Review Period R (days)</label><input id="bR" type="number" step="1" min="1" max="14" value="7"/></div>
        <div class="ctrl"><label>Target Cycle SL</label><input id="bSL" type="number" step="0.01" min="0.50" max="0.99" value="0.90"/></div>
        <div class="ctrl"><label>Target Fill Rate</label><input id="bFR" type="number" step="0.01" min="0.50" max="0.99" value="0.95"/></div>
        <div class="ctrl"><label>Gross Margin Assump.</label><input id="bMargin" type="number" step="0.05" min="0.05" max="0.85" value="0.30"/></div>
        <div class="ctrl"><label>Annual Holding Rate</label><input id="bHold" type="number" step="0.05" min="0" max="1.5" value="0.25"/></div>
        <div class="ctrl"><label>Fixed Order Cost ($)</label><input id="bFix" type="number" step="0.5" min="0" value="2.0"/></div>
        <div class="ctrl"><label>MOQ</label><input id="bMoq" type="number" step="1" min="0" value="0"/></div>
        <div class="ctrl"><label>Case Pack</label><input id="bPack" type="number" step="1" min="1" value="1"/></div>
        <div class="ctrl"><label>Storage Cap (blank=none)</label><input id="bCap" type="number" step="1" min="0" placeholder="None"/></div>
      </div>
      <button class="btn" id="bRun">Recalculate Live Plan &amp; Timeline</button>
      <span id="bStatus" class="sub" style="margin-left:10px"></span>
    </div>
    <div id="bKpis" class="kpis"></div>
    <div class="grid2">
      <div class="card"><h3>Historical Demand &amp; 28-Day Causal Forecasts (Origin d_1885)</h3><div id="bFcChart" class="chart"></div></div>
      <div class="card"><h3>Empirical Protection-Period Demand Distribution (Moving-Block Bootstrap)</h3><div id="bLtdChart" class="chart"></div></div>
    </div>
    <div class="card">
      <h3>Transparent Numerical Calculation Breakdown</h3>
      <div id="bFormula" class="mono"></div>
    </div>
  </section>

  <!-- SECTION C -->
  <section id="secC" class="tab">
    <div class="card">
      <h2>SKU Inventory Timeline (d_1858–d_1913, Live from Section B Controls)</h2>
      <div class="sub">On-hand stock, inventory position, demand, scheduled/same-day receipts, purchase orders, and stockouts/backorders.</div>
      <div id="cTimelineChart" class="chart" style="min-height:400px"></div>
    </div>
    <div class="card">
      <h3>Complete 56-Day Transaction Ledger</h3>
      <div class="scrollx"><table id="cLedgerTable"></table></div>
    </div>
  </section>

  <!-- SECTION D -->
  <section id="secD" class="tab">
    <div class="grid2">
      <div class="card">
        <h3>Cost–Service Trade-off Sweep (★ = Nondominated Pareto Frontier, SL 75% → 98%)</h3>
        <div class="sub">Lost-sales mode, 9,147 SKUs, 112-day pre-holdout eval. Lower cost &amp; higher fill rate = top-left frontier!</div>
        <div id="dParetoChart" class="chart" style="min-height:380px"></div>
      </div>
      <div class="card">
        <h3>Backorder Mode Comparison (Separate Cost Definition)</h3>
        <div class="sub">Includes event penalty + daily backlog carrying + terminal unresolved backlog continuation liability.</div>
        <div class="scrollx"><table id="dBoTable"></table></div>
      </div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>Retail-to-Wholesale Gross Margin Sensitivity (15% / 30% / 45%)</h3>
        <div id="dMarginChart" class="chart"></div>
      </div>
      <div class="card">
        <h3>Store-Level Relevant Cost Breakdown (Lost-Sales Mode)</h3>
        <div id="dStoreChart" class="chart"></div>
      </div>
    </div>
  </section>

  <!-- SECTION E -->
  <section id="secE" class="tab">
    <div class="card">
      <h2>Live Monte Carlo Scenario Lab (Selected SKU from Section B, CRN)</h2>
      <div class="controls">
        <div class="ctrl"><label>Demand Multiplier</label><input id="eDMult" type="number" step="0.05" min="0.2" max="2.5" value="1.0"/></div>
        <div class="ctrl"><label>Lead-Time Delta (days)</label><input id="eLtDelta" type="number" step="1" min="-5" max="10" value="0"/></div>
        <div class="ctrl"><label>Variable Supplier Delay</label><select id="eVarDelay"><option value="false">Fixed</option><option value="true">Stochastic (+0..+3d)</option></select></div>
        <div class="ctrl"><label>Holding Multiplier</label><input id="eHMult" type="number" step="0.1" min="0.2" max="4" value="1.0"/></div>
        <div class="ctrl"><label>Shortage Multiplier</label><input id="eSMult" type="number" step="0.2" min="0.2" max="4" value="1.0"/></div>
        <div class="ctrl"><label>MC Paths</label><select id="ePaths"><option value="100">100</option><option value="200" selected>200</option><option value="500">500</option><option value="1000">1000</option></select></div>
      </div>
      <button class="btn" id="eRun">Run Live Monte Carlo CRN Simulation</button>
      <span id="eStatus" class="sub" style="margin-left:10px"></span>
    </div>
    <div class="grid2">
      <div class="card"><h3>On-Hand Inventory Trajectory Fan Chart (P10–P95)</h3><div id="eFanChart" class="chart"></div></div>
      <div class="card"><h3>Total Relevant Cost Distribution Across CRN Paths</h3><div id="eCostHist" class="chart"></div></div>
    </div>
    <div class="card">
      <h3>Precomputed 300-SKU Portfolio Stress Scenarios (300 CRN Paths — Synthetic Tagged)</h3>
      <div class="scrollx"><table id="eStressTable"></table></div>
    </div>
    <div class="card">
      <h3>Held-Out Fold 4 LTD Distribution Validation (Block Bootstrap vs Independence vs Naive Daily-P90 Sum)</h3>
      <div id="eLtdValBox" class="mono"></div>
    </div>
  </section>

  <!-- SECTION F -->
  <section id="secF" class="tab">
    <div class="card">
      <h2>Live Budget-Constrained Optimization (SciPy HiGHS MILP)</h2>
      <div class="controls">
        <div class="ctrl"><label>Procurement Budget ($)</label><input id="fBudget" type="number" step="100" min="0" value="2500"/></div>
        <div class="ctrl"><label>SKU Population</label><select id="fN"><option value="25">25</option><option value="100" selected>100</option><option value="250">250</option><option value="500">500</option><option value="1000">1000</option></select></div>
        <div class="ctrl"><label>Store Filter</label><select id="fStore"><option value="ALL">ALL (3 stores)</option><option>CA_1</option><option>TX_2</option><option>WI_2</option></select></div>
        <div class="ctrl"><label>Min Fill Rate (blank=none)</label><input id="fFill" type="number" step="0.05" min="0.1" max="0.99" placeholder="Optional"/></div>
        <div class="ctrl"><label>Total Cap Units (blank=none)</label><input id="fCap" type="number" step="50" min="0" placeholder="Optional"/></div>
        <div class="ctrl"><label>Case Pack</label><input id="fPack" type="number" step="1" min="1" value="2"/></div>
        <div class="ctrl"><label>MOQ</label><input id="fMoq" type="number" step="1" min="0" value="2"/></div>
      </div>
      <button class="btn" id="fRun">Solve Live MILP &amp; Compare Heuristics</button>
      <span id="fStatus" class="sub" style="margin-left:10px"></span>
    </div>
    <div class="grid2">
      <div class="card"><h3>Method Comparison — Expected Relevant Cost ($)</h3><div id="fCostChart" class="chart"></div></div>
      <div class="card"><h3>Budget Utilization &amp; Solver Diagnostics</h3><div class="scrollx"><table id="fMethodTable"></table></div></div>
    </div>
    <div class="grid2">
      <div class="card"><h3>Top Recommended Orders (MILP)</h3><div class="scrollx"><table id="fRecTable"></table></div></div>
      <div class="card"><h3>Top Deferred SKUs (Order Qty = 0)</h3><div class="scrollx"><table id="fDefTable"></table></div></div>
    </div>
    <div class="card"><h3>Precomputed Scaling Benchmark (10 / 100 / 1,000 / 9,147 SKUs)</h3><div class="scrollx"><table id="fScaleTable"></table></div></div>
  </section>

  <!-- SECTION G -->
  <section id="secG" class="tab">
    <div class="card">
      <h2>Methodology, Assumptions, Limitations &amp; Reproducibility</h2>
      <div id="gMeta" class="mono"></div>
    </div>
  </section>
</main>

<script>
let OV = null;
const POLICIES = [
  ["fixed_rop_q","Fixed (ROP, Q)"],
  ["moving_average_28","Moving Avg 28"],
  ["seasonal_naive_7","Seasonal Naive 7"],
  ["periodic_order_up_to_rs","Periodic (R,S) STSB-7"],
  ["lgbm_forecast_driven","LightGBM (Normal SS)"],
  ["lgbm_uncertainty_aware","LightGBM (Empirical Block SS)"],
  ["ss_policy","Periodic (R, s, S) LightGBM"]
];
const PLAB = Object.fromEntries(POLICIES);
PLAB["lgbm_shrinkage_calibrated_sensitivity"] = "LightGBM (Shrinkage Sens.)";
const LAYOUT = {paper_bgcolor:"#1e293b",plot_bgcolor:"#0f172a",font:{color:"#e2e8f0",size:11},margin:{l:60,r:24,t:28,b:65},legend:{orientation:"h",y:-0.25}};
const fmt$ = v => v==null?"—":"$"+Number(v).toLocaleString(undefined,{maximumFractionDigits:2});
const fmtP = v => v==null?"—":(Number(v)*100).toFixed(2)+"%";
const fmtN = v => v==null?"—":Number(v).toLocaleString(undefined,{maximumFractionDigits:2});

document.querySelectorAll("#tabBar button").forEach(btn=>{
  btn.onclick = ()=>{
    document.querySelectorAll("#tabBar button").forEach(b=>b.classList.remove("active"));
    document.querySelectorAll("section.tab").forEach(s=>s.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    window.dispatchEvent(new Event("resize"));
  };
});

const polSel = document.getElementById("bPolicy");
POLICIES.forEach(([k,v])=>{const o=document.createElement("option");o.value=k;o.textContent=v;if(k==="lgbm_uncertainty_aware")o.selected=true;polSel.appendChild(o);});

function renderPolicyTable(elId, dict, cmp=null){
  const keys = Object.keys(dict);
  let html = "<thead><tr><th>Policy</th><th>Relevant Cost ($)</th><th>Holding ($)</th><th>Ordering ($)</th><th>Shortage/BO ($)</th><th>Fill Rate</th><th>Cycle SL (complete)</th><th>Avg On-Hand</th><th>Units Short</th>" + (cmp?"<th>vs SN7 Cost</th>":"") + "</tr></thead><tbody>";
  keys.forEach(k=>{
    const m = dict[k];
    const vs = cmp && cmp[k] ? (cmp[k].vs_seasonal_naive_7_pct!=null ? `${cmp[k].vs_seasonal_naive_7_pct>0?"+":""}${cmp[k].vs_seasonal_naive_7_pct}%` : "—") : "";
    const sc = (m.stockout_cost||0)+(m.backorder_cost||0)+(m.terminal_backlog_liability||0);
    html += `<tr><td>${PLAB[k]||k}</td><td><strong>${fmt$(m.total_relevant_cost)}</strong></td><td>${fmt$(m.holding_cost)}</td><td>${fmt$(m.ordering_cost)}</td><td>${fmt$(sc)}</td><td>${fmtP(m.fill_rate)}</td><td>${fmtP(m.cycle_service_level)}</td><td>${fmtN(m.avg_on_hand_inventory)}</td><td>${fmtN(m.units_short)}</td>${cmp?`<td>${vs}</td>`:""}</tr>`;
  });
  document.getElementById(elId).innerHTML = html + "</tbody>";
}

function renderOverview(){
  const p6a = OV.phase6a, mc = p6a.primary_multi_cycle_pre_holdout, ls = mc.lost_sales, cmp = mc.comparisons_vs_baselines_lost_sales;
  const best = ls.lgbm_uncertainty_aware, sn = ls.seasonal_naive_7;
  const dCost = cmp.lgbm_uncertainty_aware.vs_seasonal_naive_7_pct;
  document.getElementById("ovKpis").innerHTML = [
    ["LGBM Uncertainty-Aware Cost", fmt$(best.total_relevant_cost), `${dCost>0?"+":""}${dCost}% vs Seasonal Naive 7`],
    ["Holding / Shortage Split", `${fmt$(best.holding_cost)} / ${fmt$(best.stockout_cost)}`, `Ordering: ${fmt$(best.ordering_cost)}`],
    ["Fill Rate (Unit-Weighted)", fmtP(best.fill_rate), `SN7: ${fmtP(sn.fill_rate)}`],
    ["Cycle Service Level", fmtP(best.cycle_service_level), `${best.eval_cycles_count.toLocaleString()} complete 7d cycles`],
    ["Avg On-Hand Inventory", fmtN(best.avg_on_hand_inventory), `${fmtN(best.days_of_inventory)} days of supply`],
    ["SKUs With ≥1 Stockout", best.products_with_stockout.toLocaleString(), `of ${mc.n_skus.toLocaleString()} SKUs`],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  const pKeys = Object.keys(ls);
  const pNames = pKeys.map(k=>PLAB[k]||k);
  Plotly.newPlot("ovCostChart",[
    {type:"bar",name:"Holding ($)",x:pNames,y:pKeys.map(k=>ls[k].holding_cost),marker:{color:"#38bdf8"}},
    {type:"bar",name:"Ordering ($)",x:pNames,y:pKeys.map(k=>ls[k].ordering_cost),marker:{color:"#818cf8"}},
    {type:"bar",name:"Shortage ($)",x:pNames,y:pKeys.map(k=>ls[k].stockout_cost),marker:{color:"#f87171"}},
  ],{...LAYOUT,barmode:"stack",yaxis:{title:"Simulated Cost ($)"},xaxis:{automargin:true}},{responsive:true});

  Plotly.newPlot("ovServiceChart",[
    {type:"bar",name:"Fill Rate (%)",x:pNames,y:pKeys.map(k=>ls[k].fill_rate*100),marker:{color:"#22c55e"}},
    {type:"bar",name:"Cycle SL (%)",x:pNames,y:pKeys.map(k=>ls[k].cycle_service_level*100),marker:{color:"#fbbf24"}},
  ],{...LAYOUT,barmode:"group",yaxis:{title:"Service Level (%)",range:[0,105]},xaxis:{automargin:true}},{responsive:true});

  renderPolicyTable("ovTable", ls, cmp);
  renderPolicyTable("ov30kTable", p6a.full_30490_fold4_pre_holdout.policies_lost_sales);
  renderPolicyTable("ovHoTable", p6a.holdout_continuity_reference.policies_lost_sales);
  renderPolicyTable("dBoTable", mc.backorder);

  // Cost-service trade-off chart with nondominated Pareto markers
  const pts = p6a.pareto_frontier_lost_sales;
  const grp = {};
  pts.forEach(p=>{(grp[p.policy]=grp[p.policy]||[]).push(p);});
  const traces = Object.keys(grp).map(pol=>({
    type:"scatter",mode:"lines+markers",name:PLAB[pol]||pol,
    x:grp[pol].map(p=>p.fill_rate*100),
    y:grp[pol].map(p=>p.total_relevant_cost),
    marker:{size:grp[pol].map(p=>p.is_pareto_nondominated?10:6),symbol:grp[pol].map(p=>p.is_pareto_nondominated?"star":"circle")},
    text:grp[pol].map(p=>`SL=${(p.target_service_level*100).toFixed(0)}% | CSL=${fmtP(p.cycle_service_level)} | ${p.is_pareto_nondominated?"PARETO NONDOMINATED":"dominated"}`),
    hovertemplate:"%{fullData.name}<br>Fill Rate: %{x:.2f}%<br>Cost: $%{y:,.2f}<br>%{text}<extra></extra>"
  }));
  Plotly.newPlot("dParetoChart", traces,{...LAYOUT,xaxis:{title:"Unit Fill Rate (%) — higher is better"},yaxis:{title:"Total Relevant Cost ($) — lower is better"}},{responsive:true});

  // Margin sensitivity
  const ms = p6a.margin_sensitivity_lost_sales, mKeys = Object.keys(ms);
  const mPols = Object.keys(ms[mKeys[0]]);
  Plotly.newPlot("dMarginChart", mPols.map(pol=>({
    type:"bar",name:PLAB[pol]||pol,x:mKeys.map(m=>m.replace("margin_","Margin ").replace("pct","%")),
    y:mKeys.map(m=>ms[m][pol].total_relevant_cost)
  })),{...LAYOUT,barmode:"group",yaxis:{title:"Relevant Cost ($)"}},{responsive:true});

  // Store chart
  const ps = mc.per_store_lost_sales, sKeys = Object.keys(ps);
  Plotly.newPlot("dStoreChart", ["fixed_rop_q","seasonal_naive_7","lgbm_forecast_driven","lgbm_uncertainty_aware","ss_policy"].map(pol=>({
    type:"bar",name:PLAB[pol]||pol,x:sKeys,y:sKeys.map(s=>ps[s][pol].total_relevant_cost)
  })),{...LAYOUT,barmode:"group",yaxis:{title:"Relevant Cost ($)"}},{responsive:true});

  // Stress table
  const st = OV.phase6b.stress_scenarios_crn_300paths;
  let shtml = "<thead><tr><th>Scenario</th><th>Tag</th><th>SN7 Mean ($)</th><th>LGBM-Normal ($)</th><th>LGBM-Block ($)</th><th>LGBM-Block P95 ($)</th><th>MC SE ($)</th><th>Block Fill Rate</th><th>Block-vs-SN7 CRN Diff</th></tr></thead><tbody>";
  Object.keys(st).forEach(sk=>{
    const o = st[sk], p = o.policies, d = o.paired_crn_diffs.lgbm_uncertainty_aware_minus_seasonal_naive_7;
    const tag = o.scenario.synthetic_stress ? '<span class="badge b-warn">Synthetic</span>' : '<span class="badge b-good">Baseline</span>';
    shtml += `<tr><td>${sk}</td><td>${tag}</td><td>${fmt$(p.seasonal_naive_7.mean_relevant_cost)}</td><td>${fmt$(p.lgbm_forecast_driven.mean_relevant_cost)}</td><td><strong>${fmt$(p.lgbm_uncertainty_aware.mean_relevant_cost)}</strong></td><td>${fmt$(p.lgbm_uncertainty_aware.p95_cost)}</td><td>${fmt$(p.lgbm_uncertainty_aware.mc_standard_error)}</td><td>${fmtP(p.lgbm_uncertainty_aware.mean_fill_rate)}</td><td>${d?fmt$(d.mean_diff)+" (±"+fmt$(d.mc_se_diff)+")":"—"}</td></tr>`;
  });
  document.getElementById("eStressTable").innerHTML = shtml + "</tbody>";
  document.getElementById("eLtdValBox").textContent = JSON.stringify(OV.phase6b.ltd_validation_held_out_fold4, null, 2);

  // Scaling table
  const sc = OV.phase6c.scaling_benchmarks;
  let fhtml = "<thead><tr><th>Population</th><th>Budget ($)</th><th>Greedy ($)</th><th>Greedy Time</th><th>HiGHS MILP ($)</th><th>MILP Status</th><th>MIP Gap</th><th>MILP Time</th></tr></thead><tbody>";
  Object.keys(sc).forEach(k=>{
    const o = sc[k], grd = o.methods?o.methods.greedy_marginal_benefit:o.greedy_marginal_benefit, mh = o.methods?o.methods.milp_highs:o.milp_highs;
    fhtml += `<tr><td>${o.n_skus.toLocaleString()} SKUs</td><td>${fmt$(o.budget_60pct)}</td><td>${fmt$(grd.expected_relevant_cost)}</td><td>${grd.solve_time_sec}s</td><td><strong>${fmt$(mh.expected_relevant_cost)}</strong></td><td>${mh.status}</td><td>${mh.mip_gap==null?"—":mh.mip_gap}</td><td>${mh.solve_time_sec}s</td></tr>`;
  });
  document.getElementById("fScaleTable").innerHTML = fhtml + "</tbody>";

  // Methodology box
  document.getElementById("gMeta").textContent = JSON.stringify({
    git_commit: p6a.git_commit,
    disclaimer: p6a.simulation_disclaimer,
    event_ordering: [
      "1. Receive due scheduled shipments (arrival_day == t).",
      "2. [Backorder] Clear prior backorders FIFO (opening backlog tracked separately).",
      "3. Observe day-t demand & fulfill immediately up to available stock.",
      "4. Record lost_sales (lost_sales mode) or new_backorder (backorder mode).",
      "5. On review days, compute order from pre-order position = on_hand + on_order - backorder.",
      "6. Apply MOQ, integer case-pack rounding, physical warehouse cap (on_hand + on_order + Q <= cap).",
      "7. Schedule arrival at t + L (L=0 same-day receipt settles backlog when enabled).",
      "8. Accrue daily holding, ordering, shortage/backorder, and terminal backlog liability.",
    ],
    protection_period_formula: "P = R + max(L - 1, 0)  [L=7, R=7 => P=13 days]",
    cost_accounting_rule: "total_relevant_cost = holding + ordering + shortage_or_backorder_penalty (+ terminal backlog liability). Never adds fulfilled COGS alongside forgone margin without revenue!",
    monte_carlo_note: OV.phase6b.uncertainty_disclosure,
    optimizer_scope: OV.phase6c.optimality_scope,
    resources: OV.resources,
  }, null, 2);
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
    o.textContent = `${it.item_id} (${it.regime}, μ=${it.mean_daily_90d}, $${it.retail_price})`;
    sel.appendChild(o);
  });
  if(d.items.length>0){
    runSkuPlan();
  } else {
    document.getElementById("bStatus").textContent = "No matching SKUs — clear search filter.";
    document.getElementById("bKpis").innerHTML = "";
    document.getElementById("bFormula").textContent = "No SKU selected.";
    ["bFcChart","bLtdChart","cTimelineChart"].forEach(id=>Plotly.purge(id));
    document.getElementById("cLedgerTable").innerHTML = "";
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
    target_service_level: Number(document.getElementById("bSL").value||0.90),
    target_fill_rate: Number(document.getElementById("bFR").value||0.95),
    assumed_gross_margin: Number(document.getElementById("bMargin").value||0.30),
    annual_holding_rate: Number(document.getElementById("bHold").value||0.25),
    fixed_ordering_cost: Number(document.getElementById("bFix").value||2.0),
    min_order_qty: Number(document.getElementById("bMoq").value||0),
    case_pack_size: Number(document.getElementById("bPack").value||1),
    max_storage_capacity: document.getElementById("bCap").value===""?null:Number(document.getElementById("bCap").value),
  };
  const resp = await fetch("/api/sku-plan",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(seq !== planReqSeq) return;
  const d = await resp.json();
  if(!resp.ok){
    st.textContent="Validation error: "+(d.detail?JSON.stringify(d.detail):JSON.stringify(d));
    document.getElementById("bKpis").innerHTML = "";
    ["bFcChart","bLtdChart","cTimelineChart"].forEach(id=>Plotly.purge(id));
    document.getElementById("bFormula").textContent = st.textContent;
    return;
  }
  st.textContent = `Updated live (${body.store_id}/${body.item_id})`;

  const pl = d.plan, sku = d.sku;
  document.getElementById("bKpis").innerHTML = [
    ["Recommended Order Qty", fmtN(pl.recommended_order_qty), `Raw: ${pl.raw_recommended_order_qty}`],
    ["Order-Up-To / ROP (S)", fmtN(pl.order_up_to_selected), `CSL: ${pl.order_up_to_cycle_sl} | Fill: ${pl.order_up_to_fill_rate}`],
    ["Safety Stock", fmtN(pl.safety_stock), `E[D_P]=${pl.expected_protection_demand} (${d.protection_period_days}d)`],
    ["Shortage Prob (No Order)", fmtP(pl.shortage_prob_without_order), `After order: ${fmtP(pl.shortage_prob_after_order)}`],
    ["Assumed Unit Cost", fmt$(sku.assumed_unit_cost), `Retail: ${fmt$(sku.retail_price)} | Pen: ${fmt$(sku.lost_sale_penalty)}`],
    ["56d Sim Relevant Cost", fmt$(d.sim_metrics.total_relevant_cost), `Fill: ${fmtP(d.sim_metrics.fill_rate)}`],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  // Forecast chart
  Plotly.newPlot("bFcChart",[
    {type:"scatter",mode:"lines",name:"History (d_1830–1885)",x:d.history_56d.days,y:d.history_56d.actual,line:{color:"#94a3b8",width:1.5}},
    {type:"scatter",mode:"lines+markers",name:"Actual (d_1886–1913)",x:d.forecasts_28d.days,y:d.forecasts_28d.actual,line:{color:"#f8fafc",width:2}},
    {type:"scatter",mode:"lines",name:"LightGBM Tweedie",x:d.forecasts_28d.days,y:d.forecasts_28d.lgbm,line:{color:"#38bdf8",width:2.5}},
    {type:"scatter",mode:"lines",name:"Seasonal Naive 7",x:d.forecasts_28d.days,y:d.forecasts_28d.snaive7,line:{color:"#fbbf24",dash:"dot"}},
    {type:"scatter",mode:"lines",name:"Seasonal TSB 7",x:d.forecasts_28d.days,y:d.forecasts_28d.stsb7,line:{color:"#a78bfa",dash:"dash"}},
  ],{...LAYOUT,yaxis:{title:"Units / day"},xaxis:{title:"M5 day index (d_num)"}},{responsive:true});

  // LTD histogram
  const h = d.ltd_histogram;
  const mids = h.counts.map((_,i)=>(h.edges[i]+h.edges[i+1])/2);
  Plotly.newPlot("bLtdChart",[
    {type:"bar",name:"Empirical P-day Demand",x:mids,y:h.counts,marker:{color:"#38bdf8"}},
  ],{...LAYOUT,xaxis:{title:`Cumulative ${d.protection_period_days}-day Demand (units)`},yaxis:{title:"Bootstrap Frequency (1,000 paths)"},
    shapes:[
      {type:"line",x0:pl.inventory_position,x1:pl.inventory_position,y0:0,y1:1,yref:"paper",line:{color:"#f87171",width:2,dash:"dash"}},
      {type:"line",x0:pl.order_up_to_selected,x1:pl.order_up_to_selected,y0:0,y1:1,yref:"paper",line:{color:"#22c55e",width:2}},
    ],
    annotations:[
      {x:pl.inventory_position,y:0.95,yref:"paper",text:"IP",showarrow:false,font:{color:"#f87171"}},
      {x:pl.order_up_to_selected,y:0.85,yref:"paper",text:"S / ROP",showarrow:false,font:{color:"#22c55e"}},
    ]
  },{responsive:true});

  document.getElementById("bFormula").textContent = [
    `SKU: ${sku.store_id} / ${sku.item_id} (${sku.dept_id}, regime=${sku.regime})`,
    `Protection Period: ${d.protection_formula}`,
    `Wholesale Proxy: retail_price ($${sku.retail_price}) × (1 - margin ${body.assumed_gross_margin}) = $${sku.assumed_unit_cost}/unit`,
    `Holding Rate/unit/day: $${sku.holding_per_unit_day} | Lost-Sale Penalty: $${sku.lost_sale_penalty}/unit`,
    `Empirical Protection Demand (1,000 block-bootstrap paths): mean=${pl.expected_protection_demand}, sd=${pl.std_protection_demand}, P50=${pl.p50_demand}, P90=${pl.p90_demand}, P95=${pl.p95_demand}`,
    `Cycle SL Target (${body.target_service_level}): S_csl = ${pl.order_up_to_cycle_sl} | Fill-Rate Target (${body.target_fill_rate}): S_fill = ${pl.order_up_to_fill_rate}`,
    `Selected Order-Up-To S = max(S_csl, S_fill) = ${pl.order_up_to_selected}  =>  Safety Stock = S - E[D_P] = ${pl.safety_stock}`,
    `Inventory Position IP = on_hand (${body.current_inventory}) + on_order (${body.outstanding_orders}) = ${pl.inventory_position}`,
    `Raw Order = max(S - IP, 0) = ${pl.raw_recommended_order_qty}  =>  After MOQ/case-pack/cap: ${pl.recommended_order_qty} units (${pl.capacity_note||""})`,
  ].join("\n");

  // Section C timeline & ledger
  const led = d.ledger_56d, days = led.map(x=>x.day);
  Plotly.newPlot("cTimelineChart",[
    {type:"scatter",mode:"lines",name:"Closing On-Hand",x:days,y:led.map(x=>x.close_oh),line:{color:"#38bdf8",width:2.5}},
    {type:"scatter",mode:"lines",name:"Inventory Position",x:days,y:led.map(x=>x.inv_pos),line:{color:"#22c55e",dash:"dot"}},
    {type:"bar",name:"Demand",x:days,y:led.map(x=>x.demand),marker:{color:"rgba(148,163,184,0.45)"}},
    {type:"scatter",mode:"markers",name:"PO Placed",x:days.filter((_,i)=>led[i].order_qty>0),y:led.filter(x=>x.order_qty>0).map(x=>x.order_qty),marker:{color:"#fbbf24",size:9,symbol:"triangle-up"}},
    {type:"scatter",mode:"markers",name:"Receipts",x:days.filter((_,i)=>led[i].receipts>0),y:led.filter(x=>x.receipts>0).map(x=>x.receipts),marker:{color:"#a78bfa",size:8,symbol:"diamond"}},
    {type:"scatter",mode:"markers",name:"Stockout / New BO",x:days.filter((_,i)=>led[i].lost_sales+led[i].new_bo>0),y:led.filter(x=>x.lost_sales+x.new_bo>0).map(x=>x.lost_sales+x.new_bo),marker:{color:"#ef4444",size:9,symbol:"x"}},
  ],{...LAYOUT,yaxis:{title:"Units"},xaxis:{title:"M5 day index (d_num)"}},{responsive:true});

  let lhtml = "<thead><tr><th>Day</th><th>Open OH</th><th>Receipts</th><th>Demand</th><th>Fulfilled Imm</th><th>Fulfilled BO</th><th>Lost</th><th>New BO</th><th>Order</th><th>Close OH</th><th>Close OO</th><th>Inv Pos</th><th>Hold ($)</th><th>Ord ($)</th><th>Short ($)</th></tr></thead><tbody>";
  led.forEach(r=>{
    lhtml += `<tr><td>d_${r.day}</td><td>${r.open_oh}</td><td>${r.receipts}</td><td>${r.demand}</td><td>${r.fulfilled_imm}</td><td>${r.fulfilled_bo}</td><td>${r.lost_sales}</td><td>${r.new_bo}</td><td>${r.order_qty}</td><td>${r.close_oh}</td><td>${r.close_oo}</td><td>${r.inv_pos}</td><td>${r.hold_cost}</td><td>${r.ord_cost}</td><td>${r.short_cost}</td></tr>`;
  });
  document.getElementById("cLedgerTable").innerHTML = lhtml + "</tbody>";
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
    target_service_level: Number(document.getElementById("bSL").value||0.90),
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
    st.textContent="Validation error: "+(d.detail?JSON.stringify(d.detail):JSON.stringify(d));
    ["eFanChart","eCostHist"].forEach(id=>Plotly.purge(id));
    return;
  }
  st.textContent = `${body.store_id}/${body.item_id}: ${d.n_paths} CRN paths complete` + (d.scenario.synthetic_stress?" (Synthetic Stress)":" (Baseline)");

  const fan = d.fan_chart_on_hand, xs = fan.p50.map((_,i)=>"Day "+(i+1));
  Plotly.newPlot("eFanChart",[
    {type:"scatter",mode:"lines",name:"P95",x:xs,y:fan.p95,line:{width:0},showlegend:false},
    {type:"scatter",mode:"lines",name:"P10–P95",x:xs,y:fan.p10,fill:"tonexty",fillcolor:"rgba(56,189,248,0.16)",line:{width:0}},
    {type:"scatter",mode:"lines",name:"P75",x:xs,y:fan.p75,line:{width:0},showlegend:false},
    {type:"scatter",mode:"lines",name:"P25–P75",x:xs,y:fan.p25,fill:"tonexty",fillcolor:"rgba(56,189,248,0.30)",line:{width:0}},
    {type:"scatter",mode:"lines",name:"P50 Median",x:xs,y:fan.p50,line:{color:"#38bdf8",width:2.5}},
  ],{...LAYOUT,yaxis:{title:"Closing On-Hand Units"}},{responsive:true});

  Plotly.newPlot("eCostHist",[
    {type:"histogram",name:"LGBM Block SS",x:d.policies.lgbm_uncertainty_aware.cost_samples,opacity:0.75,marker:{color:"#38bdf8"}},
    {type:"histogram",name:"Seasonal Naive 7",x:d.policies.seasonal_naive_7.cost_samples,opacity:0.55,marker:{color:"#fbbf24"}},
  ],{...LAYOUT,barmode:"overlay",xaxis:{title:"28-day Relevant Cost ($)"},yaxis:{title:"Paths"}},{responsive:true});
}

async function runOpt(){
  const seq = ++optReqSeq;
  const st = document.getElementById("fStatus");
  st.textContent = "Solving HiGHS MILP...";
  const body = {
    budget: Number(document.getElementById("fBudget").value||2500),
    n_skus: Number(document.getElementById("fN").value||100),
    store_filter: document.getElementById("fStore").value,
    min_fill_rate: document.getElementById("fFill").value===""?null:Number(document.getElementById("fFill").value),
    total_capacity: document.getElementById("fCap").value===""?null:Number(document.getElementById("fCap").value),
    case_pack_size: Number(document.getElementById("fPack").value||2),
    min_order_qty: Number(document.getElementById("fMoq").value||2),
  };
  const resp = await fetch("/api/optimize",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(seq !== optReqSeq) return;
  const d = await resp.json();
  if(!resp.ok){
    st.textContent="Validation error: "+(d.detail?JSON.stringify(d.detail):JSON.stringify(d));
    Plotly.purge("fCostChart");
    ["fMethodTable","fRecTable","fDefTable"].forEach(id=>document.getElementById(id).innerHTML="");
    return;
  }
  st.textContent = `Solved ${d.n_skus} SKUs | MILP status: ${d.methods.milp_highs.status}`;

  const ms = d.methods, mKeys = Object.keys(ms).filter(k=>ms[k].expected_relevant_cost!=null);
  Plotly.newPlot("fCostChart",[{
    type:"bar",x:mKeys,y:mKeys.map(k=>ms[k].expected_relevant_cost),
    marker:{color:mKeys.map(k=>k==="milp_highs"?"#22c55e":(ms[k].is_feasible?"#38bdf8":"#ef4444"))},
    text:mKeys.map(k=>ms[k].is_feasible?"Feasible":"Violates Constraint"),
  }],{...LAYOUT,yaxis:{title:"Expected Relevant Cost ($) — lower is better"}},{responsive:true});

  let th = "<thead><tr><th>Method</th><th>Status</th><th>Feasible</th><th>Cost ($)</th><th>Spend ($)</th><th>Fill Rate</th><th>Deferred</th><th>Time</th></tr></thead><tbody>";
  Object.keys(ms).forEach(k=>{
    const m = ms[k];
    const fb = m.is_feasible ? '<span class="badge b-good">Yes</span>' : '<span class="badge b-bad">No</span>';
    th += `<tr><td>${k}</td><td>${m.status}</td><td>${fb}</td><td>${fmt$(m.expected_relevant_cost)}</td><td>${fmt$(m.budget_utilized)}</td><td>${fmtP(m.expected_fill_rate)}</td><td>${m.skus_deferred_count??"—"}</td><td>${m.solve_time_sec}s</td></tr>`;
  });
  document.getElementById("fMethodTable").innerHTML = th + "</tbody>";

  let rh = "<thead><tr><th>SKU</th><th>Cat</th><th>E[D_P]</th><th>IP</th><th>Order Qty</th><th>Spend ($)</th><th>E[Short]</th></tr></thead><tbody>";
  d.top_recommended_orders.forEach(r=>{rh += `<tr><td>${r.store_id}/${r.item_id}</td><td>${r.cat_id}</td><td>${r.expected_demand_p}</td><td>${r.opening_ip}</td><td><strong>${r.order_qty}</strong></td><td>${fmt$(r.spend)}</td><td>${r.expected_shortage}</td></tr>`;});
  document.getElementById("fRecTable").innerHTML = rh + "</tbody>";

  let dh = "<thead><tr><th>SKU</th><th>Cat</th><th>E[D_P]</th><th>IP</th><th>Order Qty</th><th>E[Short]</th></tr></thead><tbody>";
  d.top_deferred_skus.forEach(r=>{dh += `<tr><td>${r.store_id}/${r.item_id}</td><td>${r.cat_id}</td><td>${r.expected_demand_p}</td><td>${r.opening_ip}</td><td>0</td><td>${r.expected_shortage}</td></tr>`;});
  document.getElementById("fDefTable").innerHTML = dh + "</tbody>";
}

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
  await loadSkus();
  await runOpt();
})();
</script>
</body>
</html>
"""
