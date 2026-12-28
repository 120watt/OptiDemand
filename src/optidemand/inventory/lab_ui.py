"""Self-contained responsive HTML/CSS/Plotly frontend for Manual Checkpoint 3B Inventory Lab."""

from __future__ import annotations


def render_inventory_lab_html() -> str:
    return r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>OptiDemand — Checkpoint 3B Inventory Optimization Lab</title>
<link rel="icon" href="data:,"/>
<script src="/static/plotly.min.js"></script>
<style>
:root{--bg:#0f172a;--panel:#1e293b;--panel2:#26354d;--border:#334155;--text:#e2e8f0;--muted:#94a3b8;--accent:#38bdf8;--good:#22c55e;--warn:#f59e0b;--bad:#ef4444;}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);font-size:14px;line-height:1.45}
header{background:linear-gradient(135deg,#0b1120,#172554);border-bottom:1px solid var(--border);padding:16px 20px}
header h1{margin:0;font-size:clamp(18px,2.2vw,22px);font-weight:700;letter-spacing:-0.01em}
.sub{color:var(--muted);font-size:12px;margin-top:4px}
.banner{background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.45);color:#fde68a;padding:9px 14px;border-radius:8px;margin-top:10px;font-size:12px}
.winner-banner{background:rgba(34,197,94,0.10);border:1px solid rgba(34,197,94,0.45);color:#dcfce7;padding:11px 14px;border-radius:10px;margin-bottom:14px;font-size:13px}
.stale-banner{background:rgba(245,158,11,0.18);border:1px solid rgba(245,158,11,0.6);color:#fef3c7;padding:9px 14px;border-radius:8px;margin:10px 0;font-size:12px;font-weight:600;display:none}
.ref-card{background:#122038;border:1px solid #3b82f6;border-radius:10px;padding:12px 14px;margin-bottom:14px;font-size:13px}
.diag-card{background:rgba(239,68,68,0.10);border:1px solid rgba(239,68,68,0.55);border-radius:10px;padding:12px 14px;margin-bottom:14px;font-size:13px;display:none}
nav.tabs{display:flex;gap:6px;flex-wrap:wrap;background:#0b1120;padding:10px 20px;border-bottom:1px solid var(--border);position:sticky;top:0;z-index:30}
nav.tabs button{background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:7px 12px;cursor:pointer;font-size:13px;font-weight:600}
nav.tabs button.active{background:var(--accent);color:#0f172a;border-color:var(--accent)}
main{max-width:1480px;margin:0 auto;padding:16px 20px 44px}
section.tab{display:none}
section.tab.active{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,180px),1fr));gap:12px;margin-bottom:14px}
.kpi{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px 14px;min-width:0}
.kpi .label{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:0.04em}
.kpi .val{font-size:clamp(18px,2vw,22px);font-weight:700;margin-top:4px;overflow-wrap:anywhere}
.kpi .hint{color:var(--muted);font-size:11px;margin-top:3px;overflow-wrap:anywhere}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;margin-bottom:16px;min-width:0}
.card h2,.card h3{margin:0 0 8px 0;font-size:15px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:16px}
.grid2>*{min-width:0}
.grid2:has(table){grid-template-columns:minmax(0,1fr)}
.stack1{display:grid;grid-template-columns:minmax(0,1fr);gap:16px}
.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,165px),1fr));gap:10px;margin-bottom:12px}
.ctrl label{display:block;font-size:11px;color:var(--muted);margin-bottom:3px;font-weight:600}
.ctrl .help{display:block;font-size:10px;color:#7c93b0;margin-top:2px}
.ctrl input,.ctrl select{width:100%;min-width:0;background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px 8px;font-size:13px}
.preset-bar{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 12px}
.preset-btn{background:#16243d;color:#cbd5e1;border:1px solid #3b4f6e;border-radius:7px;padding:5px 10px;font-size:12px;cursor:pointer}
.preset-btn:hover{border-color:var(--accent);color:#f8fafc}
.btn{background:var(--accent);color:#0f172a;border:none;border-radius:8px;padding:8px 16px;font-weight:700;cursor:pointer;font-size:13px}
.btn:disabled{opacity:0.6;cursor:wait}
.stale-dim{opacity:0.45;transition:opacity 0.2s}
.table-wrap{container-type:inline-size;width:100%;max-height:460px;overflow-y:auto;border:1px solid var(--border);border-radius:8px}
table{width:100%;border-collapse:separate;border-spacing:0;font-size:12px;table-layout:auto}
th,td{padding:8px 9px;border-bottom:1px solid var(--border);text-align:right;vertical-align:top;white-space:normal;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
thead th{color:#cbd5e1;font-weight:700;background:#162134;position:sticky;top:0;z-index:5;border-bottom:2px solid #475569;box-shadow:0 1px 0 #475569}
tbody tr:nth-child(even) td{background:rgba(15,23,42,0.28)}
tbody tr:nth-child(odd) td{background:var(--panel)}
@container (max-width:980px){
  table,tbody,tr{display:block;width:100%}
  thead{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}
  tbody tr{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(140px,100%),1fr));gap:6px 10px;padding:10px 12px;border-bottom:2px solid #475569;background:var(--panel)}
  tbody td,tbody td:first-child{text-align:left;border-bottom:none;padding:2px 0;background:transparent !important}
  tbody td::before{content:attr(data-caption);display:block;color:#93a7c2;font-size:10px;text-transform:uppercase;letter-spacing:0.03em;margin-bottom:2px}
}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;white-space:normal}
.b-good{background:rgba(34,197,94,0.18);color:#86efac}
.b-warn{background:rgba(245,158,11,0.18);color:#fde68a}
.b-bad{background:rgba(239,68,68,0.18);color:#fca5a5}
.b-info{background:rgba(56,189,248,0.18);color:#7dd3fc}
.mono{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;background:#0b1120;padding:10px 12px;border-radius:8px;border:1px solid var(--border);white-space:pre-wrap;overflow-wrap:anywhere}
.chart{width:100%;min-height:330px;min-width:0}
@media (max-width:480px){
  header,nav.tabs,main{padding-left:12px;padding-right:12px}
  .card{padding:12px}
  nav.tabs button{font-size:12px;padding:6px 9px}
}
</style>
</head>
<body>
<header>
  <h1>OptiDemand — Checkpoint 3B Interactive Inventory Lab</h1>
  <div class="sub">Phase 6A (Chronological Simulation) • 6B (Monte Carlo CRN) • 6C/6D (HiGHS MILP Optimizer, Attribution &amp; Audit) — Live Local FastAPI</div>
  <div class="banner"><strong>Simulation Disclosure:</strong> Official M5 provides recorded sales and retail <code>sell_price</code> only — NOT wholesale cost, physical stock, supplier lead times, or confirmed stockouts. Recorded zero sales are <strong>NOT</strong> confirmed stockouts, and all costs below are <strong>simulated under explicit assumptions</strong>. No final holdout tuning occurred.</div>
</header>

<nav class="tabs" id="tabBar">
  <button data-tab="secA" class="active">A. Overview</button>
  <button data-tab="secB">B. Product Planner</button>
  <button data-tab="secC">C. Timeline &amp; Ledger</button>
  <button data-tab="secD">D. Policy &amp; Attribution</button>
  <button data-tab="secE">E. Monte Carlo Lab</button>
  <button data-tab="secF">F. Budget Optimizer</button>
  <button data-tab="secG">G. Methodology</button>
</nav>

<main>
  <!-- SECTION A -->
  <section id="secA" class="tab active">
    <div id="winnerBanner" class="winner-banner"></div>
    <div id="ovKpis" class="kpis"></div>
    <div class="grid2">
      <div class="card">
        <h3>Multi-Cycle Relevant Cost Breakdown ($, Lower is Better)</h3>
        <div class="sub">9,147 SKUs (CA_1, TX_2, WI_2) • 112-day eval (d_1802–d_1913) • 56-day warm-up • Lost-Sales • $2.00 fixed order fee</div>
        <div id="ovCostChart" class="chart"></div>
      </div>
      <div class="card">
        <h3>Service Level Metrics (%, Higher is Better) — Independent Axis</h3>
        <div class="sub">Unit fill rate vs complete 7-day cycle service level (no stockout during cycle)</div>
        <div id="ovServiceChart" class="chart"></div>
      </div>
    </div>
    <div class="card">
      <h3>Primary Policy Comparison (112-day Multi-Cycle Pre-Holdout, 9,147 SKUs)</h3>
      <div class="table-wrap"><table id="ovTable"></table></div>
    </div>
    <div class="stack1">
      <div class="card">
        <h3>Full-Scale 30,490-SKU Fold 4 Validation (d_1886–d_1913, 28d)</h3>
        <div class="sub">Single-cycle scale check using preserved leak-free Fold 4 predictions (normal safety-stock fallback).</div>
        <div class="table-wrap"><table id="ov30kTable"></table></div>
      </div>
      <div class="card">
        <h3>Holdout Continuity Reference <span class="badge b-warn">ALREADY EXAMINED — NOT UNSEEN</span></h3>
        <div class="sub">d_1914–d_1941 (30,490 SKUs, 28d). Shown strictly for continuity with Phase 5 — never used for tuning.</div>
        <div class="table-wrap"><table id="ovHoTable"></table></div>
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
        <div class="ctrl"><label>Search SKU</label><input id="bSearch" placeholder="e.g. FOODS_1_012"/></div>
        <div class="ctrl"><label>Product</label><select id="bItem"></select></div>
        <div class="ctrl"><label>Policy</label><select id="bPolicy"></select></div>
        <div class="ctrl"><label>Mode</label><select id="bMode"><option value="lost_sales">Lost Sales</option><option value="backorder">Backorder</option></select></div>
      </div>
      <div class="controls">
        <div class="ctrl"><label>Current On-Hand</label><input id="bOh" type="number" step="1" min="0" value="25"/></div>
        <div class="ctrl"><label>Outstanding Orders</label><input id="bOo" type="number" step="1" min="0" value="0"/></div>
        <div class="ctrl"><label>Lead Time L (days)</label><input id="bL" type="number" step="1" min="0" max="21" value="7"/></div>
        <div class="ctrl"><label>Review Period R (days)</label><input id="bR" type="number" step="1" min="1" max="14" value="7"/></div>
        <div class="ctrl"><label>Target Cycle SL (0–1)</label><input id="bSL" type="number" step="0.01" min="0.50" max="0.99" value="0.90"/></div>
        <div class="ctrl"><label>Target Fill Rate (0–1)</label><input id="bFR" type="number" step="0.01" min="0.50" max="0.99" value="0.95"/></div>
        <div class="ctrl"><label>Gross Margin (0–0.85)</label><input id="bMargin" type="number" step="0.05" min="0.05" max="0.85" value="0.30"/></div>
        <div class="ctrl"><label>Annual Holding Rate</label><input id="bHold" type="number" step="0.05" min="0" max="1.5" value="0.25"/></div>
        <div class="ctrl"><label>Fixed Order Cost ($)</label><input id="bFix" type="number" step="0.5" min="0" value="2.0"/></div>
        <div class="ctrl"><label>MOQ</label><input id="bMoq" type="number" step="1" min="0" value="0"/></div>
        <div class="ctrl"><label>Case Pack</label><input id="bPack" type="number" step="1" min="1" value="1"/></div>
        <div class="ctrl"><label>Storage Cap (units)</label><input id="bCap" type="number" step="1" min="0" placeholder="Optional"/></div>
      </div>
      <button class="btn" id="bRun">Recalculate Live Plan &amp; Timeline</button>
      <span id="bStatus" class="sub" style="margin-left:10px"></span>
    </div>
    <div id="bKpis" class="kpis"></div>
    <div class="grid2">
      <div class="card"><h3>Historical Demand &amp; 28-Day Causal Forecasts (Origin d_1885)</h3><div id="bFcChart" class="chart"></div></div>
      <div class="card"><h3>Empirical Protection-Period Demand (Moving-Block Bootstrap)</h3><div id="bLtdChart" class="chart"></div></div>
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
      <div class="sub">On-hand stock, inventory position, demand, receipts, purchase orders, and stockouts/backorders.</div>
      <div id="cTimelineChart" class="chart" style="min-height:400px"></div>
    </div>
    <div class="card">
      <h3>Complete 56-Day Transaction Ledger</h3>
      <div class="table-wrap"><table id="cLedgerTable"></table></div>
    </div>
  </section>

  <!-- SECTION D -->
  <section id="secD" class="tab">
    <div class="card">
      <h3>Phase 6D.4 — Policy Attribution: Forecast vs Policy vs EOQ vs Safety Stock</h3>
      <div id="dAttrSummary" class="mono">Loading attribution study...</div>
    </div>
    <div class="grid2">
      <div class="card">
        <h3>Cost–Service Trade-off Sweep (★ = Nondominated Pareto Point, SL 75% → 98%)</h3>
        <div class="sub">Lost-sales mode, 9,147 SKUs, 112-day pre-holdout eval. Lower cost &amp; higher fill rate = top-left!</div>
        <div id="dParetoChart" class="chart" style="min-height:380px"></div>
      </div>
      <div class="card">
        <h3>Gross Margin Sensitivity (15% / 30% / 45% Retail-to-Wholesale Proxy)</h3>
        <div id="dMarginChart" class="chart" style="min-height:380px"></div>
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
    <div class="card" id="dFeeCard" style="display:none">
      <h3>Order-Fee Sensitivity ($0.00 / $0.25 / $2.00 per Order Line — 6D.4)</h3>
      <div class="table-wrap"><table id="dFeeTable"></table></div>
    </div>
  </section>

  <!-- SECTION E -->
  <section id="secE" class="tab">
    <div class="card">
      <h2>Live Monte Carlo Scenario Lab (Selected SKU from Section B, Frozen d_1885 CRN)</h2>
      <div class="controls">
        <div class="ctrl"><label>Demand Multiplier</label><input id="eDMult" type="number" step="0.05" min="0.2" max="2.5" value="1.0"/></div>
        <div class="ctrl"><label>Lead-Time Delta (days)</label><input id="eLtDelta" type="number" step="1" min="-5" max="10" value="0"/></div>
        <div class="ctrl"><label>Variable Supplier Delay</label><select id="eVarDelay"><option value="false">Fixed</option><option value="true">Stochastic (+0..+3d)</option></select></div>
        <div class="ctrl"><label>Holding Multiplier</label><input id="eHMult" type="number" step="0.1" min="0.2" max="4" value="1.0"/></div>
        <div class="ctrl"><label>Shortage Multiplier</label><input id="eSMult" type="number" step="0.2" min="0.2" max="4" value="1.0"/></div>
        <div class="ctrl"><label>CRN Paths</label><select id="ePaths"><option value="100">100</option><option value="200" selected>200</option><option value="500">500</option><option value="1000">1000</option></select></div>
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
      <div class="table-wrap"><table id="eStressTable"></table></div>
    </div>
    <div class="card" id="eAuditCard" style="display:none">
      <h3>Extended Robustness Audit: CVaR95, Cross-SKU Dependence &amp; Extreme Disruptions (6D.5)</h3>
      <div class="table-wrap"><table id="eAuditTable"></table></div>
    </div>
    <div class="card">
      <h3>Held-Out Fold 4 LTD Distribution Validation (Block Bootstrap vs Independence vs Daily-P90 Sum)</h3>
      <div id="eLtdValBox" class="mono"></div>
    </div>
  </section>

  <!-- SECTION F -->
  <section id="secF" class="tab">
    <div class="card">
      <h2>Live Budget-Constrained Optimizer (SciPy HiGHS MILP — Discrete Candidate Grid)</h2>
      <div class="sub">Quick Scenarios (Presets):</div>
      <div id="fPresets" class="preset-bar"></div>
      <div class="controls">
        <div class="ctrl"><label>Procurement Budget ($)</label><input id="fBudget" type="number" step="50" min="0" value="1500"/></div>
        <div class="ctrl"><label>SKU Population</label><select id="fN"><option value="25" selected>25</option><option value="100">100</option><option value="250">250</option><option value="500">500</option><option value="1000">1000</option></select></div>
        <div class="ctrl"><label>Store Filter</label><select id="fStore"><option value="ALL">ALL (3 stores)</option><option value="CA_1" selected>CA_1</option><option>TX_2</option><option>WI_2</option></select></div>
        <div class="ctrl"><label>Min Fill Rate (%)</label><input id="fFillPct" type="number" step="1" min="0" max="100" placeholder="Optional"/><span class="help">e.g. 95 = 95% fill rate, blank = none</span></div>
        <div class="ctrl"><label>Total Capacity (units)</label><input id="fCap" type="number" step="50" min="0" placeholder="Optional"/><span class="help">on-hand + on-order + new order</span></div>
        <div class="ctrl"><label>Case Pack</label><input id="fPack" type="number" step="1" min="1" value="2"/></div>
        <div class="ctrl"><label>MOQ</label><input id="fMoq" type="number" step="1" min="0" value="2"/></div>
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
    </div>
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
  ["lgbm_forecast_driven","LightGBM (R,S) Normal SS"],
  ["lgbm_uncertainty_aware","LightGBM (R,S) Block SS"],
  ["ss_policy","Periodic (R, s, S) LightGBM"]
];
const PLAB = Object.fromEntries(POLICIES);
PLAB["lgbm_shrinkage_calibrated_sensitivity"] = "LightGBM (R,S) Shrinkage Sens.";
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
  infeasible: "Infeasible",
  grid_limited_infeasible: "Grid-Limited Infeasible",
  time_limit_feasible: "Time-Limit Feasible",
  time_limit_no_solution: "Timeout (No Solution)"
};

const LAYOUT = {
  paper_bgcolor:"#1e293b", plot_bgcolor:"#0f172a",
  font:{color:"#e2e8f0",size:11},
  margin:{l:60,r:28,t:44,b:52},
  legend:{orientation:"h",y:1.03,yanchor:"bottom",x:0,xanchor:"left"},
  xaxis:{automargin:true}, yaxis:{automargin:true}
};
const PLOT_CFG = {responsive:true,displaylogo:false};
const fmt$ = v => v==null?"—":"$"+Number(v).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
const fmtP = v => v==null?"—":(Number(v)*100).toFixed(2)+"%";
const fmtN = v => v==null?"—":Number(v).toLocaleString(undefined,{maximumFractionDigits:2});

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
function resizeVisibleCharts(){
  document.querySelectorAll("section.tab.active .chart").forEach(el => {
    if(el.data && window.Plotly) Plotly.Plots.resize(el);
  });
}
window.addEventListener("resize", () => { requestAnimationFrame(resizeVisibleCharts); });

document.querySelectorAll("#tabBar button").forEach(btn=>{
  btn.onclick = ()=>{
    document.querySelectorAll("#tabBar button").forEach(b=>b.classList.remove("active"));
    document.querySelectorAll("section.tab").forEach(s=>s.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    requestAnimationFrame(resizeVisibleCharts);
    setTimeout(resizeVisibleCharts, 60);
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
    html += `<tr><td>${PLAB[k]||k}</td><td><strong>${fmt$(m.total_relevant_cost)}</strong></td><td>${fmt$(m.holding_cost)}</td><td>${fmt$(m.ordering_cost)}</td><td>${fmt$(sc)}</td><td>${fmtP(m.fill_rate)}</td><td>${fmtP(m.cycle_service_level)}</td><td>${fmtN(m.avg_on_hand_inventory)}</td><td>${fmtN(m.units_short)}</td>${cmp?`<td>${vs}</td>`:""}</tr>`;
  });
  setTableHtml(elId, html + "</tbody>");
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
    `<strong>Lowest-Cost Policy (112d Multi-Cycle Lost-Sales): ${PLAB[winKey]||winKey}</strong> — ` +
    `${fmt$(win.total_relevant_cost)} (${winVsSn}% vs Seasonal Naive 7, ${winVsFx}% vs Fixed ROP/Q) • ` +
    `Fill Rate ${fmtP(win.fill_rate)} • Complete Cycle SL ${fmtP(win.cycle_service_level)} • ` +
    `${win.order_count.toLocaleString()} orders (${ordersPerSku}/SKU over 16 weeks). ` +
    `<span class="badge b-info">Assumptions: L=7, R=7 (P=13), 30% margin, 25%/yr holding, $2.00 fixed fee</span>`;

  document.getElementById("ovKpis").innerHTML = [
    ["Winning Policy Cost", fmt$(win.total_relevant_cost), `${PLAB[winKey]||winKey} (${winVsSn}% vs SN7)`],
    ["Holding / Ordering", `${fmt$(win.holding_cost)} / ${fmt$(win.ordering_cost)}`, `Shortage: ${fmt$(win.stockout_cost)}`],
    ["Fill Rate (Winner)", fmtP(win.fill_rate), `SN7: ${fmtP(sn.fill_rate)} | Fixed: ${fmtP(fx.fill_rate)}`],
    ["Complete Cycle SL", fmtP(win.cycle_service_level), `${win.eval_cycles_count.toLocaleString()} complete 7d cycles`],
    ["Ordering Frequency", `${ordersPerSku}/SKU`, `${win.order_count.toLocaleString()} total POs`],
    ["LightGBM (R,S) Note", fmt$(ls.lgbm_uncertainty_aware.total_relevant_cost), `Hold+Short: ${fmt$(ls.lgbm_uncertainty_aware.holding_cost+ls.lgbm_uncertainty_aware.stockout_cost)} (-11.5% vs SN7)`],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  const pKeys = entries.map(e=>e[0]);
  const pNames = pKeys.map(k=>PLAB[k]||k);
  Plotly.newPlot("ovCostChart",[
    {type:"bar",orientation:"h",name:"Holding ($)",y:pNames,x:pKeys.map(k=>ls[k].holding_cost),marker:{color:"#38bdf8"}},
    {type:"bar",orientation:"h",name:"Ordering ($)",y:pNames,x:pKeys.map(k=>ls[k].ordering_cost),marker:{color:"#818cf8"}},
    {type:"bar",orientation:"h",name:"Shortage ($)",y:pNames,x:pKeys.map(k=>ls[k].stockout_cost),marker:{color:"#f87171"}},
  ],{...LAYOUT,barmode:"stack",height:420,xaxis:{title:"Simulated Cost ($)",automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);

  Plotly.newPlot("ovServiceChart",[
    {type:"bar",orientation:"h",name:"Fill Rate (%)",y:pNames,x:pKeys.map(k=>ls[k].fill_rate*100),marker:{color:"#22c55e"}},
    {type:"bar",orientation:"h",name:"Cycle SL (%)",y:pNames,x:pKeys.map(k=>ls[k].cycle_service_level*100),marker:{color:"#fbbf24"}},
  ],{...LAYOUT,barmode:"group",height:420,xaxis:{title:"Service Level (%)",range:[0,105],automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);

  renderPolicyTable("ovTable", ls, cmp);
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
    text:grp[pol].map(p=>`SL=${(p.target_service_level*100).toFixed(0)}% | CSL=${fmtP(p.cycle_service_level)} | ${p.is_pareto_nondominated?"NONDOMINATED PARETO":"dominated"}`),
    hovertemplate:"%{fullData.name}<br>Fill: %{x:.2f}%<br>Cost: $%{y:,.2f}<br>%{text}<extra></extra>"
  })),{...LAYOUT,height:380,xaxis:{title:"Unit Fill Rate (%) — higher is better",automargin:true},yaxis:{title:"Relevant Cost ($)",automargin:true}},PLOT_CFG);

  const ms = p6a.margin_sensitivity_lost_sales, mKeys = Object.keys(ms);
  const mPols = Object.keys(ms[mKeys[0]]);
  Plotly.newPlot("dMarginChart", mPols.map(pol=>({
    type:"bar",orientation:"h",name:PLAB[pol]||pol,
    y:mKeys.map(m=>m.replace("margin_","Margin ").replace("pct","%")),
    x:mKeys.map(m=>ms[m][pol].total_relevant_cost)
  })),{...LAYOUT,barmode:"group",height:380,xaxis:{title:"Relevant Cost ($)",automargin:true},yaxis:{automargin:true}},PLOT_CFG);

  const ps = mc.per_store_lost_sales, sKeys = Object.keys(ps);
  Plotly.newPlot("dStoreChart", ["ss_policy","fixed_rop_q","seasonal_naive_7","lgbm_uncertainty_aware","lgbm_forecast_driven"].map(pol=>({
    type:"bar",orientation:"h",name:PLAB[pol]||pol,y:sKeys,x:sKeys.map(s=>ps[s][pol].total_relevant_cost)
  })),{...LAYOUT,barmode:"group",height:360,xaxis:{title:"Relevant Cost ($)",automargin:true},yaxis:{automargin:true}},PLOT_CFG);

  if(OV.phase6d_attribution){
    const at = OV.phase6d_attribution;
    document.getElementById("dAttrSummary").textContent = JSON.stringify({
      headline_decomposition: at.headline_decomposition,
      paired_block_bootstrap_effects: at.paired_block_bootstrap_effects,
    }, null, 2);
    if(at.fixed_order_fee_sensitivity){
      document.getElementById("dFeeCard").style.display = "block";
      let fh = "<thead><tr><th>Order Fee ($)</th><th>Forecast</th><th>Policy</th><th>Relevant Cost</th><th>Holding</th><th>Ordering</th><th>Shortage</th><th>Orders</th><th>Fill Rate</th></tr></thead><tbody>";
      at.fixed_order_fee_sensitivity.forEach(r=>{
        fh += `<tr><td>$${r.fixed_order_fee.toFixed(2)}</td><td>${r.forecast}</td><td>${r.policy_type}</td><td><strong>${fmt$(r.total_relevant_cost)}</strong></td><td>${fmt$(r.holding_cost)}</td><td>${fmt$(r.ordering_cost)}</td><td>${fmt$(r.stockout_cost)}</td><td>${r.order_count.toLocaleString()}</td><td>${fmtP(r.fill_rate)}</td></tr>`;
      });
      setTableHtml("dFeeTable", fh + "</tbody>");
    }
  } else {
    document.getElementById("dAttrSummary").textContent = "Run scripts/run_phase6d_attribution.py to populate attribution matrix.";
  }

  const st = OV.phase6b.stress_scenarios_crn_300paths;
  let shtml = "<thead><tr><th>Scenario</th><th>Type</th><th>SN7 Mean</th><th>LGBM Normal</th><th>LGBM Block</th><th>P95 Cost</th><th>MC SE</th><th>Block Fill</th><th>Block - SN7 (CRN)</th></tr></thead><tbody>";
  Object.keys(st).forEach(sk=>{
    const o = st[sk], p = o.policies, d = o.paired_crn_diffs.lgbm_uncertainty_aware_minus_seasonal_naive_7;
    const tag = o.scenario.synthetic_stress ? '<span class="badge b-warn">Synthetic</span>' : '<span class="badge b-good">Baseline</span>';
    shtml += `<tr><td>${sk}</td><td>${tag}</td><td>${fmt$(p.seasonal_naive_7.mean_relevant_cost)}</td><td>${fmt$(p.lgbm_forecast_driven.mean_relevant_cost)}</td><td><strong>${fmt$(p.lgbm_uncertainty_aware.mean_relevant_cost)}</strong></td><td>${fmt$(p.lgbm_uncertainty_aware.p95_cost)}</td><td>${fmt$(p.lgbm_uncertainty_aware.mc_standard_error)}</td><td>${fmtP(p.lgbm_uncertainty_aware.mean_fill_rate)}</td><td>${d?fmt$(d.mean_diff)+" (±"+fmt$(d.mc_se_diff)+")":"—"}</td></tr>`;
  });
  setTableHtml("eStressTable", shtml + "</tbody>");
  document.getElementById("eLtdValBox").textContent = JSON.stringify(OV.phase6b.ltd_validation_held_out_fold4, null, 2);

  if(OV.phase6d_mc_audit){
    document.getElementById("eAuditCard").style.display = "block";
    const au = OV.phase6d_mc_audit;
    const rows = [];
    Object.entries(au.dependence_audit||{}).forEach(([k,v])=>rows.push(["Dependence: "+k, v.policies.ss_policy, v.policies.lgbm_uncertainty_aware, v.synthetic_stress]));
    Object.entries(au.extreme_disruptions||{}).forEach(([k,v])=>rows.push(["Extreme: "+k, v.policies.ss_policy, v.policies.lgbm_uncertainty_aware, v.synthetic_stress]));
    let ah = "<thead><tr><th>Case</th><th>Tag</th><th>(R,s,S) Mean</th><th>(R,s,S) P95</th><th>(R,s,S) CVaR95</th><th>(R,s,S) Fill</th><th>LGBM (R,S) Mean</th><th>LGBM (R,S) CVaR95</th></tr></thead><tbody>";
    rows.forEach(([nm, ss, rs, syn])=>{
      ah += `<tr><td>${nm}</td><td>${syn?'<span class="badge b-warn">Synthetic</span>':'<span class="badge b-good">Baseline</span>'}</td><td>${fmt$(ss.mean_cost)}</td><td>${fmt$(ss.p95_cost)}</td><td>${fmt$(ss.cvar95_cost)}</td><td>${fmtP(ss.mean_fill_rate)}</td><td>${fmt$(rs.mean_cost)}</td><td>${fmt$(rs.cvar95_cost)}</td></tr>`;
    });
    setTableHtml("eAuditTable", ah + "</tbody>");
  }

  const sc = OV.phase6c.scaling_benchmarks;
  let fhtml = "<thead><tr><th>Population</th><th>Budget</th><th>Greedy Cost</th><th>Greedy Time</th><th>MILP Cost</th><th>MILP Status</th><th>MIP Gap</th><th>MILP Time</th></tr></thead><tbody>";
  Object.keys(sc).forEach(k=>{
    const o = sc[k], grd = o.methods?o.methods.greedy_marginal_benefit:o.greedy_marginal_benefit, mh = o.methods?o.methods.milp_highs:o.milp_highs;
    fhtml += `<tr><td>${o.n_skus.toLocaleString()} SKUs</td><td>${fmt$(o.budget_60pct)}</td><td>${fmt$(grd.expected_relevant_cost)}</td><td>${grd.solve_time_sec}s</td><td><strong>${fmt$(mh.expected_relevant_cost)}</strong></td><td>${STATUS_LAB[mh.status]||mh.status}</td><td>${mh.mip_gap==null?"—":mh.mip_gap}</td><td>${mh.solve_time_sec}s</td></tr>`;
  });
  setTableHtml("fScaleTable", fhtml + "</tbody>");

  document.getElementById("gMeta").textContent = JSON.stringify({
    git_commit: p6a.git_commit,
    disclaimer: p6a.simulation_disclaimer,
    zero_sales_caveat: "M5 recorded zero sales are NOT confirmed stockouts or lost demand.",
    protection_period_formula: "P = R + max(L - 1, 0)  [L=0,R=1=>1; L=1,R=1=>1; L=7,R=7=>13; L=21,R=7=>27]",
    cost_accounting_rule: "total_relevant_cost = holding + ordering + shortage_or_backorder_penalty (+ terminal backlog liability). Never adds fulfilled COGS alongside forgone margin without revenue.",
    monte_carlo_note: OV.phase6b.uncertainty_disclosure,
    optimizer_scope: OV.phase6c.optimality_scope,
    full_scale_30k_112d_status: OV.phase6d_full30k ? {
      status: OV.phase6d_full30k.status,
      completed_forecast_shards: OV.phase6d_full30k.completed_forecast_shards,
      completed_eval_stores_count: OV.phase6d_full30k.completed_eval_stores_count ?? 0,
      evaluated_skus: OV.phase6d_full30k.n_skus ?? null,
      eval_sku_days: OV.phase6d_full30k.eval_sku_days ?? null,
    } : "Assessed & pending",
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
    ["Recommended Order Qty", fmtN(pl.recommended_order_qty), `Raw: ${pl.raw_recommended_order_qty}${pl.capacity_clamped?" (capped)":""}`],
    ["Order-Up-To / ROP (S)", fmtN(pl.order_up_to_selected), `CSL: ${pl.order_up_to_cycle_sl} | Fill: ${pl.order_up_to_fill_rate}`],
    ["Safety Stock", fmtN(pl.safety_stock), `E[D_P]=${pl.expected_protection_demand} (${d.protection_period_days}d)`],
    ["Shortage Prob (No Order)", fmtP(pl.shortage_prob_without_order), `After order: ${fmtP(pl.shortage_prob_after_order)}`],
    ["Assumed Unit Cost", fmt$(sku.assumed_unit_cost), `Retail: ${fmt$(sku.retail_price)} | Pen: ${fmt$(sku.lost_sale_penalty)}`],
    ["56d Sim Relevant Cost", fmt$(d.sim_metrics.total_relevant_cost), `Fill: ${fmtP(d.sim_metrics.fill_rate)}`],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  Plotly.newPlot("bFcChart",[
    {type:"scatter",mode:"lines",name:"History (d_1830–1885)",x:d.history_56d.days,y:d.history_56d.actual,line:{color:"#94a3b8",width:1.5}},
    {type:"scatter",mode:"lines+markers",name:"Actual (d_1886–1913)",x:d.forecasts_28d.days,y:d.forecasts_28d.actual,line:{color:"#f8fafc",width:2}},
    {type:"scatter",mode:"lines",name:"LightGBM Tweedie",x:d.forecasts_28d.days,y:d.forecasts_28d.lgbm,line:{color:"#38bdf8",width:2.5}},
    {type:"scatter",mode:"lines",name:"Seasonal Naive 7",x:d.forecasts_28d.days,y:d.forecasts_28d.snaive7,line:{color:"#fbbf24",dash:"dot"}},
    {type:"scatter",mode:"lines",name:"Seasonal TSB 7",x:d.forecasts_28d.days,y:d.forecasts_28d.stsb7,line:{color:"#a78bfa",dash:"dash"}},
  ],{...LAYOUT,yaxis:{title:"Units / day",automargin:true},xaxis:{title:"M5 day index (d_num)",automargin:true}},PLOT_CFG);

  const h = d.ltd_histogram;
  const mids = h.counts.map((_,i)=>(h.edges[i]+h.edges[i+1])/2);
  Plotly.newPlot("bLtdChart",[
    {type:"bar",name:"Empirical P-day Demand",x:mids,y:h.counts,marker:{color:"#38bdf8"}},
  ],{...LAYOUT,xaxis:{title:`Cumulative ${d.protection_period_days}-day Demand (units)`,automargin:true},yaxis:{title:"Bootstrap Frequency",automargin:true},
    shapes:[
      {type:"line",x0:pl.inventory_position,x1:pl.inventory_position,y0:0,y1:1,yref:"paper",line:{color:"#f87171",width:2,dash:"dash"}},
      {type:"line",x0:pl.order_up_to_selected,x1:pl.order_up_to_selected,y0:0,y1:1,yref:"paper",line:{color:"#22c55e",width:2}},
    ],
    annotations:[
      {x:pl.inventory_position,y:0.95,yref:"paper",text:"IP",showarrow:false,font:{color:"#f87171"}},
      {x:pl.order_up_to_selected,y:0.85,yref:"paper",text:"S / ROP",showarrow:false,font:{color:"#22c55e"}},
    ]
  },PLOT_CFG);

  document.getElementById("bFormula").textContent = [
    `SKU: ${sku.store_id} / ${sku.item_id} (${sku.dept_id}, regime=${sku.regime})`,
    `Protection Period: ${d.protection_formula}`,
    `Wholesale Proxy: retail_price ($${sku.retail_price}) × (1 - margin ${body.assumed_gross_margin}) = $${sku.assumed_unit_cost}/unit`,
    `Holding/unit/day: $${sku.holding_per_unit_day} | Lost-Sale Penalty: $${sku.lost_sale_penalty}/unit`,
    `Empirical Protection Demand (1,000 block-bootstrap paths): mean=${pl.expected_protection_demand}, sd=${pl.std_protection_demand}, P50=${pl.p50_demand}, P90=${pl.p90_demand}, P95=${pl.p95_demand}`,
    `Cycle SL (${body.target_service_level}): S_csl=${pl.order_up_to_cycle_sl} | Fill Rate (${body.target_fill_rate}): S_fill=${pl.order_up_to_fill_rate}`,
    `Selected S = max(S_csl, S_fill) = ${pl.order_up_to_selected}  =>  Safety Stock = ${pl.safety_stock}`,
    `IP = on_hand (${body.current_inventory}) + on_order (${body.outstanding_orders}) = ${pl.inventory_position}`,
    `Raw Order = max(S - IP, 0) = ${pl.raw_recommended_order_qty}  =>  After MOQ/pack/cap: ${pl.recommended_order_qty} units (${pl.capacity_note||""})`,
  ].join("\n");

  const led = d.ledger_56d, days = led.map(x=>x.day);
  Plotly.newPlot("cTimelineChart",[
    {type:"scatter",mode:"lines",name:"Closing On-Hand",x:days,y:led.map(x=>x.close_oh),line:{color:"#38bdf8",width:2.5}},
    {type:"scatter",mode:"lines",name:"Inventory Position",x:days,y:led.map(x=>x.inv_pos),line:{color:"#22c55e",dash:"dot"}},
    {type:"bar",name:"Demand",x:days,y:led.map(x=>x.demand),marker:{color:"rgba(148,163,184,0.45)"}},
    {type:"scatter",mode:"markers",name:"PO Placed",x:days.filter((_,i)=>led[i].order_qty>0),y:led.filter(x=>x.order_qty>0).map(x=>x.order_qty),marker:{color:"#fbbf24",size:9,symbol:"triangle-up"}},
    {type:"scatter",mode:"markers",name:"Receipts",x:days.filter((_,i)=>led[i].receipts>0),y:led.filter(x=>x.receipts>0).map(x=>x.receipts),marker:{color:"#a78bfa",size:8,symbol:"diamond"}},
    {type:"scatter",mode:"markers",name:"Stockout / New BO",x:days.filter((_,i)=>led[i].lost_sales+led[i].new_bo>0),y:led.filter(x=>x.lost_sales+x.new_bo>0).map(x=>x.lost_sales+x.new_bo),marker:{color:"#ef4444",size:9,symbol:"x"}},
  ],{...LAYOUT,height:400,yaxis:{title:"Units",automargin:true},xaxis:{title:"M5 day index (d_num)",automargin:true}},PLOT_CFG);

  let lhtml = "<thead><tr><th>Day</th><th>Open OH</th><th>Rec</th><th>Demand</th><th>Ful Imm</th><th>Ful BO</th><th>Lost</th><th>New BO</th><th>Order</th><th>Close OH</th><th>Close OO</th><th>Inv Pos</th><th>Hold</th><th>Ord</th><th>Short</th></tr></thead><tbody>";
  led.forEach(r=>{
    lhtml += `<tr><td>d_${r.day}</td><td>${r.open_oh}</td><td>${r.receipts}</td><td>${r.demand}</td><td>${r.fulfilled_imm}</td><td>${r.fulfilled_bo}</td><td>${r.lost_sales}</td><td>${r.new_bo}</td><td>${r.order_qty}</td><td>${r.close_oh}</td><td>${r.close_oo}</td><td>${r.inv_pos}</td><td>${r.hold_cost}</td><td>${r.ord_cost}</td><td>${r.short_cost}</td></tr>`;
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
  st.textContent = `${body.store_id}/${body.item_id}: ${d.n_paths} CRN paths` + (d.scenario.synthetic_stress?" (Synthetic Stress)":" (Baseline)");

  const fan = d.fan_chart_on_hand, xs = fan.p50.map((_,i)=>"D"+(i+1));
  Plotly.newPlot("eFanChart",[
    {type:"scatter",mode:"lines",name:"P95",x:xs,y:fan.p95,line:{width:0},showlegend:false},
    {type:"scatter",mode:"lines",name:"P10–P95",x:xs,y:fan.p10,fill:"tonexty",fillcolor:"rgba(56,189,248,0.16)",line:{width:0}},
    {type:"scatter",mode:"lines",name:"P75",x:xs,y:fan.p75,line:{width:0},showlegend:false},
    {type:"scatter",mode:"lines",name:"P25–P75",x:xs,y:fan.p25,fill:"tonexty",fillcolor:"rgba(56,189,248,0.30)",line:{width:0}},
    {type:"scatter",mode:"lines",name:"P50 Median",x:xs,y:fan.p50,line:{color:"#38bdf8",width:2.5}},
  ],{...LAYOUT,yaxis:{title:"Closing On-Hand Units",automargin:true}},PLOT_CFG);

  Plotly.newPlot("eCostHist",[
    {type:"histogram",name:"LGBM (R,S) Block",x:d.policies.lgbm_uncertainty_aware.cost_samples,opacity:0.70,marker:{color:"#38bdf8"}},
    {type:"histogram",name:"Periodic (R,s,S) LGBM",x:d.policies.ss_policy.cost_samples,opacity:0.65,marker:{color:"#22c55e"}},
    {type:"histogram",name:"Seasonal Naive 7",x:d.policies.seasonal_naive_7.cost_samples,opacity:0.45,marker:{color:"#fbbf24"}},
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
    st.textContent = "Network error: " + err;
    ["fCostChart","fDeltaChart","fBudgetChart","fFillChart","fTradeCostChart","fTradeFillChart"].forEach(id=>Plotly.purge(id));
    ["fMethodTable","fRecTable","fDefTable"].forEach(id=>setTableHtml(id,""));
    document.getElementById("fRefCard").innerHTML = "";
    document.getElementById("fKpis").innerHTML = "";
    return;
  }
  if(seq !== optReqSeq) return;
  if(!resp.ok){
    st.textContent = "Validation error: " + (d.detail?JSON.stringify(d.detail):JSON.stringify(d));
    ["fCostChart","fDeltaChart","fBudgetChart","fFillChart","fTradeCostChart","fTradeFillChart"].forEach(id=>Plotly.purge(id));
    ["fMethodTable","fRecTable","fDefTable"].forEach(id=>setTableHtml(id,""));
    document.getElementById("fRefCard").innerHTML = "";
    document.getElementById("fKpis").innerHTML = "";
    clearOptStale();
    return;
  }
  clearOptStale();
  const ms = d.methods, ref = ms.unconstrained, sol = ms.milp_highs, inp = d.submitted_inputs;
  st.textContent = `Evaluated ${inp.store_filter}, ${d.n_skus} SKUs, Budget ${fmt$(inp.budget)} | MILP: ${STATUS_LAB[sol.status]||sol.status}`;

  const relaxes = (ref.relaxed_constraints||[]).length ? ref.relaxed_constraints.join(", ") : "none";
  const refBadge = ref.user_constraints_satisfied
    ? '<span class="badge b-good">Meets user limits</span>'
    : '<span class="badge b-warn">Reference Only — Violates user limits</span>';
  document.getElementById("fRefCard").innerHTML =
    `<strong>Unconstrained Reference (Per-SKU Optimum, Relaxed: ${relaxes})</strong> ${refBadge}<br/>` +
    `Expected Relevant Cost: <strong>${fmt$(ref.expected_relevant_cost)}</strong> • ` +
    `Procurement Spend: <strong>${fmt$(ref.budget_utilized)}</strong> • ` +
    `Expected Fill Rate: <strong>${fmtP(ref.expected_fill_rate)}</strong> • ` +
    `Opening Stock (OH+OO): ${fmtN(d.opening_stock_sum)} units` +
    (ref.additional_funding_required>0 ? ` • <span style="color:#fde68a">Additional funding required: <strong>${fmt$(ref.additional_funding_required)}</strong></span>` : "") +
    (ref.capacity_excess_units>0 ? ` • <span style="color:#fca5a5">Capacity excess: <strong>${fmtN(ref.capacity_excess_units)} units</strong></span>` : "") +
    (ref.fill_rate_shortfall>0 ? ` • <span style="color:#fca5a5">Fill shortfall: <strong>${fmtP(ref.fill_rate_shortfall)}</strong></span>` : "");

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
      `<strong>Infeasibility Diagnostics</strong> <span class="badge b-bad">${dg.infeasibility_class}</span><br/>` +
      `Max Attainable Fill (Grid Ceiling): <strong>${fmtP(dg.max_attainable_fill_rate_on_grid)}</strong> • ` +
      `Max Attainable Fill (Within Your Limits): <strong>${dg.max_attainable_fill_rate_within_limits!=null?fmtP(dg.max_attainable_fill_rate_within_limits):"—"}</strong> (${dg.max_attainable_fill_status||"n/a"}${dg.max_attainable_fill_certified_exact?" ✓":""}) • ` +
      `Min Required Budget for Requested Fill: <strong>${dg.min_required_budget_for_requested_fill!=null?fmt$(dg.min_required_budget_for_requested_fill):"—"}</strong> (${dg.min_required_budget_status||"n/a"}${dg.min_required_budget_certified_exact?" ✓":""})` +
      (dg.existing_stock_exceeds_capacity ? `<br/>Existing inventory (${fmtN(dg.existing_stock_on_hand_plus_order)} units) exceeds total capacity by <strong>${fmtN(dg.capacity_excess_units)} units</strong>.` : "") +
      ((dg.moq_case_pack_notes||[]).length ? `<br/>` + dg.moq_case_pack_notes.join(" ") : "") +
      `<br/><span class="sub">${dg.candidate_grid_note}</span>`;
  } else {
    dc.style.display = "none";
  }

  document.getElementById("fKpis").innerHTML = [
    ["MILP Expected Cost", sol.is_feasible?fmt$(sol.expected_relevant_cost):"Infeasible", d.has_tie_for_best_feasible?"Tied for best feasible":(STATUS_LAB[sol.status]||sol.status)],
    ["Budget Utilized", sol.is_feasible?fmt$(sol.budget_utilized):"—", sol.is_feasible?`Remaining: ${fmt$(sol.budget_unallocated)} (${sol.budget_utilization_pct??0}%)`:`Limit: ${fmt$(inp.budget)}`],
    ["Expected Fill Rate", sol.is_feasible?fmtP(sol.expected_fill_rate):"—", sol.is_feasible?`Shortage: ${fmtN(sol.expected_shortage_units)} units`:`Requested: ${inp.min_fill_rate_pct!=null?inp.min_fill_rate_pct+"%":"none"}`],
    ["Deferred SKUs (q=0)", sol.is_feasible?sol.skus_deferred_count.toLocaleString():"—", `Ordered: ${sol.skus_ordered_count??"—"} of ${d.n_skus}`],
    ["Binding Constraints", (sol.binding_constraints||[]).length?sol.binding_constraints.join(", "):"None", sol.mip_gap!=null?`MIP Gap: ${sol.mip_gap}`:"Scope: Discrete Grid"],
  ].map(([l,v,h])=>`<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="hint">${h}</div></div>`).join("");

  const cKeys = Object.keys(ms).filter(k=>k!=="unconstrained" && ms[k].expected_relevant_cost!=null);
  const cNames = cKeys.map(k=>MLAB[k]||k);
  const cColors = cKeys.map(k=>!ms[k].is_feasible?"#ef4444":(k==="milp_highs"?"#22c55e":"#38bdf8"));

  Plotly.newPlot("fCostChart", cKeys.length?[{
    type:"bar",orientation:"h",y:cNames,x:cKeys.map(k=>ms[k].expected_relevant_cost),
    marker:{color:cColors},
    text:cKeys.map(k=>fmt$(ms[k].expected_relevant_cost)+(ms[k].is_feasible?"":" (violates)")),
    textposition:"auto"
  }]:[],{...LAYOUT,height:290,xaxis:{title:"Expected Relevant Cost ($)",rangemode:"tozero",automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);

  const dKeys = cKeys.filter(k=>ms[k].is_feasible && ms[k].cost_diff_vs_best_feasible!=null);
  if(dKeys.length){
    Plotly.newPlot("fDeltaChart",[{
      type:"bar",orientation:"h",y:dKeys.map(k=>MLAB[k]||k),x:dKeys.map(k=>ms[k].cost_diff_vs_best_feasible),
      marker:{color:dKeys.map(k=>ms[k].cost_diff_vs_best_feasible<=0.01?"#22c55e":"#f59e0b")},
      text:dKeys.map(k=>`+${fmt$(ms[k].cost_diff_vs_best_feasible)} (${ms[k].cost_diff_pct_vs_best_feasible}%)`),
      textposition:"auto",cliponaxis:false
    }],{...LAYOUT,height:290,xaxis:{title:"Extra Cost Above Best Feasible ($)",rangemode:"tozero",automargin:true},yaxis:{automargin:true,autorange:"reversed"}},PLOT_CFG);
  } else {
    Plotly.newPlot("fDeltaChart",[],{...LAYOUT,height:290,xaxis:{visible:false},yaxis:{visible:false},
      annotations:[{text:"No feasible solution meets all requested constraints.",x:0.5,y:0.5,xref:"paper",yref:"paper",showarrow:false,font:{color:"#fca5a5",size:13}}]},PLOT_CFG);
  }

  Plotly.newPlot("fBudgetChart", cKeys.length?[{
    type:"bar",orientation:"h",y:cNames,x:cKeys.map(k=>ms[k].budget_utilized),
    marker:{color:cColors},
    text:cKeys.map(k=>fmt$(ms[k].budget_utilized)),textposition:"auto"
  }]:[],{...LAYOUT,height:290,xaxis:{title:"Procurement Spend ($)",rangemode:"tozero",automargin:true},yaxis:{automargin:true,autorange:"reversed"},
    shapes:[{type:"line",x0:inp.budget,x1:inp.budget,y0:0,y1:1,yref:"paper",line:{color:"#fbbf24",width:2,dash:"dash"}}]},PLOT_CFG);

  Plotly.newPlot("fFillChart", cKeys.length?[{
    type:"bar",orientation:"h",y:cNames,x:cKeys.map(k=>(ms[k].expected_fill_rate||0)*100),
    marker:{color:cColors},
    text:cKeys.map(k=>fmtP(ms[k].expected_fill_rate)),textposition:"auto"
  }]:[],{...LAYOUT,height:290,xaxis:{title:"Expected Fill Rate (%)",range:[0,105],automargin:true},yaxis:{automargin:true,autorange:"reversed"},
    shapes:inp.min_fill_rate_pct!=null?[{type:"line",x0:inp.min_fill_rate_pct,x1:inp.min_fill_rate_pct,y0:0,y1:1,yref:"paper",line:{color:"#ef4444",width:2,dash:"dash"}}]:[]},PLOT_CFG);

  const tc = (d.budget_tradeoff_curve||[]).filter(p=>p.is_feasible);
  const tcCard = document.getElementById("fTradeoffCard");
  if(tc.length>=2){
    tcCard.style.display = "block";
    Plotly.newPlot("fTradeCostChart",[{
      type:"scatter",mode:"lines+markers",name:"MILP Cost",x:tc.map(p=>p.budget),y:tc.map(p=>p.expected_relevant_cost),
      line:{color:"#38bdf8",width:2.5},marker:{size:7}
    }],{...LAYOUT,height:270,xaxis:{title:"Budget ($)",automargin:true},yaxis:{title:"Expected Relevant Cost ($)",automargin:true}},PLOT_CFG);
    Plotly.newPlot("fTradeFillChart",[{
      type:"scatter",mode:"lines+markers",name:"MILP Fill",x:tc.map(p=>p.budget),y:tc.map(p=>p.expected_fill_rate*100),
      line:{color:"#22c55e",width:2.5},marker:{size:7}
    }],{...LAYOUT,height:270,xaxis:{title:"Budget ($)",automargin:true},yaxis:{title:"Expected Fill Rate (%)",range:[0,105],automargin:true}},PLOT_CFG);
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
    th += `<tr><td>${MLAB[k]||k}</td><td>${STATUS_LAB[m.status]||m.status}</td><td>${fb}</td><td><strong>${fmt$(m.expected_relevant_cost)}</strong></td><td>${vsMilp}</td><td>${fmt$(m.budget_utilized)}</td><td>${fmt$(m.budget_unallocated)}</td><td>${fmtP(m.expected_fill_rate)}</td><td>${fmtN(m.expected_shortage_units)}</td><td>${m.skus_deferred_count??"—"}</td><td>${(m.binding_constraints||[]).join(", ")||"—"}</td><td>${m.mip_gap==null?"—":m.mip_gap}</td><td>${m.solve_time_sec}s</td></tr>`;
  });
  setTableHtml("fMethodTable", th + "</tbody>");

  let rh = "<thead><tr><th>SKU</th><th>Category</th><th>E[D_P]</th><th>Opening IP</th><th>Order Qty</th><th>Spend</th><th>E[Short]</th></tr></thead><tbody>";
  d.top_recommended_orders.forEach(r=>{rh += `<tr><td>${r.store_id}/${r.item_id}</td><td>${r.cat_id}</td><td>${r.expected_demand_p}</td><td>${r.opening_ip}</td><td><strong>${r.order_qty}</strong></td><td>${fmt$(r.spend)}</td><td>${r.expected_shortage}</td></tr>`;});
  setTableHtml("fRecTable", rh + "</tbody>");

  let dh = "<thead><tr><th>SKU</th><th>Category</th><th>E[D_P]</th><th>Opening IP</th><th>Order Qty</th><th>E[Short]</th></tr></thead><tbody>";
  d.top_deferred_skus.forEach(r=>{dh += `<tr><td>${r.store_id}/${r.item_id}</td><td>${r.cat_id}</td><td>${r.expected_demand_p}</td><td>${r.opening_ip}</td><td>0</td><td>${r.expected_shortage}</td></tr>`;});
  setTableHtml("fDefTable", dh + "</tbody>");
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
  await loadPresets();
  await loadSkus();
  await runOpt();
})();
</script>
</body>
</html>
"""
