import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ChevronDown,
  Compass,
  ExternalLink,
  LifeBuoy,
  Search,
} from "lucide-react";
import { useApp } from "../../app/AppContext";
import { Badge, Button, Card, Input } from "../../components/ui";

type FaqItem = {
  id: string;
  issue: string;
  cause: string;
  steps: string[];
  action?: { label: string; to: string };
};

type FaqCategory = {
  id: string;
  title: string;
  items: FaqItem[];
};

const FAQ_CATEGORIES: FaqCategory[] = [
  {
    id: "datasets",
    title: "Datasets & Local Files",
    items: [
      {
        id: "local-missing",
        issue: "A local dataset shows 'File missing / moved' in the dropdown",
        cause: "The registered file was renamed, moved, or deleted outside OptiDemand.",
        steps: [
          "Open Datasets and scroll to Local & downloaded datasets.",
          "Inspect the exact file path shown under the red error banner.",
          "Move the file back to that path and click Re-check paths, OR click Remove and register the new path.",
        ],
        action: { label: "Open Datasets", to: "/datasets" },
      },
      {
        id: "row-cap",
        issue: "Upload or import fails with '>500,000 rows' or 'exceeds 50 MB'",
        cause: "The interactive single-node workspace enforces 500k rows and 50 MB to keep browser and RAM usage safe.",
        steps: [
          "Slice the CSV/Parquet by store, region, or recent date window (for example, store_item_2stores.csv or online_retail_50k.csv).",
          "Save the smaller file into data/external_test/ or upload it via the Import Wizard.",
          "Click Import into workspace.",
        ],
        action: { label: "Open Datasets", to: "/datasets" },
      },
      {
        id: "bad-dates",
        issue: "Import fails with invalid date / timestamp errors",
        cause: "Date strings are mixed, ambiguous, or outside 4-digit-year ISO / M/D/YYYY / D/M/YYYY formats.",
        steps: [
          "Check the error details for accepted_date_formats.",
          "Ensure timestamps use 4-digit years (e.g., 2024-01-15, 2024-01-15 14:30:00, or consistent 12/31/2023 09:00).",
          "Re-preview the file in the Import Wizard before confirming.",
        ],
        action: { label: "Open Import Wizard", to: "/datasets?import=1" },
      },
      {
        id: "dataset-not-found",
        issue: "Red banner says 'Dataset ... was not found in your workspace'",
        cause: "The URL contains an old, mistyped, or deleted ?dataset= identifier.",
        steps: [
          "Click Clear dataset in the red banner to reset the URL.",
          "Pick an active dataset from the top Dataset dropdown or import one from Local Files.",
        ],
        action: { label: "Open Datasets", to: "/datasets" },
      },
      {
        id: "neg-qty",
        issue: "Some rows are dropped during import (negative quantity or blanks)",
        cause: "Retail invoice files often contain returns (negative sales) or blank dates/SKU IDs.",
        steps: [
          "Review the Dataset Data Quality tab after import to see dropped-row counts.",
          "Missing calendar dates stay null (gaps) rather than silently becoming zero sales.",
          "Upload a cleaned new version if returns should be mapped separately.",
        ],
        action: { label: "Open Datasets", to: "/datasets" },
      },
    ],
  },
  {
    id: "forecasting",
    title: "Forecasting & Intervals",
    items: [
      {
        id: "no-p10-p90",
        issue: "P10–P90 uncertainty band is unavailable or stops early",
        cause: "Calibrated intervals exist only for direct-horizon trained days and never cover extrapolated tails.",
        steps: [
          "Shorten the requested horizon to match trained_horizon_days (e.g., 14 days).",
          "Ensure a model trained with residual calibration (e.g., XGBoost Tweedie) is selected.",
          "Retrain on Forecasting if you need longer direct-horizon intervals.",
        ],
        action: { label: "Open Forecasting", to: "/forecasting" },
      },
      {
        id: "legacy-409",
        issue: "Model list shows 'unverified_legacy' or API returns HTTP 409",
        cause: "Older pre-RC2 trained artifacts lack signed manifest SHA-256 verification.",
        steps: [
          "Fail-closed protection blocks serving unverified legacy models for planning decisions.",
          "Retrain your selected models on the Forecasting page to generate a fresh RC2 verified run.",
          "Use latest_only=false on the API only if auditing historical pre-RC2 metadata.",
        ],
        action: { label: "Open Forecasting", to: "/forecasting" },
      },
      {
        id: "matrix-too-large",
        issue: "XGBoost/LightGBM was skipped with 'skipped_matrix_too_large' while baselines succeeded",
        cause: "High SKU × day panels exceed the safe dense training matrix cap (12M cells / 768 MB).",
        steps: [
          "Use Seasonal Naive (7d), Moving Average (28d), or TSB baselines directly on very wide catalogs.",
          "Or filter/slice to top stores or recent days before training GBDT models.",
        ],
        action: { label: "Open Forecasting", to: "/forecasting" },
      },
      {
        id: "blank-gaps",
        issue: "Demand chart line has blank gaps instead of zeros",
        cause: "OptiDemand never conflates missing calendar dates with observed zero-demand days.",
        steps: [
          "Check Data Quality → Missing Calendar Date Gaps on your dataset.",
          "Toggle View as table under the chart to verify null vs 0 rows.",
        ],
        action: { label: "Open Overview", to: "/" },
      },
    ],
  },
  {
    id: "inventory",
    title: "Inventory Planner & Simulation",
    items: [
      {
        id: "outdated-exports",
        issue: "Results say 'Outdated' and Export CSV / JSON buttons are disabled",
        cause: "You modified a business parameter after running the calculation.",
        steps: [
          "Click Calculate / Run Simulation / Run Optimization to recompute using your new inputs.",
          "Once fresh results load, all export buttons re-enable automatically.",
        ],
        action: { label: "Open Inventory Planner", to: "/inventory" },
      },
      {
        id: "ma28-fallback",
        issue: "Simulation displays 'Moving Average (28d, causal)' instead of XGBoost/LightGBM",
        cause: "No matching verified GBDT out-of-fold predictions exist for the requested evaluation window.",
        steps: [
          "Check the fallback reason note shown beneath the simulation summary.",
          "Train XGBoost Tweedie with a matching validation_days window on Forecasting, or enable Strict mode to reject fallbacks.",
        ],
        action: { label: "Open Inventory Planner", to: "/inventory" },
      },
      {
        id: "cap-clamp",
        issue: "Recommended order quantity dropped sharply (e.g., to 0 or 20 units)",
        cause: "Storage cap minus opening stock (or MOQ / case-pack rounding) clamped the target order.",
        steps: [
          "Expand Step-by-step calculation math in the SKU Planner card.",
          "Verify Opening stock, Storage cap, MOQ, and Case pack values.",
        ],
        action: { label: "Open Inventory Planner", to: "/inventory" },
      },
    ],
  },
  {
    id: "optimizer",
    title: "Budget Optimizer (MILP)",
    items: [
      {
        id: "milp-infeasible",
        issue: "Optimizer reports 'No actionable order plan — infeasible' and blocks order CSV",
        cause: "Budget, warehouse capacity, opening stock, MOQ/case pack, and minimum fill rate cannot all be satisfied simultaneously.",
        steps: [
          "Read the red diagnostics card: check Min budget for requested fill, Max attainable fill rate, and Violated constraints.",
          "Lower Min fill rate (%), raise Budget ($), or relax Total capacity.",
          "Use Download Diagnostic CSV only for debugging — never for placing orders.",
        ],
        action: { label: "Open Budget Optimizer", to: "/optimizer" },
      },
      {
        id: "fill-unit",
        issue: "Entered 0.95 for Min fill rate and got almost zero enforcement",
        cause: "Min fill rate uses percentage units (0–100), not a decimal fraction.",
        steps: [
          "Enter 95 for a 95% portfolio fill rate target (0.95 means 0.95%).",
          "Re-run optimization to verify binding constraints and slack.",
        ],
        action: { label: "Open Budget Optimizer", to: "/optimizer" },
      },
      {
        id: "zero-order-ok",
        issue: "Budget $0 still says 'Feasible plan verified'",
        cause: "Ordering 0 units is a mathematically valid feasible plan when no minimum fill constraint is active.",
        steps: [
          "Add a Min fill rate (%) target (e.g., 90%) if you want the solver to require stock coverage.",
          "Compare Expected relevant cost against the Moderate or Generous presets.",
        ],
        action: { label: "Open Budget Optimizer", to: "/optimizer" },
      },
      {
        id: "unconstrained-vs-constrained",
        issue: "Unconstrained reference shows different violated vs relaxed constraints",
        cause: "Solving without limits ignores budget/capacity/fill caps; some limits may still happen to be met naturally.",
        steps: [
          "Check Violated constraints for limits the unconstrained optimum actually broke.",
          "Check Structurally relaxed (met) for limits that were ignored during solving yet satisfied anyway.",
        ],
        action: { label: "Open Budget Optimizer", to: "/optimizer" },
      },
    ],
  },
  {
    id: "risk-benchmarks",
    title: "Risk Analysis & M5 Benchmarks",
    items: [
      {
        id: "naive-p90-dash",
        issue: "'Naive Sum of Daily P90' shows '—' in Fold 4 Calibration table",
        cause: "That historical Phase 6B reference did not store P10–P90 width, Winkler score, or downstream (R,s,S)+EOQ cost.",
        steps: [
          "OptiDemand displays '—' instead of fabricating $0.00 or 0.00% values.",
          "Compare P90 coverage and Mean P90 on the chart for that reference row.",
        ],
        action: { label: "Open Benchmarks", to: "/benchmarks" },
      },
      {
        id: "rc2-c34",
        issue: "Why are two sets of M5 numbers shown (Frozen Phase 6 vs RC2-C34)?",
        cause: "Frozen Phase 6 M5 scripts indexed weekly forecasts 7 days early (timing defect, not future leakage).",
        steps: [
          "Frozen Phase 6 artifacts are preserved unchanged for auditability.",
          "Separately versioned RC2-C34 recomputations fix the (t+1)//7 slicing and show corrected 10-store & 3-store Shapley results.",
          "Remember: M5 research benchmarks never predict performance on your uploaded files.",
        ],
        action: { label: "Open Benchmarks", to: "/benchmarks" },
      },
    ],
  },
  {
    id: "system",
    title: "API, Jobs & Navigation",
    items: [
      {
        id: "api-unavailable",
        issue: "Sidebar shows 'API Unavailable' or requests return 401/403",
        cause: "FastAPI on port 8000 is stopped, on a different URL, or requires an X-API-Key header.",
        steps: [
          "Check that Start-OptiDemand.cmd (or uvicorn on 127.0.0.1:8000) is running.",
          "Open Settings to verify API Base URL (/api/v1) and optional X-API-Key.",
          "Inspect /health and /ready diagnostics on the Settings page.",
        ],
        action: { label: "Open Settings", to: "/settings" },
      },
      {
        id: "job-waiting",
        issue: "Background job stays in 'waiting_resources' or 'queued'",
        cause: "Worker admission checks free RAM and disk headroom before launching heavy ML jobs.",
        steps: [
          "Open Jobs & Experiments to view RAM/disk details and logs.",
          "Close heavy applications to free RAM, or cancel unneeded queued jobs.",
        ],
        action: { label: "Open Jobs", to: "/jobs" },
      },
      {
        id: "replay-tour",
        issue: "How do I replay the first-time guided walkthrough?",
        cause: "The tour auto-opens once per browser and saves completion in localStorage.",
        steps: [
          "Click the Compass (Guided tour) icon in the top bar anytime, or use the button below.",
        ],
      },
    ],
  },
];

export function FaqPage() {
  const { openTour } = useApp();
  const [query, setQuery] = useState("");
  const [activeCat, setActiveCat] = useState("all");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return FAQ_CATEGORIES.filter(
      (cat) => activeCat === "all" || cat.id === activeCat,
    )
      .map((cat) => ({
        ...cat,
        items: cat.items.filter(
          (item) =>
            !q ||
            item.issue.toLowerCase().includes(q) ||
            item.cause.toLowerCase().includes(q) ||
            item.steps.some((s) => s.toLowerCase().includes(q)),
        ),
      }))
      .filter((cat) => cat.items.length > 0);
  }, [query, activeCat]);

  const totalMatches = filtered.reduce((sum, c) => sum + c.items.length, 0);

  return (
    <div className="stack">
      <div className="faq-hero">
        <div className="row spread wrap">
          <div>
            <h2 style={{ margin: 0 }}>How can we help?</h2>
            <small>
              Pick a feature area or search an error message. Expand any issue
              for the root cause, numbered fix steps, and a direct link.
            </small>
          </div>
          <div className="row wrap">
            <Button onClick={openTour}>
              <Compass size={14} />
              Replay tour
            </Button>
            <Link className="btn" to="/help">
              <LifeBuoy size={14} />
              Contact / Report issue
            </Link>
          </div>
        </div>
        <div className="row" style={{ gap: 8 }}>
          <Search size={16} aria-hidden="true" />
          <Input
            className="faq-search-input"
            aria-label="Search FAQ issues"
            placeholder="Search issues (e.g. missing path, 500k, infeasible, P10, legacy, 409)…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="faq-cats" role="tablist" aria-label="Feature categories">
          <Button
            variant={activeCat === "all" ? "primary" : "secondary"}
            onClick={() => setActiveCat("all")}
          >
            All ({FAQ_CATEGORIES.reduce((s, c) => s + c.items.length, 0)})
          </Button>
          {FAQ_CATEGORIES.map((cat) => (
            <Button
              key={cat.id}
              variant={activeCat === cat.id ? "primary" : "secondary"}
              onClick={() => setActiveCat(cat.id)}
            >
              {cat.title} ({cat.items.length})
            </Button>
          ))}
        </div>
      </div>

      {filtered.length ? (
        filtered.map((cat) => (
          <Card key={cat.id} className="faq-cat-card">
            <div className="row spread wrap">
              <h2 style={{ margin: 0 }}>{cat.title}</h2>
              <Badge tone="info">
                {cat.items.length}{" "}
                {cat.items.length === 1 ? "issue" : "issues"}
              </Badge>
            </div>
            {cat.items.map((item) => (
              <details key={item.id} className="faq-issue">
                <summary>
                  <span>{item.issue}</span>
                  <ChevronDown size={16} aria-hidden="true" />
                </summary>
                <div className="faq-body">
                  <p className="faq-cause">
                    <strong>Cause:</strong> {item.cause}
                  </p>
                  <div>
                    <strong>Fix:</strong>
                    <ol className="faq-steps">
                      {item.steps.map((step) => (
                        <li key={step}>{step}</li>
                      ))}
                    </ol>
                  </div>
                  <div className="row wrap">
                    {item.action ? (
                      <Link className="btn secondary" to={item.action.to}>
                        <ExternalLink size={14} />
                        {item.action.label}
                      </Link>
                    ) : (
                      <Button variant="secondary" onClick={openTour}>
                        <Compass size={14} />
                        Replay guided walkthrough
                      </Button>
                    )}
                  </div>
                </div>
              </details>
            ))}
          </Card>
        ))
      ) : (
        <Card className="stack">
          <strong>No matching issues found for "{query}".</strong>
          <small>
            Try a shorter keyword, or{" "}
            <Link to="/help">report this issue directly</Link>.
          </small>
        </Card>
      )}

      {query && totalMatches > 0 && (
        <small>
          Showing {totalMatches} matching{" "}
          {totalMatches === 1 ? "issue" : "issues"}.
        </small>
      )}
    </div>
  );
}
