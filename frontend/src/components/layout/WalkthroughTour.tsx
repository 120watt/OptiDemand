import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Compass,
  ExternalLink,
  X,
} from "lucide-react";
import { useApp } from "../../app/AppContext";
import { Badge, Button } from "../ui";

type TourStep = {
  title: string;
  badge: string;
  path?: string;
  summary: string;
  bullets: string[];
};

export const TOUR_STEPS: TourStep[] = [
  {
    title: "Welcome to OptiDemand",
    badge: "Start Here",
    path: "/",
    summary:
      "OptiDemand turns historical store-SKU sales data into calibrated demand forecasts, risk-aware stock recommendations, and budget-constrained purchase plans — all running locally on your machine.",
    bullets: [
      "Light & dark theme toggle in the top bar.",
      "Every result tracks the exact inputs used and marks itself Outdated when parameters change.",
      "Official M5 research benchmarks stay strictly isolated from your own uploaded datasets.",
    ],
  },
  {
    title: "Dataset Switcher & Local File Discovery",
    badge: "Top Bar",
    path: "/datasets",
    summary:
      "Pick any imported dataset or inspect downloaded local files directly from the top Dataset dropdown.",
    bullets: [
      "Managed Datasets: already validated and stored as versioned Parquet inside OptiDemand.",
      "Local Files: auto-discovers CSV/Parquet files in data/external_test/ plus custom paths you add.",
      "Live path checker flags missing, moved, renamed, or oversized (>500k rows) files immediately.",
    ],
  },
  {
    title: "Overview Dashboard",
    badge: "Workspace",
    path: "/",
    summary:
      "Check volume KPIs, demand history, store/category filters, and missing-calendar-gap vs zero-sales counts at a glance.",
    bullets: [
      "Filter by date range, store, category, or SKU search — filters persist in the URL.",
      "Observed zero sales are distinct from missing calendar dates (shown as chart gaps).",
      "Toggle View as table on charts to inspect or export exact raw series values.",
    ],
  },
  {
    title: "Datasets & Import Wizard",
    badge: "Workspace",
    path: "/datasets",
    summary:
      "Import CSV/Parquet files with automatic column detection, timestamp validation, versioning, and 1-click local imports.",
    bullets: [
      "Add custom absolute file paths and click Re-check paths anytime a file moves.",
      "Upload a new version to compare row counts, schema, and data quality side-by-side.",
      "Full datasets can require substantial RAM. Review the size and estimated memory before importing.",
    ],
  },
  {
    title: "Forecasting & Uncertainty Intervals",
    badge: "Planning",
    path: "/forecasting",
    summary:
      "Train and compare Seasonal Naive, Moving Average, Croston/SBA, TSB, LightGBM, and XGBoost Tweedie models chronologically.",
    bullets: [
      "Select a Primary model, Compare with another model, or view all compatible forecasts.",
      "P10–P90 bands appear only for calibrated direct-horizon days — never fabricated over tails.",
      "Feature importance & per-SKU TreeSHAP explain why LightGBM or XGBoost raised or lowered demand.",
    ],
  },
  {
    title: "Inventory Planner & Simulation",
    badge: "Planning",
    path: "/inventory",
    summary:
      "Convert forecasts into actionable order quantities respecting lead time, review period, MOQ, case pack, and storage caps.",
    bullets: [
      "Switch between Single-SKU Planner and chronological Policy Simulation.",
      "Fallback simulations relabel themselves honestly (e.g., Moving Average 28d causal).",
      "Exports disable automatically whenever inputs change until you recalculate.",
    ],
  },
  {
    title: "Monte Carlo Risk Analysis",
    badge: "Planning",
    path: "/risk",
    summary:
      "Stress-test stockout risk, fill rate, and lead-time demand distributions under Demand Shock and Cost Shock presets.",
    bullets: [
      "Compare two scenarios side-by-side using common random numbers.",
      "Inspect exact P50/P90/P95 tail outcomes before committing working capital.",
    ],
  },
  {
    title: "Budget Optimizer (HiGHS MILP)",
    badge: "Planning",
    path: "/optimizer",
    summary:
      "Allocate limited procurement budget across SKUs subject to capacity, MOQ, case pack, and optional minimum fill rate.",
    bullets: [
      "Min fill rate expects percentage 0–100 (enter 95, not 0.95).",
      "Infeasible constraints block actionable CSV exports and show min required budget & violations.",
      "Unconstrained reference is shown separately and clearly flags violated vs met limits.",
    ],
  },
  {
    title: "Jobs, Benchmarks, FAQ & Help",
    badge: "Operations",
    path: "/faq",
    summary:
      "Track background runs, review read-only M5 research evidence, and find step-by-step troubleshooting fixes anytime.",
    bullets: [
      "Jobs & Experiments tracks live progress, SSE updates, cancellation, and logs.",
      "Benchmarks displays frozen M5 holdout results plus RC2-C34 timing-corrected recomputations.",
      "Open FAQ & Fixes from the sidebar for categorized troubleshooting, or replay this tour from the top bar.",
    ],
  },
];

export function WalkthroughTour() {
  const { tourOpen, closeTour } = useApp();
  const navigate = useNavigate();
  const [stepIdx, setStepIdx] = useState(0);

  useEffect(() => {
    if (tourOpen) setStepIdx(0);
  }, [tourOpen]);

  useEffect(() => {
    if (!tourOpen) return;
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        closeTour(true);
      } else if (e.key === "ArrowRight") {
        setStepIdx((i) => Math.min(TOUR_STEPS.length - 1, i + 1));
      } else if (e.key === "ArrowLeft") {
        setStepIdx((i) => Math.max(0, i - 1));
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tourOpen, closeTour]);

  if (!tourOpen) return null;

  const step = TOUR_STEPS[stepIdx];
  const isFirst = stepIdx === 0;
  const isLast = stepIdx === TOUR_STEPS.length - 1;
  const pct = ((stepIdx + 1) / TOUR_STEPS.length) * 100;

  return (
    <div
      className="tour-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="tour-step-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) closeTour(true);
      }}
    >
      <div className="tour-modal">
        <div className="row spread wrap">
          <div className="row" style={{ gap: 8 }}>
            <Compass size={18} />
            <Badge tone="info">{step.badge}</Badge>
            <small>
              Step {stepIdx + 1} of {TOUR_STEPS.length}
            </small>
          </div>
          <Button
            variant="ghost"
            aria-label="Close guided tour"
            onClick={() => closeTour(true)}
          >
            <X size={16} />
          </Button>
        </div>

        <div className="tour-progress" aria-hidden="true">
          <div style={{ width: `${pct}%` }} />
        </div>

        <div className="stack" style={{ gap: 8 }}>
          <h2 id="tour-step-title" style={{ margin: 0 }}>
            {step.title}
          </h2>
          <p style={{ margin: 0 }}>{step.summary}</p>
          <ul className="tour-bullets">
            {step.bullets.map((b) => (
              <li key={b}>{b}</li>
            ))}
          </ul>
        </div>

        <div className="row spread wrap" style={{ paddingTop: 6 }}>
          <div className="row wrap" style={{ gap: 6 }}>
            <Button variant="ghost" onClick={() => closeTour(true)}>
              Skip tour
            </Button>
            {step.path && (
              <Button
                variant="secondary"
                onClick={() => {
                  navigate(step.path!);
                  closeTour(true);
                }}
              >
                <ExternalLink size={14} />
                Open page
              </Button>
            )}
          </div>
          <div className="row wrap" style={{ gap: 6 }}>
            <Button
              disabled={isFirst}
              onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
            >
              <ArrowLeft size={14} />
              Back
            </Button>
            {isLast ? (
              <Button variant="primary" onClick={() => closeTour(true)}>
                <Check size={14} />
                Finish
              </Button>
            ) : (
              <Button
                variant="primary"
                onClick={() =>
                  setStepIdx((i) => Math.min(TOUR_STEPS.length - 1, i + 1))
                }
              >
                Next
                <ArrowRight size={14} />
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
