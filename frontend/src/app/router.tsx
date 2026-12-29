import { lazy, Suspense } from "react";
import { createBrowserRouter, Navigate } from "react-router-dom";
import { App } from "./App";
import { Skeleton } from "../components/ui";

const Overview = lazy(() =>
  import("../features/overview/Overview").then((m) => ({
    default: m.Overview,
  })),
);
const Datasets = lazy(() =>
  import("../features/datasets/Datasets").then((m) => ({
    default: m.Datasets,
  })),
);
const Forecasting = lazy(() =>
  import("../features/forecasting/Forecasting").then((m) => ({
    default: m.Forecasting,
  })),
);
const InventoryPlanner = lazy(() =>
  import("../features/inventory/InventoryPlanner").then((m) => ({
    default: m.InventoryPlanner,
  })),
);
const RiskAnalysis = lazy(() =>
  import("../features/risk/RiskAnalysis").then((m) => ({
    default: m.RiskAnalysis,
  })),
);
const BudgetOptimizer = lazy(() =>
  import("../features/optimizer/BudgetOptimizer").then((m) => ({
    default: m.BudgetOptimizer,
  })),
);
const Jobs = lazy(() =>
  import("../features/jobs/Jobs").then((m) => ({ default: m.Jobs })),
);
const Benchmarks = lazy(() =>
  import("../features/benchmarks/Benchmarks").then((m) => ({
    default: m.Benchmarks,
  })),
);

function RouteSlot({ children }: { children: React.ReactNode }) {
  return <Suspense fallback={<Skeleton />}>{children}</Suspense>;
}

export const router = createBrowserRouter([
  {
    element: <App />,
    children: [
      { path: "/", element: <RouteSlot><Overview /></RouteSlot> },
      { path: "/datasets", element: <RouteSlot><Datasets /></RouteSlot> },
      { path: "/forecasting", element: <RouteSlot><Forecasting /></RouteSlot> },
      { path: "/inventory", element: <RouteSlot><InventoryPlanner /></RouteSlot> },
      { path: "/risk", element: <RouteSlot><RiskAnalysis /></RouteSlot> },
      { path: "/optimizer", element: <RouteSlot><BudgetOptimizer /></RouteSlot> },
      { path: "/jobs", element: <RouteSlot><Jobs /></RouteSlot> },
      { path: "/benchmarks", element: <RouteSlot><Benchmarks /></RouteSlot> },
      { path: "*", element: <Navigate replace to="/" /> },
    ],
  },
]);
