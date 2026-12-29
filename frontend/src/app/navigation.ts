import {
  LayoutDashboard,
  Database,
  ChartSpline,
  Boxes,
  ShieldCheck,
  SlidersHorizontal,
  FlaskConical,
  ChartColumn,
} from "lucide-react";
export const pages = [
  { path: "/", label: "Overview", group: "Workspace", icon: LayoutDashboard },
  { path: "/datasets", label: "Datasets", group: "Workspace", icon: Database },
  {
    path: "/forecasting",
    label: "Forecasting",
    group: "Planning",
    icon: ChartSpline,
  },
  {
    path: "/inventory",
    label: "Inventory Planner",
    group: "Planning",
    icon: Boxes,
  },
  {
    path: "/risk",
    label: "Risk Analysis",
    group: "Planning",
    icon: ShieldCheck,
  },
  {
    path: "/optimizer",
    label: "Budget Optimizer",
    group: "Planning",
    icon: SlidersHorizontal,
  },
  {
    path: "/jobs",
    label: "Jobs & Experiments",
    group: "Operations",
    icon: FlaskConical,
  },
  {
    path: "/benchmarks",
    label: "Benchmarks",
    group: "Operations",
    icon: ChartColumn,
  },
];
