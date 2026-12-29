import {
  createContext,
  useContext,
  useState,
  useLayoutEffect,
  type ReactNode,
} from "react";
import { useSearchParams } from "react-router-dom";
export type Density = "comfortable" | "compact";
export type Theme = "light" | "dark";
type Panel = "settings" | "jobs" | "help" | "menu" | null;
export const TOUR_STORAGE_KEY = "optidemand.walkthrough.completed.v1";
function useSettings() {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      return localStorage.getItem("theme") === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const [density, setDensity] = useState<Density>(() => {
    try {
      return localStorage.getItem("density") === "compact"
        ? "compact"
        : "comfortable";
    } catch {
      return "comfortable";
    }
  });
  const [collapsed, setCollapsed] = useState(false);
  const [panel, setPanel] = useState<Panel>(null);
  const [jobId, setJobId] = useState("");
  const [tourOpen, setTourOpen] = useState<boolean>(() => {
    try {
      return localStorage.getItem(TOUR_STORAGE_KEY) !== "1";
    } catch {
      return false;
    }
  });
  function openTour() {
    setTourOpen(true);
  }
  function closeTour(markComplete = true) {
    setTourOpen(false);
    if (markComplete) {
      try {
        localStorage.setItem(TOUR_STORAGE_KEY, "1");
      } catch {
        // Ignore restricted browser storage errors.
      }
    }
  }
  function openJob(id = "") {
    setJobId(id);
    setPanel("jobs");
  }
  const [params, setParams] = useSearchParams();
  const dataset = params.get("dataset") || "";
  const version = dataset ? params.get("version") || "" : "";
  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.dataset.density = density;
    try {
      localStorage.setItem("theme", theme);
      localStorage.setItem("density", density);
    } catch {
      // Restricted browser storage must not crash app rendering.
    }
  }, [theme, density]);
  function select(id: string, v = "") {
    const next = new URLSearchParams(params);
    if (id !== dataset)
      for (const k of [
        "start_date",
        "end_date",
        "stores",
        "categories",
        "q",
        "store",
        "item",
        "model",
      ])
        next.delete(k);
    if (id) next.set("dataset", id);
    else next.delete("dataset");
    if (id && v) next.set("version", v);
    else next.delete("version");
    setParams(next);
  }
  return {
    theme,
    setTheme,
    density,
    setDensity,
    collapsed,
    setCollapsed,
    jobId,
    openJob,
    panel,
    setPanel,
    tourOpen,
    openTour,
    closeTour,
    dataset,
    version,
    select,
  };
}
const Context = createContext<ReturnType<typeof useSettings> | null>(null);
export function AppProvider({ children }: { children: ReactNode }) {
  return <Context.Provider value={useSettings()}>{children}</Context.Provider>;
}
export function useApp() {
  const value = useContext(Context);
  if (!value) throw Error("Missing AppProvider");
  return value;
}
