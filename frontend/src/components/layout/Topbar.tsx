import { Menu, PanelLeft, Settings, Activity } from "lucide-react";
import { useLocation } from "react-router-dom";
import { useApp } from "../../app/AppContext";
import { pages } from "../../app/navigation";
import {
  useDatasets,
  useVersions,
  useActiveJobs,
} from "../../hooks/useWorkspace";
import { Button, Select } from "../ui";
import { ThemeToggle } from "./ThemeToggle";
export function Topbar({ mobile }: { mobile: boolean }) {
  const {
    collapsed,
    setCollapsed,
    dataset,
    version,
    select,
    openJob,
    setPanel,
  } = useApp();
  const datasets = useDatasets(),
    versions = useVersions(dataset);
  const { count } = useActiveJobs();
  const { pathname } = useLocation();
  const page = pages.find((p) => p.path === pathname) ?? pages[0];
  return (
    <header className="topbar">
      <Button
        variant="ghost"
        aria-label={
          mobile
            ? "Open navigation"
            : collapsed
              ? "Expand sidebar"
              : "Collapse sidebar"
        }
        onClick={() => (mobile ? setPanel("menu") : setCollapsed(!collapsed))}
      >
        {mobile ? <Menu /> : <PanelLeft />}
      </Button>
      <div className="crumb">
        <small>{page.group}</small>
        <strong>{page.label}</strong>
      </div>
      <div className="selectors">
        <label>
          Dataset
          <Select
            aria-label="Dataset"
            value={dataset}
            onChange={(e) => select(e.target.value)}
          >
            <option value="">
              {datasets.error ? "Unavailable" : "Select dataset"}
            </option>
            {dataset && !datasets.data?.items.some((d) => d.id === dataset) && (
              <option value={dataset}>{dataset}</option>
            )}
            {datasets.data?.items.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </Select>
        </label>
        <label>
          Version
          <Select
            aria-label="Version"
            disabled={!dataset}
            value={version}
            onChange={(e) => select(dataset, e.target.value)}
          >
            <option value="">
              {versions.error ? "Unavailable" : "Latest"}
            </option>
            {version &&
              !versions.data?.some((d) => String(d.version) === version) && (
                <option value={version}>v{version} ?</option>
              )}
            {versions.data?.map((d) => (
              <option key={d.id} value={d.version}>
                v{d.version}
              </option>
            ))}
          </Select>
        </label>
      </div>
      <Button
        className="jobs-pill"
        aria-label={"Active jobs " + (count ?? "unknown")}
        onClick={() => openJob()}
      >
        <Activity />
        {count ?? "—"}
        <span>active</span>
      </Button>
      <ThemeToggle />
      <Button
        variant="ghost"
        aria-label="Open settings"
        onClick={() => setPanel("settings")}
      >
        <Settings />
      </Button>
    </header>
  );
}
