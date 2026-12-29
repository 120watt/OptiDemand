import { Menu, PanelLeft, Settings, Activity, Compass } from "lucide-react";
import { useLocation, useNavigate } from "react-router-dom";
import { useApp } from "../../app/AppContext";
import { pages } from "../../app/navigation";
import {
  useDatasets,
  useLocalDatasets,
  useVersions,
  useActiveJobs,
} from "../../hooks/useWorkspace";
import { Button, Select } from "../ui";
import { ThemeToggle } from "./ThemeToggle";

const EXTRA_CRUMBS: Record<string, { group: string; label: string }> = {
  "/faq": { group: "Support", label: "FAQ & Fixes" },
  "/help": { group: "Support", label: "Help" },
  "/settings": { group: "Support", label: "Settings" },
};
const LOCAL_STATUS_TAG: Record<string, string> = {
  ready: "[Local · Ready]",
  missing: "[Missing!]",
  too_large: "[>500k cap]",
  invalid_format: "[Invalid]",
  unreadable: "[Unreadable]",
};

export function Topbar({ mobile }: { mobile: boolean }) {
  const {
    collapsed,
    setCollapsed,
    dataset,
    version,
    select,
    openJob,
    openTour,
    setPanel,
  } = useApp();
  const navigate = useNavigate();
  const datasets = useDatasets(),
    localDatasets = useLocalDatasets(),
    knownDataset =
      !!dataset &&
      (!datasets.data || datasets.data.items.some((d) => d.id === dataset)),
    versions = useVersions(knownDataset ? dataset : "");
  const { count } = useActiveJobs();
  const { pathname } = useLocation();
  const page =
    pages.find((p) => p.path === pathname) ??
    EXTRA_CRUMBS[pathname] ?? { group: "Navigation", label: "Not Found" };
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
            onChange={(e) => {
              const val = e.target.value;
              if (val.startsWith("local:")) {
                const lid = val.slice("local:".length);
                navigate(`/datasets?local=${encodeURIComponent(lid)}`);
                return;
              }
              select(val);
            }}
          >
            <option value="">
              {datasets.error ? "Unavailable" : "Select dataset"}
            </option>
            {dataset && !datasets.data?.items.some((d) => d.id === dataset) && (
              <option value={dataset}>{dataset} [Not found]</option>
            )}
            {!!datasets.data?.items.length && (
              <optgroup label="Managed Datasets">
                {datasets.data.items.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </optgroup>
            )}
            {!!localDatasets.data?.items.length && (
              <optgroup label="Local Files (data/external_test/)">
                {localDatasets.data.items.map((item) => (
                  <option key={item.id} value={`local:${item.id}`}>
                    {item.name} {LOCAL_STATUS_TAG[item.status] ?? `[${item.status}]`}
                  </option>
                ))}
              </optgroup>
            )}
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
      <Button
        variant="ghost"
        aria-label="Start guided walkthrough"
        title="Guided walkthrough"
        onClick={openTour}
      >
        <Compass />
      </Button>
      <ThemeToggle />
      <Button
        variant="ghost"
        aria-label="Open settings"
        onClick={() => navigate("/settings")}
      >
        <Settings />
      </Button>
    </header>
  );
}
