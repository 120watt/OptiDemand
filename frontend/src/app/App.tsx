import { Link, Outlet, useLocation } from "react-router-dom";
import { AlertTriangle } from "lucide-react";
import { AppProvider, useApp } from "./AppContext";
import { useMedia } from "../hooks/useMedia";
import { useDatasets } from "../hooks/useWorkspace";
import { Sidebar } from "../components/layout/Sidebar";
import { Topbar } from "../components/layout/Topbar";
import { SettingsDrawer } from "../components/layout/SettingsDrawer";
import { HelpDialog } from "../components/layout/HelpDialog";
import { WalkthroughTour } from "../components/layout/WalkthroughTour";
import { JobDrawer, JobMonitor } from "../features/jobs/Jobs";
import { Button, Drawer } from "../components/ui";
import { pages } from "./navigation";
const EXTRA_TITLES: Record<string, string> = {
  "/faq": "FAQ & Troubleshooting",
  "/help": "Help & Support",
  "/settings": "Settings & Diagnostics",
};
function Shell() {
  const mobile = useMedia("(max-width: 1023px)");
  const { panel, setPanel, dataset, select } = useApp();
  const datasets = useDatasets();
  const { pathname } = useLocation();
  const close = () => setPanel(null);
  const title =
    pages.find((p) => p.path === pathname)?.label ??
    EXTRA_TITLES[pathname] ??
    "Page Not Found";
  const missingDataset =
    !!dataset &&
    !datasets.isLoading &&
    !datasets.error &&
    !!datasets.data &&
    !datasets.data.items.some((d) => d.id === dataset);
  return (
    <div className="shell">
      {!mobile && <Sidebar />}
      <div className="workspace">
        <Topbar mobile={mobile} />
        <main className="stack">
          <h1>{title}</h1>
          {missingDataset && (
            <div className="callout-error row spread wrap" role="alert">
              <div className="row wrap" style={{ gap: 8 }}>
                <AlertTriangle size={16} />
                <span>
                  Dataset <code>{dataset}</code> was not found in your workspace
                  (it may have been deleted or the URL is outdated).
                </span>
              </div>
              <div className="row wrap" style={{ gap: 6 }}>
                <Button onClick={() => select("")}>Clear dataset</Button>
                <Link className="btn secondary" to="/datasets">
                  Open Datasets
                </Link>
              </div>
            </div>
          )}
          <Outlet />
        </main>
      </div>
      <Drawer
        side="left"
        title="Navigation"
        open={mobile && panel === "menu"}
        onClose={close}
      >
        <Sidebar mobile />
      </Drawer>
      <JobMonitor />
      <JobDrawer />
      <SettingsDrawer />
      <HelpDialog />
      <WalkthroughTour />
    </div>
  );
}
export function App() {
  return (
    <AppProvider>
      <Shell />
    </AppProvider>
  );
}
