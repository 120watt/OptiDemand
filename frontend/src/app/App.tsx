import { Outlet, useLocation } from "react-router-dom";
import { AppProvider, useApp } from "./AppContext";
import { useMedia } from "../hooks/useMedia";
import { Sidebar } from "../components/layout/Sidebar";
import { Topbar } from "../components/layout/Topbar";
import { SettingsDrawer } from "../components/layout/SettingsDrawer";
import { HelpDialog } from "../components/layout/HelpDialog";
import { JobDrawer, JobMonitor } from "../features/jobs/Jobs";
import { Drawer } from "../components/ui";
import { pages } from "./navigation";
function Shell() {
  const mobile = useMedia("(max-width: 1023px)");
  const { panel, setPanel } = useApp();
  const { pathname } = useLocation();
  const close = () => setPanel(null);
  return (
    <div className="shell">
      {!mobile && <Sidebar />}
      <div className="workspace">
        <Topbar mobile={mobile} />
        <main className="stack">
          <h1>{pages.find((p) => p.path === pathname)?.label}</h1>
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
