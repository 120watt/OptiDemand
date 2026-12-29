import { Settings, CircleHelp, LifeBuoy } from "lucide-react";
import { NavLink, useLocation } from "react-router-dom";
import { useApp } from "../../app/AppContext";
import { pages } from "../../app/navigation";
import { useDiagnostics } from "../../hooks/useWorkspace";
import { Tooltip } from "../ui";
import { BrandLogo } from "./BrandLogo";
export function Sidebar({ mobile = false }: { mobile?: boolean }) {
  const { collapsed, setPanel } = useApp();
  const small = collapsed && !mobile;
  const params = new URLSearchParams(useLocation().search);
  for (const key of ["import", "target", "tab"]) params.delete(key);
  const search = params.toString();
  const { health, ready } = useDiagnostics();
  const status =
    health.error || ready.error
      ? "Unavailable"
      : !health.data || !ready.data
        ? "Checking"
        : health.data.status === "ok" && ready.data.status === "ready"
          ? "Connected"
          : "Degraded";
  return (
    <aside className={"sidebar " + (small ? "small" : "")}>
      <div className="brand">
        <BrandLogo />
        {!small && "OptiDemand"}
      </div>
      <nav aria-label="Main">
        {["Workspace", "Planning", "Operations"].map((group) => (
          <div key={group} className="nav-group">
            {!small && <h3>{group}</h3>}
            {pages
              .filter((p) => p.group === group)
              .map(({ label, path, icon: Icon }) => {
                const link = (
                  <NavLink
                    key={path}
                    end
                    to={{ pathname: path, search }}
                    aria-label={label}
                    onClick={() => setPanel(null)}
                  >
                    <Icon />
                    {!small && label}
                  </NavLink>
                );
                return small ? (
                  <Tooltip key={path} label={label}>
                    {link}
                  </Tooltip>
                ) : (
                  link
                );
              })}
          </div>
        ))}
      </nav>
      <div className="nav-bottom">
        {(
          [
            ["/faq", "FAQ & Fixes", LifeBuoy],
            ["/help", "Help", CircleHelp],
            ["/settings", "Settings", Settings],
          ] as const
        ).map(([toPath, label, Icon]) => {
          const link = (
            <NavLink
              key={toPath}
              to={{ pathname: toPath, search }}
              aria-label={label}
              onClick={() => setPanel(null)}
            >
              <Icon />
              {!small && label}
            </NavLink>
          );
          return small ? (
            <Tooltip key={toPath} label={label}>
              {link}
            </Tooltip>
          ) : (
            link
          );
        })}
        <Tooltip label={"API · " + status}>
          <button
            className="connection"
            aria-label={"API " + status}
            onClick={() => setPanel("settings")}
          >
            <span className={"dot " + status} />
            {!small && "API " + status}
          </button>
        </Tooltip>
      </div>
    </aside>
  );
}
