import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  Compass,
  ExternalLink,
  Mail,
  MessageSquareWarning,
  Settings,
} from "lucide-react";
import { useApp } from "../../app/AppContext";
import { Badge, Button, Card, Input, Select } from "../../components/ui";

const FALLBACK_EMAIL = "devsrivastava54@gmail.com";
const GITHUB_PROFILE_URL = "https://github.com/120watt";

export function HelpPage() {
  const { openTour, dataset, version } = useApp();
  const { pathname } = useLocation();
  const envEmail = (
    import.meta.env.VITE_SUPPORT_EMAIL as string | undefined
  )?.trim();
  const supportEmail = envEmail || FALLBACK_EMAIL;
  const usingEnvOverride = Boolean(envEmail);

  const [feature, setFeature] = useState("Datasets & Local Files");
  const [title, setTitle] = useState("");
  const [details, setDetails] = useState("");

  const mailBody = [
    `Feature area: ${feature}`,
    `Current page: ${pathname}`,
    `Active dataset: ${dataset || "(none)"}${version ? ` v${version}` : ""}`,
    "",
    "What happened / steps to reproduce:",
    details || "(Describe the issue here)",
  ].join("\n");

  const mailtoHref = `mailto:${encodeURIComponent(supportEmail)}?subject=${encodeURIComponent(
    `[OptiDemand Issue] ${title.trim() || feature}`,
  )}&body=${encodeURIComponent(mailBody)}`;

  return (
    <div className="stack">
      <Card className="stack">
        <div className="row spread wrap">
          <div>
            <h2 style={{ margin: 0 }}>Help &amp; Support</h2>
            <small>
              Start the guided walkthrough, search categorized fixes, or send an
              issue report directly to the maintainer.
            </small>
          </div>
          <div className="row wrap">
            <Button variant="primary" onClick={openTour}>
              <Compass size={14} />
              Start guided tour
            </Button>
            <Link className="btn" to="/faq">
              Open FAQ &amp; Fixes
            </Link>
          </div>
        </div>
      </Card>

      <div className="help-grid">
        <Card className="stack">
          <div className="row spread wrap">
            <h2 className="row" style={{ gap: 8, margin: 0 }}>
              <Mail size={18} />
              Report an issue
            </h2>
            {usingEnvOverride && (
              <Badge tone="info">Configured via VITE_SUPPORT_EMAIL</Badge>
            )}
          </div>
          <small>
            Maintainer email:{" "}
            <a href={`mailto:${encodeURIComponent(supportEmail)}`}>
              {supportEmail}
            </a>{" "}
            · GitHub:{" "}
            <a href={GITHUB_PROFILE_URL} target="_blank" rel="noreferrer">
              github.com/120watt
            </a>
          </small>
          <div className="stack" style={{ gap: 10 }}>
            <label htmlFor="help-feature">
              Feature area
              <Select
                id="help-feature"
                value={feature}
                onChange={(e) => setFeature(e.target.value)}
              >
                <option>Datasets &amp; Local Files</option>
                <option>Overview Dashboard</option>
                <option>Forecasting &amp; Intervals</option>
                <option>Inventory Planner &amp; Simulation</option>
                <option>Monte Carlo Risk Analysis</option>
                <option>Budget Optimizer (MILP)</option>
                <option>Jobs &amp; Experiments</option>
                <option>Benchmarks</option>
                <option>UI / Theme / Mobile</option>
              </Select>
            </label>
            <label htmlFor="help-title">
              Short issue title
              <Input
                id="help-title"
                placeholder="e.g. Local CSV path missing after rename"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
              />
            </label>
            <label htmlFor="help-details">
              Steps to reproduce &amp; error message
              <textarea
                id="help-details"
                className="support-textarea"
                placeholder="Include the exact message, dataset name, and what you clicked."
                value={details}
                onChange={(e) => setDetails(e.target.value)}
              />
            </label>
            <div className="row wrap">
              <a className="btn primary" href={mailtoHref}>
                <Mail size={14} />
                Open email draft
              </a>
              <a
                className="btn secondary"
                href={GITHUB_PROFILE_URL}
                target="_blank"
                rel="noreferrer"
              >
                <ExternalLink size={14} />
                GitHub Profile
              </a>
              <a
                className="btn secondary"
                href="https://github.com/120watt/OptiDemand/issues"
                target="_blank"
                rel="noreferrer"
              >
                <MessageSquareWarning size={14} />
                GitHub Issues
              </a>
            </div>
          </div>
        </Card>

        <Card className="stack">
          <h2 style={{ margin: 0 }}>Quick references</h2>
          <ul className="tour-bullets">
            <li>
              <strong>Keyboard shortcuts:</strong> Tab to move, Enter to
              activate, Escape to close dialogs/tour, Shift-click headings for
              multi-column sorting.
            </li>
            <li>
              <strong>Data honesty:</strong> Missing calendar dates appear as
              gaps (null), distinct from observed zero sales.
            </li>
            <li>
              <strong>Benchmark isolation:</strong> Official M5 research tables
              never describe uploaded custom datasets.
            </li>
            <li>
              <strong>Stale results:</strong> Changing any input flags results
              as Outdated and disables CSV/JSON exports until recalculated.
            </li>
          </ul>
          <div className="row wrap">
            <a
              className="btn secondary"
              href="http://127.0.0.1:8000/docs"
              target="_blank"
              rel="noreferrer"
              title="Available when running native Windows mode on port 8000 (Docker Compose keeps /docs internal by default)."
            >
              <ExternalLink size={14} />
              Native API docs (:8000)
            </a>
            <Link className="btn secondary" to="/settings">
              <Settings size={14} />
              Connection &amp; Diagnostics
            </Link>
          </div>
        </Card>
      </div>
    </div>
  );
}
