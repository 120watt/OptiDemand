import { Link, useLocation } from "react-router-dom";
import { Compass, Database, Home, LifeBuoy } from "lucide-react";
import { Card } from "../../components/ui";

export function NotFoundPage() {
  const { pathname } = useLocation();
  return (
    <Card className="notfound-card">
      <div style={{ fontSize: 42, fontWeight: 700, color: "var(--primary)" }}>
        404
      </div>
      <h2 style={{ margin: 0 }}>Page not found</h2>
      <p style={{ margin: 0, color: "var(--text-secondary)" }}>
        No workspace route matches <code>{pathname}</code>. Use one of the links
        below to return safely.
      </p>
      <div className="row wrap" style={{ justifyContent: "center" }}>
        <Link className="btn primary" to="/">
          <Home size={14} />
          Overview
        </Link>
        <Link className="btn secondary" to="/datasets">
          <Database size={14} />
          Datasets
        </Link>
        <Link className="btn secondary" to="/faq">
          <Compass size={14} />
          FAQ &amp; Fixes
        </Link>
        <Link className="btn secondary" to="/help">
          <LifeBuoy size={14} />
          Help
        </Link>
      </div>
    </Card>
  );
}
