import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useApp, type Theme, type Density } from "../../app/AppContext";
import { useDiagnostics } from "../../hooks/useWorkspace";
import { getApiBase, getApiKey, setConnection } from "../../api/client";
import { formatUploadLimits } from "../../lib/format";
import { Facts } from "../../components/feedback/Records";
import {
  Button,
  Card,
  ErrorState,
  Input,
  Select,
  Skeleton,
} from "../../components/ui";

export function SettingsPage() {
  const { theme, setTheme, density, setDensity, openTour } = useApp();
  const query = useQueryClient();
  const [base, setBase] = useState(getApiBase);
  const [key, setKey] = useState(getApiKey);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  const diagnostics = useDiagnostics();

  return (
    <div className="stack">
      <div className="help-grid">
        <Card className="stack">
          <h2 style={{ margin: 0 }}>API Connection</h2>
          <form
            className="stack"
            onSubmit={(e) => {
              e.preventDefault();
              try {
                setConnection(base, key);
                setError("");
                setSaved(true);
                void query.resetQueries();
              } catch (err) {
                setSaved(false);
                setError(String(err));
              }
            }}
          >
            <label htmlFor="settings-api-base">
              API base URL
              <Input
                id="settings-api-base"
                value={base}
                placeholder="/api/v1"
                onChange={(e) => {
                  setBase(e.target.value);
                  setKey("");
                  setSaved(false);
                }}
              />
            </label>
            <label htmlFor="settings-api-key">
              X-API-Key (optional)
              <Input
                id="settings-api-key"
                autoComplete="off"
                type="password"
                value={key}
                onChange={(e) => {
                  setKey(e.target.value);
                  setSaved(false);
                }}
              />
            </label>
            <small>
              Keys clear automatically when the tab closes. Only enter keys for
              trusted local or private servers.
            </small>
            {error && <p role="alert">{error}</p>}
            {saved && (
              <div className="callout-ok" role="status">
                Connection updated and live diagnostics refreshed.
              </div>
            )}
            <Button variant="primary" type="submit">
              Apply connection
            </Button>
          </form>
        </Card>

        <Card className="stack">
          <h2 style={{ margin: 0 }}>Appearance &amp; Onboarding</h2>
          <div className="form-grid">
            <label htmlFor="settings-theme">
              Theme
              <Select
                id="settings-theme"
                value={theme}
                onChange={(e) => setTheme(e.target.value as Theme)}
              >
                <option value="light">Light</option>
                <option value="dark">Dark</option>
              </Select>
            </label>
            <label htmlFor="settings-density">
              Table density
              <Select
                id="settings-density"
                value={density}
                onChange={(e) => setDensity(e.target.value as Density)}
              >
                <option value="comfortable">Comfortable</option>
                <option value="compact">Compact</option>
              </Select>
            </label>
          </div>
          <div className="row wrap">
            <Button onClick={openTour}>Replay guided walkthrough</Button>
          </div>
        </Card>
      </div>

      <Card className="stack">
        <h2 style={{ margin: 0 }}>Live API diagnostics</h2>
        {Object.entries(diagnostics).map(([name, q]) => (
          <details key={name} open={name === "ready" || !!q.error}>
            <summary>/{name}</summary>
            {q.error ? (
              <ErrorState error={q.error} retry={() => void q.refetch()} />
            ) : q.data ? (
              name === "capabilities" &&
              typeof q.data === "object" &&
              q.data !== null &&
              "upload_limits" in q.data ? (
                <div className="stack">
                  <Facts
                    data={formatUploadLimits(
                      (q.data as { upload_limits: Record<string, unknown> })
                        .upload_limits,
                    )}
                  />
                  <details>
                    <summary>Raw JSON</summary>
                    <pre>{JSON.stringify(q.data, null, 2)}</pre>
                  </details>
                </div>
              ) : (
                <pre>{JSON.stringify(q.data, null, 2)}</pre>
              )
            ) : (
              <Skeleton />
            )}
          </details>
        ))}
      </Card>
    </div>
  );
}
