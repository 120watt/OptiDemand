import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useApp, type Theme, type Density } from "../../app/AppContext";
import { useDiagnostics } from "../../hooks/useWorkspace";
import { getApiBase, getApiKey, setConnection } from "../../api/client";
import { formatUploadLimits } from "../../lib/format";
import { Facts } from "../feedback/Records";
import { Button, Drawer, Input, Select, ErrorState, Skeleton } from "../ui";
function Settings() {
  const { theme, setTheme, density, setDensity } = useApp();
  const query = useQueryClient();
  const [base, setBase] = useState(getApiBase),
    [key, setKey] = useState(getApiKey),
    [error, setError] = useState("");
  const diagnostics = useDiagnostics();
  return (
    <>
      <form
        className="stack"
        onSubmit={(e) => {
          e.preventDefault();
          try {
            setConnection(base, key);
            setError("");
            void query.resetQueries();
          } catch (e) {
            setError(String(e));
          }
        }}
      >
        <label>
          API base URL
          <Input
            value={base}
            placeholder="/api/v1"
            onChange={(e) => {
              setBase(e.target.value);
              setKey("");
            }}
          />
        </label>
        <label>
          X-API-Key (optional)
          <Input
            autoComplete="off"
            type="password"
            value={key}
            onChange={(e) => setKey(e.target.value)}
          />
        </label>
        <small>
          The key clears on tab close. Changing the URL clears the key field.
          Only enter a key for a trusted server.
        </small>
        {error && <p role="alert">{error}</p>}
        <Button variant="primary" type="submit">
          Apply connection
        </Button>
      </form>
      <div className="row">
        <label>
          Theme
          <Select
            value={theme}
            onChange={(e) => setTheme(e.target.value as Theme)}
          >
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </Select>
        </label>
        <label>
          Table density
          <Select
            value={density}
            onChange={(e) => setDensity(e.target.value as Density)}
          >
            <option value="comfortable">Comfortable</option>
            <option value="compact">Compact</option>
          </Select>
        </label>
      </div>
      <h2>Live diagnostics</h2>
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
    </>
  );
}
export function SettingsDrawer() {
  const { panel, setPanel } = useApp();
  return (
    <Drawer
      title="Settings"
      open={panel === "settings"}
      onClose={() => setPanel(null)}
    >
      <Settings />
    </Drawer>
  );
}
