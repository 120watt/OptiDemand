import { useEffect, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import {
  FolderOpen,
  RefreshCw,
  AlertTriangle,
  Plus,
  Trash2,
  DownloadCloud,
  CheckCircle2,
} from "lucide-react";
import { api, type LocalSourceItem } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { useLocalDatasets } from "../../hooks/useWorkspace";
import { Badge, Button, Card, Input } from "../../components/ui";
import { formatBytes } from "../../lib/format";

const STATUS_BADGE: Record<
  LocalSourceItem["status"],
  { label: string; tone: "positive" | "negative" | "warning" | "info" }
> = {
  ready: { label: "Ready", tone: "positive" },
  missing: { label: "File missing / moved", tone: "negative" },
  too_large: { label: "Exceeds cap", tone: "warning" },
  invalid_format: { label: "Invalid format", tone: "negative" },
  unreadable: { label: "Unreadable", tone: "negative" },
};

export function LocalSourcesCard() {
  const local = useLocalDatasets();
  const client = useQueryClient();
  const { select } = useApp();
  const [params, setParams] = useSearchParams();
  const highlightId = params.get("local") || "";

  const [review, setReview] = useState<LocalSourceItem | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const dialog = useRef<HTMLDialogElement>(null);
  const [newPath, setNewPath] = useState("");
  const [newName, setNewName] = useState("");
  const [actionError, setActionError] = useState("");
  const [actionMsg, setActionMsg] = useState("");

  const registerMut = useMutation({
    mutationFn: () =>
      api.registerLocalDataset({
        path: newPath.trim(),
        name: newName.trim() || null,
      }),
    onSuccess: async (item) => {
      setActionError("");
      setActionMsg(
        item.importable
          ? `Registered "${item.name}". Click "Import into workspace" to load it into the main dataset selector.`
          : `Registered "${item.name}", but path check flagged: ${item.error_message || item.status}`,
      );
      setNewPath("");
      setNewName("");
      await client.invalidateQueries({ queryKey: queryKeys.localDatasets() });
      const next = new URLSearchParams(params);
      next.set("local", item.id);
      setParams(next);
    },
    onError: (err: Error) => {
      setActionMsg("");
      setActionError(err.message);
    },
  });

  const removeMut = useMutation({
    mutationFn: (id: string) => api.deleteLocalDataset(id),
    onSuccess: async () => {
      setActionError("");
      setActionMsg("Removed custom path from registry (file on disk was untouched).");
      await client.invalidateQueries({ queryKey: queryKeys.localDatasets() });
    },
    onError: (err: Error) => {
      setActionMsg("");
      setActionError(err.message);
    },
  });

  const importMut = useMutation({
    mutationFn: (item: LocalSourceItem) => api.importLocalDataset(item.id, {}),
    onSuccess: async (ds) => {
      setActionError("");
      setActionMsg(
        `Imported "${ds.name}" (${ds.latest_version?.row_count.toLocaleString() ?? "?"} rows, ${ds.latest_version?.unique_series_count.toLocaleString() ?? "?"} series). Selected in the workspace dropdown.`,
      );
      await client.invalidateQueries({ queryKey: ["datasets"] });
      select(ds.id, String(ds.current_version));
    },
    onError: (err: Error) => {
      setActionMsg("");
      setActionError(err.message);
    },
  });

  useEffect(() => {
    if (review) dialog.current?.showModal();
  }, [review]);
  useEffect(() => {
    if (!review || !importMut.isPending) return;
    const start = Date.now();
    const timer = window.setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [review, importMut.isPending]);
  const rows = review?.estimated_rows ?? 0;
  const seconds = Math.ceil(rows / 200000 + (review?.size_bytes ?? 0) / 25000000);
  const data = local.data;
  const sortedItems = data?.items
    ? [...data.items].sort((a, b) => {
        if (a.id === highlightId && b.id !== highlightId) return -1;
        if (b.id === highlightId && a.id !== highlightId) return 1;
        return 0;
      })
    : [];

  return (
    <Card className="stack" id="local-datasets">
      <div className="row spread wrap">
        <div>
          <h2 className="row" style={{ gap: 8 }}>
            <FolderOpen size={18} />
            Local &amp; downloaded datasets
          </h2>
          <small>
            Auto-discovers <code>.csv</code> / <code>.parquet</code> files inside{" "}
            <code>{data?.local_dir ?? "data/external_test"}</code> plus any custom
            paths you register below, with live path checking.
          </small>
        </div>
        <div className="row wrap">
          {data && (
            <>
              <Badge tone="positive">{data.ready_count} ready</Badge>
              {data.issue_count > 0 && (
                <Badge tone="warning">{data.issue_count} flagged</Badge>
              )}
            </>
          )}
          <Button
            disabled={local.isFetching}
            onClick={() => {
              setActionError("");
              void local.refetch();
            }}
          >
            <RefreshCw size={14} />
            {local.isFetching ? "Checking…" : "Re-check paths"}
          </Button>
        </div>
      </div>

      {data?.container_mode && (
        <div className="callout-info stack" style={{ gap: 4 }}>
          <strong>Running inside Docker container mode</strong>
          <small>
            Host Windows paths such as <code>C:\Users\...\Downloads</code> are
            not directly reachable inside Linux containers. Mount your approved
            import folder read-only to{" "}
            <code>{data.import_dir_hint ?? data.local_dir}</code> (see{" "}
            <code>OPTIDEMAND_IMPORT_HOST_DIR</code> in <code>.env.example</code>
            ), then click <strong>Re-check paths</strong>.
          </small>
        </div>
      )}

      {actionMsg && (
        <div className="callout-ok row wrap" role="status">
          <CheckCircle2 size={16} />
          <span>{actionMsg}</span>
        </div>
      )}
      {actionError && (
        <div className="callout-error row wrap" role="alert">
          <AlertTriangle size={16} />
          <span>{actionError}</span>
        </div>
      )}

      {local.error && (
        <div className="callout-error row wrap" role="alert">
          <AlertTriangle size={16} />
          <span>Could not check local datasets: {local.error.message}</span>
        </div>
      )}

      {review && (
        <dialog ref={dialog} onCancel={e => { if (importMut.isPending) e.preventDefault(); else setReview(null); }}
          style={{maxWidth:"min(92vw, 30rem)", borderRadius:16, background:"Canvas",color:"CanvasText",padding:24}}>
          <div className="stack">
            <h2>{review.name}</h2>
            <strong>Heavy RAM usage · {formatBytes(review.size_bytes ?? 0)} · ~{rows.toLocaleString()} rows</strong>
            <p>Loading all rows in memory could use roughly {(rows * 120 / 2**30).toFixed(2)}–{(rows * 350 / 2**30).toFixed(2)} GiB at 120–350 bytes per row, plus application overhead. Training can use substantially more.</p>
            <small>Large imports use temporary disk space. No model will be trained. Rough ETA assumes 200k rows/s plus file reads at 25 MB/s.</small>
            {importMut.isPending && <progress aria-label="Importing dataset" />}
            <div role="status">{elapsed >= seconds ? "Final time unknown" : "About " + (seconds - elapsed) + " s remaining"} · {elapsed} s elapsed</div>
            <div className="row wrap">
              <Button disabled={importMut.isPending} onClick={() => setReview(null)}>Cancel</Button>
              <Button disabled={importMut.isPending} onClick={() => importMut.mutate(review, {onSettled: () => setReview(null)})}>
                {importMut.isPending ? "Importing…" : "Import full dataset"}
              </Button>
            </div>
          </div>
        </dialog>
      )}
      <div className="local-src-list">
        {sortedItems.length ? (
          sortedItems.map((item) => {
            const st = STATUS_BADGE[item.status] ?? {
              label: item.status,
              tone: "info" as const,
            };
            const isHighlighted = highlightId === item.id;
            return (
              <article
                key={item.id}
                className={
                  "local-src-item" +
                  (isHighlighted ? " local-src-item-highlight" : "")
                }
                aria-label={`Local source ${item.name}`}
              >
                {((item.estimated_rows ?? 0) > 500000 || (item.size_bytes ?? 0) > 32 * 1024 ** 2) &&
                  <strong className="callout-warn">Heavy RAM usage · full dataset</strong>}
                <div className="row spread wrap">
                  <div className="row wrap" style={{ gap: 8 }}>
                    <strong>{item.name}</strong>
                    <Badge tone={st.tone}>{st.label}</Badge>
                    <Badge tone="info">
                      {item.origin === "discovered" ? "Discovered" : "Custom path"}
                    </Badge>
                    {item.file_format && (
                      <small style={{ textTransform: "uppercase" }}>
                        {item.file_format}
                      </small>
                    )}
                    {item.size_bytes != null && (
                      <small>{formatBytes(item.size_bytes)}</small>
                    )}
                    {item.estimated_rows != null && (
                      <small>
                        {item.status === "too_large"
                          ? `~${item.estimated_rows.toLocaleString()} rows`
                          : `~${item.estimated_rows.toLocaleString()} rows`}
                      </small>
                    )}
                  </div>
                  <div className="row wrap">
                    <Button
                      variant={item.importable ? "primary" : "secondary"}
                      disabled={!item.importable || importMut.isPending}
                      title={
                        item.importable
                          ? "Validate and import into the managed workspace"
                          : item.error_message || "Source cannot be imported"
                      }
                      onClick={() => {
                        setActionError("");
                        if ((item.estimated_rows ?? 0) > 500000 || (item.size_bytes ?? 0) > 32 * 1024 ** 2) {
                          setElapsed(0);
                          setReview(item);
                        } else importMut.mutate(item);
                      }}
                    >
                      <DownloadCloud size={14} />
                      {importMut.isPending && importMut.variables?.id === item.id
                        ? "Importing…"
                        : "Import into workspace"}
                    </Button>
                    {item.origin === "registered" && (
                      <Button
                        variant="ghost"
                        disabled={removeMut.isPending}
                        aria-label={`Remove path ${item.name}`}
                        onClick={() => removeMut.mutate(item.id)}
                      >
                        <Trash2 size={14} />
                        Remove
                      </Button>
                    )}
                  </div>
                </div>
                {item.description && <small>{item.description}</small>}
                <div className="local-src-path">{item.path}</div>
                {item.error_message && (
                  <div className="local-src-error" role="alert">
                    <strong>Path check failed:</strong> {item.error_message}
                  </div>
                )}
              </article>
            );
          })
        ) : !local.isLoading ? (
          <small>
            No local files found yet. Drop a <code>.csv</code> or{" "}
            <code>.parquet</code> file into{" "}
            <code>{data?.local_dir ?? "data/external_test"}</code> or register
            an absolute path below.
          </small>
        ) : null}
      </div>

      {data?.arbitrary_paths_allowed === false ? (
        <small>
          Registering arbitrary filesystem paths outside{" "}
          <code>{data.local_dir}</code> is disabled in this environment for
          safety. Place approved <code>.csv</code> or <code>.parquet</code>{" "}
          files inside the mounted import folder, or use{" "}
          <Link to="/datasets?import=1">Import Wizard</Link>.
        </small>
      ) : (
        <form
          className="stack"
          onSubmit={(e) => {
            e.preventDefault();
            if (!newPath.trim()) {
              setActionError("Enter a full absolute path to a .csv or .parquet file.");
              return;
            }
            setActionError("");
            registerMut.mutate();
          }}
        >
          <h3 style={{ margin: 0, fontSize: 15 }}>Add a local file path</h3>
          <div className="form-grid">
            <label htmlFor="local-path-input" style={{ gridColumn: "span 2" }}>
              Full file path (.csv or .parquet)
              <span className="param-unit">
                Checked immediately &amp; on every refresh (errors appear if moved or deleted)
              </span>
              <Input
                id="local-path-input"
                placeholder="C:\Users\you\Downloads\my_sales.csv"
                value={newPath}
                onChange={(e) => setNewPath(e.target.value)}
              />
            </label>
            <label htmlFor="local-name-input">
              Display name (optional)
              <span className="param-unit">Shown in dropdown</span>
              <Input
                id="local-name-input"
                placeholder="My Store Sales"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
              />
            </label>
          </div>
          <div className="row wrap">
            <Button type="submit" disabled={registerMut.isPending}>
              <Plus size={14} />
              {registerMut.isPending ? "Checking path…" : "Check & Add Path"}
            </Button>
            <small>
              Need custom column mapping before import? Use{" "}
              <Link to="/datasets?import=1">Import Wizard</Link>.
            </small>
          </div>
        </form>
      )}
    </Card>
  );
}
