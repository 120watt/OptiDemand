import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useLocation } from "react-router-dom";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { Facts, Load } from "../../components/feedback/Records";
import { DataTable } from "../../components/tables/DataTable";
import {
  Button,
  Card,
  Badge,
  Drawer,
  ErrorState,
  EmptyState,
} from "../../components/ui";
import { useActiveJobs, useDatasets } from "../../hooks/useWorkspace";
import { saveFile } from "../../lib/csv";
import {
  live,
  statuses,
  useHistory,
  useJob,
  useLiveJob,
  type Job,
} from "./jobQueries";

const STATUS_LABEL: Record<string, string> = {
  queued: "Queued",
  running: "Running",
  waiting_resources: "Waiting for resources",
  paused: "Paused",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled",
};
const JOB_LABEL: Record<string, string> = {
  feature_build: "Feature Build",
  train: "Model Training",
  backtest: "Backtest",
  simulation: "Inventory Simulation",
  monte_carlo: "Monte Carlo",
  full_workflow: "Full Workflow",
};
function statusText(status: string): string {
  return STATUS_LABEL[status] ?? status.replaceAll("_", " ");
}
function jobText(jobType: string): string {
  return JOB_LABEL[jobType] ?? jobType.replaceAll("_", " ");
}
function Status({ status }: { status: string }) {
  return (
    <Badge
      tone={
        status === "failed"
          ? "negative"
          : status === "completed"
            ? "positive"
            : ["paused", "waiting_resources"].includes(status)
              ? "warning"
              : "info"
      }
    >
      {statusText(status)}
    </Badge>
  );
}
export function JobMonitor() {
  const { panel, jobId } = useApp();
  const active = useActiveJobs();
  const id =
    panel === "jobs" && jobId
      ? jobId
      : (active.items.find((j) => live.includes(j.status))?.id ?? "");
  const { data } = useJob(id);
  const polling = useLiveJob(data && live.includes(data.status) ? id : "");
  return polling && panel !== "jobs" ? (
    <small className="sr-only">Polling for job updates</small>
  ) : null;
}
export function RecentJobs({ items }: { items: Job[] }) {
  const { openJob } = useApp();
  return items.length ? (
    <div>
      {items.map((j) => (
        <button className="job-link" key={j.id} onClick={() => openJob(j.id)}>
          <span>
            {jobText(j.job_type)}
            <small>
              {j.stage} · {j.progress_pct}%
            </small>
          </span>
          <Status status={j.status} />
        </button>
      ))}
    </div>
  ) : (
    <small>No jobs recorded</small>
  );
}

function Logs({ id }: { id: string }) {
  const query = useQuery({
    queryKey: queryKeys.jobLogs(id),
    queryFn: async ({ signal }) => (await api.jobLogs(id, signal)).text(),
  });
  return (
    <Load query={query}>
      {(text) => (
        <>
          <pre>{text || "No log entries yet"}</pre>
          <Button
            onClick={() =>
              saveFile(id + ".log", new Blob([text], { type: "text/plain" }))
            }
          >
            Download .log
          </Button>
        </>
      )}
    </Load>
  );
}
function Result({ id }: { id: string }) {
  const query = useQuery({
    queryKey: queryKeys.jobResult(id),
    queryFn: ({ signal }) => api.jobResult(id, signal),
  });
  return (
    <Load query={query}>
      {(result) => (
        <>
          <Facts
            data={{
              "Result type": result.result_type,
              Version: result.dataset_version,
              ...result.summary,
              "Artifact SHA-256": result.artifact_sha256,
            }}
          />
          <details>
            <summary>Raw JSON</summary>
            <pre>{JSON.stringify(result, null, 2)}</pre>
          </details>
        </>
      )}
    </Load>
  );
}
export function JobDetail({ job: j }: { job: Job }) {
  const client = useQueryClient();
  const refresh = () => client.invalidateQueries({ queryKey: ["jobs"] });
  const action = useMutation({
    mutationFn: (name: "pause" | "resume" | "retry" | "cancel") =>
      api[name](j.id),
    onSettled: refresh,
  });
  const busy = action.isPending;
  const tel = j.telemetry;
  const [logs, showLogs] = useState(false),
    [result, showResult] = useState(false),
    [tech, showTech] = useState(false);
  const active = live.includes(j.status),
    paused = j.status === "paused";
  const retryable = ["failed", "cancelled"].includes(j.status);
  return (
    <div className="stack">
      <div className="row spread wrap">
        <h2>{jobText(j.job_type)}</h2>
        <Status status={j.status} />
      </div>
      <small>
        Attempt {j.attempt_count} of {j.max_attempts}
      </small>
      <div>
        <div className="row spread">
          <strong>{j.stage}</strong>
          {j.progress_pct}%
        </div>
        <progress aria-label="Job progress" max="100" value={j.progress_pct} />
      </div>
      <Facts
        data={{
          Elapsed: j.elapsed_sec + " s",
          ETA: j.eta_sec == null ? "Estimating..." : j.eta_sec + " s",
        }}
      />
      {j.error_message && <p role="alert">{j.error_message}</p>}
      {active && (j.cancel_requested || j.pause_requested) && (
        <small>{j.cancel_requested ? "Cancel" : "Pause"} requested</small>
      )}
      <div className="row wrap">
        {active && (
          <Button
            disabled={busy || j.pause_requested || j.cancel_requested}
            onClick={() => action.mutate("pause")}
          >
            Pause
          </Button>
        )}
        {(paused || j.status === "waiting_resources") && (
          <Button
            disabled={busy || j.cancel_requested}
            onClick={() => action.mutate("resume")}
          >
            Resume
          </Button>
        )}
        {(active || paused) && (
          <Button
            disabled={busy || j.cancel_requested}
            onClick={() => action.mutate("cancel")}
          >
            Cancel
          </Button>
        )}
        {retryable && (
          <Button
            disabled={busy || j.attempt_count >= j.max_attempts}
            onClick={() => action.mutate("retry")}
          >
            Retry
          </Button>
        )}
        <Button disabled={busy} onClick={() => void refresh()}>
          Refresh
        </Button>
      </div>
      {action.error && <p role="alert">{action.error.message}</p>}
      <details onToggle={(e) => showTech(e.currentTarget.open)}>
        <summary>Technical Details</summary>
        {tech && (
          <Facts
            data={{
              "Job ID": j.id,
              "Dataset ID": j.dataset_id,
              "Experiment ID": j.experiment_id,
              Attempt: `${j.attempt_count} of ${j.max_attempts}`,
              Created: new Date(j.created_at).toLocaleString(),
              Updated: new Date(j.updated_at).toLocaleString(),
            }}
          />
        )}
      </details>
      <details>
        <summary>Advanced Telemetry</summary>
        <Facts
          data={{
            "CPU %": tel?.cpu_percent,
            "Peak RSS MB": tel?.peak_rss_mb,
            "Available RAM GB": tel?.available_ram_gb,
            "Disk Free GB": tel?.disk_free_gb,
          }}
        />
      </details>
      <details onToggle={(e) => showLogs(e.currentTarget.open)}>
        <summary>Logs</summary>
        {logs && <Logs id={j.id} />}
      </details>
      <details onToggle={(e) => showResult(e.currentTarget.open)}>
        <summary>Result</summary>
        {result &&
          (j.result_id || j.status === "completed" ? (
            <Result id={j.id} />
          ) : (
            <p>No saved result yet.</p>
          ))}
      </details>
    </div>
  );
}
function DrawerContent() {
  const { jobId, openJob, setPanel } = useApp();
  const active = useActiveJobs(),
    history = useHistory();
  const id = jobId || active.items[0]?.id || history.data?.items[0]?.id || "";
  const detail = useJob(id);
  const { search } = useLocation();
  const items = [...new Map(active.items.map((j) => [j.id, j])).values()];
  return (
    <div className="stack">
      {id && (
        <Load query={detail}>{(j) => <JobDetail key={j.id} job={j} />}</Load>
      )}
      {jobId && <Button onClick={() => openJob()}>Show latest job</Button>}
      <h2>Active jobs</h2>
      {active.error ? (
        <ErrorState error={active.error} retry={active.retry} />
      ) : (
        <RecentJobs items={items} />
      )}
      <h2>Recent jobs</h2>
      <Load query={history}>
        {(h) => (
          <RecentJobs
            items={h.items.filter((j) => !items.some((a) => a.id === j.id))}
          />
        )}
      </Load>
      <Link to={{ pathname: "/jobs", search }} onClick={() => setPanel(null)}>
        All jobs
      </Link>
    </div>
  );
}
export function JobDrawer() {
  const { panel, setPanel } = useApp();
  return (
    <Drawer
      title="Job activity"
      open={panel === "jobs"}
      onClose={() => setPanel(null)}
    >
      <DrawerContent />
    </Drawer>
  );
}
export function Jobs() {
  const { dataset, version, openJob, density } = useApp();
  const dsItems = useDatasets().data?.items ?? [];
  const current = dsItems.find((d) => d.id === dataset);
  const dsName = (id?: string | null) =>
    (id && dsItems.find((d) => d.id === id)?.name) || id || "—";
  const client = useQueryClient(),
    history = useHistory(true);
  const [status, set] = useState("");
  const rows = useMemo(
    () =>
      history.data?.items.filter((j) => !status || j.status === status) ?? [],
    [history.data, status],
  );
  const launch = useMutation({
    mutationFn: () =>
      api.submitJob({
        job_type: "feature_build",
        dataset_id: dataset,
        dataset_version: Number(version) || current?.current_version || null,
        idempotency_key: crypto.randomUUID(),
        max_attempts: 2,
      }),
    onSuccess: (j) => {
      client.setQueryData(queryKeys.jobDetail(j.id), j);
      void client.invalidateQueries({ queryKey: ["jobs"] });
      openJob(j.id);
    },
  });
  return (
    <Card className="stack">
      <div className="row wrap spread">
        <h2>Job history</h2>
        <Button
          variant="primary"
          disabled={!dataset || launch.isPending}
          onClick={() => launch.mutate()}
        >
          Build Causal Features
        </Button>
      </div>
      <p>
        {dataset
          ? "Build historical features for the selected dataset version without training a model."
          : "Select a dataset above to build historical features."}
      </p>
      {launch.error && <p role="alert">{launch.error.message}</p>}
      <div className="row wrap">
        {["", ...statuses].map((s) => (
          <Button key={s} aria-pressed={status === s} onClick={() => set(s)}>
            {s ? statusText(s) : "All"}
          </Button>
        ))}
      </div>
      <Load query={history}>
        {() =>
          rows.length ? (
            <DataTable
              id="jobs"
              data={rows}
              density={density}
              onRowClick={(j) => openJob(j.id)}
              columns={[
                {
                  accessorKey: "job_type",
                  header: "Job",
                  size: 132,
                  cell: ({ row }) => (
                    <button
                      className="link"
                      onClick={() => openJob(row.original.id)}
                    >
                      {jobText(row.original.job_type)}
                    </button>
                  ),
                },
                {
                  accessorKey: "status",
                  header: "Status",
                  size: 120,
                  cell: ({ row }) => <Status status={row.original.status} />,
                },
                {
                  accessorKey: "stage",
                  header: "Stage",
                  size: 110,
                  cell: ({ row }) => statusText(row.original.stage),
                },
                { accessorKey: "progress_pct", header: "Prog.", size: 70 },
                {
                  accessorKey: "dataset_id",
                  header: "Dataset",
                  size: 155,
                  cell: ({ row }) => dsName(row.original.dataset_id),
                },
                {
                  accessorKey: "dataset_version",
                  header: "Ver.",
                  size: 62,
                  cell: ({ row }) =>
                    row.original.dataset_version != null
                      ? `v${row.original.dataset_version}`
                      : "—",
                },
                {
                  accessorKey: "updated_at",
                  header: "Updated",
                  size: 135,
                  cell: ({ row }) =>
                    new Date(row.original.updated_at).toLocaleDateString(
                      undefined,
                      { year: "2-digit", month: "short", day: "numeric" },
                    ),
                },
              ]}
            />
          ) : (
            <EmptyState title="No matching jobs" />
          )
        }
      </Load>
    </Card>
  );
}
