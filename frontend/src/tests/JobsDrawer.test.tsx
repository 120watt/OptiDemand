import { fireEvent, screen, waitFor } from "@testing-library/react";
import { it, expect, vi } from "vitest";
import { JobDetail, JobDrawer, JobMonitor, Jobs } from "../features/jobs/Jobs";
import { useApp } from "../app/AppContext";
import { mount, job } from "./workspace";

import * as sse from "../api/sse";

function Open() {
  const { openJob } = useApp();
  return <button onClick={() => openJob()}>Open jobs</button>;
}
it("recovers the active job and shows live progress without inventing telemetry", async () => {
  const stream = vi
    .spyOn(sse, "subscribeJobEvents")
    .mockResolvedValue({ polling: true });
  mount(
    <>
      <Open />
      <JobMonitor />
      <JobDrawer />
    </>,
    "/benchmarks",
    { "/jobs": { items: [job], total: 1 }, "/jobs/job1": job },
  );
  await waitFor(() =>
    expect(stream).toHaveBeenCalledWith("job1", expect.anything()),
  );
  fireEvent.click(screen.getByText("Open jobs"));
  expect(await screen.findByRole("progressbar")).toHaveAttribute("value", "43");
  expect(screen.getByText("Estimating...")).toBeVisible();
  fireEvent.click(screen.getByText("Advanced Telemetry"));
  expect(screen.getAllByText("Not reported")).toHaveLength(3);
  expect(screen.getByText("34")).toBeVisible();
  expect(screen.queryByText("0")).toBeNull();
});
it.each([
  ["running", ["Pause", "Cancel"]],
  ["queued", ["Pause", "Cancel"]],
  ["waiting_resources", ["Pause", "Resume", "Cancel"]],
  ["paused", ["Resume", "Cancel"]],
  ["completed", []],
  ["failed", ["Retry"]],
  ["cancelled", ["Retry"]],
] as [string, string[]][])("guards actions for %s jobs", (status, actions) => {
  mount(<JobDetail job={{ ...job, status }} />, "/jobs");
  for (const name of ["Pause", "Resume", "Cancel", "Retry"]) {
    const button = screen.queryByRole("button", { name });
    if (actions.includes(name)) expect(button).toBeEnabled();
    else expect(button).toBeNull();
  }
});
it("disables retry after the final attempt", () => {
  mount(
    <JobDetail job={{ ...job, status: "failed", attempt_count: 2 }} />,
    "/jobs",
  );
  expect(screen.getByText("Retry")).toBeDisabled();
});
it("submits the versioned feature job with an idempotency key", async () => {
  const requests = mount(<Jobs />, "/jobs?dataset=retail&version=2");
  fireEvent.click(screen.getByText("Build Causal Features"));
  await waitFor(() =>
    expect(requests.some((r) => r.options.method === "POST")).toBe(true),
  );
  expect(
    JSON.parse(
      String(requests.find((r) => r.options.method === "POST")?.options.body),
    ),
  ).toMatchObject({
    job_type: "feature_build",
    dataset_id: "retail",
    dataset_version: 2,
    idempotency_key: expect.any(String),
  });
});
