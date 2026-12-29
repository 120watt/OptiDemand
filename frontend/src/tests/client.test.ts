import { it, expect, vi } from "vitest";
import { request, setConnection, ApiRequestError } from "../api/client";
import { api } from "../api/endpoints";
it("uses sessionStorage only and ignores local credentials", async () => {
  const mock = vi
    .fn()
    .mockImplementation(() => Promise.resolve(Response.json({})));
  vi.stubGlobal("fetch", mock);
  localStorage.setItem("optidemand.apiKey", "local");
  await api.health();
  expect(mock.mock.calls[0][0]).toBe("/api/v1/health");
  expect(mock.mock.calls[0][1].headers.get("X-API-Key")).toBeNull();
  setConnection("/custom/", "session");
  await api.series("dataset", { history_days: 14, include_val_pred: false });
  expect(mock.mock.calls[1][0]).toBe(
    "/custom/datasets/dataset/series?history_days=14&include_val_pred=false",
  );
  expect(mock.mock.calls[1][1].headers.get("X-API-Key")).toBe("session");
  expect(localStorage.getItem("optidemand.apiKey")).toBe("local");
  expect(sessionStorage.getItem("optidemand.apiKey")).toBe("session");
});
it("preserves envelope details and request ID", async () => {
  const error = {
    code: "validation_error",
    message: "Invalid",
    request_id: "123",
    details: [{ hint: "Check SKU" }],
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json({ error }, { status: 422 })),
  );
  const failure = await request("/test").catch((e) => e);
  expect(failure).toBeInstanceOf(ApiRequestError);
  expect(failure).toMatchObject({ ...error, status: 422 });
});
it("leaves multipart boundaries to fetch and handles binary and empty responses", async () => {
  const mock = vi
    .fn()
    .mockResolvedValueOnce(Response.json({}))
    .mockResolvedValueOnce(new Response("sku"))
    .mockResolvedValueOnce(new Response(null, { status: 204 }));
  vi.stubGlobal("fetch", mock);
  await api.upload({ file: new File(["x"], "x.csv"), name: "Sales" });
  expect(mock.mock.calls[0][1].headers.has("Content-Type")).toBe(false);
  expect(mock.mock.calls[0][1].body.get("name")).toBe("Sales");
  const blob = await api.sample();
  const text =
    typeof blob.text === "function"
      ? await blob.text()
      : await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result));
          reader.onerror = () => reject(reader.error);
          reader.readAsText(blob);
        });
  expect(text).toBe("sku");
  expect(await api.deleteDataset("a")).toBeUndefined();
});
