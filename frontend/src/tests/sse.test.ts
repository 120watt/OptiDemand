import { expect, it, vi } from "vitest";
import { parseSSE, streamJob } from "../api/sse";
import { setConnection } from "../api/client";
const sse = (s: string) =>
  new Response(s, { headers: { "Content-Type": "text/event-stream" } });
it("handles split UTF-8, CRLF, comments, and multiline data", async () => {
  const bytes = new TextEncoder().encode(
    ": heartbeat\r\n\r\nid: 2\r\nevent: progress\r\ndata: café\r\ndata: a:b\r\n\r\n",
  );
  const stream = new ReadableStream({
    start(c) {
      for (const b of bytes) c.enqueue(Uint8Array.of(b));
      c.close();
    },
  });
  const events = [];
  for await (const event of parseSSE(stream)) events.push(event);
  expect(events).toEqual([{ id: "2", event: "progress", data: "café\na:b" }]);
});
it("reconnects with the cursor and stops at end", async () => {
  setConnection("/api/v1", "key");
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(sse("id: 7\nevent: progress\ndata: {}\n\n"))
    .mockResolvedValueOnce(sse("event: end\ndata: {}\n\n"));
  vi.stubGlobal("fetch", fetcher);
  const onEvent = vi.fn();
  const result = await streamJob("abc", {
    signal: new AbortController().signal,
    onEvent,
    backoffMs: 1,
  });
  expect(fetcher).toHaveBeenCalledTimes(2);
  expect(fetcher.mock.calls[1][1].headers.get("Last-Event-ID")).toBe("7");
  expect(fetcher.mock.calls[1][1].headers.get("X-API-Key")).toBe("key");
  expect(onEvent).toHaveBeenCalledTimes(2);
  expect(result.polling).toBe(false);
});
it("cancels the reader on abort without retries", async () => {
  const controller = new AbortController(),
    cancel = vi.fn();
  const fetcher = vi.fn(
    async () =>
      new Response(
        new ReadableStream({
          start(c) {
            c.enqueue(new TextEncoder().encode("data: a\n\n"));
          },
          cancel,
        }),
        { headers: { "Content-Type": "text/event-stream" } },
      ),
  );
  vi.stubGlobal("fetch", fetcher);
  const result = await streamJob("abc", {
    signal: controller.signal,
    onEvent: () => controller.abort(),
  });
  expect(cancel).toHaveBeenCalledOnce();
  expect(fetcher).toHaveBeenCalledOnce();
  expect(result.polling).toBe(false);
});
it("signals polling fallback after bounded retries", async () => {
  const fetcher = vi.fn().mockRejectedValue(new Error("offline"));
  vi.stubGlobal("fetch", fetcher);
  const result = await streamJob("abc", {
    signal: new AbortController().signal,
    onEvent: vi.fn(),
    maxRetries: 2,
    backoffMs: 1,
  });
  expect(fetcher).toHaveBeenCalledTimes(3);
  expect(result.polling).toBe(true);
});
