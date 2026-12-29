import { apiFetch, ApiRequestError } from "./client";
import { jobPath } from "./endpoints";
export type StreamEvent = { event: string; id?: string; data: string };
export async function* parseSSE(
  stream: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
) {
  const reader = stream.getReader(),
    decoder = new TextDecoder();
  const cancel = () => {
    void reader.cancel().catch(() => {});
  };
  signal?.addEventListener("abort", cancel, { once: true });
  let buffer = "";
  try {
    while (!signal?.aborted) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      if (done && buffer.endsWith("\r")) buffer += "\n";
      // Retain a trailing CR until its possible LF arrives.
      buffer = buffer.replace(/\r\n|\r(?=.)/gs, "\n");
      let end: number;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const lines = buffer.slice(0, end).split("\n");
        buffer = buffer.slice(end + 2);
        const data: string[] = [];
        let event = "message",
          id: string | undefined;
        for (const line of lines) {
          const [field, ...rest] = line.split(":");
          const text = rest.join(":").replace(/^ /, "");
          if (field === "data") data.push(text);
          if (field === "event") event = text;
          if (field === "id" && !text.includes("\0")) id = text;
        }
        if (data.length && !signal?.aborted)
          yield { id, event, data: data.join("\n") };
      }
      if (done) return;
    }
  } finally {
    signal?.removeEventListener("abort", cancel);
    cancel();
    reader.releaseLock();
  }
}
function delay(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve) => {
    function finish() {
      clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    }
    const timer = setTimeout(finish, ms);
    signal.addEventListener("abort", finish, { once: true });
  });
}
export { streamJob as subscribeJobEvents };
export async function streamJob(
  jobId: string,
  {
    signal,
    onEvent,
    lastEventId = "",
    maxRetries = 3,
    backoffMs = 500,
  }: {
    signal: AbortSignal;
    onEvent: (event: StreamEvent) => void;
    lastEventId?: string;
    maxRetries?: number;
    backoffMs?: number;
  },
) {
  let failures = 0;
  while (!signal.aborted) {
    try {
      const headers = new Headers({ Accept: "text/event-stream" });
      if (lastEventId) headers.set("Last-Event-ID", lastEventId);
      const response = await apiFetch(jobPath(jobId) + "/events", {
        signal,
        headers,
      });
      if (
        !response.body ||
        !response.headers.get("content-type")?.includes("text/event-stream")
      ) {
        await response.body?.cancel();
        return { polling: true };
      }
      for await (const message of parseSSE(response.body, signal)) {
        onEvent(message);
        if (message.id !== undefined) lastEventId = message.id;
        if (message.event === "end") return { polling: false };
        if (message.event === "timeout") {
          failures = 0;
          break;
        }
        if (message.event === "progress") failures = 0;
      }
    } catch (error) {
      if (signal.aborted) break;
      if (error instanceof ApiRequestError && error.status < 500)
        return { polling: true, error };
    }
    if (signal.aborted) break;
    if (failures >= maxRetries) return { polling: true };
    await delay(Math.min(15000, backoffMs * 2 ** failures++), signal);
  }
  return { polling: false };
}
