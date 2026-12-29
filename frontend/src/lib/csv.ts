function cell(value: unknown) {
  const s = String(value ?? "");
  const escape =
    typeof value === "string" && /^(?:[\r\n\t]|\s*[=+@\-＝＋－＠])/.test(s);
  return '"' + (escape ? "'" : "") + s.replaceAll('"', '""') + '"';
}
export function csv(rows: unknown[][]) {
  return rows.map((row) => row.map(cell).join(",")).join("\r\n");
}
export function saveFile(name: string, content: Blob | string) {
  const a = document.createElement("a");
  a.href = typeof content === "string" ? content : URL.createObjectURL(content);
  a.download = name;
  a.click();
  if (typeof content !== "string")
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
