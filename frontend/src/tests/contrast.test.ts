import { it, expect } from "vitest";
import { readFileSync } from "node:fs";
const tokens = readFileSync("src/styles/tokens.css", "utf8");
function luminance(hex: string) {
  const rgb = hex
    .slice(1)
    .match(/../g)!
    .map((part) => parseInt(part, 16) / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
}
for (const [i, block] of tokens.split("}").slice(0, 2).entries()) {
  it(
    "meets 4.5:1 for the " + (i ? "dark" : "light") + " text and control pairs",
    () => {
      const colors = Object.fromEntries(
        [...block.matchAll(/--([\w-]+):\s*(#[a-f\d]{6}|white);/gi)].map(
          ([, k, v]) => [k, luminance(v === "white" ? "#ffffff" : v)],
        ),
      );
      function check(fg: string, bg: string) {
        const [a, b] = [colors[fg], colors[bg]].sort((a, b) => a - b);
        expect(
          (b + 0.05) / (a + 0.05),
          fg + " over " + bg,
        ).toBeGreaterThanOrEqual(4.5);
      }
      for (const bg of ["app-bg", "surface", "surface-2"])
        for (const fg of ["text", "text-secondary"]) check(fg, bg);
      for (const fg of ["positive", "warning", "negative", "info", "primary"])
        check(fg, "surface");
      check("primary", "nav-selected");
      check("on-primary", "primary");
      check("on-primary", "primary-hover");
    },
  );
}
