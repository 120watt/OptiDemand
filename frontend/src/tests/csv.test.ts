import { expect, it } from "vitest";
import { csv } from "../lib/csv";
it("neutralizes formula strings, preserves numbers and doubles quotes", () => {
  for (const value of ["=SUM(A1)", " +1", "-2", "@cmd", "\t1", "\r2", "\n3"])
    expect(csv([[value]])).toBe("\"'" + value + '"');
  expect(csv([[-1, 'a,"b"']])).toBe('"-1","a,""b"""');
});
