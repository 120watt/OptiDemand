import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { it, expect } from "vitest";
import { AppProvider, useApp } from "../app/AppContext";
function Selection() {
  const { dataset, version, select } = useApp();
  const { search } = useLocation();
  return (
    <>
      <button onClick={() => select("second")}>
        {dataset + " " + version}
      </button>
      <button onClick={() => select(dataset, "3")}>Version 3</button>
      <output>{search}</output>
    </>
  );
}
it("reads a deep link and clears the old version when switching datasets", () => {
  render(
    <MemoryRouter initialEntries={["/?dataset=first&version=2&tab=quality"]}>
      <AppProvider>
        <Selection />
      </AppProvider>
    </MemoryRouter>,
  );
  fireEvent.click(screen.getByText("first 2"));
  expect(screen.getByRole("status")).toHaveTextContent(
    "?dataset=second&tab=quality",
  );
  fireEvent.click(screen.getByText("Version 3"));
  expect(screen.getByRole("status")).toHaveTextContent(
    "?dataset=second&tab=quality&version=3",
  );
  expect(localStorage.getItem("dataset")).toBeNull();
  expect(localStorage.getItem("version")).toBeNull();
});
