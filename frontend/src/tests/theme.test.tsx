import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { it, expect } from "vitest";
import { AppProvider } from "../app/AppContext";
import { ThemeToggle } from "../components/layout/ThemeToggle";
it("defaults to light and restores the selected theme on mount", () => {
  const tree = (
    <MemoryRouter>
      <AppProvider>
        <ThemeToggle />
      </AppProvider>
    </MemoryRouter>
  );
  const ui = render(tree);
  fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
  expect(localStorage.getItem("theme")).toBe("dark");
  ui.unmount();
  render(tree);
  expect(document.documentElement.dataset.theme).toBe("dark");
  fireEvent.click(
    screen.getByRole("button", { name: "Switch to light theme" }),
  );
  expect(localStorage.getItem("theme")).toBe("light");
});
