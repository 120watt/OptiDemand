import { Sun, Moon } from "lucide-react";
import { useApp } from "../../app/AppContext";
export function ThemeToggle() {
  const { theme, setTheme } = useApp();
  const dark = theme === "dark";
  return (
    <button
      className="btn ghost icon"
      aria-label={"Switch to " + (dark ? "light" : "dark") + " theme"}
      onClick={() => setTheme(dark ? "light" : "dark")}
    >
      {dark ? <Sun /> : <Moon />}
    </button>
  );
}
