import { useApp } from "../../app/AppContext";
import { Dialog } from "../ui";
export function HelpDialog() {
  const { panel, setPanel } = useApp();
  return (
    <Dialog
      title="Using OptiDemand"
      open={panel === "help"}
      onClose={() => setPanel(null)}
    >
      <p>
        Choose a dataset and version above. Open Overview to inspect the
        returned SKU history. The activity counter shows running, queued and
        resource-waiting jobs.
      </p>
      <p>
        Use Tab to move, Enter to activate and Escape to close panels.
        Shift-click a table heading to sort by another column. Open Columns to
        move fields.
      </p>
      <p>
        M5 benchmarks describe read-only research. They cannot predict
        performance or savings on your uploaded data. Missing dates appear as
        gaps, separate from observed zero sales.
      </p>
      <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">
        Open local API documentation
      </a>
    </Dialog>
  );
}
