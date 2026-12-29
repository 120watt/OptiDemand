import { useState } from "react";
import { Bookmark, Copy, RotateCcw, Trash2 } from "lucide-react";
import { Button, Input } from "./index";

export type ScenarioType = "inventory" | "risk" | "optimizer";

export interface SavedScenario<T extends Record<string, unknown>> {
  id: string;
  name: string;
  type: ScenarioType;
  datasetId: string;
  datasetVersion: number | null;
  assumptions: T;
  createdAt: string;
  updatedAt: string;
}

const storageKey = (type: ScenarioType) => `optidemand.scenarios.${type}.v1`;

function readAll<T extends Record<string, unknown>>(
  type: ScenarioType,
): SavedScenario<T>[] {
  try {
    const raw = localStorage.getItem(storageKey(type));
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is SavedScenario<T> =>
        item &&
        typeof item === "object" &&
        typeof item.id === "string" &&
        typeof item.name === "string" &&
        item.type === type &&
        typeof item.datasetId === "string" &&
        item.assumptions &&
        typeof item.assumptions === "object",
    );
  } catch {
    return [];
  }
}

function writeAll<T extends Record<string, unknown>>(
  type: ScenarioType,
  items: SavedScenario<T>[],
) {
  try {
    localStorage.setItem(storageKey(type), JSON.stringify(items));
  } catch {
    // Ignore storage quota failures silently; UI keeps in-memory list accurate.
  }
}

/**
 * Lightweight browser-local saved planning scenarios.
 * Explicitly discloses local storage scope and NEVER treats loaded parameters as fresh calculated results.
 */
export function SavedScenarios<T extends Record<string, unknown>>({
  type,
  datasetId,
  datasetVersion,
  currentAssumptions,
  onLoad,
  onResetDefaults,
}: {
  type: ScenarioType;
  datasetId: string;
  datasetVersion: number | null;
  currentAssumptions: T;
  onLoad: (assumptions: T, scenarioName: string) => void;
  onResetDefaults: () => void;
}) {
  const [items, setItems] = useState<SavedScenario<T>[]>(() => readAll<T>(type));
  const [nameInput, setNameInput] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameVal, setRenameVal] = useState("");

  const scoped = items.filter((s) => s.datasetId === datasetId);

  const persist = (next: SavedScenario<T>[]) => {
    setItems(next);
    writeAll(type, next);
  };

  const handleSave = () => {
    const clean = nameInput.trim();
    if (!clean) return;
    const now = new Date().toISOString();
    const existing = items.find(
      (s) => s.datasetId === datasetId && s.name === clean,
    );
    const next = existing
      ? items.map((s) =>
          s.id === existing.id
            ? {
                ...s,
                assumptions: structuredClone(currentAssumptions),
                datasetVersion,
                updatedAt: now,
              }
            : s,
        )
      : [
          ...items,
          {
            id: `scn_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            name: clean,
            type,
            datasetId,
            datasetVersion,
            assumptions: structuredClone(currentAssumptions),
            createdAt: now,
            updatedAt: now,
          },
        ];
    persist(next);
    setNameInput("");
    setNotice(
      existing
        ? `Updated local scenario "${clean}".`
        : `Saved local scenario "${clean}".`,
    );
  };

  const handleDuplicate = (s: SavedScenario<T>) => {
    const now = new Date().toISOString();
    const copyName = `${s.name} (copy)`;
    persist([
      ...items,
      {
        ...s,
        id: `scn_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        name: copyName,
        assumptions: structuredClone(s.assumptions),
        createdAt: now,
        updatedAt: now,
      },
    ]);
    setNotice(`Duplicated as "${copyName}".`);
  };

  const handleRename = (id: string) => {
    const clean = renameVal.trim();
    if (!clean) return;
    persist(
      items.map((s) =>
        s.id === id ? { ...s, name: clean, updatedAt: new Date().toISOString() } : s,
      ),
    );
    setRenamingId(null);
    setRenameVal("");
    setNotice(`Renamed scenario to "${clean}".`);
  };

  const handleDelete = (id: string) => {
    persist(items.filter((s) => s.id !== id));
    setConfirmDeleteId(null);
    setNotice("Deleted saved scenario.");
  };

  return (
    <details className="advanced-params">
      <summary>
        <span className="row" style={{ display: "inline-flex", gap: 6 }}>
          <Bookmark size={14} /> Saved scenarios ({scoped.length})
        </span>
      </summary>
      <div className="stack" style={{ gap: 8 }}>
        <small>
          Stored locally in this browser (not synced to server). Loading a
          scenario restores input assumptions only — recalculate to generate
          fresh results.
        </small>
        <div className="row wrap" style={{ gap: 6 }}>
          <Input
            aria-label="Scenario name"
            placeholder="Scenario name (e.g. Peak Season)"
            value={nameInput}
            onChange={(e) => setNameInput(e.target.value)}
          />
          <Button disabled={!nameInput.trim()} onClick={handleSave}>
            Save scenario
          </Button>
          <Button
            variant="ghost"
            onClick={() => {
              onResetDefaults();
              setNotice("Inputs reset to defaults. Recalculate to update results.");
            }}
          >
            <RotateCcw size={14} /> Reset defaults
          </Button>
        </div>
        {notice && (
          <small role="status" className="positive">
            {notice}
          </small>
        )}
        {scoped.length > 0 && (
          <div className="scenario-list">
            {scoped.map((s) => (
              <div key={s.id} className="row spread wrap scenario-row">
                <div>
                  {renamingId === s.id ? (
                    <div className="row" style={{ gap: 6 }}>
                      <Input
                        aria-label="New scenario name"
                        value={renameVal}
                        onChange={(e) => setRenameVal(e.target.value)}
                      />
                      <Button onClick={() => handleRename(s.id)}>Save</Button>
                      <Button
                        variant="ghost"
                        onClick={() => setRenamingId(null)}
                      >
                        Cancel
                      </Button>
                    </div>
                  ) : (
                    <>
                      <strong>{s.name}</strong>
                      <small style={{ display: "block" }}>
                        v{s.datasetVersion ?? "latest"} · updated{" "}
                        {new Date(s.updatedAt).toLocaleString()}
                      </small>
                    </>
                  )}
                </div>
                <div className="row wrap" style={{ gap: 4 }}>
                  <Button
                    onClick={() => {
                      onLoad(structuredClone(s.assumptions), s.name);
                      setNotice(
                        `Loaded "${s.name}". Recalculate to update displayed results.`,
                      );
                    }}
                  >
                    Load
                  </Button>
                  <Button
                    variant="ghost"
                    onClick={() => {
                      setRenamingId(s.id);
                      setRenameVal(s.name);
                    }}
                  >
                    Rename
                  </Button>
                  <Button
                    variant="ghost"
                    aria-label={`Duplicate ${s.name}`}
                    onClick={() => handleDuplicate(s)}
                  >
                    <Copy size={14} />
                  </Button>
                  {confirmDeleteId === s.id ? (
                    <>
                      <Button
                        variant="secondary"
                        className="negative"
                        onClick={() => handleDelete(s.id)}
                      >
                        Confirm delete
                      </Button>
                      <Button
                        variant="ghost"
                        onClick={() => setConfirmDeleteId(null)}
                      >
                        Cancel
                      </Button>
                    </>
                  ) : (
                    <Button
                      variant="ghost"
                      aria-label={`Delete ${s.name}`}
                      onClick={() => setConfirmDeleteId(s.id)}
                    >
                      <Trash2 size={14} />
                    </Button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </details>
  );
}
