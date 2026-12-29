import { useState } from "react";
import { Bookmark, Copy, RotateCcw, Trash2 } from "lucide-react";
import { Badge, Button, Input } from "./index";

export type ScenarioType = "inventory" | "risk" | "optimizer";

const CURRENT_SCHEMA_VERSION = 2;

export interface SavedScenario<T extends Record<string, unknown>> {
  id: string;
  schemaVersion: number;
  name: string;
  type: ScenarioType;
  datasetId: string;
  datasetVersion: number | null;
  storeId?: string | null;
  itemId?: string | null;
  assumptions: T;
  createdAt: string;
  updatedAt: string;
}

const storageKey = (type: ScenarioType) => `optidemand.scenarios.${type}.v1`;

function upgradeRecord<T extends Record<string, unknown>>(
  item: unknown,
  type: ScenarioType,
): SavedScenario<T> | null {
  if (!item || typeof item !== "object") return null;
  const r = item as Record<string, unknown>;
  if (
    typeof r.id !== "string" ||
    !r.id.trim() ||
    typeof r.name !== "string" ||
    !r.name.trim() ||
    r.type !== type ||
    typeof r.datasetId !== "string" ||
    !r.datasetId.trim() ||
    !r.assumptions ||
    typeof r.assumptions !== "object" ||
    Array.isArray(r.assumptions)
  ) {
    return null;
  }
  const now = new Date().toISOString();
  const ver =
    typeof r.datasetVersion === "number" && Number.isFinite(r.datasetVersion)
      ? r.datasetVersion
      : null;
  return {
    id: r.id,
    schemaVersion: CURRENT_SCHEMA_VERSION,
    name: r.name,
    type,
    datasetId: r.datasetId,
    datasetVersion: ver,
    storeId: typeof r.storeId === "string" ? r.storeId : null,
    itemId: typeof r.itemId === "string" ? r.itemId : null,
    assumptions: r.assumptions as T,
    createdAt: typeof r.createdAt === "string" ? r.createdAt : now,
    updatedAt: typeof r.updatedAt === "string" ? r.updatedAt : now,
  };
}

function readAllWithStatus<T extends Record<string, unknown>>(
  type: ScenarioType,
): { items: SavedScenario<T>[]; warning: string | null } {
  try {
    const raw = localStorage.getItem(storageKey(type));
    if (!raw) return { items: [], warning: null };
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return {
        items: [],
        warning:
          "Saved scenario storage format was invalid and could not be loaded.",
      };
    }
    const items: SavedScenario<T>[] = [];
    let dropped = 0;
    let upgraded = 0;
    for (const entry of parsed) {
      const rec = entry as Record<string, unknown> | null;
      const wasLegacy =
        rec && typeof rec === "object" && rec.schemaVersion !== CURRENT_SCHEMA_VERSION;
      const ok = upgradeRecord<T>(entry, type);
      if (ok) {
        if (wasLegacy) upgraded += 1;
        items.push(ok);
      } else {
        dropped += 1;
      }
    }
    const warning =
      dropped > 0
        ? `Ignored ${dropped} malformed saved scenario record${dropped === 1 ? "" : "s"}.`
        : upgraded > 0
          ? `Upgraded ${upgraded} saved scenario${upgraded === 1 ? "" : "s"} to schema v${CURRENT_SCHEMA_VERSION}.`
          : null;
    if (upgraded > 0 && dropped === 0) {
      try {
        localStorage.setItem(storageKey(type), JSON.stringify(items));
      } catch {
        // Keep upgraded items in memory; storage error will surface on next save.
      }
    }
    return { items, warning };
  } catch (err) {
    return {
      items: [],
      warning: `Could not read browser scenario storage: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

function writeAll<T extends Record<string, unknown>>(
  type: ScenarioType,
  items: SavedScenario<T>[],
): string | null {
  try {
    localStorage.setItem(storageKey(type), JSON.stringify(items));
    return null;
  } catch (err) {
    return `Failed to save scenario in browser storage (quota or access error): ${err instanceof Error ? err.message : String(err)}`;
  }
}

/**
 * Browser-local saved planning scenarios (schema v2 with v1 auto-upgrade).
 * Explicitly discloses local storage scope, surfaces quota/corruption errors,
 * flags version/SKU/model mismatches, and NEVER treats loaded parameters as fresh calculated results.
 */
export function SavedScenarios<T extends Record<string, unknown>>({
  type,
  datasetId,
  datasetVersion,
  currentAssumptions,
  activeStoreId = null,
  activeItemId = null,
  availableModels,
  onLoad,
  onResetDefaults,
}: {
  type: ScenarioType;
  datasetId: string;
  datasetVersion: number | null;
  currentAssumptions: T;
  activeStoreId?: string | null;
  activeItemId?: string | null;
  /** Optional trained model list for active dataset version to detect deleted/missing models. */
  availableModels?: string[];
  onLoad: (assumptions: T, scenarioName: string) => void;
  onResetDefaults: () => void;
}) {
  const [init] = useState(() => readAllWithStatus<T>(type));
  const [items, setItems] = useState<SavedScenario<T>[]>(init.items);
  const [nameInput, setNameInput] = useState("");
  const [notice, setNotice] = useState<string | null>(init.warning);
  const [storageErr, setStorageErr] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameVal, setRenameVal] = useState("");

  const scoped = items.filter((s) => s.datasetId === datasetId);
  const expectedKeys = Object.keys(currentAssumptions);

  const persist = (next: SavedScenario<T>[], okMsg: string) => {
    const err = writeAll(type, next);
    if (err) {
      setStorageErr(err);
      return false;
    }
    setStorageErr(null);
    setItems(next);
    setNotice(okMsg);
    return true;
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
                schemaVersion: CURRENT_SCHEMA_VERSION,
                assumptions: structuredClone(currentAssumptions),
                datasetVersion,
                storeId: activeStoreId,
                itemId: activeItemId,
                updatedAt: now,
              }
            : s,
        )
      : [
          ...items,
          {
            id: `scn_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            schemaVersion: CURRENT_SCHEMA_VERSION,
            name: clean,
            type,
            datasetId,
            datasetVersion,
            storeId: activeStoreId,
            itemId: activeItemId,
            assumptions: structuredClone(currentAssumptions),
            createdAt: now,
            updatedAt: now,
          },
        ];
    if (
      persist(
        next,
        existing
          ? `Updated local scenario "${clean}".`
          : `Saved local scenario "${clean}".`,
      )
    ) {
      setNameInput("");
    }
  };

  const handleDuplicate = (s: SavedScenario<T>) => {
    const now = new Date().toISOString();
    const copyName = `${s.name} (copy)`;
    persist(
      [
        ...items,
        {
          ...s,
          id: `scn_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          schemaVersion: CURRENT_SCHEMA_VERSION,
          name: copyName,
          assumptions: structuredClone(s.assumptions),
          createdAt: now,
          updatedAt: now,
        },
      ],
      `Duplicated as "${copyName}".`,
    );
  };

  const handleRename = (id: string) => {
    const clean = renameVal.trim();
    if (!clean) return;
    if (
      persist(
        items.map((s) =>
          s.id === id
            ? { ...s, name: clean, updatedAt: new Date().toISOString() }
            : s,
        ),
        `Renamed scenario to "${clean}".`,
      )
    ) {
      setRenamingId(null);
      setRenameVal("");
    }
  };

  const handleDelete = (id: string) => {
    if (
      persist(
        items.filter((s) => s.id !== id),
        "Deleted saved scenario.",
      )
    ) {
      setConfirmDeleteId(null);
    }
  };

  const warningsFor = (s: SavedScenario<T>): string[] => {
    const out: string[] = [];
    if (
      datasetVersion !== null &&
      s.datasetVersion !== null &&
      s.datasetVersion !== datasetVersion
    ) {
      out.push(`Saved on v${s.datasetVersion} (active v${datasetVersion})`);
    }
    const savedModel = s.assumptions.modelName;
    if (
      availableModels &&
      typeof savedModel === "string" &&
      savedModel.trim() !== "" &&
      !availableModels.includes(savedModel)
    ) {
      out.push(`Model "${savedModel}" unavailable`);
    }
    if (
      activeStoreId &&
      activeItemId &&
      s.storeId &&
      s.itemId &&
      (s.storeId !== activeStoreId || s.itemId !== activeItemId)
    ) {
      out.push(`Saved for ${s.storeId} · ${s.itemId}`);
    }
    const missing = expectedKeys.filter((k) => !(k in s.assumptions));
    if (missing.length > 0) {
      out.push(`${missing.length} newer field${missing.length === 1 ? "" : "s"} will keep current values`);
    }
    return out;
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
        {storageErr && (
          <small role="alert" className="negative">
            {storageErr}
          </small>
        )}
        {notice && (
          <small role="status" className="positive">
            {notice}
          </small>
        )}
        {scoped.length > 0 && (
          <div className="scenario-list">
            {scoped.map((s) => {
              const warns = warningsFor(s);
              return (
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
                        <div className="row wrap" style={{ gap: 6 }}>
                          <strong>{s.name}</strong>
                          {warns.map((w) => (
                            <Badge key={w} tone="warning">
                              {w}
                            </Badge>
                          ))}
                        </div>
                        <small style={{ display: "block" }}>
                          v{s.datasetVersion ?? "latest"}
                          {s.storeId && s.itemId ? ` · ${s.storeId} · ${s.itemId}` : ""} ·
                          updated {new Date(s.updatedAt).toLocaleString()}
                        </small>
                      </>
                    )}
                  </div>
                  <div className="row wrap" style={{ gap: 4 }}>
                    <Button
                      onClick={() => {
                        onLoad(structuredClone(s.assumptions), s.name);
                        setNotice(
                          warns.length
                            ? `Loaded "${s.name}" (${warns.join("; ")}). Recalculate to update displayed results.`
                            : `Loaded "${s.name}". Recalculate to update displayed results.`,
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
              );
            })}
          </div>
        )}
      </div>
    </details>
  );
}
