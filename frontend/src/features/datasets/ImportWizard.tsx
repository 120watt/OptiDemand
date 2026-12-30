import { useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import { z } from "zod";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { UploadCloud } from "lucide-react";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { Button, Card, Input, Select } from "../../components/ui";
import { Facts, Load, Records, humanizeCode } from "../../components/feedback/Records";
import { formatBytes, formatUploadLimits } from "../../lib/format";
import type { UploadPreview } from "../../types/responses";

type Dataset = Awaited<ReturnType<typeof api.dataset>>;
const steps = ["Select File", "Map Columns", "Validate", "Import Summary"];
const required = ["date", "store_id", "item_id", "quantity"];
const optional = ["price", "promo", "holiday", "category", "region"];
type Mapping = Record<string, string | null>;
const schema = z.object({
  name: z.string().trim().min(1, "Enter a dataset name").max(160),
  description: z.string().trim().max(1000),
});
type Form = z.infer<typeof schema>;

function Validation({ preview: p }: { preview: UploadPreview }) {
  const v = p.validation_summary!;
  return (
    <>
      {(p.estimated_rows > 100000 || p.file_size_bytes > 32 * 1024 ** 2) && (
        <p className="callout-warn">Heavy RAM usage possible · {p.estimated_rows.toLocaleString()} source rows.
          Preview counts cover up to 100,000 rows locally. Import validates the complete file.</p>
      )}
      <Facts
        data={{
          "Accepted rows": v.accepted_rows,
          "Rejected rows": v.rejected_rows,
          "Null dates": v.null_dates,
          "Invalid dates": v.invalid_dates,
          "Null quantities": v.null_quantities,
          "Invalid quantities": v.invalid_quantities,
          "Negative quantities": v.negative_quantities,
          "Blank or null keys": v.null_or_blank_keys,
          "Duplicate key rows to aggregate": v.duplicate_key_rows_to_aggregate,
          "Null prices": v.null_price_rows,
          "Invalid or nonpositive prices": v.invalid_or_nonpositive_price_rows,
        }}
      />
      <div className="tiles">
        <Card>
          <h2>Observed zero sales rows</h2>
          <strong className="kpi">{String(v.observed_zero_sales_rows)}</strong>
          <p>A recorded zero cannot confirm a stockout.</p>
        </Card>
        <Card>
          <h2>Missing calendar dates</h2>
          <strong className="kpi">
            {String(v.missing_calendar_dates_in_span)}
          </strong>
          <p>Unobserved days stay missing.</p>
        </Card>
      </div>
      <h2>Sample invalid rows</h2>
      <Records
        rows={p.sample_invalid_rows.map((r) => ({
          ...r,
          reasons: Array.isArray(r.reasons)
            ? r.reasons.map((c) => humanizeCode(String(c)))
            : r.reasons,
        }))}
        columns={["row_number", "reasons", "values"]}
      />
      <aside className="note">
        <h2>Feature usage</h2>
        <Facts data={p.feature_usage_disclosure} />
      </aside>
    </>
  );
}
export function ImportWizard({ datasets }: { datasets: Dataset[] }) {
  const [params, setParams] = useSearchParams();
  const client = useQueryClient();
  const [step, go] = useState(0),
    [file, choose] = useState<File>(),
    [target, setTarget] = useState(params.get("target") ?? "");
  const existing = datasets.find((d) => d.id === target);
  const [mapping, setMapping] = useState<Mapping>({});
  const [auto, setAuto] = useState<Mapping>({});
  const [p, setPreview] = useState<UploadPreview>();
  const [validated, mark] = useState("");
  const limits = useQuery({
    queryKey: queryKeys.capabilities(),
    queryFn: ({ signal }) => api.capabilities(signal),
  });
  const max = Number(limits.data?.upload_limits.max_upload_bytes);
  const problem = !file
    ? ""
    : !/\.(csv|parquet)$/i.test(file.name)
      ? "Select a CSV or Parquet file."
      : !file.size
        ? "This file is empty."
        : max > 0 && file.size > max
          ? `File exceeds the upload limit (${formatBytes(max)}).`
          : "";
  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<Form>({ resolver: zodResolver(schema) });
  const json = JSON.stringify(mapping);
  const preview = useMutation({
    mutationFn: (initial: boolean) =>
      api.preview({
        file: file!,
        column_mapping_json: initial ? undefined : json,
      }),
    onSuccess: (result, initial) => {
      setPreview(result);
      if (initial) {
        setAuto(result.effective_mapping);
        setMapping({});
        reset({
          name: existing?.name ?? file!.name.replace(/\.[^.]+$/, ""),
          description: existing?.description ?? "",
        });
      }
      mark(initial ? "{}" : json);
      go(1);
    },
  });
  const upload = useMutation({
    mutationFn: (values: Form) =>
      api.upload({
        ...values,
        file: file!,
        dataset_id: target || undefined,
        column_mapping_json: json === "{}" ? undefined : json,
      }),
    onSuccess: async (d) => {
      const next = new URLSearchParams({
        dataset: d.id,
        version: String(d.current_version),
        import: "1",
      });
      setParams(next, { replace: true });
      await client.invalidateQueries({ queryKey: ["datasets"] });
    },
  });
  const busy = preview.isPending || upload.isPending;
  const effective = { ...auto, ...mapping };
  const columns = p?.source_columns ?? [];
  const missing = required.filter((k) => !columns.includes(effective[k] ?? ""));
  const mapped = Object.values(effective).filter(Boolean);
  const duplicate = new Set(mapped).size !== mapped.length;
  const valid =
    validated === json &&
    p?.mapping_ready &&
    !!p.validation_summary &&
    !duplicate &&
    !missing.length;
  function selector(k: string) {
    const req = required.includes(k);
    const val = req ? effective[k] : mapping[k];
    const index = columns.indexOf(val ?? "");
    return (
      <label key={k}>
        {k}
        <Select
          aria-label={k}
          disabled={busy}
          value={val === null ? "exclude" : index < 0 ? "" : String(index)}
          onChange={(e) => {
            const choice = e.target.value;
            const updated = { ...mapping };
            if (!choice) delete updated[k];
            else
              updated[k] =
                choice === "exclude" ? null : columns[Number(choice)];
            setMapping(updated);
            preview.reset();
          }}
        >
          <option disabled={req} value="">
            {req
              ? "Select column"
              : "Auto-detect" + (auto[k] ? " · " + auto[k] : "")}
          </option>
          {!req && <option value="exclude">Exclude</option>}
          {columns.map((c, i) => (
            <option value={i} key={c}>
              {c} · {p?.inferred_types[c]}
            </option>
          ))}
        </Select>
      </label>
    );
  }
  function close() {
    const next = new URLSearchParams(params);
    next.delete("import");
    next.delete("target");
    next.delete("tab");
    setParams(next);
  }
  if (upload.isSuccess) {
    const d = upload.data;
    const selection = new URLSearchParams({
      dataset: d.id,
      version: String(d.current_version),
    });
    return (
      <Card className="stack">
        <h2>Import complete</h2>
        <Facts
          data={{
            Dataset: d.name,
            Version: d.current_version,
            parquet_sha256: d.latest_version?.parquet_sha256,
          }}
        />
        <div className="row wrap">
          <Link
            className="btn primary"
            to={"/datasets?" + selection + "&tab=summary"}
          >
            Open Dataset Details
          </Link>
          <Link className="btn" to={"/?" + selection}>
            Overview
          </Link>
        </div>
      </Card>
    );
  }
  return (
    <Card className="stack">
      <div className="row wrap spread">
        <h2>Import Dataset</h2>
        <Button disabled={busy} variant="ghost" onClick={close}>
          Close import
        </Button>
      </div>
      <ol className="steps">
        {steps.map((name, i) => (
          <li key={name} aria-current={i === step ? "step" : undefined}>
            {i + 1}. {name}
          </li>
        ))}
      </ol>
      <h2 aria-live="polite">{steps[step]}</h2>
      {step === 0 && (
        <>
          <label
            className="drop-zone"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              if (!busy) {
                choose(e.dataTransfer.files[0]);
                preview.reset();
              }
            }}
          >
            <UploadCloud /> Drop a .csv or .parquet file here, or choose a file
            <Input
              type="file"
              aria-label="Select File"
              accept=".csv,.parquet"
              disabled={busy}
              onChange={(e) => {
                choose(e.target.files?.[0]);
                preview.reset();
              }}
            />
            {file && (
              <strong>
                {file.name} · {formatBytes(file.size)}
              </strong>
            )}
          </label>
          {problem && <p role="alert">{problem}</p>}
          <label>
            Import into
            <Select
              value={target}
              disabled={busy}
              onChange={(e) => setTarget(e.target.value)}
            >
              <option value="">New dataset</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} · new version v{d.current_version + 1}
                </option>
              ))}
            </Select>
          </label>
          {target && !existing && (
            <p role="alert">Choose an available dataset.</p>
          )}
          <h2>Upload limits</h2>
          <Load query={limits}>
            {(c) => (
              <Facts
                data={formatUploadLimits(
                  c.upload_limits as Record<string, unknown>,
                )}
              />
            )}
          </Load>
        </>
      )}
      {step === 1 && p && (
        <>
          <p>
            {p.original_filename} · First {p.preview_rows.slice(0, 10).length}{" "}
            rows. Preview leaves the library unchanged.
          </p>
          <Records rows={p.preview_rows.slice(0, 10)} columns={columns} />
          <h2>Required fields</h2>
          <div className="mapping">{required.map(selector)}</div>
          <h2>Optional fields</h2>
          <div className="mapping">{optional.map(selector)}</div>
          {duplicate && (
            <p role="alert">A source column can only be mapped once.</p>
          )}
          {missing.length > 0 && (
            <p role="alert">Select columns for {missing.join(", ")}.</p>
          )}
          {!duplicate &&
            !missing.length &&
            validated === json &&
            !p.mapping_ready && (
              <p role="alert">
                Mapping did not pass validation. Check duplicate columns and
                invalid rows.
              </p>
            )}
          {validated !== json && (
            <small>Re-validate changes before continuing.</small>
          )}
          <div>
            <Button
              disabled={busy || duplicate || !!missing.length}
              onClick={() => preview.mutate(false)}
            >
              Re-validate Mapping
            </Button>
          </div>
        </>
      )}
      {step === 2 && p && <Validation preview={p} />}
      {step === 3 && p && (
        <form
          className="stack"
          id="commit"
          onSubmit={handleSubmit((values) => {
            if (valid && !busy) upload.mutate(values);
          })}
        >
          <Facts
            data={{
              File: file?.name,
              Destination: existing
                ? existing.name + " · next immutable version"
                : "New dataset",
              "Accepted rows": p.validation_summary?.accepted_rows,
              "Rejected rows": p.validation_summary?.rejected_rows,
              "Column mapping": p.effective_mapping,
            }}
          />
          {existing && (
            <small>
              Existing dataset metadata and all earlier versions are preserved.
            </small>
          )}
          <label>
            Dataset name
            <Input readOnly={!!existing || busy} {...register("name")} />
          </label>
          {errors.name && <p role="alert">{errors.name.message}</p>}
          <label>
            Description
            <Input readOnly={!!existing || busy} {...register("description")} />
          </label>
          {errors.description && (
            <p role="alert">{errors.description.message}</p>
          )}
        </form>
      )}
      {(preview.error || upload.error) && (
        <p role="alert">{(preview.error ?? upload.error)?.message}</p>
      )}
      <div className="row wrap">
        {step > 0 && (
          <Button
            disabled={busy}
            onClick={() => {
              go(step - 1);
              preview.reset();
              upload.reset();
            }}
          >
            Back
          </Button>
        )}
        {step === 3 ? (
          <Button
            form="commit"
            type="submit"
            variant="primary"
            disabled={busy || !valid}
          >
            {busy ? "Importing…" : "Confirm Import"}
          </Button>
        ) : (
          <Button
            variant="primary"
            disabled={
              busy ||
              !file ||
              !!problem ||
              !!(target && !existing) ||
              (step === 1 && !valid)
            }
            onClick={() => (step === 0 ? preview.mutate(true) : go(step + 1))}
          >
            {busy ? "Checking…" : "Next"}
          </Button>
        )}
      </div>
    </Card>
  );
}
