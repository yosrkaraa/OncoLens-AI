import { CellGuide } from "./CellGuide";
import Decimal from "decimal.js-light";
import { useState, useEffect, useMemo } from "react";

import {
  ArrowRight,
  Database,
  Activity,
  RotateCcw,
  Minus,
  Plus,
} from "lucide-react";

import {
  type Row,
  names,
  fmt,
  pink,
  purple,
  api,
  Table,
  Metrics,
  Panel,
  Hist,
} from "./shared";
export function Dataset({ d }: { d: Row }) {
  const [feature, set] = useState("radius_mean"),
    [q, search] = useState(""),
    [filter, choose] = useState(""),
    [pair, hover] = useState([0, 1]);
  let f = d.features,
    rows = d.rows.filter(
      (r: Row) =>
        r.diagnosis.includes(filter) &&
        Object.values(r).join(" ").toLowerCase().includes(q.toLowerCase()),
    );
  return (
    <>
      <Metrics
        data={{
          Observations: d.n,
          Measurements: f.length,
          Missing: d.missing,
          Benign: d.counts.B,
          Malignant: d.counts.M,
        }}
      />
      <div className="two">
        <Panel title="Feature distribution">
          <select
            aria-label="Feature"
            value={feature}
            onChange={(e) => set(e.target.value)}
          >
            {f.map((k: string) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <Hist values={d.rows.map((r: Row) => r[feature])} />
          <p>Bin lower bound · observation count</p>
        </Panel>
        <Panel title="Pearson correlation">
          <p>
            {f[pair[0]]} × {f[pair[1]]} · {fmt(d.corr[pair[0]][pair[1]])}
          </p>
          <div className="heat">
            {d.corr.map((row: number[], i: number) =>
              row.map((v, j) => (
                <button
                  key={i + "-" + j}
                  aria-label={f[i] + " " + f[j] + " " + v}
                  onClick={() => hover([i, j])}
                  onFocus={() => hover([i, j])}
                  onMouseEnter={() => hover([i, j])}
                  style={{
                    background: v > 0 ? pink : purple,
                    opacity: 0.08 + 0.92 * Math.abs(v),
                  }}
                />
              )),
            )}
          </div>
          <p>Violet −1 · White 0 · Pink +1</p>
        </Panel>
      </div>
      <Panel title="Descriptive statistics">
        <Table
          rows={d.stats.map((r: Row) => ({ ...r, type: d.types[r.Feature] }))}
        />
      </Panel>
      <Panel title={"Observations (" + rows.length + ")"}>
        <div className="actions">
          <input
            placeholder="Search ID or value"
            aria-label="Search"
            onChange={(e) => search(e.target.value)}
          />
          <select aria-label="Class" onChange={(e) => choose(e.target.value)}>
            <option value="">All classes</option>
            <option value="B">Benign</option>
            <option value="M">Malignant</option>
          </select>
        </div>
        <p>
          ID · {d.types.id} / Diagnosis · {d.types.diagnosis}
        </p>
        <Table rows={rows} />
      </Panel>
    </>
  );
}
// Use the most common recorded decimal precision for this feature.
export function typicalIncrement(rows: Row[], name: string) {
  const counts = new Map<number, number>();
  for (const row of rows) {
    const places = new Decimal(row[name]).decimalPlaces();
    counts.set(places, (counts.get(places) ?? 0) + 1);
  }
  const [places] = [...counts].sort((a, b) => b[1] - a[1] || b[0] - a[0])[0];
  return new Decimal(10).pow(-places).toFixed();
}

export function Measurement({
  name,
  active,
  onSelect,
  value,
  increment,
  min,
  max,
  update,
}: {
  name: string;
  active: boolean;
  onSelect: () => void;
  value: string;
  increment: string;
  min: number;
  max: number;
  update: (value: string) => void;
}) {
  const numeric = Number(value);
  const outside = value !== "" && (numeric < min || numeric > max);
  const range = `${min} to ${max}`;
  function adjust(direction: number) {
    if (!value || numeric < min) {
      if (direction > 0) update(String(min));
      return;
    }
    if (numeric > max) {
      if (direction < 0) update(String(max));
      return;
    }
    if (
      (direction < 0 && numeric === min) ||
      (direction > 0 && numeric === max)
    )
      return;
    // Add to the typed value without snapping it to a step grid.
    const Exact = Decimal.clone({ precision: Math.max(32, value.length + 12) });
    const moved = new Exact(value).plus(
      direction > 0 ? increment : "-" + increment,
    );
    const digits = value.match(/\.(\d+)$/)?.[1].length ?? 0;
    update(
      moved.lt(min)
        ? String(min)
        : moved.gt(max)
          ? String(max)
          : moved.toFixed(Math.max(digits, moved.decimalPlaces())),
    );
  }
  return (
    <div
      className="measurement"
      data-active={active}
      onFocus={onSelect}
      onClick={onSelect}
    >
      <label htmlFor={name}>{name}</label>
      <div className="stepper">
        <button
          type="button"
          aria-label={`Decrease ${name} by ${increment}`}
          disabled={!value || numeric <= min}
          onClick={() => adjust(-1)}
        >
          <Minus />
        </button>
        <input
          required
          name={name}
          id={name}
          aria-label={name}
          aria-describedby={name + "-range"}
          aria-invalid={outside}
          type="number"
          step="any"
          min="0"
          max={max}
          inputMode="decimal"
          ref={(input) => {
            input?.setCustomValidity(
              outside ? `Enter ${name} within ${range}.` : "",
            );
          }}
          value={value}
          onChange={(e) => update(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === "ArrowUp" || e.key === "ArrowDown") {
              e.preventDefault();
              adjust(e.key === "ArrowUp" ? 1 : -1);
            }
          }}
        />
        <button
          type="button"
          aria-label={`Increase ${name} by ${increment}`}
          disabled={!!value && numeric >= max}
          onClick={() => adjust(1)}
        >
          <Plus />
        </button>
      </div>
      <span id={name + "-range"} className="feature-range">
        {outside ? "Outside range" : "WDBC range"} &middot; {range}
      </span>
    </div>
  );
}

export function Analysis({ d, finish }: { d: Row; finish: (x: Row) => void }) {
  let [step, go] = useState(0),
    [v, set] = useState<string[]>(Array(30).fill("")),
    [error, err] = useState(""),
    [busy, wait] = useState(false),
    [id, identify] = useState(""),
    [idx, next] = useState(0);
  const [selected, select] = useState(0);
  const group = d.features.slice(step * 10, step * 10 + 10);
  const increments = useMemo(
    () => d.features.map((name: string) => typicalIncrement(d.rows, name)),
    [d],
  );
  async function action(example = false) {
    wait(true);
    err("");
    try {
      if (example) {
        const rows = await api("dataset/examples"),
          r = rows[idx % rows.length];
        next(idx + 1);
        identify(r.id);
        set(r.values.map(String));
        go(0);
        select(0);
      } else if (step < 2) go(step + 1);
      else {
        const values = v.map(Number);
        finish({
          ...(await api("observations", { values })),
          values,
          exampleId: id,
        });
      }
    } catch (e: any) {
      err(e.message);
    } finally {
      wait(false);
    }
  }
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        action();
      }}
    >
      <fieldset disabled={busy}>
        <div className="actions">
          <button type="button" onClick={() => action(true)}>
            <Database />
            Load Real Dataset Example
          </button>
          <button
            type="button"
            onClick={() => {
              go(0);
              select(0);
              set(Array(30).fill(""));
              identify("");
              err("");
            }}
          >
            <RotateCcw />
            Reset
          </button>
          {id && "Held-out ID " + id}
        </div>
        <div className="steps">
          {["Mean", "Standard error", "Worst"].map((s, i) => (
            <span key={s} className={i <= step ? "current" : ""}>
              {i + 1}. {s}
            </span>
          ))}
        </div>
        <div className="analysis-grid">
          <CellGuide names={group} selected={selected} select={select} />
          <div className="entry-panel">
            <Panel
              title={
                ["Mean", "Standard error", "Worst"][step] + " measurements"
              }
            >
              <p className="step-description">
                {
                  [
                    "Average across the nuclei in the image.",
                    "Standard error of each measurement across nuclei.",
                    "Average of the three largest values for each measurement.",
                  ][step]
                }{" "}
                Select a field to explore it.
              </p>
              <div className="fields">
                {group.map((name: string, j: number) => {
                  const i = j + step * 10;
                  const { min, max } = d.stats[i];
                  return (
                    <Measurement
                      key={name}
                      name={name}
                      min={min}
                      max={max}
                      active={selected === j}
                      onSelect={() => select(j)}
                      increment={increments[i]}
                      value={v[i]}
                      update={(value) => {
                        set((previous) =>
                          previous.map((x, k) => (i === k ? value : x)),
                        );
                        identify("");
                      }}
                    />
                  );
                })}
              </div>
            </Panel>
            <p role="alert">{error}</p>
            <div className="actions">
              {step > 0 && (
                <button type="button" onClick={() => go(step - 1)}>
                  Back
                </button>
              )}
              <button className="primary">
                {busy ? "Working…" : step === 2 ? "Run All Models" : "Continue"}
                <ArrowRight />
              </button>
            </div>
          </div>
        </div>
      </fieldset>
    </form>
  );
}

export function Studio({
  models,
  reload,
}: {
  models: Row;
  reload: () => void;
}) {
  let [job, set] = useState<Row>({ running: true, logs: [], elapsed: 0 }),
    [err, error] = useState("");
  useEffect(() => {
    let active = true,
      was = false;
    async function tick() {
      try {
        const r = await api("train/status");
        if (active) {
          set(r);
          if (was && !r.running) reload();
          was = r.running;
        }
      } catch (e: any) {
        error(e.message);
      }
    }
    tick();
    const t = setInterval(tick, 1300);
    return () => {
      active = false;
      clearInterval(t);
    };
  }, []);
  async function run(objective: string) {
    error("");
    set({ ...job, running: true });
    try {
      set(await api("train", { objective }));
    } catch (e: any) {
      error(e.message);
    }
  }
  return (
    <>
      <button
        className="primary"
        disabled={job.running}
        onClick={() => run("all")}
      >
        Train All Models <Activity />
      </button>
      <Panel
        title={
          (job.running
            ? "Training"
            : job.error
              ? "Failed"
              : job.progress === 100
                ? "Completed"
                : "Ready") +
          " · " +
          job.elapsed.toFixed(1) +
          " s"
        }
      >
        <progress value={job.progress || 0} max="100" />
        <p role="alert">{err || job.error}</p>
        <pre aria-live="polite">{job.logs.join("\n")}</pre>
      </Panel>
      {names.map((n, i) => {
        let k = "bo" + (i + 1),
          m = models[k];
        return (
          <Panel key={n} title={n}>
            <button disabled={job.running} onClick={() => run(k)}>
              {m ? "Retrain" : "Train"} BO{i + 1}
            </button>
            {m && (
              <>
                <p>
                  {m.name} · v{m.version} · {new Date(m.date).toLocaleString()}{" "}
                  · {fmt(m.seconds)} s
                </p>
                <Metrics data={m.metrics} />
              </>
            )}
          </Panel>
        );
      })}
    </>
  );
}
