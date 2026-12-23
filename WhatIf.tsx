import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  FlaskConical,
  RotateCcw,
  SlidersHorizontal,
  Undo2,
} from "lucide-react";
import { api, fmt, pct, type Row } from "./shared";
import { Measurement, typicalIncrement } from "./workspace";
import "./whatif.css";

type Sample = { id: number; values: number[] };
type Output = {
  probability: number;
  label: string;
  group: number;
  distances: number[];
  score: number;
  threshold: number;
  flag: boolean;
  versions: string[];
  outside: string[];
  shap: Record<string, number>;
  attr: Record<string, number>;
  lime: Record<string, number>;
  r2: number;
};
type Current = { values: number[]; exampleId?: number };
const signed = (v: number) => (v > 0 ? "+" : "") + fmt(v);
const methods = {
  shap: "Classification · Shapley",
  attr: "Anomaly · Shapley",
  lime: "Classification · LIME-style",
};

function Effects({
  a,
  b,
  edited,
}: {
  a?: Output;
  b?: Output;
  edited: string[];
}) {
  const [kind, method] = useState<keyof typeof methods>("shap");
  const [all, expand] = useState(false);
  if (!a || !b) return null;
  const entries = Object.keys(a[kind])
    .map((name) => ({
      name,
      original: a[kind][name],
      simulation: b[kind][name],
      change: b[kind][name] - a[kind][name],
    }))
    .sort(
      (x, y) =>
        Math.abs(y.change) - Math.abs(x.change) ||
        Math.abs(y.original) - Math.abs(x.original),
    );
  const scale =
    Math.max(
      ...entries.flatMap((x) => [Math.abs(x.original), Math.abs(x.simulation)]),
    ) || 1;
  return (
    <section className="panel effects">
      <div className="scenario-heading">
        <h3>Local explanations</h3>
        <select
          aria-label="Explanation method"
          value={kind}
          onChange={(e) => method(e.target.value as keyof typeof methods)}
        >
          {Object.entries(methods).map(([key, title]) => (
            <option key={key} value={key}>
              {title}
            </option>
          ))}
        </select>
      </div>
      <p>
        {kind === "lime" ? (
          <>
            Weighted ridge slopes per standardized unit. Local fit R² changes
            from {fmt(a.r2)} to {fmt(b.r2)}.
          </>
        ) : (
          <>
            Sampled Shapley contributions to{" "}
            {kind === "shap"
              ? "malignant probability"
              : "the atypicality score"}{" "}
            using the same 20 reference paths.
          </>
        )}{" "}
        Bars start at zero in the center. Left is negative and right is
        positive.
      </p>
      <div className="effect-row effect-labels">
        <span>Feature</span>
        <span>Contribution</span>
        <span>Original</span>
        <span>Simulated</span>
        <span>Change</span>
      </div>
      {entries.slice(0, all ? 30 : 8).map((x) => (
        <div className="effect-row" key={x.name} data-name={x.name}>
          <span>
            {x.name}
            {edited.includes(x.name) && <em>Edited</em>}
          </span>
          <div className="effect-track" aria-hidden="true">
            {[x.original, x.simulation].map((value, i) => (
              <i
                key={i}
                style={{
                  left: 50 + (50 * Math.min(value, 0)) / scale + "%",
                  width: (50 * Math.abs(value)) / scale + "%",
                }}
              />
            ))}
          </div>
          <span>{signed(x.original)}</span>
          <span>{signed(x.simulation)}</span>
          <span>{signed(x.change)}</span>
        </div>
      ))}
      <button type="button" onClick={() => expand(!all)}>
        {all ? "Show top 8" : "Show all 30 features"}
      </button>
      <p>
        Sorted by absolute change. Editing a single input can change the
        contributions of other features. These are model explanations and do not
        establish cause and effect.
      </p>
    </section>
  );
}

function Predictions({ a, b }: { a: Output; b: Output }) {
  return (
    <section className="panel prediction-pair">
      <h3>Model comparison</h3>
      <div className="scenario-heading">
        <strong>Malignant probability</strong>
        <span className="delta">
          {signed((b.probability - a.probability) * 100)} percentage points
        </span>
      </div>
      {[a, b].map((output, i) => (
        <div key={i} className="probability-line">
          <div>
            <span>{i ? "Simulated" : "Original"}</span>
            <b>
              {output.label} · {pct(output.probability)}
            </b>
          </div>
          <div className="probability-track">
            <i style={{ width: output.probability * 100 + "%" }} />
          </div>
        </div>
      ))}
      <div className="scenario-table">
        <div>
          <strong>Model output</strong>
          <b>Original</b>
          <b>Simulated</b>
        </div>
        <div>
          <span>Cluster</span>
          <span>{a.group}</span>
          <span>{b.group}</span>
        </div>
        {a.distances.map((v, i) => (
          <div key={i}>
            <span>Distance to centroid {i}</span>
            <span>{fmt(v)}</span>
            <span>{fmt(b.distances[i])}</span>
          </div>
        ))}
        <div>
          <span>Atypicality score</span>
          <span>{fmt(a.score)}</span>
          <span>{fmt(b.score)}</span>
        </div>
        <div>
          <span>Score above {fmt(a.threshold)}</span>
          <span>{a.flag ? "Flagged" : "No"}</span>
          <span>{b.flag ? "Flagged" : "No"}</span>
        </div>
      </div>
      <p>
        Clusters describe morphology. Atypicality flags unusual measurements and
        does not establish malignancy.
      </p>
      {[a, b].map(
        (out, i) =>
          out.outside.length > 0 && (
            <p key={i} role="alert">
              {i ? "Simulated" : "Original"} outside training ranges ·{" "}
              {out.outside.join(", ")}
            </p>
          ),
      )}
    </section>
  );
}

function Scenario({ d, values }: { d: Row; values: number[] }) {
  const [index, choose] = useState(0);
  const [draft, setDraft] = useState(() => values.map(String));
  const [baseline, setBaseline] = useState<Output>();
  const [result, setResult] = useState<{ key: string; output: Output }>();
  const [error, fail] = useState("");
  const [attempt, retry] = useState(0);
  const stats: { Feature: string; min: number; max: number }[] = d.stats;
  const { Feature: name, min, max } = stats[index];
  const edited = stats.flatMap((s, i) =>
    draft[i].trim() === "" || Number(draft[i]) !== values[i] ? [s.Feature] : [],
  );
  const invalid = stats.findIndex(
    (s, i) =>
      draft[i].trim() === "" ||
      !Number.isFinite(Number(draft[i])) ||
      Number(draft[i]) < s.min ||
      Number(draft[i]) > s.max,
  );
  const key = JSON.stringify(draft.map(Number));
  const modified = edited.length > 0;
  const comparison = !modified
    ? baseline
    : result?.key === key
      ? result.output
      : undefined;
  useEffect(() => {
    let active = true;
    fail("");
    api("explain", { values })
      .then((output) => {
        if (active) setBaseline(output);
      })
      .catch((e) => {
        if (active) fail(e.message);
      });
    return () => {
      active = false;
    };
  }, [values, attempt]);
  useEffect(() => {
    if (!baseline || !modified || invalid !== -1) return;
    let active = true;
    const timer = setTimeout(async () => {
      try {
        const output: Output = await api("explain", {
          values: JSON.parse(key),
        });
        if (!active) return;
        if (output.versions.join("|") !== baseline.versions.join("|"))
          throw Error(
            "The models changed. Refresh both predictions to compare the same versions.",
          );
        setResult({ key, output });
      } catch (e: any) {
        if (active) fail(e.message);
      }
    }, 400);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [baseline, key, modified, invalid]);
  function change(i: number, s: string) {
    setDraft((old) => old.map((value, j) => (i === j ? s : value)));
    if (baseline) fail("");
  }
  const increment = useMemo(() => typicalIncrement(d.rows, name), [d, name]);
  return (
    <>
      <div className="scenario-grid">
        <section className="panel editor">
          <div className="scenario-heading">
            <h3>
              <SlidersHorizontal size={20} /> Edit features
            </h3>
            <button
              type="button"
              disabled={!modified}
              onClick={() => {
                setDraft(values.map(String));
                if (baseline) fail("");
              }}
            >
              <RotateCcw />
              Reset
            </button>
          </div>
          <label>
            Measurement
            <select value={index} onChange={(e) => choose(+e.target.value)}>
              {["Mean", "Standard error", "Worst"].map((title, g) => (
                <optgroup key={title} label={title}>
                  {stats.slice(10 * g, 10 * g + 10).map((s, i) => (
                    <option key={s.Feature} value={10 * g + i}>
                      {s.Feature}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
          <p>
            Original value <b>{values[index]}</b>
          </p>
          <Measurement
            key={name}
            name={name}
            active={false}
            onSelect={() => {}}
            value={draft[index]}
            min={min}
            max={max}
            increment={increment}
            update={(s) => change(index, s)}
          />
          <input
            aria-label={"Adjust " + name}
            type="range"
            min={min}
            max={max}
            step="any"
            value={draft[index] || values[index]}
            onChange={(e) => {
              const n = e.target.valueAsNumber;
              change(
                index,
                n === min || n === max
                  ? String(n)
                  : n.toFixed(Math.max(0, increment.length - 2)),
              );
            }}
          />
          <div className="slider-bounds">
            <span>{min}</span>
            <span>{max}</span>
          </div>
          <h4>Changed features ({edited.length})</h4>
          {!modified && (
            <p>
              Move the slider or type a value. Results update automatically
              after you pause.
            </p>
          )}
          {stats.map(
            ({ Feature }, i) =>
              edited.includes(Feature) && (
                <div className="edit-row" key={Feature}>
                  <button type="button" onClick={() => choose(i)}>
                    {Feature}
                    <span>
                      {values[i]} → {draft[i] || "Enter a value"}
                    </span>
                  </button>
                  <button
                    type="button"
                    aria-label={"Restore " + Feature}
                    onClick={() => change(i, String(values[i]))}
                  >
                    <Undo2 />
                  </button>
                </div>
              ),
          )}
        </section>
        <div className="scenario-output" aria-live="polite">
          {error ? (
            <section className="panel" role="alert">
              {error}{" "}
              <button
                onClick={() => {
                  setBaseline(undefined);
                  setResult(undefined);
                  retry((n) => n + 1);
                }}
              >
                Refresh predictions
              </button>
            </section>
          ) : invalid !== -1 ? (
            <section className="panel" role="alert">
              Enter {stats[invalid].Feature} between {stats[invalid].min} and{" "}
              {stats[invalid].max} to compare results.
            </section>
          ) : baseline && comparison ? (
            <Predictions a={baseline} b={comparison} />
          ) : (
            <section className="panel pending">
              Computing model outputs and explanations…
            </section>
          )}
        </div>
      </div>
      <Effects
        a={baseline}
        b={error || invalid !== -1 ? undefined : comparison}
        edited={edited}
      />
    </>
  );
}

export function WhatIf({ d, current }: { d: Row; current?: Current }) {
  const [examples, setExamples] = useState<Sample[]>([]);
  const [source, select] = useState(current ? "current" : "0");
  const [error, fail] = useState("");
  useEffect(() => {
    api("dataset/examples")
      .then(setExamples)
      .catch((e) => fail(e.message));
  }, []);
  const selected = source === "current" && !current ? "0" : source;
  const values =
    selected === "current"
      ? current?.values
      : examples[Number(selected)]?.values;
  return (
    <div className="whatif">
      <div className="simulation-notice">
        <FlaskConical />
        <div>
          <strong>Educational simulation</strong>
          <br />
          These changes show how the trained models respond to hypothetical
          measurements. They do not predict clinical outcomes or treatment
          effects. Edited combinations may be unrealistic.
        </div>
      </div>
      <div className="scenario-heading source">
        <label>
          Original observation
          <select value={selected} onChange={(e) => select(e.target.value)}>
            {current && (
              <option value="current">
                Latest analysis
                {current.exampleId ? " · " + current.exampleId : ""}
              </option>
            )}
            {examples.map((r, i) => (
              <option key={r.id} value={i}>
                Held-out WDBC · {r.id}
              </option>
            ))}
          </select>
        </label>
        <Link className="btn" to="/analysis">
          Enter a new observation
        </Link>
      </div>
      {error && <p role="alert">{error}</p>}
      {values ? (
        <Scenario key={selected} d={d} values={values} />
      ) : (
        !error && <p>Loading observation…</p>
      )}
    </div>
  );
}
