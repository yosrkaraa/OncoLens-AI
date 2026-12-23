import { useState } from "react";

import { Link, NavLink } from "react-router-dom";
import { ArrowRight, ChevronRight } from "lucide-react";

import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  LineChart,
  Line,
  ReferenceLine,
} from "recharts";
import {
  type Row,
  paths,
  names,
  fmt,
  pct,
  pink,
  purple,
  Table,
  Metrics,
  Panel,
  Bars,
  Hist,
} from "./shared";
export function Evaluation({ m }: { m: Row }) {
  const [key, set] = useState("Final BO1 candidate");
  const a = m.bo1,
    b = m.bo2,
    c = m.bo3,
    curve = a?.curves[key];
  return (
    <>
      {a && (
        <Panel title="Supervised classification · held out">
          <p>
            {a.name} · {a.strategy} · {a.features} inputs
          </p>
          <pre>{a.details}</pre>
          <Table rows={a.comparison} />
          <select
            value={key}
            aria-label="ROC model"
            onChange={(e) => set(e.target.value)}
          >
            {Object.keys(a.curves).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <div className="two">
            <div>
              <h4>ROC · false vs true positive rate</h4>
              <ResponsiveContainer width="100%" height={245}>
                <LineChart data={curve.points}>
                  <XAxis type="number" dataKey="x" domain={[0, 1]} />
                  <YAxis width={36} domain={[0, 1]} />
                  <CartesianGrid />
                  <Tooltip />
                  <ReferenceLine
                    segment={[
                      { x: 0, y: 0 },
                      { x: 1, y: 1 },
                    ]}
                    strokeDasharray="4 4"
                  />
                  <Line dataKey="y" stroke={pink} strokeWidth={3} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div>
              <h4>Confusion matrix</h4>
              <Table
                rows={curve.matrix.map(([B, M]: number[], i: number) => ({
                  Actual: i ? "Malignant" : "Benign",
                  "Predicted B": B,
                  "Predicted M": M,
                }))}
              />
            </div>
          </div>
          <details>
            <summary>Five-fold training results</summary>
            <h4>Baseline</h4>
            <Table rows={a.baseline} />
            <h4>Tuned</h4>
            <Table rows={a.cv} />
            <h4>Feature experiments</h4>
            <Table rows={a.experiments} />
          </details>
        </Panel>
      )}
      {b && (
        <Panel title="Clustering · internal metrics">
          <p>Held-out assignments in standardized measurement space</p>
          <Metrics data={b.metrics} />
          <h4>Training comparison</h4>
          <Table rows={b.comparison} />
          {!b.db && (
            <p>
              No DBSCAN solution met the coverage, size and group count
              constraints.
            </p>
          )}
        </Panel>
      )}
      {c && (
        <Panel title="Anomaly detection · synthetic proxy">
          <p>
            Original held-out rows versus corrupted copies. Genuine anomaly
            labels are unavailable.
          </p>
          <Metrics data={c.metrics} />
          <h4>Validation search</h4>
          <Table rows={c.comparison} />
        </Panel>
      )}
    </>
  );
}
function Profile({ b, r }: { b: Row; r?: Row }) {
  return (
    <>
      <Panel title="Principal component projection">
        <p>
          PC1 × PC2 · Standardized training measurements
          {r ? " · Black marks your observation" : ""}
        </p>
        <ResponsiveContainer width="100%" height={330}>
          <ScatterChart>
            <CartesianGrid stroke="#eddfee" />
            <XAxis dataKey="x" name="PC1" type="number" />
            <YAxis width={40} dataKey="y" name="PC2" type="number" />
            <Tooltip />
            {b.sizes.map((_: number, i: number) => (
              <Scatter
                key={i}
                name={"Cluster " + i}
                data={b.points.filter((p: Row) => p.group === i)}
                fill={i ? pink : purple}
                opacity={0.62}
              />
            ))}
            {r && (
              <Scatter
                data={[r.point]}
                name="Input"
                shape="star"
                fill="black"
              />
            )}
          </ScatterChart>
        </ResponsiveContainer>
      </Panel>
      <div className="two">
        {b.profiles.map((p: Row, i: number) => (
          <Panel key={i} title={"Cluster " + i + " · " + b.sizes[i] + " rows"}>
            <p>
              {i ? "Pink" : "Violet"} · Mean deviation in standard deviations
            </p>
            <Bars data={p} />
          </Panel>
        ))}
      </div>
    </>
  );
}
export function Results({ i, m, r }: { i: number; m: Row; r?: Row }) {
  let [local, set] = useState(false);
  const a = m.bo1,
    b = m.bo2,
    c = m.bo3;
  const empty = (
    <Panel title="Explore a real example">
      <p>
        Load a held-out observation or enter 30 measurements to see all three
        results.
      </p>
      <Link className="primary" to="/analysis">
        Start Analysis <ArrowRight />
      </Link>
    </Panel>
  );
  if (i === 4)
    return (
      <>
        <div className="actions">
          {["Global", "Local"].map((n, j) => (
            <button
              key={n}
              className={local === !!j ? "primary" : ""}
              onClick={() => set(!!j)}
            >
              {n}
            </button>
          ))}
        </div>
        {local ? (
          r ? (
            <>
              <Panel title="LIME-style weighted ridge">
                <p>
                  Local probability slopes per standardized unit · weighted R²{" "}
                  {fmt(r.r2)} · 1,000 perturbations
                </p>
                <Bars data={r.lime} />
              </Panel>
              <Local r={r} />
              <Panel title="Centroid distances">
                <Metrics data={distances(r)} />
              </Panel>
              <Local r={r} anomaly />
            </>
          ) : (
            empty
          )
        ) : (
          <>
            <p>
              Charts show the ten largest absolute values. Pink indicates
              positive values and violet indicates negative values.
            </p>
            <div className="two">
              {[
                ["Ante-hoc · logistic log-odds", a.lr],
                ["Post-hoc · permutation F1 decrease", a.perm],
                ["Probability · mean absolute Shapley", a.shap],
                ["Atypicality · mean absolute Shapley", c.shap],
              ].map(([n, data]) => (
                <Panel key={n} title={n}>
                  <Bars data={data} />
                </Panel>
              ))}
            </div>
            <p>
              Shapley estimates average 20 held-out rows with 20 sampled paths
              each.
            </p>
            <Profile b={b} />
          </>
        )}
      </>
    );
  return (
    <>
      <div className="actions">
        {r && (
          <Link className="primary" to="/what-if">
            What-if analysis
          </Link>
        )}
        {names.map((n, j) => (
          <NavLink className="btn" key={j} to={paths[j + 7]}>
            {n}
          </NavLink>
        ))}
      </div>
      {r?.outside.length > 0 && (
        <p role="alert">Outside training ranges · {r?.outside.join(", ")}</p>
      )}
      {!r && empty}
      {i === 7 && (
        <>
          {r && (
            <>
              <Panel title={r.label}>
                <Metrics
                  data={{
                    "Estimated P(malignant)": pct(r.probability),
                    "Estimated P(benign)": pct(1 - r.probability),
                  }}
                />
                <p>
                  The label comes from the classifier. Probability refers to its
                  learned WDBC classes and is not an individual risk estimate.
                </p>
              </Panel>
              <Local r={r} />
            </>
          )}
          <Panel title={a.name + " · held-out performance"}>
            <Metrics data={a.metrics} />
          </Panel>
        </>
      )}
      {i === 8 && (
        <>
          <Panel title={r ? "Assigned cluster " + r.group : b.name}>
            <p>
              {b.representation} · Clusters describe similar morphology and have
              no clinical stage ordering. The nearest centroid determines
              assignment.
            </p>
            {r && <Metrics data={distances(r)} />}
          </Panel>
          <Profile b={b} r={r} />
        </>
      )}
      {i === 9 && (
        <>
          <Panel
            title={
              r
                ? r.flag
                  ? "Flagged for review"
                  : "Below or at threshold"
                : c.name
            }
          >
            <p>
              {c.name} · {c.representation}. Unusual measurements may merit
              review. A flag does not imply malignancy.
            </p>
            {r && (
              <>
                <Metrics
                  data={{
                    Score: fmt(r.score),
                    "Training 95th percentile": fmt(r.threshold),
                  }}
                />
                <meter
                  className="w-full"
                  min={0}
                  max={Math.max(r.threshold * 1.5, r.score)}
                  high={r.threshold}
                  value={r.score}
                />
              </>
            )}
            <h4>Training score distribution</h4>
            <Hist values={c.distribution} />
          </Panel>
          {r && <Local r={r} anomaly />}
        </>
      )}
      {r && (
        <Link className="btn" to="/xai">
          Explainable AI <ChevronRight />
        </Link>
      )}
    </>
  );
}
function distances(r: Row) {
  return Object.fromEntries(
    r.distances.map((x: number, i: number) => ["Distance to " + i, x]),
  );
}
function Local({ r, anomaly = false }: { r: Row; anomaly?: boolean }) {
  return (
    <Panel
      title={
        "Local Shapley contributions · " +
        (anomaly ? "atypicality" : "malignant probability")
      }
    >
      <p>
        Sampled baseline {fmt(anomaly ? r.reference : r.base)} · Pink raises the
        output and violet lowers it. Showing the ten largest effects across 20
        paths.
      </p>
      <Bars data={anomaly ? r.attr : r.shap} />
    </Panel>
  );
}
export function Project() {
  return (
    <>
      {[
        [
          "Business understanding",
          "Support classification, discover morphological profiles and identify unusual measurements for review.",
        ],
        [
          "Data understanding",
          "Inspect public WDBC measurements of cell nuclei. Each observation summarizes ten properties by mean, standard error and worst value.",
        ],
        [
          "Data preparation",
          "Remove duplicate rows, exclude identifiers and encode malignant as 1. Split 80/20 with stratification and seed 42. Derive circularity, two size ratios, concavity difference and relative radius error.",
        ],
        [
          "Modeling",
          "Compare logistic regression, random forests and neural networks with five-fold CV. Test four representations for clustering and novelty detection.",
        ],
        [
          "Evaluation",
          "Prioritize recall in training. Evaluate classification on held-out labels, cluster separation without labels and anomaly detection on synthetic corruptions.",
        ],
        [
          "Deployment",
          "Reload fitted pipelines from disk. K-means assigns unseen observations directly and LOF uses novelty mode.",
        ],
        [
          "Explainable AI",
          "Inspect logistic coefficients, permutation importance, local ridge surrogates, sampled Shapley contributions and cluster means.",
        ],
      ].map(([n, p], i) => (
        <Panel key={n} title={"0" + (i + 1) + "  " + n}>
          <p>{p}</p>
        </Panel>
      ))}
    </>
  );
}
