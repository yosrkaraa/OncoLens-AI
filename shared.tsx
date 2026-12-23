import React from "react";

import { ScanLine, Orbit, Activity } from "lucide-react";

import {
  ResponsiveContainer,
  XAxis,
  YAxis,
  Tooltip,
  BarChart,
  Bar,
} from "recharts";
export type Row = Record<string, any>;
export const nav = [
  "Home",
  "Dataset",
  "Training",
  "Evaluation",
  "Explainable AI",
  "Project",
];
export const paths = [
  "/",
  "/dataset",
  "/training",
  "/evaluation",
  "/xai",
  "/project",
  "/analysis",
  "/bo1",
  "/bo2",
  "/bo3",
  "/what-if",
];
export const names = [
  "Classification",
  "Tumor segmentation",
  "Anomaly detection",
];
export const icons = [ScanLine, Orbit, Activity];
export const titles = [
  "",
  "Dataset explorer",
  "Model training studio",
  "Model evaluation",
  "Explainable AI",
  "CRISP-DM overview",
  "New analysis",
  ...names,
  "What-if analysis",
];
export const fmt = (x: any) => (typeof x === "number" ? +x.toPrecision(5) : x);
export const pct = (x: number) =>
  x > 0 && x < 0.00005
    ? "<0.01%"
    : x < 1 && x > 0.99995
      ? ">99.99%"
      : (100 * x).toFixed(2) + "%";
export const pink = "#d42479",
  purple = "#7134a4";
export async function api(path: string, body?: Row) {
  const r = await fetch(
    "/api/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  if (!r.ok) {
    const msg = (await r.json()).detail;
    throw Error(
      typeof msg === "string"
        ? msg
        : "Check that all 30 measurements are numbers within their displayed WDBC ranges.",
    );
  }
  return r.json();
}
export function Table({ rows }: { rows: Row[] }) {
  return rows.length ? (
    <div className="scroll">
      <table>
        <thead>
          <tr>
            {Object.keys(rows[0]).map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {Object.entries(r).map(([k, x]) => (
                <td key={k}>{fmt(x)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  ) : (
    <p>No matches</p>
  );
}
export function Metrics({ data }: { data: Row }) {
  return (
    <div className="metrics">
      {Object.entries(data).map(([k, v]) => (
        <div key={k}>
          {k}
          <strong>{fmt(v)}</strong>
        </div>
      ))}
    </div>
  );
}
export function Panel({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="panel">
      <h3>{title}</h3>
      {children}
    </section>
  );
}
export function Bars({ data }: { data: Row }) {
  let arr = Object.entries(data).sort(
      (a, b) => Math.abs(b[1]) - Math.abs(a[1]),
    ),
    max = Math.abs(arr[0][1]) || 1;
  return (
    <div className="bars">
      {arr.slice(0, 10).map(([k, x]) => (
        <div key={k}>
          <span>{k}</span>
          <div>
            <i
              style={{
                width: (Math.abs(x) / max) * 50 + "%",
                background: x >= 0 ? pink : purple,
                left: (x >= 0 ? 50 : 50 + (x / max) * 50) + "%",
              }}
            />
          </div>
          {fmt(x)}
        </div>
      ))}
    </div>
  );
}
export function Hist({ values }: { values: number[] }) {
  let lo = Math.min(...values),
    step = (Math.max(...values) - lo) / 18 || 1,
    bins = Array.from({ length: 18 }, (_, i) => ({
      from: fmt(lo + i * step),
      count: 0,
    }));
  values.forEach(
    (v) => bins[Math.min(17, Math.floor((v - lo) / step))].count++,
  );
  return (
    <ResponsiveContainer width="100%" height={230}>
      <BarChart data={bins}>
        <XAxis dataKey="from" />
        <YAxis width={34} />
        <Tooltip />
        <Bar dataKey="count" fill={purple} radius={[5, 5, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}
