import { useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  HashRouter,
  Link,
  NavLink,
  useLocation,
  useNavigate,
} from "react-router-dom";
import {
  ArrowRight,
  ArrowUpRight,
  Database,
  Menu,
  X,
  Plus,
  Dna,
  ShieldCheck,
} from "lucide-react";
import { MotionConfig, motion, useReducedMotion } from "framer-motion";

import {
  type Row,
  nav,
  paths,
  names,
  icons,
  titles,
  pink,
  purple,
  api,
} from "./shared";
import "@fontsource-variable/manrope";
import "@fontsource/dm-serif-display";
import "@fontsource/dm-serif-display/400-italic.css";
import "./style.css";
import { Dataset, Analysis, Studio } from "./workspace";
import { WhatIf } from "./WhatIf";
import { Evaluation, Results, Project } from "./research";
export function Home() {
  const reduce = useReducedMotion();
  return (
    <>
      <section
        className="hero"
        onPointerMove={(e) => {
          if (!reduce)
            e.currentTarget.style.setProperty(
              "--shift",
              (e.clientX / window.innerWidth - 0.5) * 14 + "px",
            );
        }}
      >
        <div className="art" />
        <div className="dust">
          {Array.from({ length: 14 }, (_, i) => (
            <i
              key={i}
              style={{
                left: 46 + ((i * 17) % 53) + "%",
                top: 10 + ((i * 31) % 84) + "%",
                animationDelay: -i + "s",
              }}
            />
          ))}
        </div>
        <div className="wrap relative">
          <div className="eyebrow">
            <Dna size={18} /> Explainable machine learning
          </div>
          <h1>
            Breast cancer
            <br />
            <em>intelligence.</em>
          </h1>
          <p>
            Explore breast tumor morphology through classification, clustering,
            and anomaly detection on the Wisconsin Diagnostic dataset.
          </p>
          <div className="actions">
            <Link className="primary" to="/analysis">
              Start Analysis <ArrowRight />
            </Link>
            <Link className="btn" to="/dataset">
              <Database /> Explore Dataset
            </Link>
          </div>
        </div>
        <div className="caption">
          <span /> Cellular morphology
        </div>
      </section>
      <section className="wrap objectives">
        <div className="eyebrow">Research objectives</div>
        <div className="cards">
          {names.map((n, i) => {
            let Icon = icons[i];
            return (
              <motion.div
                key={n}
                initial={{ opacity: 0, y: 12 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.09 }}
              >
                <Link to={paths[7 + i]}>
                  <div className="flex items-center gap-4">
                    <b>
                      <Icon />
                    </b>
                    <small>BO 0{i + 1}</small>
                    <ArrowUpRight className="ml-auto" />
                  </div>
                  <h3>{n}</h3>
                  <p>
                    {
                      [
                        "Estimate the probability of a malignant label from nuclear measurements.",
                        "Discover groups of tumors with similar morphological features.",
                        "Flag unusual measurement patterns for further review.",
                      ][i]
                    }
                  </p>
                </Link>
              </motion.div>
            );
          })}
        </div>
      </section>
    </>
  );
}
function App() {
  const { pathname } = useLocation(),
    page = Math.max(0, paths.indexOf(pathname)),
    navigate = useNavigate();
  const [open, toggle] = useState(false),
    [d, data] = useState<Row>(),
    [m, models] = useState<Row>({}),
    [r, result] = useState<Row>(),
    [err, error] = useState("");
  function reload() {
    Promise.all([api("dataset/summary"), api("evaluation")])
      .then(([ds, ev]) => {
        data(ds);
        models(ev);
        error("");
        result((old) =>
          old &&
          old.versions.every(
            (v: string, i: number) => ev["bo" + (i + 1)]?.version === v,
          )
            ? old
            : undefined,
        );
      })
      .catch((e) => error(e.message));
  }
  useEffect(() => {
    reload();
  }, []);
  useEffect(() => {
    window.scrollTo(0, 0);
    toggle(false);
    if (page >= 3) reload();
  }, [page]);
  const ready = Object.keys(m).length === 3;
  return (
    <>
      <header>
        <div className="wrap">
          <Link to="/" className="brand">
            <svg width="40" height="40" viewBox="0 0 42 42" aria-hidden="true">
              <defs>
                <linearGradient id="g" x2="1" y2="1">
                  <stop stopColor={pink} />
                  <stop offset="1" stopColor={purple} />
                </linearGradient>
              </defs>
              {Array.from({ length: 6 }, (_, i) => (
                <ellipse
                  key={i}
                  cx="21"
                  cy="13"
                  rx="8"
                  ry="11"
                  fill="none"
                  stroke="url(#g)"
                  strokeWidth="1.6"
                  transform={"rotate(" + i * 60 + " 21 21)"}
                />
              ))}
              <circle cx="21" cy="21" r="4" fill={pink} />
            </svg>
            OncoLens <span>AI</span>
          </Link>
          <nav className={open ? "open" : ""}>
            {nav.map((n, i) => (
              <NavLink key={i} to={paths[i]} onClick={() => toggle(false)}>
                {n}
              </NavLink>
            ))}
            <NavLink to="/what-if" onClick={() => toggle(false)}>
              What-if
            </NavLink>
          </nav>
          <Link to="/analysis" className="primary">
            <Plus />
            New Analysis
          </Link>
          <button
            aria-label="Menu"
            aria-expanded={open}
            className="menu"
            onClick={() => toggle(!open)}
          >
            {open ? <X /> : <Menu />}
          </button>
        </div>
      </header>
      <motion.main
        key={page}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.32 }}
      >
        {!page ? (
          <Home />
        ) : (
          <div className="wrap page">
            <div className="eyebrow">
              <Dna size={17} />
              {page >= 7 && page <= 9
                ? "Research objective 0" + (page - 6)
                : "OncoLens AI · Research workspace"}
            </div>
            <h2>{titles[page]}</h2>
            {err ? (
              <p role="alert">
                API unavailable · {err} <button onClick={reload}>Retry</button>
              </p>
            ) : !d ? (
              "Loading…"
            ) : page === 1 ? (
              <Dataset d={d} />
            ) : page === 2 ? (
              <Studio models={m} reload={reload} />
            ) : page === 5 ? (
              <Project />
            ) : page === 6 ? (
              <Analysis
                d={d}
                finish={(x) => {
                  result(x);
                  navigate("/bo1");
                }}
              />
            ) : !ready && !(page === 3 && Object.keys(m).length) ? (
              <Link className="btn" to="/training">
                Train models first <ArrowRight />
              </Link>
            ) : page === 3 ? (
              <Evaluation m={m} />
            ) : page === 10 ? (
              <WhatIf
                d={d}
                current={
                  r ? { values: r.values, exampleId: r.exampleId } : undefined
                }
              />
            ) : (
              <Results i={page} r={r} m={m} />
            )}
          </div>
        )}
      </motion.main>
      <footer>
        <ShieldCheck size={17} /> Academic research prototype · Not a clinical
        diagnostic system
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <MotionConfig reducedMotion="user">
    <HashRouter>
      <App />
    </HashRouter>
  </MotionConfig>,
);
