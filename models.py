"""Train and persist each objective independently. No notebook execution at runtime."""

import os
import time
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import method as m
from data import root, train, test, target, split

directory = root / "artifacts"
directory.mkdir(exist_ok=True)
functions = {"bo1": m.classification, "bo2": m.clustering, "bo3": m.anomaly}


def project(b, raw):
    rep = b["info"]["representation"]
    if rep == "Original Standardized":
        return b["original"].transform(raw)
    eng = m.engineer_features(raw)
    z = pd.DataFrame(b["scale"].transform(eng), columns=eng.columns, index=raw.index)
    if rep == "Correlation Selection":
        return z.drop(columns=b["drop"])
    return b["pca"].transform(z) if rep == "PCA" else z


def scores(b, raw):
    return m.anomaly_score(b["model"], m.transform_anomaly(raw, b["prep"]))


def global_mc(fn, seed):
    sample = test.sample(20, random_state=42)
    return (
        pd.DataFrame(
            [
                m.shapley_mc(fn, sample.loc[[idx]], train, 20, seed + i)[0]
                for i, idx in enumerate(sample.index)
            ]
        )
        .abs()
        .mean()
        .to_dict()
    )


def package(key, result, log):
    model = result[0]
    info = {}
    b = dict(model=model, info=info, schema=list(train.columns))
    if key == "bo1":
        _, name, strategy, estimators, metrics, lr, perm, cv, base, experiments = result
        curves = {}
        for title, est in estimators.items():
            x, y, _ = roc_curve(target, est.predict_proba(test)[:, 1])
            curves[title] = dict(
                points=[dict(x=a, y=c) for a, c in zip(x, y)],
                matrix=confusion_matrix(
                    target, est.predict(test), labels=[0, 1]
                ).tolist(),
            )
        log("Global probability attributions")
        info.update(
            name=name,
            strategy=strategy,
            details=str(model.steps[-1][1]),
            features=model.steps[-1][1].n_features_in_,
            metrics=metrics.iloc[-1].to_dict(),
            comparison=metrics.rename_axis("Model").reset_index().to_dict("records"),
            curves=curves,
            lr=lr.to_dict(),
            perm=perm.to_dict(),
            cv=cv.to_dict("records"),
            baseline=base.to_dict("records"),
            experiments=experiments.to_dict("records"),
            shap=global_mc(lambda x: model.predict_proba(x)[:, 1], 100),
        )
        b.update(scale=StandardScaler().fit(train))
    elif key == "bo2":
        _, rep, orig, scale, drop, pca, profiles, table, metrics, db = result
        b.update(original=orig, scale=scale, drop=drop, pca=pca)
        info.update(
            name="K-means",
            representation=rep,
            metrics=metrics.to_dict(),
            profiles=profiles.to_dict("records"),
            comparison=table.to_dict("records"),
            db=bool(db),
        )
        projection = PCA(n_components=2).fit(orig.transform(train))
        b["projection"] = projection
        info["points"] = [
            dict(x=x, y=y, group=int(g))
            for (x, y), g in zip(
                projection.transform(orig.transform(train)), model.labels_
            )
        ]
        info["sizes"] = np.bincount(model.labels_).tolist()
    else:
        _, prep, threshold, table, metrics, hist = result
        b.update(prep=prep, threshold=threshold)
        log("Global score attributions")
        info.update(
            name=table.iloc[0].Model,
            representation=table.iloc[0].Representation,
            metrics=metrics.to_dict(),
            threshold=threshold,
            distribution=hist.tolist(),
            comparison=table.to_dict("records"),
            shap=global_mc(lambda x: scores(b, x), 200),
        )
    return b


def fit(key, log=print):
    start = time.monotonic()
    with threadpool_limits(limits=1):
        result = functions[key](*split, log)
        return save(key, result, start, log)


def save(key, result, start, log=print):
    b = package(key, result, log)
    now = datetime.now(timezone.utc)
    b["info"].update(
        version=now.strftime("%Y%m%d-%H%M%S"),
        date=now.isoformat(),
        seconds=time.monotonic() - start,
    )
    path = directory / (key + ".joblib")
    joblib.dump(b, path.with_suffix(".part"), compress=3)
    os.replace(path.with_suffix(".part"), path)
    log("Saved " + key)
    return b


def load():
    return {
        k: joblib.load(directory / (k + ".joblib"))
        for k in functions
        if (directory / (k + ".joblib")).exists()
    }


def analyze_observation(values, bundles, explain=False):
    values = np.asarray(values, dtype=float)
    if values.shape != (30,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Enter 30 finite nonnegative measurements.")
    a, b, c = [bundles[k] for k in functions]
    raw = pd.DataFrame([values], columns=a["schema"])
    probability = lambda x: a["model"].predict_proba(x)[:, 1]
    unusual = lambda x: scores(c, x)
    z = project(b, raw)
    group = int(b["model"].predict(z)[0])
    score = float(unusual(raw)[0])
    shap, base, p = m.shapley_mc(probability, raw, train, 20)
    attr, ref, _ = m.shapley_mc(unusual, raw, train, 20)
    point = b["projection"].transform(b["original"].transform(raw))[0]
    result = dict(
        label="Malignant" if a["model"].predict(raw)[0] == 1 else "Benign",
        probability=float(probability(raw)[0]),
        base=base,
        shap=shap.to_dict(),
        group=group,
        distances=b["model"].transform(z)[0].tolist(),
        point=dict(x=point[0], y=point[1]),
        score=score,
        threshold=c["threshold"],
        flag=score > c["threshold"],
        reference=ref,
        attr=attr.to_dict(),
        outside=list(raw.columns[((raw < train.min()) | (raw > train.max())).iloc[0]]),
        versions=[bundles[k]["info"]["version"] for k in functions],
    )
    if explain:
        coeff, r2 = m.lime_style(a["model"], raw, train, a["scale"])
        result.update(lime=coeff.to_dict(), r2=r2)
    return result


if __name__ == "__main__":
    for key in functions:
        fit(key)
