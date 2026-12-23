import time
from threading import Thread, Lock
from contextlib import asynccontextmanager
from sqlalchemy.exc import SQLAlchemyError
import database
from typing import Literal, Annotated
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from data import df, X, test, root
import models

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        database.initialize()
        yield
    finally:
        database.engine.dispose()


app = FastAPI(
    lifespan=lifespan,
    title="OncoLens AI", description="Academic prototype for public WDBC measurements."
)
bundles = models.load()
feature_stats = X.describe().T.rename_axis("Feature").reset_index().to_dict("records")
lock = Lock()
job = dict(running=False, progress=0, logs=[], elapsed=0, error=None)


@app.get("/api/dataset/summary")
def summary():
    return dict(
        n=len(df),
        features=list(X.columns),
        missing=int(df.isna().sum().sum()),
        types=df.dtypes.astype(str).to_dict(),
        counts=df.diagnosis.value_counts().to_dict(),
        stats=feature_stats,
        corr=X.corr().values.tolist(),
        rows=df.to_dict("records"),
    )


@app.get("/api/dataset/examples")
def examples():
    return [dict(id=int(df.id.loc[i]), values=test.loc[i].tolist()) for i in test.index]


@app.get("/api/models")
def metadata():
    return {
        k: {f: b["info"][f] for f in ["name", "date", "version", "seconds", "metrics"]}
        for k, b in bundles.copy().items()
    }


@app.get("/api/evaluation")
def evaluation():
    return {k: b["info"] for k, b in bundles.copy().items()}


class Training(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: Literal["all", "bo1", "bo2", "bo3"] = "all"


def train(keys):
    total = sum(dict(bo1=11, bo2=8, bo3=6)[k] for k in keys)
    try:
        for key in keys:

            def log(msg):
                with lock:
                    job["logs"].append(
                        f"{time.monotonic()-job['start']:.1f}s  {key.upper()} · {msg}"
                    )
                    job["progress"] = min(99, int(len(job["logs"]) * 100 / total))

            bundles[key] = models.fit(key, log)
        job["progress"] = 100
    except Exception as e:
        job["error"] = f"{key} · {type(e).__name__} · {e}"
    finally:
        with lock:
            job.update(running=False, elapsed=time.monotonic() - job["start"])


@app.post("/api/train", status_code=202)
def launch(request: Training):
    with lock:
        if job["running"]:
            raise HTTPException(409, "Training already in progress.")
        job.update(
            running=True, logs=[], error=None, progress=0, start=time.monotonic()
        )
        keys = (
            list(models.functions)
            if request.objective == "all"
            else [request.objective]
        )
        Thread(target=train, args=(keys,), daemon=True).start()
    return status()


@app.get("/api/train/status")
def status():
    with lock:
        return dict(
            job,
            logs=job["logs"].copy(),
            elapsed=(
                time.monotonic() - job["start"] if job["running"] else job["elapsed"]
            ),
        )


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    values: list[
        Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
    ] = Field(min_length=30, max_length=30)


def run(row, local):
    for value, stats in zip(row.values, feature_stats, strict=True):
        if not stats["min"] <= value <= stats["max"]:
            raise HTTPException(
                422,
                f"{stats['Feature']} must be between {stats['min']} and {stats['max']} inclusive.",
            )
    if len(bundles) != 3:
        raise HTTPException(409, "Train all three objectives in Training Studio first.")
    return models.analyze_observation(row.values, bundles.copy(), local)


@app.post("/api/predict")
def predict(row: Observation):
    return run(row, False)


@app.post("/api/explain")
def explain(row: Observation):
    return run(row, True)


@app.post("/api/observations", status_code=201)
def submit_observation(row: Observation):
    """Run the trained models once and commit the form submission before returning."""
    result = run(row, True)
    try:
        observation_id = database.save_observation(row.values, result)
    except SQLAlchemyError as exc:
        raise HTTPException(
            503, "Could not confirm the save. Check the PostgreSQL connection."
        ) from exc
    return {**result, "observation_id": observation_id}


if (root / "dist").exists():
    app.mount("/", StaticFiles(directory=root / "dist", html=True), name="frontend")
