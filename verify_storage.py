"""Verify the public example saved by submission.test.mjs, without adding rows."""
import sys
from unittest.mock import patch

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from fastapi.testclient import TestClient

from api import app
from data import X, df, train, test
from database import dataset, engine, observations


def count():
    with engine.connect() as conn:
        return conn.scalar(select(func.count()).select_from(observations))


with TestClient(app) as client:
    example = client.get("/api/dataset/examples").json()[0]
    payload = {"values": example["values"]}
    before = count()
    with engine.connect() as conn:
        stored = conn.execute(select(dataset).order_by(dataset.c.id)).mappings().all()
        assert len(stored) == 569 and stored == df.sort_values("id").to_dict("records")
        assert len(train) == 455 and len(test) == 114
        query = select(observations)
        if len(sys.argv) > 1:
            query = query.where(observations.c.id == int(sys.argv[1]))
        else:
            query = query.order_by(observations.c.id.desc()).limit(1)
        saved = conn.execute(query).mappings().one()
    assert [saved[k] for k in X.columns] == example["values"]
    result = client.post("/api/explain", json=payload).json()
    assert saved["predicted_classification"] == result["label"]
    assert saved["model_probability"] == result["probability"]
    assert saved["assigned_cluster"] == result["group"]
    assert saved["anomaly_score"] == result["score"]
    assert saved["submitted_at"].utcoffset() is not None
    assert client.post("/api/observations", json={"values": [0]*30}).status_code == 422
    with patch("database.save_observation", side_effect=SQLAlchemyError("test")):
        assert client.post("/api/observations", json=payload).status_code == 503
    assert count() == before
    print("PASS full dataset, saved values and model outputs, timestamp, validation, simulated save failure")
    print("Observation ID", saved["id"], "rows", before)
