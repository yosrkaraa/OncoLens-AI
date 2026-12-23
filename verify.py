import ast, json, pathlib
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)
reference = ast.literal_eval(
    json.loads(pathlib.Path("WDBC_CRISP_DM_Complete.ipynb").read_text(encoding="utf8"))[
        "cells"
    ][193]["outputs"][0]["data"]["text/plain"]
)


def get(path):
    r = client.get("/api/" + path)
    assert r.status_code == 200
    return r.json()


assert get("dataset/summary")["counts"] == {"M": 212, "B": 357}
assert len(get("models")) == 3
assert get("train/status")["running"] == False
ev = get("evaluation")
assert ev["bo1"]["curves"]["Final BO1 candidate"]["matrix"] == [[72, 0], [2, 40]]
assert sorted(ev["bo2"]["sizes"]) == [158, 297]
assert round(ev["bo2"]["metrics"]["Silhouette"], 4) == 0.3174
assert round(ev["bo3"]["metrics"]["Synthetic proxy AUC"], 4) == 0.9385
row = get("dataset/examples")[0]


def post(path, v):
    return client.post("/api/" + path, json={"values": v})


r = post("predict", row["values"]).json()
e = post("explain", row["values"]).json()
assert all(e[k] == v for k, v in r.items())
print(
    row["id"],
    r["label"],
    r["probability"],
    r["group"],
    r["distances"],
    r["score"],
    r["threshold"],
    e["r2"],
)
assert (
    r["label"] == reference["BO1 classification"]
    and round(r["probability"], 4) == reference["BO1 estimated model probability"]
)
assert (
    r["group"] == reference["BO2 cluster"]
    and [round(x, 4) for x in r["distances"]] == reference["BO2 centroid distances"]
)
assert (
    round(r["score"], 5) == reference["BO3 atypicality score"]
    and round(r["threshold"], 5) == reference["BO3 threshold"]
    and r["flag"] == reference["BO3 flagged"]
)
for key, base, value, num in [
    ("shap", "base", "probability", 1),
    ("attr", "reference", "score", 3),
]:
    assert abs(r[base] + sum(r[key].values()) - r[value]) < 1e-8
    for k, v in reference[f"BO{num} top local contributions"].items():
        assert round(r[key][k], 5) == v, (k, r[key][k], v)
assert len(e["lime"]) == 30 and e["r2"] <= 1
for v in [[1] * 29, [2] * 31, [-1] * 30, [None] * 30, ["1"] * 30, [True] * 30]:
    assert post("predict", v).status_code == 422
assert client.post("/api/train", json={"objective": "custom"}).status_code == 422
stats = get("dataset/summary")["stats"]
for limit in ("min", "max"):
    assert post("predict", [s[limit] for s in stats]).status_code == 200
for i, feature in enumerate(stats):
    values = row["values"].copy()
    for value in (feature["min"] / 2, feature["max"] * 1.01):
        if value < feature["min"] or value > feature["max"]:
            values[i] = value
            for route in ("predict", "explain"):
                response = post(route, values)
                assert response.status_code == 422
                assert feature["Feature"] in response.json()["detail"]
print("PASS")
