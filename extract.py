"""One-time developer tool. Only run against the reviewed original notebook."""

import ast, json, pathlib, textwrap

cells = json.loads(
    pathlib.Path("WDBC_CRISP_DM_Complete.ipynb").read_text(encoding="utf8")
)["cells"]


def source(i):
    return "".join(cells[i]["source"])


def block(indices):
    result = []
    for i in indices:
        tree = ast.parse(source(i))
        lines = [
            ast.get_source_segment(source(i), n)
            for n in tree.body
            if not isinstance(n, ast.Expr)
            or (
                isinstance(n.value, ast.Call)
                and ast.unparse(n.value.func).endswith((".fit", ".append"))
            )
        ]
        result.append(f"# Cell {i}\n" + "\n".join(lines))
    return "\n\n".join(result)


out = '''"""Numerical routines extracted from WDBC_CRISP_DM_Complete. See extract.py."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from functools import partial
'''
out += (
    block([11, 52, 77, 120])
    + "\n"
    + "\n"
    + source(164).split("X_an_fit")[0]
    + "\n"
    + source(164)[source(164).index("anomaly_rep_names") :]
    + "\n"
    + source(165).split("X_an_val_synthetic")[0]
    + "\n"
    + source(166)[source(166).index("def anomaly_score") :]
    + "\n"
    + source(183)
    .split("example =")[0]
    .replace("training, seed", "training, scale, seed")
    .replace("    scale = StandardScaler().fit(training)", "")
    + "\n"
    + source(184).split("malignancy_score =")[0]
)


def routine(name, ids, logs, tail):
    global out
    body = ""
    for i in ids:
        if i in logs:
            body += f'log("{logs[i]}")\n'
        if i == 132:
            body += source(i).split("fig,")[0]
        elif i == 164:
            body += "X_an_fit, X_an_val = train_test_split(X_train, test_size=.25, random_state=42)\n"
        elif i == 165:
            body += "X_an_val_synthetic = inject_corruptions(X_an_val,seed=123)\n"
        elif i == 166:
            body += source(i).split("print(")[0]
        elif i == 169:
            body += source(i).split("print(")[0]
        else:
            body += block([i]) + "\n"
    out += (
        "\n\ndef "
        + name
        + "(X_train,X_test,y_train,y_test,log=print):\n"
        + textwrap.indent(body + tail, "    ")
        + "\n"
    )


routine(
    "classification",
    [
        78,
        80,
        81,
        84,
        85,
        89,
        90,
        94,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        108,
        109,
        110,
        111,
        113,
        116,
        118,
        171,
        180,
        181,
    ],
    {
        78: "Cross-validation",
        100: "Logistic grid",
        102: "Forest grid",
        104: "ANN grid",
        109: "Feature experiments",
        113: "Mutual information",
        118: "Article baseline",
        171: "Holdout evaluation",
        181: "Permutation importance",
    },
    "return final_bo1_model,best_model_name,final_bo1_strategy,evaluation_models,bo1_test_results,lr_coeff,global_importance,optimized_comparison,classification_comparison,feature_experiment_comparison",
)
out = (
    out.replace("X_dso1_train", "X_train")
    .replace("y_dso1_train", "y_train")
    .replace(
        "lr_coeff.loc[lr_coeff.abs().nlargest(12).index].sort_values().plot.barh",
        "lr_coeff.loc[lr_coeff.abs().nlargest(12).index].sort_values().plot.barh",
    )
)
routine(
    "clustering",
    [
        53,
        57,
        64,
        65,
        68,
        71,
        72,
        121,
        123,
        132,
        133,
        143,
        147,
        155,
        156,
        157,
        159,
        161,
        175,
    ],
    {
        53: "Representations",
        123: "K-means",
        133: "Linkage search",
        143: "DBSCAN search",
        155: "Common space",
        156: "Stability",
        157: "Final assignment",
    },
    """return final_bo2_model,final_bo2_rep,original_scaler,scaler,features_to_drop,pca,cluster_z_profiles,top_cluster_rows.drop(columns='Config'),bo2_test_metrics,dbscan_eligible""",
)
out = out.replace(
    "# Cell 155", "dbscan_eligible = not valid_dbscan.empty\n    # Cell 155"
)
routine(
    "anomaly",
    [164, 165, 166, 167, 169, 177],
    {
        164: "Inner validation",
        167: "Proxy AUC and stability",
        169: "Threshold calibration",
        177: "Synthetic holdout",
    },
    "return final_bo3_model,final_bo3_prep,anomaly_threshold,anomaly_results,bo3_test_metrics,train_anomaly_scores",
)
pathlib.Path("method.py").write_text(
    out.replace("        display(", "        # display("), encoding="utf8"
)
