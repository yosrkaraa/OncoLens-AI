"""Numerical routines extracted from WDBC_CRISP_DM_Complete. See extract.py."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from functools import partial

# Cell 11
features = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]
columns = ["id", "diagnosis"]
for suffix in ["mean", "se", "worst"]:
    for feature in features:
        columns.append(feature + "_" + suffix)


# Cell 52
def engineer_features(data):

    data = data.copy()

    epsilon = 1e-8

    data["circularity_index"] = (
        4 * np.pi * data["area_mean"] / (data["perimeter_mean"] ** 2 + epsilon)
    )

    data["radius_ratio"] = data["radius_worst"] / (data["radius_mean"] + epsilon)

    data["area_ratio"] = data["area_worst"] / (data["area_mean"] + epsilon)

    data["concavity_difference"] = data["concavity_worst"] - data["concavity_mean"]

    data["relative_radius_se"] = data["radius_se"] / (data["radius_mean"] + epsilon)

    return data


# Cell 77
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

# Cell 120
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.neighbors import NearestNeighbors

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split


anomaly_rep_names = [
    "Original Standardized",
    "Engineered Standardized",
    "Correlation Selection",
    "PCA",
]


def fit_anomaly_preprocessor(raw, representation):
    use_fe = representation != "Original Standardized"
    frame = engineer_features(raw) if use_fe else raw.copy()
    scale = StandardScaler().fit(frame)
    z = pd.DataFrame(scale.transform(frame), columns=frame.columns, index=frame.index)
    keep = list(z.columns)
    reducer = None
    if representation == "Correlation Selection":
        corr = z.corr().abs()
        keep = []
        for name in z.columns:
            if not keep or not (corr.loc[name, keep] > 0.90).any():
                keep.append(name)
    if representation == "PCA":
        reducer = PCA(n_components=0.95, svd_solver="full").fit(z)
    return {"engineering": use_fe, "scaler": scale, "keep": keep, "pca": reducer}


def transform_anomaly(raw, prep):
    frame = engineer_features(raw) if prep["engineering"] else raw.copy()
    z = pd.DataFrame(
        prep["scaler"].transform(frame), columns=frame.columns, index=frame.index
    )
    return (
        prep["pca"].transform(z)
        if prep["pca"] is not None
        else z[prep["keep"]].to_numpy()
    )


def inject_corruptions(raw, seed=42):
    # Perturb 1-3 randomly selected original measurements on each copied row.
    # Multipliers preserve nonnegativity but can break normal feature relationships.
    rng = np.random.default_rng(seed)
    corrupted = raw.copy()
    for i in range(len(corrupted)):
        cols = rng.choice(
            corrupted.shape[1], size=int(rng.integers(1, 4)), replace=False
        )
        factors = rng.choice([0.1, 0.25, 2.5, 4.0], size=len(cols))
        corrupted.iloc[i, cols] = corrupted.iloc[i, cols].to_numpy() * factors
    return corrupted


def anomaly_score(model, features):
    # All three score_samples methods score larger values as more normal.
    # Negate so larger means more statistically unusual.
    return -model.score_samples(features)


from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def lime_style(model, observation, training, scale, seed=42, n=1000):
    rng = np.random.default_rng(seed)

    x = scale.transform(observation)[0]
    perturbed = x + rng.normal(0, 0.35, size=(n, len(x)))
    perturbed[0] = x
    frame = pd.DataFrame(scale.inverse_transform(perturbed), columns=training.columns)
    # Morphological variables are nonnegative.
    frame = frame.clip(lower=0)
    z = scale.transform(frame) - x
    weights = np.exp(-np.sum(z * z, axis=1) / (len(x) * 0.25))
    target = model.predict_proba(frame)[:, 1]
    local = Ridge(alpha=0.1).fit(z, target, sample_weight=weights)
    fidelity = r2_score(target, local.predict(z), sample_weight=weights)
    return pd.Series(local.coef_, index=training.columns), fidelity


def shapley_mc(score_function, observation, background, permutations=40, seed=42):
    rng = np.random.default_rng(seed)
    x = observation.iloc[0].to_numpy()
    p = len(x)
    ref = background.iloc[rng.integers(len(background), size=permutations)].to_numpy()
    paths = []
    orders = []
    for base in ref:
        order = rng.permutation(p)
        orders.append(order)
        row = base.copy()
        states = [row.copy()]
        for j in order:
            row[j] = x[j]
            states.append(row.copy())
        paths.extend(states)
    scores = np.asarray(
        score_function(pd.DataFrame(paths, columns=background.columns))
    ).reshape(permutations, p + 1)
    contributions = np.zeros(p)
    for order, values in zip(orders, scores):
        contributions[order] += np.diff(values)
    contributions /= permutations
    return (
        pd.Series(contributions, index=background.columns),
        float(scores[:, 0].mean()),
        float(scores[:, -1].mean()),
    )


def classification(X_train, X_test, y_train, y_test, log=print):
    log("Cross-validation")
    # Cell 78
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    # Cell 80
    lr_pipeline = Pipeline(
        [
            ("engineering", FunctionTransformer(engineer_features, validate=False)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=5000, random_state=42)),
        ]
    )
    # Cell 81
    lr_cv_results = cross_validate(
        lr_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
    )
    lr_summary = pd.DataFrame(
        {
            "Metric": list(scoring.keys()),
            "Mean Score": [
                lr_cv_results[f"test_{metric}"].mean() for metric in scoring
            ],
            "Standard Deviation": [
                lr_cv_results[f"test_{metric}"].std() for metric in scoring
            ],
        }
    )
    # Cell 84
    rf_pipeline = Pipeline(
        [
            ("engineering", FunctionTransformer(engineer_features, validate=False)),
            (
                "classifier",
                RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1),
            ),
        ]
    )
    # Cell 85
    rf_cv_results = cross_validate(
        rf_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
    )
    rf_summary = pd.DataFrame(
        {
            "Metric": list(scoring.keys()),
            "Mean Score": [
                rf_cv_results[f"test_{metric}"].mean() for metric in scoring
            ],
            "Standard Deviation": [
                rf_cv_results[f"test_{metric}"].std() for metric in scoring
            ],
        }
    )
    # Cell 89
    ann_pipeline = Pipeline(
        [
            ("engineering", FunctionTransformer(engineer_features, validate=False)),
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32, 16),
                    activation="relu",
                    solver="adam",
                    alpha=0.0001,
                    learning_rate_init=0.001,
                    batch_size=32,
                    max_iter=1000,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=30,
                    random_state=42,
                ),
            ),
        ]
    )
    # Cell 90
    ann_cv_results = cross_validate(
        ann_pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
    )
    ann_summary = pd.DataFrame(
        {
            "Metric": list(scoring.keys()),
            "Mean Score": [
                ann_cv_results[f"test_{metric}"].mean() for metric in scoring
            ],
            "Standard Deviation": [
                ann_cv_results[f"test_{metric}"].std() for metric in scoring
            ],
        }
    )
    # Cell 94
    classification_comparison = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "ANN"],
            "Accuracy": [
                lr_cv_results["test_accuracy"].mean(),
                rf_cv_results["test_accuracy"].mean(),
                ann_cv_results["test_accuracy"].mean(),
            ],
            "Precision": [
                lr_cv_results["test_precision"].mean(),
                rf_cv_results["test_precision"].mean(),
                ann_cv_results["test_precision"].mean(),
            ],
            "Recall": [
                lr_cv_results["test_recall"].mean(),
                rf_cv_results["test_recall"].mean(),
                ann_cv_results["test_recall"].mean(),
            ],
            "F1-score": [
                lr_cv_results["test_f1"].mean(),
                rf_cv_results["test_f1"].mean(),
                ann_cv_results["test_f1"].mean(),
            ],
            "ROC-AUC": [
                lr_cv_results["test_roc_auc"].mean(),
                rf_cv_results["test_roc_auc"].mean(),
                ann_cv_results["test_roc_auc"].mean(),
            ],
        }
    )
    # Cell 99
    lr_param_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"],
    }
    log("Logistic grid")
    # Cell 100
    lr_grid = GridSearchCV(
        estimator=lr_pipeline,
        param_grid=lr_param_grid,
        cv=cv,
        scoring=scoring,
        refit="recall",
        n_jobs=1,
    )
    lr_grid.fit(X_train, y_train)
    # Cell 101
    rf_param_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_leaf": [1, 3],
        "classifier__class_weight": [None, "balanced"],
    }
    log("Forest grid")
    # Cell 102
    rf_grid = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=rf_param_grid,
        cv=cv,
        scoring=scoring,
        refit="recall",
        n_jobs=1,
    )
    rf_grid.fit(X_train, y_train)
    # Cell 103
    ann_param_grid = {
        "classifier__hidden_layer_sizes": [(32,), (64, 32), (64, 32, 16)],
        "classifier__alpha": [0.0001, 0.001],
        "classifier__learning_rate_init": [0.001, 0.01],
    }
    log("ANN grid")
    # Cell 104
    ann_grid = GridSearchCV(
        estimator=ann_pipeline,
        param_grid=ann_param_grid,
        cv=cv,
        scoring=scoring,
        refit="recall",
        n_jobs=1,
    )
    ann_grid.fit(X_train, y_train)
    # Cell 105
    grids = {"Logistic Regression": lr_grid, "Random Forest": rf_grid, "ANN": ann_grid}
    optimized_results = []
    for name, grid in grids.items():

        idx = grid.best_index_

        result = {"Model": name}

        for metric in scoring:

            result[metric] = grid.cv_results_[f"mean_test_{metric}"][idx]

        optimized_results.append(result)
    optimized_comparison = pd.DataFrame(optimized_results)
    # Cell 108
    best_model_name = optimized_comparison.sort_values(
        by=["recall", "roc_auc", "f1"], ascending=False
    ).iloc[0]["Model"]
    best_grid = grids[best_model_name]
    log("Feature experiments")
    # Cell 109
    from functools import partial
    from sklearn.base import clone

    best_classifier = clone(best_grid.best_estimator_.named_steps["classifier"])
    mi_function = partial(mutual_info_classif, random_state=42)

    def create_experiment(use_engineering=False, k="all"):

        steps = []

        if use_engineering:
            steps.append(
                ("engineering", FunctionTransformer(engineer_features, validate=False))
            )

        if best_model_name != "Random Forest":
            steps.append(("scaler", StandardScaler()))

        if k != "all":
            steps.append(("selection", SelectKBest(score_func=mi_function, k=k)))

        steps.append(("classifier", clone(best_classifier)))

        return Pipeline(steps)

    # Cell 110
    experiments = {
        "Original Features": create_experiment(False),
        "Engineered Features": create_experiment(True),
        "Original + Selection": create_experiment(False, 15),
        "Engineered + Selection": create_experiment(True, 15),
    }
    # Cell 111
    experiment_results = []
    for name, pipeline in experiments.items():

        results = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
        )

        row = {"Experiment": name}

        for metric in scoring:
            row[metric] = results[f"test_{metric}"].mean()

        experiment_results.append(row)
    feature_experiment_comparison = pd.DataFrame(experiment_results)
    log("Mutual information")
    # Cell 113
    selection_pipeline = create_experiment(use_engineering=True, k=15)
    selection_grid = GridSearchCV(
        estimator=selection_pipeline,
        param_grid={"selection__k": [5, 10, 15, 20, 25, 30, 35]},
        scoring=scoring,
        refit="recall",
        cv=cv,
        n_jobs=1,
    )
    selection_grid.fit(X_train, y_train)
    # Cell 116
    best_experiment = feature_experiment_comparison.sort_values(
        by=["recall", "roc_auc", "f1"], ascending=False
    ).iloc[0]
    idx = selection_grid.best_index_
    selection_rank = (
        selection_grid.best_score_,
        selection_grid.cv_results_["mean_test_roc_auc"][idx],
        selection_grid.cv_results_["mean_test_f1"][idx],
    )
    experiment_rank = (
        best_experiment["recall"],
        best_experiment["roc_auc"],
        best_experiment["f1"],
    )
    if selection_rank >= experiment_rank:

        final_bo1_model = clone(selection_grid.best_estimator_)

        final_bo1_strategy = "Optimized Feature Selection"

    else:

        final_bo1_strategy = best_experiment["Experiment"]

        final_bo1_model = clone(experiments[final_bo1_strategy])
    final_bo1_model.fit(X_train, y_train)
    log("Article baseline")
    # Cell 118
    article_ann = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(15,),
                    activation="relu",
                    solver="adam",
                    alpha=0.0001,
                    learning_rate_init=0.001,
                    batch_size=32,
                    max_iter=1000,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=30,
                    random_state=42,
                ),
            ),
        ]
    )
    article_cv = cross_validate(
        article_ann, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
    )
    article_ann.fit(X_train, y_train)
    log("Holdout evaluation")

    # Cell 171
    def classification_metrics(model, raw, target):
        pred = model.predict(raw)
        prob = model.predict_proba(raw)[:, 1]
        tn, fp, fn, tp = confusion_matrix(target, pred, labels=[0, 1]).ravel()
        return {
            "Accuracy": accuracy_score(target, pred),
            "Precision M": precision_score(target, pred, zero_division=0),
            "Recall M": recall_score(target, pred, zero_division=0),
            "Specificity": tn / (tn + fp),
            "F1 M": f1_score(target, pred, zero_division=0),
            "ROC AUC": roc_auc_score(target, prob),
            "FN": fn,
            "FP": fp,
        }

    evaluation_models = {
        "Article-inspired ANN (15)": article_ann,
        **{name + " optimized": grid.best_estimator_ for name, grid in grids.items()},
        "Final BO1 candidate": final_bo1_model,
    }
    bo1_test_results = pd.DataFrame(
        {
            name: classification_metrics(model, X_test, y_test)
            for name, model in evaluation_models.items()
        }
    ).T
    # Cell 180
    lr_explain = lr_grid.best_estimator_
    lr_names = engineer_features(X_train.iloc[:1]).columns
    lr_coeff = pd.Series(lr_explain.named_steps["classifier"].coef_[0], index=lr_names)
    log("Permutation importance")
    # Cell 181
    from sklearn.inspection import permutation_importance

    perm = permutation_importance(
        final_bo1_model,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=10,
        random_state=42,
        n_jobs=1,
    )
    global_importance = pd.Series(perm.importances_mean, index=X_test.columns)
    top = global_importance.nlargest(12).sort_values()
    return (
        final_bo1_model,
        best_model_name,
        final_bo1_strategy,
        evaluation_models,
        bo1_test_results,
        lr_coeff,
        global_importance,
        optimized_comparison,
        classification_comparison,
        feature_experiment_comparison,
    )


def clustering(X_train, X_test, y_train, y_test, log=print):
    log("Representations")
    # Cell 53
    X_train_fe = engineer_features(X_train)
    X_test_fe = engineer_features(X_test)
    # Cell 57
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_fe)
    X_test_scaled = scaler.transform(X_test_fe)
    X_train_scaled = pd.DataFrame(
        X_train_scaled, columns=X_train_fe.columns, index=X_train_fe.index
    )
    X_test_scaled = pd.DataFrame(
        X_test_scaled, columns=X_test_fe.columns, index=X_test_fe.index
    )
    # Cell 64
    correlation_train = X_train_scaled.corr().abs()
    upper_triangle = correlation_train.where(
        np.triu(np.ones(correlation_train.shape), k=1).astype(bool)
    )
    threshold = 0.90
    features_to_drop = [
        column
        for column in upper_triangle.columns
        if any(upper_triangle[column] > threshold)
    ]
    for feature in features_to_drop:
        print(feature)
    # Cell 65
    X_train_reduced = X_train_scaled.drop(columns=features_to_drop)
    X_test_reduced = X_test_scaled.drop(columns=features_to_drop)
    # Cell 68
    from sklearn.decomposition import PCA

    pca_full = PCA()
    pca_full.fit(X_train_scaled)
    explained_variance = pca_full.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    pca_summary = pd.DataFrame(
        {
            "Component": [f"PC{i+1}" for i in range(len(explained_variance))],
            "Explained Variance (%)": explained_variance * 100,
            "Cumulative Variance (%)": cumulative_variance * 100,
        }
    )
    # Cell 71
    n_components = np.argmax(cumulative_variance >= 0.95) + 1
    # Cell 72
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    # Cell 121
    original_scaler = StandardScaler()
    X_train_original_scaled = original_scaler.fit_transform(X_train)
    X_test_original_scaled = original_scaler.transform(X_test)
    clustering_datasets = {
        "Original Standardized": X_train_original_scaled,
        "Engineered Standardized": X_train_scaled,
        "Correlation Selection": X_train_reduced,
        "PCA": X_train_pca,
    }
    for name, data in clustering_datasets.items():
        print(name, ":", data.shape)
    log("K-means")
    # Cell 123
    kmeans_results = []
    for dataset_name, data in clustering_datasets.items():

        for k in range(2, 11):

            model = KMeans(
                n_clusters=k, init="k-means++", n_init=20, max_iter=300, random_state=42
            )

            labels = model.fit_predict(data)

            kmeans_results.append(
                {
                    "Dataset": dataset_name,
                    "K": k,
                    "Inertia": model.inertia_,
                    "Minimum Cluster Size": pd.Series(labels).value_counts().min(),
                    "Silhouette": silhouette_score(data, labels),
                    "Davies-Bouldin": davies_bouldin_score(data, labels),
                    "Calinski-Harabasz": calinski_harabasz_score(data, labels),
                }
            )
    kmeans_results = pd.DataFrame(kmeans_results)
    linkage_methods = ["ward", "complete", "average", "single"]

    log("Linkage search")
    # Cell 133
    hierarchical_results = []
    for dataset_name, data in clustering_datasets.items():

        for method in linkage_methods:

            for k in range(2, 11):

                model = AgglomerativeClustering(n_clusters=k, linkage=method)

                labels = model.fit_predict(data)

                hierarchical_results.append(
                    {
                        "Dataset": dataset_name,
                        "Linkage": method,
                        "K": k,
                        "Silhouette": silhouette_score(data, labels),
                        "Davies-Bouldin": davies_bouldin_score(data, labels),
                        "Calinski-Harabasz": calinski_harabasz_score(data, labels),
                        "Minimum Cluster Size": pd.Series(labels).value_counts().min(),
                    }
                )
    hierarchical_results = pd.DataFrame(hierarchical_results)
    log("DBSCAN search")
    # Cell 143
    dbscan_results = []
    min_samples_values = [3, 5, 7, 10, 15]
    quantiles = np.linspace(0.10, 0.99, 20)
    for dataset_name, data in clustering_datasets.items():

        data = np.asarray(data)

        for min_samples in min_samples_values:

            neighbors = NearestNeighbors(n_neighbors=min_samples)

            neighbors.fit(data)

            distances, _ = neighbors.kneighbors(data)

            eps_values = np.unique(np.quantile(distances[:, -1], quantiles))

            for eps in eps_values:

                if eps <= 0:
                    continue

                model = DBSCAN(eps=float(eps), min_samples=min_samples)

                labels = model.fit_predict(data)

                mask = labels != -1

                n_clusters = len(set(labels[mask]))

                n_noise = np.sum(~mask)

                coverage = np.mean(mask)

                if 2 <= n_clusters < np.sum(mask):

                    dbscan_results.append(
                        {
                            "Dataset": dataset_name,
                            "Epsilon": eps,
                            "Min Samples": min_samples,
                            "Clusters": n_clusters,
                            "Noise Points": n_noise,
                            "Noise Percentage": 100 * (1 - coverage),
                            "Coverage": coverage,
                            "Minimum Cluster Size": pd.Series(labels[mask])
                            .value_counts()
                            .min(),
                            "Silhouette": silhouette_score(data[mask], labels[mask]),
                            "Davies-Bouldin": davies_bouldin_score(
                                data[mask], labels[mask]
                            ),
                            "Calinski-Harabasz": calinski_harabasz_score(
                                data[mask], labels[mask]
                            ),
                        }
                    )
    dbscan_results = pd.DataFrame(dbscan_results)
    # Cell 147
    valid_dbscan = dbscan_results[
        (dbscan_results["Coverage"] >= 0.80)
        & (dbscan_results["Minimum Cluster Size"] >= 10)
        & (dbscan_results["Clusters"] <= 10)
    ].copy()
    if valid_dbscan.empty:

        best_dbscan_config = None

        print("No configuration satisfies " "the selected quality constraints.")

    else:

        ranked_dbscan = valid_dbscan.sort_values(
            by=["Silhouette", "Coverage", "Davies-Bouldin"],
            ascending=[False, False, True],
        )

        best_dbscan_config = ranked_dbscan.iloc[0]

        # display(ranked_dbscan.head(10).round(4))

        print("\nSelected configuration:")

        # display(best_dbscan_config)
    log("Common space")
    dbscan_eligible = not valid_dbscan.empty
    # Cell 155
    from sklearn.metrics import adjusted_rand_score
    from sklearn.base import clone

    def cluster_estimator(kind, row):
        if kind == "K-means":
            return KMeans(n_clusters=int(row["K"]), n_init=20, random_state=42)
        if kind == "Hierarchical":
            return AgglomerativeClustering(
                n_clusters=int(row["K"]), linkage=row["Linkage"]
            )
        return DBSCAN(eps=float(row["Epsilon"]), min_samples=int(row["Min Samples"]))

    cluster_candidates = []
    for kind, table in [
        ("K-means", kmeans_results),
        ("Hierarchical", hierarchical_results),
        ("DBSCAN", dbscan_results),
    ]:
        for _, row in table.iterrows():
            if row["Minimum Cluster Size"] < 10:
                continue
            if kind == "DBSCAN" and (row["Coverage"] < 0.8 or row["Clusters"] > 10):
                continue
            data = np.asarray(clustering_datasets[row["Dataset"]])
            model = cluster_estimator(kind, row)
            labels = model.fit_predict(data)
            mask = labels != -1
            # Evaluate in a common standardized feature space.
            common_sil = silhouette_score(X_train_original_scaled[mask], labels[mask])
            cluster_candidates.append(
                {
                    "Model": kind,
                    "Dataset": row["Dataset"],
                    "K": len(np.unique(labels[mask])),
                    "Coverage": mask.mean(),
                    "Minimum size": pd.Series(labels[mask]).value_counts().min(),
                    "Common silhouette": common_sil,
                    "Native silhouette": row["Silhouette"],
                    "Config": row.to_dict(),
                }
            )
    cluster_candidates = pd.DataFrame(cluster_candidates)
    assert not cluster_candidates.empty
    log("Stability")
    # Cell 156
    rng = np.random.default_rng(42)
    subsets = [
        rng.choice(len(X_train), size=int(0.8 * len(X_train)), replace=False)
        for _ in range(5)
    ]
    top_cluster_rows = (
        cluster_candidates.sort_values("Common silhouette", ascending=False)
        .groupby("Model", sort=False)
        .head(1)
        .copy()
    )
    stabilities = []
    for _, row in top_cluster_rows.iterrows():
        data = np.asarray(clustering_datasets[row["Dataset"]])
        labels = cluster_estimator(row["Model"], row["Config"]).fit_predict(data)
        scores = []
        for idx in subsets:
            sub_labels = cluster_estimator(row["Model"], row["Config"]).fit_predict(
                data[idx]
            )
            scores.append(adjusted_rand_score(labels[idx], sub_labels))
        stabilities.append(float(np.mean(scores)))
    top_cluster_rows["Stability ARI"] = stabilities
    log("Final assignment")
    # Cell 157
    final_bo2_row = top_cluster_rows.loc[top_cluster_rows["Model"] == "K-means"].iloc[0]
    final_bo2_rep = final_bo2_row["Dataset"]
    final_bo2_model = cluster_estimator("K-means", final_bo2_row["Config"])
    final_bo2_labels = final_bo2_model.fit_predict(clustering_datasets[final_bo2_rep])
    # Cell 159
    test_representations = {
        "Original Standardized": X_test_original_scaled,
        "Engineered Standardized": X_test_scaled,
        "Correlation Selection": X_test_reduced,
        "PCA": X_test_pca,
    }

    def transform_bo2(raw):
        engineered = engineer_features(raw)
        if final_bo2_rep == "Original Standardized":
            return original_scaler.transform(raw)
        scaled = pd.DataFrame(
            scaler.transform(engineered), columns=engineered.columns, index=raw.index
        )
        if final_bo2_rep == "Correlation Selection":
            return scaled.drop(columns=features_to_drop)
        if final_bo2_rep == "PCA":
            return pca.transform(scaled)
        return scaled

    # Cell 161
    profile_train = X_train.copy()
    profile_train["Cluster"] = final_bo2_labels
    cluster_profiles = profile_train.groupby("Cluster").mean()
    profile_std = pd.DataFrame(
        X_train_original_scaled, columns=X_train.columns, index=X_train.index
    )
    profile_std["Cluster"] = final_bo2_labels
    cluster_z_profiles = profile_std.groupby("Cluster").mean()
    # Cell 175
    bo2_test_labels = final_bo2_model.predict(transform_bo2(X_test))
    test_cluster_counts = pd.Series(bo2_test_labels).value_counts().sort_index()
    if 1 < len(test_cluster_counts) < len(X_test):
        bo2_test_metrics = pd.Series(
            {
                "Silhouette": silhouette_score(X_test_original_scaled, bo2_test_labels),
                "Davies-Bouldin": davies_bouldin_score(
                    X_test_original_scaled, bo2_test_labels
                ),
                "Calinski-Harabasz": calinski_harabasz_score(
                    X_test_original_scaled, bo2_test_labels
                ),
            }
        )
        # display(bo2_test_metrics.round(4))
    else:
        bo2_test_metrics = pd.Series(dtype=float)
        print("Internal metrics undefined: fewer than two nonempty clusters.")
    return (
        final_bo2_model,
        final_bo2_rep,
        original_scaler,
        scaler,
        features_to_drop,
        pca,
        cluster_z_profiles,
        top_cluster_rows.drop(columns="Config"),
        bo2_test_metrics,
        dbscan_eligible,
    )


def anomaly(X_train, X_test, y_train, y_test, log=print):
    log("Inner validation")
    X_an_fit, X_an_val = train_test_split(X_train, test_size=0.25, random_state=42)
    X_an_val_synthetic = inject_corruptions(X_an_val, seed=123)
    anomaly_models = {}
    for trees in [100, 200]:
        anomaly_models[f"Isolation Forest | trees={trees}"] = IsolationForest(
            n_estimators=trees, contamination="auto", random_state=42, n_jobs=1
        )
    for k in [10, 20, 35]:
        anomaly_models[f"LOF | neighbors={k}"] = LocalOutlierFactor(
            n_neighbors=k, novelty=True, contamination="auto"
        )
    for nu in [0.03, 0.05, 0.10]:
        for gamma in ["scale", 0.1]:
            anomaly_models[f"One-Class SVM | nu={nu}, gamma={gamma}"] = OneClassSVM(
                kernel="rbf", nu=nu, gamma=gamma
            )
    log("Proxy AUC and stability")
    # Cell 167
    anomaly_results = []
    rng = np.random.default_rng(42)
    subset_an = [
        rng.choice(len(X_an_fit), int(0.8 * len(X_an_fit)), replace=False)
        for _ in range(3)
    ]
    from scipy.stats import spearmanr

    for rep in anomaly_rep_names:
        prep = fit_anomaly_preprocessor(X_an_fit, rep)
        fit_data = transform_anomaly(X_an_fit, prep)
        val_data = transform_anomaly(X_an_val, prep)
        synthetic = transform_anomaly(X_an_val_synthetic, prep)
        for name, template in anomaly_models.items():
            estimator = clone(template).fit(fit_data)
            real_score = anomaly_score(estimator, val_data)
            synthetic_score = anomaly_score(estimator, synthetic)
            proxy_auc = roc_auc_score(
                np.r_[np.zeros(len(real_score)), np.ones(len(synthetic_score))],
                np.r_[real_score, synthetic_score],
            )
            # Calibration threshold uses only fitting scores.
            cutoff = np.quantile(anomaly_score(estimator, fit_data), 0.95)
            stability = []
            for idx in subset_an:
                alt = clone(template).fit(fit_data[idx])
                rho = spearmanr(real_score, anomaly_score(alt, val_data)).statistic
                stability.append(rho if np.isfinite(rho) else 0.0)
            anomaly_results.append(
                {
                    "Model": name,
                    "Representation": rep,
                    "Proxy AUC": proxy_auc,
                    "Stability Spearman": np.mean(stability),
                    "Original flag rate": np.mean(real_score > cutoff),
                    "Injected flag rate": np.mean(synthetic_score > cutoff),
                }
            )
    anomaly_results = pd.DataFrame(anomaly_results).sort_values(
        ["Proxy AUC", "Stability Spearman"], ascending=False
    )
    log("Threshold calibration")
    final_bo3_config = anomaly_results.iloc[0]
    final_bo3_rep = final_bo3_config["Representation"]
    final_bo3_prep = fit_anomaly_preprocessor(X_train, final_bo3_rep)
    X_an_final_train = transform_anomaly(X_train, final_bo3_prep)
    final_bo3_model = clone(anomaly_models[final_bo3_config["Model"]]).fit(
        X_an_final_train
    )
    train_anomaly_scores = anomaly_score(final_bo3_model, X_an_final_train)
    anomaly_threshold = float(np.quantile(train_anomaly_scores, 0.95))
    log("Synthetic holdout")
    # Cell 177
    test_anomaly_scores = anomaly_score(
        final_bo3_model, transform_anomaly(X_test, final_bo3_prep)
    )
    X_test_synthetic = inject_corruptions(X_test, seed=987)
    synthetic_test_scores = anomaly_score(
        final_bo3_model, transform_anomaly(X_test_synthetic, final_bo3_prep)
    )
    bo3_test_metrics = pd.Series(
        {
            "Synthetic proxy AUC": roc_auc_score(
                np.r_[np.zeros(len(X_test)), np.ones(len(X_test))],
                np.r_[test_anomaly_scores, synthetic_test_scores],
            ),
            "Original flag rate": np.mean(test_anomaly_scores > anomaly_threshold),
            "Injected flag rate": np.mean(synthetic_test_scores > anomaly_threshold),
        }
    )
    return (
        final_bo3_model,
        final_bo3_prep,
        anomaly_threshold,
        anomaly_results,
        bo3_test_metrics,
        train_anomaly_scores,
    )
