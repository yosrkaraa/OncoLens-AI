# OncoLens AI

Academic research prototype. Not a clinical diagnostic system. Use public WDBC examples. Do not enter identifiable patient data.


<img width="1915" height="967" alt="image" src="https://github.com/user-attachments/assets/cd8e0ff7-56ad-4699-a3b5-380b25ca2a80" />
<img width="1861" height="946" alt="image" src="https://github.com/user-attachments/assets/2d6f7355-d066-41e0-bbe1-5cbe62250098" />




## Windows quick start

The current workspace includes a Vite production build and three fitted artifacts. Open PowerShell in the project directory. If the server is already running, visit [OncoLens AI](http://127.0.0.1:8000/). To start it again on this computer, run `.\Start-OncoLens.ps1`. It uses .venv if present, otherwise the local Anaconda installation plus project-local packages. Stop with Ctrl+C.

### PostgreSQL storage

This workspace is configured for PostgreSQL on localhost port 5432. Keep the PostgreSQL service running. The backend reads connection settings from the local .env file. Store that file privately. The ZIP intentionally includes only .env.example. On a new installation, copy the template only if the local file is missing.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set DB_USER and DB_PASSWORD in .env and keep DB_NAME set to oncolens_db. When FastAPI starts, database.py checks the server catalog through the postgres maintenance database. If oncolens_db is missing, it creates it automatically. The configured role needs CONNECT on postgres, CREATEDB for first-time creation and access to create and use tables in oncolens_db. Other target database names are rejected.

Startup creates missing tables, inserts only missing WDBC IDs and checks every original measurement and label. Conflicts fail startup without overwriting existing records. Running `python database.py` performs the same setup without launching FastAPI.

SQLAlchemy Core stores the 569 original IDs, B/M labels and 30 double-precision features in wdbc_dataset. Run All Models saves one row in new_observations after validation and inference. The row contains the 30 features, predicted_classification, model_probability (the full P(malignant), even for a benign prediction), assigned_cluster, anomaly_score and submitted_at with time zone. The timestamp is set by PostgreSQL. Submitting the same measurements twice creates two observations. What-if uses the read-only explanation route. Training and evaluation continue to use only the supplied WDBC archive.

### Fresh Windows installation

Use 64-bit Python 3.13. The portable ZIP includes dist, so Node is optional for a demo. Extract the whole ZIP first. From the folder containing api.py run

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start-OncoLens.ps1
```

If local script execution is disabled, use these commands after installing dependencies

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Keep this single-worker demo on localhost. It has no authentication. Only load trusted joblib files. Keep the supplied dataset, preprocessing code and artifacts together. If changing the dataset or library versions, move old artifacts aside first and retrain all objectives. Never run offline training and web training simultaneously.

### Frontend development

Install Node 24 and run in another PowerShell window

```powershell
npm.cmd ci
npm.cmd run dev
```

Vite proxies /api to port 8000. Use the address Vite prints. To update dist run `npm.cmd run build` and refresh. Start FastAPI after building if dist did not exist. Browser routing uses URL fragments so deep links work without a rewrite server.

### Training and testing

Training Studio accepts all objectives or one at a time. Keep the backend running. Progress counts processing stages and does not estimate time remaining. Training can take several minutes. Events and job state live in memory. Each successful objective replaces its bundle atomically. A failure later in a batch leaves earlier successes intact. Restarting discards unsaved job progress.

For offline retraining run `.\.venv\Scripts\python.exe models.py` with the server stopped. The optional OncoLens_shared.ipynb imports these same routines using a Jupyter kernel with the requirements installed. The original WDBC_CRISP_DM_Complete.ipynb is preserved. The developer utility extract.py documents the original cell-to-module transfer. It overwrites method.py if run, so it is unnecessary for setup or training. No web endpoint executes notebooks or supplied code.

Run `.\.venv\Scripts\python.exe verify.py` for API and notebook parity checks. Run `node browser.mjs` after npm ci with Microsoft Edge installed and the production server on port 8000. See [test report](TEST_REPORT.md) and [presentation](DEMO.md).

## Design and scientific audit

- data.py reads wdbc.data directly from the original ZIP. It removes duplicate rows, checks IDs, missing data and B/M labels, and excludes ID and diagnosis from measurements. The split reproduces 455 training and 114 test rows with stratification and seed 42. Test labels only enter evaluation and post-hoc interpretation.
- method.py retains cell references for the numerical logic. models.py packages selected fits, feature schema, calibration, profiles, explainers, PCA and evaluation metadata. analyze_observation adapts cell 192 to explicit persisted bundles and returns full-precision values. api.py exposes typed requests and a background training thread. main.tsx handles the shell, shared.tsx the shared controls, workspace.tsx the data and training workflows, and research.tsx the model views.
- BO1 uses five shuffled stratified folds. Candidate transformations run inside the folds. The five additions are circularity, worst-to-mean radius and area ratios, worst minus mean concavity and relative radius standard error. Compare the article-inspired single 15-unit ANN against logistic regression, random forest and MLP. The article model is an adaptation. Grid search refits by malignant recall. The family and feature comparisons break ties by AUC and F1. Mutual information tests 5 to 35 features in steps of five. The selected ReLU ANN has 64 and 32 hidden units, Adam, learning rate 0.01, alpha 0.0001, batch size 32 and early stopping. All 35 features survived. The test set does not pick the winner.
- BO2 compares original standardized, engineered standardized, correlation-filtered and 95% PCA spaces. K-means and four linkages test k from 2 to 10. DBSCAN searches neighbor-distance quantiles. Require at least ten members per group, at least 80% coverage and at most ten groups for DBSCAN. Compare separation in the original standardized space and measure stability on five subsamples. K-means supports direct unseen assignment. The separate 2D PCA plot fits training data only and does not determine assignments.
- BO3 compares isolation forests, novelty LOF and one-class SVM across four representations. An inner 25% validation partition receives copies with one to three perturbed values. Rank by synthetic AUC and subsample Spearman stability, refit the winner on the outer training set and use the 95th percentile of negated training score_samples. The notebook uses this same novelty scoring convention for calibration. The flag rate on new rows need not be 5%. Holdout corruption uses a different seed.
- Post-hoc explanations use ten-repeat F1 permutation importance and sampled Shapley paths. Global estimates average absolute effects on 20 held-out rows. Local estimates use 20 paths as in the original callback. Positive effects increase malignant probability or atypicality, depending on the panel. Correlated inputs and unrealistic mixed feature combinations can make individual effects unstable. The ante-hoc coefficients belong to logistic regression. The LIME-style explanation uses 1,000 clipped perturbations and weighted ridge. Its standardized slopes and weighted R² describe the surrogate. It is fitted only for explanation. Model and scaler fitting never occurs in prediction.

## HTTP API

Open [interactive API documentation](http://127.0.0.1:8000/docs) or [OpenAPI JSON](http://127.0.0.1:8000/openapi.json).

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /api/dataset/summary | Schema, counts, types, missing data, descriptive statistics, Pearson matrix and rows |
| GET | /api/dataset/examples | Held-out IDs and ordered values |
| POST | /api/train | JSON body `{"objective":"all"}` or bo1, bo2, bo3. Returns 202 |
| GET | /api/train/status | Running state, progress, logs, elapsed seconds and error |
| GET | /api/models | Latest version, UTC timestamp, duration and metrics per objective |
| GET | /api/evaluation | Comparisons, curves, matrices, profiles, PCA coordinates and global explanations |
| POST | /api/observations | Save one analysis and return its prediction, explanations and observation_id. Returns 201 after commit, or 503 if storage cannot be confirmed. |
| POST | /api/predict | All outputs, centroid distances, local sampled effects and range warnings |
| POST | /api/explain | Same outputs plus LIME-style coefficients and weighted R² |

The observation, prediction and explanation routes accept a JSON object with a values array of exactly 30 finite nonnegative numbers in summary.features order. Decimals are accepted. Each value must fall between its feature's inclusive min and max in summary.stats. These bounds describe the observed WDBC dataset and have no clinical significance. Invalid shapes, types and ranges return 422. Conflicting training and missing models return 409.

```powershell
$base = 'http://127.0.0.1:8000/api'
$row = (Invoke-RestMethod "$base/dataset/examples")[0]
$body = @{ values = $row.values } | ConvertTo-Json
Invoke-RestMethod "$base/explain" -Method Post -ContentType application/json -Body $body
```


## Measurement increments

Use the plus and minus buttons or Up and Down keys. Each feature moves by one unit in its most frequently observed decimal place across WDBC, with ties favoring finer precision. For example, radius_mean moves by 0.01, area_mean by 0.1 and smoothness_se by 0.000001. These increments are editing aids. They do not constrain manual entry to multiples of the increment. Adjustments stop at the dataset limits.

The form keeps typed values as strings and uses decimal arithmetic for adjustments. The inference request converts them to the floating-point numbers used by the notebook. Values beyond double precision may lose digits at that point.

## Interactive cell guide

On New Analysis, focus a field or use the guide arrows to explore ten nuclear characteristics. For example, radius shows center-to-edge distances, smoothness compares nearby radii and concavity marks an inward curve. Mean, standard error and worst describe different summaries of the same characteristics. The definitions follow wdbc.names in the supplied archive.

CellGuide.tsx draws a fixed educational SVG illustration. The diagram receives feature names and the selected position only. It never receives measured values or predictions and cannot reconstruct a tumor. Reduced-motion preferences turn off its animations.

## What-if analysis

Open [What-if](http://127.0.0.1:8000/#/what-if) from the navigation or an objective result. The initial observation is the most recent analysis in this tab, or the first held-out WDBC example if no analysis is available. You can select another held-out row. The editor accepts all 30 features, in their original order and observed ranges. Use the slider for exploration, or type a value to preserve finer decimals. Edit several features, undo one, or reset them all. Switching observations or leaving What-if discards the draft. No simulations are stored on the server.

WhatIf.tsx sends the original values and then the edited values to the existing /api/explain endpoint. Changes are evaluated after a 400 ms pause. Invalid drafts hide the comparison. Late responses are ignored. A model version mismatch requires a refresh before comparing. No fitted pipeline or original result is changed.

Read violet as original and pink as simulated. Probability changes are in percentage points. The local chart compares 20-path sampled Shapley effects for class probability or atypicality and LIME-style standardized slopes for class probability. Select Show all 30 features to inspect small changes. Effects are sorted by absolute change. The underlying feature relationships can produce changes in other contributions even if a single input is edited.

These experiments demonstrate model sensitivity. Independent changes can produce unrealistic combinations of correlated measurements. They do not estimate treatment effects, disease progression or clinical outcomes.

With the server running, run `node whatif.test.mjs` in the project directory to check comparisons against direct API responses.


### Persistence checks

With the local server running, `node submission.test.mjs` submits a public example once and verifies the UI and local explanations. After restarting the backend, run `python verify_storage.py 1` in the same environment, substituting the observation ID printed by the browser test. This checks a fresh database connection against the example and the current model outputs. Tests that click Run All Models, including browser.mjs and whatif.test.mjs, create persistent test submissions. The read-only verify.py checks do not.


For a non-destructive end-to-end test on Windows, run `python test_bootstrap.py` after installing dependencies, including npm packages, and building dist. The test uses PostgreSQL 18 binaries in Program Files and Microsoft Edge. It starts a disposable, loopback-only PostgreSQL server with random credentials and a separate FastAPI process, submits a public example in Edge, then verifies persistence in a fresh process. It leaves the configured databases untouched.
