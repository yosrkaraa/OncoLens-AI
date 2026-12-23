# Verification · 23 December 2026

Windows, Python 3.13.5, scikit-learn 1.8.0, Node 24.18, headless Microsoft Edge. Tested locally with the supplied ZIP and an Anaconda installation supplemented by project-local packages.

| Check | Observed outcome |
| --- | --- |
| Original data and split | 569 rows, 30 predictors, 455 training, 114 held out. Matched the first notebook example. |
| Training | Ran all three training routines. Saved and reloaded bo1.joblib, bo2.joblib and bo3.joblib. BO1 initial duration is approximate, based on process start and intermediate output time. Subsequent studio durations use a monotonic timer. |
| Classification | ANN (64, 32), 35 selected. Accuracy 0.982456, malignant recall 0.952381, F1 0.975610, ROC AUC 0.994378. TN 72, FP 0, FN 2, TP 40. |
| Segmentation | K-means in original standardized space. Sizes 297 and 158, training silhouette 0.343236, stability ARI 0.933126, holdout silhouette 0.317388. |
| Novelty | Engineered standardized LOF with ten neighbors. Synthetic holdout AUC 0.938520. Original flag rate 7.89%, corrupted flag rate 75.44%. |
| Notebook parity | ID 865137 matched cell 193 at displayed precision. Benign, cluster 0, distances 3.3280 and 7.8557, score 1.05854, cutoff 1.43093, unflagged. |
| Explanations | Both baselines plus all 30 sampled contributions reconstruct the respective output within 1e-8. Top five effects for both targets matched cell 193. Checked the ten printed LIME-style coefficients against cell 183 to four decimals. Weighted R² 0.31229. |
| Validation | Rejected 29 and 31 inputs, negative values, nulls, strings, booleans and unknown objective with 422. |
| Training API | Live BO2 retraining completed with progress 100. Concurrent POST returned 409. |
| Persistence | Stopped and restarted the Uvicorn process. All three metadata records including versions matched. Repeated inference after restart. |
| Frontend | TypeScript and Vite production build passed. Edge at 1440×900, 900×900 and 390×900 with reduced motion passed navigation, example loading, all steps and results, XAI local toggle, evaluation, studio, dataset ID search and project overview. An initial signed bar overflow was corrected and retested. |

The notebook summary and callback served as references. The original Colab/Gradio notebook was not rerun in full. The full training batch was exercised through Python, not by clicking Train All Models in the browser. No fresh-machine installation, physical mobile device, cross-browser, screen reader or clinical validation was performed. The browser bundle is about 915 kB before compression. This is a local single-worker prototype.


## Decimal field regression

Edge accepted both observed bounds and an interior decimal for every feature. It rejected values above the maxima and below positive minima. The first invalid field blocked Continue. API tests covered inclusive boundaries and out-of-range rejection on both inference routes. Held-out notebook parity still passed.

## Measurement increment regression

At 1440 pixels in Edge, all 30 controls preserved 12-place manual decimals on blur, including a trailing zero. The test checked both buttons and keyboard arrows against independent integer arithmetic, reversed each increment, and verified the observed minimum and maximum limits.

## Manual entry through submission

The Edge tablet test typed all 30 values character by character, including a trailing zero and additional digits beyond each feature's increment. After navigating back from Worst to Mean and continuing forward, every displayed string matched. The /api/explain request contained all 30 expected numeric values in order and returned HTTP 200. JSON numbers do not preserve formatting such as trailing zeros. The model uses floating-point precision.

## Interactive illustration

Verified all 30 field-to-guide mappings in Edge, including a non-empty SVG overlay and the corresponding characteristic title. Tested guide navigation without edits, the educational disclaimer and reduced motion. Rechecked numeric input, step navigation, submitted values, held-out predictions and local explanation parity.

## What-if analysis

Built the production frontend and tested the new page in headless Edge against the running API. Compared ID 865137 with radius_mean set to 23.451234. Verified labels, displayed probabilities, clusters, anomaly scores and flags against direct API responses. Checked all 30 original values, simulated values and deltas for each of three local explanation methods at display precision.

Also checked range rejection, multiple edits, slider keyboard input, undo, reset, observation switching, preservation of the chosen explanation method, the texture_mean example in DEMO.md, and isolation of a manually edited latest analysis. Page width checks passed at 1440, 1100, 900 and 390 pixels. Model code and artifacts were unchanged. The version mismatch warning was not exercised with a live retraining job.

## PostgreSQL integration

Connected to PostgreSQL 18.4 on localhost:5432 as postgres. Created oncolens_db. SQLAlchemy verified the complete 569-row import against the original archive, including all 30 values per ID and the 357 B and 212 M labels. Repeated startup left those counts unchanged.

The Edge submission test used held-out WDBC ID 865137. Exactly one new row was committed with observation ID 1. Classification probabilities, cluster assignment and centroid distances, anomaly score, threshold, flag, and the visible local Shapley and LIME-style bars matched the model response. A What-if edit issued no additional observation write. The original notebook parity suite passed.

After restarting FastAPI, a fresh connection verified all stored values and the timezone-aware timestamp. A malformed observation returned 422. A simulated SQLAlchemy write error returned 503. Neither added a row. The database service itself was not restarted. The original training and test split remained 455 and 114.

## Automatic first startup

Rechecked the live PostgreSQL 18.4 instance on localhost port 5432 with read-only transactions. All 569 originals and the single prior submission were preserved. Notebook parity, all saved fields and timestamp passed. The existing web UI, notebook, dataset, ML code and saved models matched the previous archive byte for byte.

On a separate disposable PostgreSQL 18 instance, verified that oncolens_db did not exist before startup. FastAPI created the database, created both tables, imported the complete source and accepted one browser submission. Tested displayed results and local explanations against the read-only endpoint. A fresh backend process verified the committed row, exact dataset contents, validation failures and simulated write failure. No live database was used for test writes.
