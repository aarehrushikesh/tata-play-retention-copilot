# Tata Play Subscriber Retention & Support Copilot

## Overview
An end-to-end subscriber retention and customer support system built for Tata Play across four connected stages:
- **Part A (Data Foundation):** Audits, cleans, and stores raw subscriber, recharge, and plan exports into `data/tataplay.db` (SQLite) without imputing missing values, and answers core business queries using SQL joins and window functions.
- **Part B (Churn Prediction):** Engineers point-in-time recharge features as of `2026-03-31`, eliminates future data leakage, tunes Logistic Regression and Random Forest pipelines via 5-fold stratified cross-validation, selects a cost-optimal alert threshold (`1,200 * FN + 300 * FP`), and exports test scores and the serialized model.
- **Part C (Segmentation, Spend Model & Revenue at Risk):** Segments subscribers via K-Means clustering, models next-cycle spend under collinearity using Ridge and Lasso regression, and ranks the top 15 test subscribers by expected revenue at risk.
- **Part D (Support Copilot):** Implements a retry-capable LLM client (`mock_llm.py` by default, switchable to a hosted OpenRouter endpoint via `LLM_MODE=live`), classifies support tickets via few-shot prompting, extracts Pydantic-validated JSON records with retry/fallback, answers policy questions via ChromaDB RAG (`ONNXMiniLM_L6_V2`), and generates validated retention briefs for the top 15 priority subscribers.

All reference checkpoints were reproduced on **Python 3.12.10** with `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9`, and `joblib==1.6.0`.

---

## Reproduce
1. `python -m venv venv`
2. `venv\Scripts\activate` (or `source venv/bin/activate` on macOS/Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d.py`
9. `python copilot.py`

---

## Part A

### Raw Data Audit
- **`subscribers.csv`:** Shape `(2415, 17)`, `15` exact duplicate rows, `2,400` distinct `subscriber_id`, `99` blank `age` (`4.10%`), `6` `age` values outside `10–100`, `116` blank `payment_mode` (`4.80%`), `22` distinct raw `city` spellings, `6` distinct raw `auto_renew` spellings, `516` blank `next_cycle_recharge_inr` (`21.37%`). All other columns (`subscriber_id`, `city`, `plan_id`, `tenure_months`, `auto_renew`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `closure_request_logged`, `churned`) have `0` missing values (`0.00%`).
- **`recharges.csv`:** Shape `(13055, 6)`, `60` exact duplicate rows, `12,995` distinct `recharge_id`, `366` `amount_inr` values that are not plain numbers, `6` distinct raw `status` spellings, `10` rows whose `subscriber_id` does not exist in `subscribers.csv`. No column has null values in the raw export.

### Cleaning Rules & Exact Post-Cleaning Counts
No missing values were imputed in Part A so that median/mode statistics are learned strictly inside the Part B training pipeline without test-set leakage.
- **`subscribers.csv` (`2,400` rows remaining):**
  - Dropped `15` exact duplicate rows.
  - Trimmed whitespace, lowercased, and mapped `city` variants (`Bangalore` -> `Bengaluru`, `Bombay` -> `Mumbai`, `Madras` -> `Chennai`, `Calcutta` -> `Kolkata`, `New Delhi` -> `Delhi`, `Hyd` -> `Hyderabad`). Counts: **Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156**.
  - Standardized `auto_renew` (`Y`/`yes` -> `Yes`, `N`/`no` -> `No`). Counts: **No 1,355 / Yes 1,045**.
  - Converted `6` impossible `age` values outside `10–100` to `NaN`, leaving **104 missing `age`** and **114 missing `payment_mode`**, and **514 churned subscribers (21.42%)**.
- **`recharges.csv` (`12,985` rows remaining):**
  - Dropped `60` exact duplicate rows and `10` orphan `subscriber_id` rows.
  - Lowercased `status`: **success 11,442, failed 1,422, pending 121**.
  - Rebuilt **364 non-numeric `amount_inr` values** from each subscriber's `monthly_recharge_inr` and parsed `recharge_date` to ISO dates (`YYYY-MM-DD`). Total successful recharge amount: **INR 6,457,573**.
- **`plans.csv`:** Copied unchanged to `data/clean/plans.csv`.

### SQL Query Results (`data/tataplay.db` & `sql/queries.sql`)
- **Q1 — Revenue by Plan (successful recharges):**

| Plan Name | Total Revenue (INR) | Average Amount (INR) | Unique Subscribers |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

  Confirmed `Premium` row via pandas `groupby`: `total_revenue = 1471199`, `avg_amount = 860.35`, `unique_subscribers = 339`.
- **Q2 — Subscribers who never successfully recharged:** **76 subscribers**, of whom **68 have `tenure_months = 0`**. An `INNER JOIN` requires matching keys in both tables, so any subscriber with zero successful recharge rows would be silently dropped from the result set.
- **Q3 — City Ranking:** Subscribers with `RANK() = 1`: **Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4** (`ROW_NUMBER() = 1` is always `1` per city). Kolkata first four rows:
  - `TP00074`: `6,876` (`RANK=1`, `DENSE_RANK=1`, `ROW_NUMBER=1`)
  - `TP00917`: `6,876` (`RANK=1`, `DENSE_RANK=1`, `ROW_NUMBER=2`)
  - `TP00143`: `6,582` (`RANK=3`, `DENSE_RANK=2`, `ROW_NUMBER=3`)
  - `TP01355`: `6,582` (`RANK=3`, `DENSE_RANK=2`, `ROW_NUMBER=4`)
  - Use `RANK() = 1` (or `DENSE_RANK() = 1`) to list all top spenders per city because `ROW_NUMBER() = 1` arbitrarily drops tied top spenders.
- **Q4 — Running Total for `TP00010`:** **5 rows** (`R000046` 498 -> `498`, `R000047` 498 -> `996`, `R000048` 498 -> `1,494`, `R000049` 498 -> `1,992`, `R000050` 498 -> **`2,490`**).

---

## Part B

### Problem Framing
| Question | Answer |
| :--- | :--- |
| What decision does the prediction drive? | Which active subscribers receive proactive retention outreach before April 2026 renewal. |
| Who acts and what do they do differently? | The Tata Play retention desk prioritizes high-risk subscribers for targeted offers (grace extensions, loyalty discounts, or free add-on packs) instead of generic untargeted outreach. |
| Exact target column | `churned` (`1` = cancelled in April 2026, `0` = retained). |
| Target type | Binary category (`0` / `1`). |
| Cost of wrong predictions | False Negative (missed churner): **INR 1,200** lost revenue; False Positive (unnecessary retention offer): **INR 300** offer cost. |

- **Class balance:** **514 of 2,400 subscribers churned (21.42%)**.

### Feature Engineering, Split & Leakage Proof
- Built `n_success_6m`, `n_failed_6m`, and `recency_days` from clean recharges up to `2026-03-31` (`recency_days` is missing for **76 subscribers** with no successful recharge).
- **Three-way stratified split (`random_state=42`):** **1,440 train / 480 validation / 480 test** rows with **308 / 103 / 103** churners. The training set fits preprocessing and models, the validation set tunes hyperparameters and selects the decision threshold, and the test set is touched once at the very end for unbiased final evaluation.
- **Leakage columns excluded:** `closure_request_logged` (logged during cancellation in the label window) and `next_cycle_recharge_inr` (known only after the next cycle completes).
  - **With leakage (validation):** Accuracy `0.983`, Churn F1 `0.961`.
  - **Without leakage (validation):** Accuracy `0.819`, Churn F1 `0.506`.
  - The leaky score cannot be shipped because neither column exists at prediction time (`2026-03-31`), so the model would fail or receive missing inputs in production.

### Leak-Free Preprocessing & Baseline Sweep
- `ColumnTransformer` fit on training rows only: **31 output columns**, learned median `age = 38.0`, scaler mean `tenure_months = 22.65` vs full-data mean `22.46` (differs slightly because training is a 60% stratified sample rather than all 2,400 rows). Zero missing values remain after transformation.
- **Validation Baselines:**
  - Majority baseline (always stays): Accuracy `0.785`, Churn F1 `0.000`.
  - Default Logistic Regression: Accuracy `0.833`, Precision `0.646`, Recall `0.495`, Churn F1 `0.560`.
  - Unrestricted Decision Tree: Train Accuracy `1.000`, Validation F1 `0.456`.
  - Default Random Forest: Train Accuracy `1.000`, Validation F1 `0.506`.
- **Decision Tree Depth Sweep (`max_depth` 1 to 10):** Training accuracy rises monotonically from `0.815` (depth 1) to `0.957` (depth 10), while validation F1 peaks around depth 6 (`0.545`) and drops to `0.440` at depth 10—demonstrating classic greedy tree overfitting to training noise.

### Cross-Validation & Cost-Optimal Threshold Selection
- **5-Fold Stratified GridSearchCV (`scoring="f1"`, train set only):**
  - **Logistic Regression (`C` in `{0.01, 0.1, 1, 10, 100}`):** Best `C = 100`, CV F1 = **`0.507` (std `0.035`)**.
  - **Random Forest (`45` combinations, `225` fits):** Best `max_depth = 8, max_features = 5, n_estimators = 100`, CV F1 = **`0.434` (std `0.060`)**.
  - Logistic Regression is more consistent across folds (`std 0.035` vs `0.060`), which reduces variance when deploying on unseen monthly cohorts.
- **Validation Cost Optimization (`1,200 * FN + 300 * FP`):**
  - Random Forest optimal threshold: **`0.30`** -> Validation cost **INR 51,900**.
  - Logistic Regression optimal threshold: **`0.20`** -> Validation cost **INR 56,400**.
- **Final Test Set Evaluation (480 rows):**
  - **Random Forest (`t = 0.30`):** `TN = 311, FP = 66, FN = 29, TP = 74` | Precision `0.529`, Recall `0.718`, F1 `0.609` | **Total Cost = INR 54,600** (44.2% of the INR 123,600 no-action cost and well below the INR 113,100 blanket-offer cost).
  - **Logistic Regression (`t = 0.20`):** `TN = 275, FP = 102, FN = 17, TP = 86` | Precision `0.457`, Recall `0.835`, F1 `0.591` | **Total Cost = INR 51,000**.
- **Model Selection Justification:** Random Forest (`t = 0.30`) was selected strictly on lower validation cost (**INR 51,900** vs **INR 56,400**) before viewing test results. On the test set it achieves strong precision (`0.529`), recall (`0.718`), and F1 (`0.609`) while cutting retention costs by 55.8% relative to doing nothing, and its feature importances give the retention desk clear operational drivers.

### Explainability, Serialization & Leakage Statement
- **Top 5 Random Forest Features:** `num__support_calls_90d` (`0.201`), `num__recency_days` (`0.091`), `num__tenure_months` (`0.082`), `cat__auto_renew_No` (`0.074`), `num__n_failed_6m` (`0.068`).
- **Logistic Regression Coefficient Signs:** `num__support_calls_90d` (`+1.072`, more complaints increase churn risk), `num__tenure_months` (`-0.511`, longer-tenured subscribers are more loyal), `num__n_failed_6m` (`+0.214`, payment friction raises cancellation risk).
- Saved `outputs/churn_model.joblib` and verified exact `1e-12` prediction match on reload; exported 480 test predictions to `outputs/test_scores.csv`.
- **Leakage Guarantee:** No imputer, scaler, encoder, hyperparameter search, or threshold search ever saw test rows. Execution order: `train` (fit transformers + `GridSearchCV`) -> `validation` (leakage comparison, depth sweep, cost threshold selection, model selection) -> `test` (single final evaluation & `test_scores.csv`).

---

## Part C

### K-Means Clustering (`K = 2..8`)
| K | Inertia | Silhouette Score |
| :-: | ---: | ---: |
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

- Adding clusters always shrinks within-cluster sum of squares (`K=8` has lower inertia than `K=2`), while `K=2` maximizes silhouette simply by splitting high-spend from low-spend users into two coarse halves. We select **`K = 4`** at the inertia elbow because it balances silhouette (`0.340`) with four distinct, actionable subscriber personas.

### Segment Profiles (`K = 4`) & New Subscriber Assignment
*(Note: Cluster IDs `0..3` are arbitrary labels with no ordinal meaning.)*
- **At-Risk (`784` subscribers):** Mean tenure `6.3` months, `12.8` hrs/wk, mean recharge `INR 431`, churn rate **`33.2%`** -> *Action:* Proactive payment/onboarding check-in and retention offer eligibility review.
- **Loyal Family (`593` subscribers):** Mean tenure `28.4` months, `21.2` hrs/wk, mean recharge `INR 474`, churn rate **`14.5%`** -> *Action:* Reward loyalty with regional or family add-on bundles.
- **Value Casual (`543` subscribers):** Mean tenure `23.1` months, `7.4` hrs/wk, mean recharge `INR 289`, churn rate **`17.9%`** -> *Action:* Keep on low-friction auto-renew with affordable base packs.
- **Premium (`480` subscribers):** Mean tenure `35.6` months, `33.8` hrs/wk, mean recharge **`INR 942`**, churn rate **`11.0%`** -> *Action:* Priority 24-hour engineer SLA and VIP retention care.
- **Hand Assignment Check (`tenure=4, hours=15, monthly_recharge=520`):** Scaled vector `[-1.132, -0.365, +0.021]`; nearest centroid is **At-Risk** at Euclidean distance **`0.15`** (next nearest is **`1.72`**), matching `kmeans.predict` identically. Saved `outputs/segments.csv` (`2,400` rows).

### Collinearity & Next-Cycle Spend Regression (`churned = 0`, `1,508` Train / `378` Test)
- **Pairs with `|r| > 0.90`:** `hours–HD` (`0.979`), `hours–sports` (`0.947`), `hours–channels` (`0.938`), `HD–sports` (`0.927`), `HD–channels` (`0.921`); `sports–channels` (`0.891`) is below `0.90`.
- **Model Comparison:**
  - `LinearRegression`: Test `R² = 0.9930`, `MAE = 20.16`, `RMSE = 24.70`
  - `Ridge (alpha = 0.01)`: CV `R² = 0.9941`, Test `R² = 0.9930`, `MAE = 20.16`, `RMSE = 24.70`
  - `Lasso (alpha = 0.1)`: CV `R² = 0.9941`, Test `R² = 0.9930`, `MAE = 20.11`, `RMSE = 24.65`
- **Lasso Zero Coefficients:** `['tenure_months', 'hours_watched_per_week', 'channels_watched']` — L1 regularization zeros out redundant collinear viewing predictors whose variance is already captured by `hd_hours_per_week` and `sports_hours_per_week`.
- **5-Subsample Stability (`ddof=0` std of `hours_watched_per_week` coef):** Linear Regression **`1.945`** vs Ridge (`alpha=30`) **`0.896`** — showing that individual OLS coefficients swing widely under multicollinearity unless regularized.

### Revenue at Risk (Top 15 Test Subscribers — `outputs/retention_priority.csv`)
| Subscriber ID | Churn Prob | Predicted Next Recharge (INR) | Revenue at Risk (INR) | Segment | Churned |
| :--- | ---: | ---: | ---: | :--- | :-: |
| TP00798 | 0.818 | 973.555 | 795.995 | Premium | 1 |
| TP02346 | 0.727 | 1012.065 | 735.795 | Premium | 1 |
| TP02228 | 0.583 | 1194.096 | 695.887 | Premium | 1 |
| TP00923 | 0.532 | 1298.758 | 690.812 | Premium | 1 |
| TP00986 | 0.705 | 908.657 | 640.195 | At-Risk | 1 |
| TP00453 | 0.576 | 1037.072 | 597.152 | At-Risk | 1 |
| TP00061 | 0.689 | 866.387 | 596.668 | At-Risk | 1 |
| TP01620 | 0.653 | 893.394 | 583.633 | At-Risk | 1 |
| TP00188 | 0.657 | 784.090 | 515.325 | Loyal Family | 1 |
| TP02317 | 0.443 | 1116.045 | 494.271 | Premium | 1 |
| TP01548 | 0.366 | 1320.746 | 483.714 | Premium | 0 |
| TP01015 | 0.402 | 1195.126 | 480.604 | Premium | 0 |
| TP00834 | 0.651 | 726.822 | 473.372 | At-Risk | 1 |
| TP00447 | 0.443 | 1059.248 | 469.761 | At-Risk | 0 |
| TP02113 | 0.745 | 621.593 | 463.346 | Loyal Family | 1 |

- **Top 15 Sum of Revenue at Risk:** **INR 8,716.53**; **12 of 15 actually churned** (`80.0%` precision vs `21.4%` base rate). Note that this list is built from held-out test subscribers whose outcomes are already known, so it illustrates the prioritization method rather than serving as a forward-looking live evaluation.

---

## Part D

### LLM Client (`llm_client.py`)
- Uses `mock_llm.post` by default; setting environment variable `LLM_MODE=live` switches `call_llm` to `requests.post` against OpenRouter (`OPENROUTER_API_KEY` read from environment, never hardcoded).
- **Demonstrations:**
  - (a) Missing `Authorization` header returns **`401`**; invalid URL returns **`404`** (raised immediately without retry).
  - (b) `max_tokens=3` returns `finish_reason="length"` and logs truncation.
  - (c) Stateless memory: asking `"What is my name?"` alone returns `"I do not know your name."`; including prior turn `"My name is Asha."` returns `"Your name is Asha."`.
  - (d) 30 sequential calls trigger **3** rate-limited (`429`) responses (calls 9, 18, 27), all recovered via exponential backoff using **33** total `post` calls.

### Ticket Classification (`146` Readable Tickets — `outputs/ticket_classification.csv`)
- **Weak prompt:** `0 / 146` valid labels (`0.00%` accuracy).
- **Strong zero-shot prompt:** `146 / 146` valid labels, `123 / 146` correct (**`84.25%`**), `18` rate limits recovered.
- **Few-shot prompt (13 examples):** `146 / 146` valid labels, `142 / 146` correct (**`97.26%`**), `18` rate limits recovered.
- **4 Remaining Few-Shot Errors:** Each is a mixed-intent ticket mentioning two topics in one sentence (`T0013` signal + cancellation, `T0025` signal + refund/billing, `T0084` signal + cancellation, `T0129` recharge/billing + plan_change). Adding multi-intent examples and instructing the model to classify by the primary requested action fixes this; chain-of-thought prompting is helpful for multi-step reasoning tasks but unnecessary overhead for single-label triage.

### Pydantic Structured Extraction (`150` Tickets — `outputs/ticket_extractions.jsonl`)
- **Validation Demos:** `urgency="3"` coerces to integer `3`; `urgency=9` fails with `less_than_equal`; `category="refund"` fails with `literal_error`.
- **Full Run Outcomes:** **`118` valid on first attempt**, **`28` valid after one retry**, **`4` `manual_review`** (the four `...` unreadable tickets); `32` first-attempt failures (`16` non-JSON — `12` chatty prose + `4` unreadable — and `16` schema errors — `6` with `urgency=7` + `10` with invalid category); `23` rate-limited calls recovered. Among the `146` valid records, **`31` have `wants_refund=True`** and **`75` have `subscriber_id=None`**. In production, `manual_review` records route to a human agent queue with raw ticket text attached.

### Policy RAG Assistant (`outputs/rag_eval.csv`)
- **Chunking & Embeddings (`size=400, overlap=60`):** **13 total chunks** (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2) indexed in ChromaDB (`hnsw:space="cosine"`) using `ONNXMiniLM_L6_V2` (`all-MiniLM-L6-v2`).
- **Retrieval Evaluation (`16` questions):** **`12 / 12` top-3 hits** and **`12 / 12` top-1 hits** on answerable questions (vs **`9 / 12`** for the keyword baseline). Answerable top-1 similarity ranges from **`0.334` to `0.637`** (mean `0.51`); unanswerable similarities are **`0.069`, `-0.047`, `0.295`, `0.304`** (the student discount question reaches `0.304` because it shares discount terminology with `retention_offers_policy.txt`).
- **Grounding & Threshold (`0.32`):** Narrow `0.030` separation margin (`0.304` vs `0.334`). With the `0.32` threshold, **`12 / 12`** grounded answers contain the expected fact and **`4 / 4`** unanswerable questions return `"I don't have enough information to answer that."`, whereas the ungrounded prompt fabricates the same unsupported answer for every question.
- **Smaller Chunk Comparison (`size=200, overlap=30`):** Produces **25 chunks**; expected fact appears in top-3 for **`11 / 12`** questions and in **`8 / 12`** grounded answers because splitting at 200 characters severs conditions from their numeric thresholds across chunk boundaries.

### Retention Copilot (`outputs/retention_briefs.jsonl`)
- **Validation & Counts (`15 / 15` valid and consistent):**
  - Risk bands: **`14` High**, **`1` Medium** (`TP01548` at `0.366`; `TP01015` sits just above the cutoff at `0.402`).
  - Recommended actions: **`6`** free add-on pack for 2 months, **`4`** auto-renew setup call and 7-day grace extension, **`4`** 15% loyalty discount on next three recharges, **`1`** no retention offer applies.
  - Policy source: **`retention_offers_policy.txt`** for all `15` briefs.
- **Verified Retention Offer Rule Table:**

| Condition | Action | Policy Source |
| :--- | :--- | :--- |
| `risk_band == "High"` and `failed_recharges_6m >= 3` | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| `risk_band == "High"` and `tenure_months >= 12` (with `< 3` failed recharges) | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| `risk_band == "High"` and `tenure_months < 12` (with `< 3` failed recharges) | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| `risk_band` is `"Medium"` or `"Low"` | No retention offer applies; keep monitoring the account. | `retention_offers_policy.txt` |

---

## Limitations and Next Steps
1. **Synthetic Data & Single Observation Window:** The dataset covers a single simulated window ending `2026-03-31` and lacks seasonal sporting/festival viewing cycles; next step is validating on multi-month rolling production snapshots.
2. **Offline Deterministic Mock LLM:** All classification, extraction, and brief generation runs against `mock_llm.py`; before live deployment, run shadow evaluations using `LLM_MODE=live` against a real hosted model to measure latency, token spend, and edge-case prompt drift.
3. **Retrospective Test-Set Priority List:** The 15-subscriber priority list is constructed from held-out test rows whose April churn outcomes were already recorded; in production, the scoring pipeline should run on active, unlabelled subscribers at month-end.
4. **Thin Retrieval Rejection Margin (`0.030`):** Only `0.030` separates the highest unanswerable similarity (`0.304`) from the lowest answerable similarity (`0.334`); adding hybrid BM25 + dense re-ranking or domain-tuned embeddings would widen the safety margin.# tata-play-retention-copilot