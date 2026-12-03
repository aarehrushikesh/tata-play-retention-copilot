import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def make_preprocessor(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])


def main():
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))
    df = build_features(subs, rech)

    print(f"Class balance: {df['churned'].sum()} of {len(df)} ({df['churned'].mean()*100:.2f}%)")
    print(f"recency_days missing count: {df['recency_days'].isna().sum()}")

    # Three-way split: 60% train (1440), 20% val (480), 20% test (480)
    y = df["churned"].astype(int)
    idx_tv, idx_test = train_test_split(df.index, test_size=0.2, stratify=y, random_state=42)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.25, stratify=y.loc[idx_tv], random_state=42)

    train_df, val_df, test_df = df.loc[idx_train], df.loc[idx_val], df.loc[idx_test]
    y_train, y_val, y_test = y.loc[idx_train], y.loc[idx_val], y.loc[idx_test]
    print(f"Splits: {len(train_df)} / {len(val_df)} / {len(test_df)} | Churners: {y_train.sum()} / {y_val.sum()} / {y_test.sum()}")

    # Task 2(c): Leakage proof
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_pipe = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_pipe.fit(train_df[leaky_num + leaky_cat], y_train)
    pred_leaky = leaky_pipe.predict(val_df[leaky_num + leaky_cat])

    clean_rf_pipe = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_pipe.fit(train_df[ALL_FEATURES], y_train)
    pred_clean = clean_rf_pipe.predict(val_df[ALL_FEATURES])

    print(f"\nLeakage proof (val): WITH leakage Acc={accuracy_score(y_val, pred_leaky):.3f}, F1={f1_score(y_val, pred_leaky):.3f} | "
          f"WITHOUT leakage Acc={accuracy_score(y_val, pred_clean):.3f}, F1={f1_score(y_val, pred_clean):.3f}")

    # Task 3: Preprocessing stats on train only
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    Xt_train = prep.fit_transform(train_df[ALL_FEATURES])
    Xt_val = prep.transform(val_df[ALL_FEATURES])
    assert not np.isnan(Xt_train).any() and not np.isnan(Xt_val).any()
    age_idx = NUMERIC_FEATURES.index("age")
    ten_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_med_age = prep.named_transformers_["num"].named_steps["imp"].statistics_[age_idx]
    learned_mean_ten = prep.named_transformers_["num"].named_steps["sc"].mean_[ten_idx]
    print(f"Preprocessed cols={Xt_train.shape[1]}, learned_median_age={learned_med_age:.1f}, "
          f"scaler_mean_tenure={learned_mean_ten:.2f} vs full_data_mean={df['tenure_months'].mean():.2f}")

    # Task 4: Baselines & Depth Sweep
    maj_pred = np.zeros_like(y_val)
    print(f"\nMajority baseline (val): Acc={accuracy_score(y_val, maj_pred):.3f}, F1={f1_score(y_val, maj_pred):.3f}")

    lr_base = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("clf", LogisticRegression(max_iter=1000))])
    lr_base.fit(train_df[ALL_FEATURES], y_train)
    lr_vp = lr_base.predict(val_df[ALL_FEATURES])
    print(f"Default LR (val): Acc={accuracy_score(y_val, lr_vp):.3f}, Prec={precision_score(y_val, lr_vp):.3f}, "
          f"Rec={recall_score(y_val, lr_vp):.3f}, F1={f1_score(y_val, lr_vp):.3f}")

    dt_full = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("clf", DecisionTreeClassifier(random_state=42))])
    dt_full.fit(train_df[ALL_FEATURES], y_train)
    print(f"Unrestricted DT: train_acc={accuracy_score(y_train, dt_full.predict(train_df[ALL_FEATURES])):.3f}, "
          f"val_F1={f1_score(y_val, dt_full.predict(val_df[ALL_FEATURES])):.3f}")
    print(f"Default RF: train_acc={accuracy_score(y_train, clean_rf_pipe.predict(train_df[ALL_FEATURES])):.3f}, "
          f"val_F1={f1_score(y_val, pred_clean):.3f}")

    print("\n--- DT Depth Sweep (1..10) ---")
    for d in range(1, 11):
        dt = Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))])
        dt.fit(train_df[ALL_FEATURES], y_train)
        print(f"depth={d:2d} | train_acc={accuracy_score(y_train, dt.predict(train_df[ALL_FEATURES])):.3f} | "
              f"val_F1={f1_score(y_val, dt.predict(val_df[ALL_FEATURES])):.3f}")

    # Task 5: Cross-Validated GridSearchCV on train only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_gs = GridSearchCV(
        Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("clf", LogisticRegression(max_iter=1000))]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv, scoring="f1", n_jobs=-1
    ).fit(train_df[ALL_FEATURES], y_train)

    rf_gs = GridSearchCV(
        Pipeline([("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("clf", RandomForestClassifier(random_state=42))]),
        param_grid={"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]},
        cv=cv, scoring="f1", n_jobs=-1
    ).fit(train_df[ALL_FEATURES], y_train)

    print(f"\nLR GridSearch: best={lr_gs.best_params_}, CV_F1={lr_gs.best_score_:.3f} (std={lr_gs.cv_results_['std_test_score'][lr_gs.best_index_]:.3f})")
    print(f"RF GridSearch: combos={len(rf_gs.cv_results_['params'])}, fits={len(rf_gs.cv_results_['params'])*5}, "
          f"best={rf_gs.best_params_}, CV_F1={rf_gs.best_score_:.3f} (std={rf_gs.cv_results_['std_test_score'][rf_gs.best_index_]:.3f})")

    # Task 6: Cost-based threshold selection on validation set
    def best_thresh(model):
        probs = model.predict_proba(val_df[ALL_FEATURES])[:, 1]
        best_t, best_cost = 0.5, float("inf")
        for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
            preds = (probs >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
            cost = 1200 * fn + 300 * fp
            if cost < best_cost:
                best_cost, best_t = cost, float(t)
        return best_t, best_cost

    t_lr, val_cost_lr = best_thresh(lr_gs.best_estimator_)
    t_rf, val_cost_rf = best_thresh(rf_gs.best_estimator_)
    print(f"\nValidation optimal thresholds: RF t={t_rf:.2f} (cost INR {val_cost_rf:,}) | LR t={t_lr:.2f} (cost INR {val_cost_lr:,})")

    # Evaluate once on test set
    for name, est, thr in [("Random Forest", rf_gs.best_estimator_, t_rf), ("Logistic Regression", lr_gs.best_estimator_, t_lr)]:
        tp_probs = est.predict_proba(test_df[ALL_FEATURES])[:, 1]
        tp_preds = (tp_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, tp_preds).ravel()
        cost = 1200 * fn + 300 * fp
        print(f"TEST {name} (t={thr:.2f}): TN={tn}, FP={fp}, FN={fn}, TP={tp} | "
              f"Prec={precision_score(y_test, tp_preds):.3f}, Rec={recall_score(y_test, tp_preds):.3f}, "
              f"F1={f1_score(y_test, tp_preds):.3f}, Cost=INR {cost:,}")

    # Select lowest validation cost model
    if val_cost_rf <= val_cost_lr:
        selected_name, selected_est, selected_thr = "Random Forest", rf_gs.best_estimator_, t_rf
    else:
        selected_name, selected_est, selected_thr = "Logistic Regression", lr_gs.best_estimator_, t_lr
    print(f"\nSelected model by validation cost: {selected_name} (threshold={selected_thr:.2f})")

    # Task 7: Feature importances, signs, persist & reload check
    feat_names = rf_gs.best_estimator_.named_steps["prep"].get_feature_names_out()
    rf_imp = pd.Series(rf_gs.best_estimator_.named_steps["clf"].feature_importances_, index=feat_names).sort_values(ascending=False)
    print("\nTop 5 RF features:\n", rf_imp.head(5).round(4).to_string())

    lr_coef = pd.Series(lr_gs.best_estimator_.named_steps["clf"].coef_[0], index=feat_names)
    for col in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]:
        print(f"LR coef {col}: {lr_coef[col]:+.3f}")

    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump({"model": selected_est, "threshold": selected_thr, "model_name": selected_name}, model_path)
    reloaded = joblib.load(model_path)
    orig_probs = selected_est.predict_proba(test_df[ALL_FEATURES])[:, 1]
    reload_probs = reloaded["model"].predict_proba(test_df[ALL_FEATURES])[:, 1]
    assert np.allclose(orig_probs, reload_probs, atol=1e-12)
    print("Reload assertion passed: predictions match identically.")

    scores_df = pd.DataFrame({
        "subscriber_id": test_df["subscriber_id"].values,
        "churn_probability": orig_probs,
        "churned": y_test.values,
    })
    scores_df.to_csv(os.path.join(OUT_DIR, "test_scores.csv"), index=False)
    print("Saved outputs/churn_model.joblib and outputs/test_scores.csv (480 rows).")


if __name__ == "__main__":
    main()