import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"


def main():
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

    scaler_km = StandardScaler()
    X_km = scaler_km.fit_transform(subs[cluster_cols])

    print("=== PART C TASK 1: K-MEANS SWEEP (K=2..8) ===")
    km_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_km)
        sil = silhouette_score(X_km, km.labels_)
        km_models[k] = km
        print(f"K={k} | Inertia={km.inertia_:8.1f} | Silhouette={sil:.3f}")

    # Choose K=4
    chosen_k = 4
    km4 = km_models[chosen_k]
    subs["segment_id"] = km4.labels_

    prof = subs.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    print("\n=== PART C TASK 2: SEGMENT PROFILES (K=4) ===")
    print(prof.round(3).to_string())

    # Assign business names dynamically based on highest recharge (Premium) and highest churn (At-Risk)
    premium_id = int(prof["mean_recharge"].idxmax())
    at_risk_id = int(prof["churn_rate"].idxmax())
    remaining = [c for c in prof.index if c not in (premium_id, at_risk_id)]
    # Higher tenure among remaining -> Loyal Family, other -> Value Casual
    remaining_sorted = sorted(remaining, key=lambda c: prof.loc[c, "mean_tenure"], reverse=True)
    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        remaining_sorted[0]: "Loyal Family",
        remaining_sorted[1]: "Value Casual",
    }
    subs["segment_name"] = subs["segment_id"].map(name_map)
    print("\nSegment Name Mapping:", name_map)

    # Hand assignment for new subscriber (tenure=4, hours=15, monthly_recharge=520)
    new_sub = pd.DataFrame([[4, 15, 520]], columns=cluster_cols)
    new_scaled = scaler_km.transform(new_sub)[0]
    dists = {cid: float(np.linalg.norm(new_scaled - km4.cluster_centers_[cid])) for cid in range(chosen_k)}
    nearest_hand = min(dists, key=dists.get)
    pred_km = int(km4.predict(scaler_km.transform(new_sub))[0])
    assert nearest_hand == pred_km
    print("\nNew subscriber scaled:", np.round(new_scaled, 4))
    for cid, d in sorted(dists.items(), key=lambda x: x[1]):
        print(f"  Cluster {cid} ({name_map[cid]}): distance={d:.4f}")
    print(f"Hand nearest={nearest_hand} ({name_map[nearest_hand]}) == kmeans.predict={pred_km}")

    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(os.path.join(OUT_DIR, "segments.csv"), index=False)
    print("Saved outputs/segments.csv (2,400 rows).")

    # Task 3: Collinearity & Spend Model
    print("\n=== PART C TASK 3: COLLINEARITY & SPEND MODEL ===")
    corr_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    corr = subs[corr_cols].corr()
    print("Correlation matrix:\n", corr.round(3).to_string())

    active = subs[subs["churned"] == 0].copy()
    spend_feats = [
        "monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
        "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"
    ]
    X_sp = active[spend_feats]
    y_sp = active["next_cycle_recharge_inr"].astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X_sp, y_sp, test_size=0.2, random_state=42)
    print(f"Active spend split: train={len(X_tr)}, test={len(X_te)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
    lr_pipe = Pipeline([("sc", StandardScaler()), ("reg", LinearRegression())]).fit(X_tr, y_tr)
    ridge_gs = GridSearchCV(Pipeline([("sc", StandardScaler()), ("reg", Ridge())]), {"reg__alpha": alphas}, cv=5, scoring="r2").fit(X_tr, y_tr)
    lasso_gs = GridSearchCV(Pipeline([("sc", StandardScaler()), ("reg", Lasso(max_iter=10000))]), {"reg__alpha": alphas}, cv=5, scoring="r2").fit(X_tr, y_tr)

    for label, est, best_a, cv_r2 in [
        ("LinearRegression", lr_pipe, None, None),
        ("Ridge", ridge_gs.best_estimator_, ridge_gs.best_params_["reg__alpha"], ridge_gs.best_score_),
        ("Lasso", lasso_gs.best_estimator_, lasso_gs.best_params_["reg__alpha"], lasso_gs.best_score_),
    ]:
        preds = est.predict(X_te)
        print(f"{label:16s} | alpha={str(best_a):5s} | CV_R2={f'{cv_r2:.4f}' if cv_r2 else 'N/A':6s} | "
              f"Test_R2={r2_score(y_te, preds):.4f} | MAE={mean_absolute_error(y_te, preds):.2f} | RMSE={root_mean_squared_error(y_te, preds):.2f}")

    lasso_coefs = pd.Series(lasso_gs.best_estimator_.named_steps["reg"].coef_, index=spend_feats)
    print("Lasso zero coefficients:", lasso_coefs[lasso_coefs == 0].index.tolist())

    # Stability experiment (5 x 80% subsamples)
    hrs_idx = spend_feats.index("hours_watched_per_week")
    lr_hrs, ridge_hrs = [], []
    for k in range(5):
        sub_idx = X_tr.sample(frac=0.8, random_state=k).index
        m_lr = Pipeline([("sc", StandardScaler()), ("reg", LinearRegression())]).fit(X_tr.loc[sub_idx], y_tr.loc[sub_idx])
        m_rg = Pipeline([("sc", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(X_tr.loc[sub_idx], y_tr.loc[sub_idx])
        lr_hrs.append(m_lr.named_steps["reg"].coef_[hrs_idx])
        ridge_hrs.append(m_rg.named_steps["reg"].coef_[hrs_idx])
    print(f"Stability std (ddof=0) hours_watched_per_week: LR={np.std(lr_hrs, ddof=0):.3f} vs Ridge(alpha=30)={np.std(ridge_hrs, ddof=0):.3f}")

    # Task 4: Revenue at risk on the 480 test subscribers
    print("\n=== PART C TASK 4: REVENUE AT RISK (TOP 15 TEST SUBSCRIBERS) ===")
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))
    merged = test_scores.merge(subs.drop(columns=["churned"]), on="subscriber_id", how="left")
    merged["predicted_next_recharge_inr"] = ridge_gs.best_estimator_.predict(merged[spend_feats])
    merged["revenue_at_risk_inr"] = merged["churn_probability"] * merged["predicted_next_recharge_inr"]

    top15 = merged.sort_values("revenue_at_risk_inr", ascending=False).head(15).copy()
    out_cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
    top15[out_cols].to_csv(os.path.join(OUT_DIR, "retention_priority.csv"), index=False)
    print(top15[out_cols].round(3).to_string(index=False))
    print(f"Top 15 sum revenue_at_risk_inr = INR {top15['revenue_at_risk_inr'].sum():,.2f} | Actual churned = {int(top15['churned'].sum())} of 15")


if __name__ == "__main__":
    main()