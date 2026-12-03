import os
import shutil
import sqlite3
import numpy as np
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")
os.makedirs(CLEAN_DIR, exist_ok=True)


def audit_table(df: pd.DataFrame, name: str):
    print(f"\n=== AUDIT: {name} ===")
    print(f"Shape: {df.shape}")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())


def main():
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"), keep_default_na=True)
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"), keep_default_na=True)

    audit_table(subs_raw, "subscribers.csv (raw)")
    audit_table(rech_raw, "recharges.csv (raw)")

    # Specific audit checkpoints
    age_num_raw = pd.to_numeric(subs_raw["age"], errors="coerce")
    outside_age = ((age_num_raw < 10) | (age_num_raw > 100)).sum()
    non_num_amt = pd.to_numeric(rech_raw["amount_inr"], errors="coerce").isna().sum()
    orphan_rows = (~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()

    print("\n--- Exact Reference Audit Checks ---")
    print(f"subscribers: rows={len(subs_raw)}, exact_dups={subs_raw.duplicated().sum()}, "
          f"distinct_id={subs_raw['subscriber_id'].nunique()}, blank_age={subs_raw['age'].isna().sum()}, "
          f"age_outside_10_100={outside_age}, blank_payment={subs_raw['payment_mode'].isna().sum()}, "
          f"distinct_raw_city={subs_raw['city'].nunique(dropna=True)}, "
          f"distinct_raw_auto={subs_raw['auto_renew'].nunique(dropna=True)}, "
          f"blank_next_cycle={subs_raw['next_cycle_recharge_inr'].isna().sum()}")
    print(f"recharges: rows={len(rech_raw)}, exact_dups={rech_raw.duplicated().sum()}, "
          f"distinct_id={rech_raw['recharge_id'].nunique()}, non_numeric_amt={non_num_amt}, "
          f"distinct_raw_status={rech_raw['status'].nunique(dropna=True)}, orphan_rows={orphan_rows}")

    # Clean subscribers (do NOT fill missing values)
    subs = subs_raw.drop_duplicates().copy()

    city_map = {
        "chennai": "Chennai", "madras": "Chennai",
        "mumbai": "Mumbai", "bombay": "Mumbai",
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
        "delhi": "Delhi", "new delhi": "Delhi",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata", "calcutta": "Kolkata",
    }
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(city_map)

    auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(auto_map)

    subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
    subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = np.nan

    print("\n--- Cleaned Subscribers Checkpoints ---")
    print("City counts:\n", subs["city"].value_counts().to_string())
    print("auto_renew counts:\n", subs["auto_renew"].value_counts().to_string())
    print(f"Missing age={subs['age'].isna().sum()}, Missing payment_mode={subs['payment_mode'].isna().sum()}, "
          f"Churned={subs['churned'].sum()} ({subs['churned'].mean()*100:.2f}%)")

    # Clean recharges
    rech = rech_raw.drop_duplicates().copy()
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()

    parsed_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad_mask = parsed_amt.isna()
    rebuilt_count = int(bad_mask.sum())
    sub_monthly_map = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    parsed_amt.loc[bad_mask] = rech.loc[bad_mask, "subscriber_id"].map(sub_monthly_map)
    rech["amount_inr"] = parsed_amt.astype(int)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    print("\n--- Cleaned Recharges Checkpoints ---")
    print(f"Rows remaining={len(rech)}, Rebuilt amounts={rebuilt_count}")
    print("Status counts:\n", rech["status"].value_counts().to_string())
    print("Total successful recharge amount:", rech.loc[rech["status"] == "success", "amount_inr"].sum())

    # Save clean CSVs
    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))
    plans = pd.read_csv(os.path.join(CLEAN_DIR, "plans.csv"))

    # Write SQLite DB & execute queries.sql
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    subs.to_sql("subscribers", conn, index=False)
    rech.to_sql("recharges", conn, index=False)
    plans.to_sql("plans", conn, index=False)

    with open(SQL_PATH, "r", encoding="utf-8") as f:
        queries = [q.strip() for q in f.read().split(";") if q.strip()]

    for idx, q in enumerate(queries, 1):
        print(f"\n=== SQL Q{idx} ===")
        res = pd.read_sql_query(q, conn)
        if idx == 2:
            print(f"Total rows={len(res)}, tenure_months==0 count={(res['tenure_months'] == 0).sum()}")
        elif idx == 3:
            rank1 = res[res["rnk"] == 1].groupby("city")["subscriber_id"].count()
            print("Rank 1 counts per city:\n", rank1.to_string())
            print("\nKolkata first 4 rows:\n", res[res["city"] == "Kolkata"].head(4).to_string(index=False))
        else:
            print(res.to_string(index=False))

    # Pandas groupby confirmation for Q1
    succ = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
    q1_pd = succ.groupby("plan_name").agg(
        total_revenue=("amount_inr", "sum"),
        avg_amount=("amount_inr", "mean"),
        unique_subscribers=("subscriber_id", "nunique"),
    ).sort_values("total_revenue", ascending=False)
    print("\nPandas Q1 confirmation (top row):\n", q1_pd.head(1).round(2).to_string())
    conn.close()


if __name__ == "__main__":
    main()