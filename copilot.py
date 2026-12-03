import json
import os
import sqlite3
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import ALL_FEATURES, build_features
from llm_client import call_llm
from part_d import build_policy_collection, retrieve_from_col

DB_PATH = os.path.join("data", "tataplay.db")
OUT_DIR = "outputs"
VALID_POLICIES = {
    "recharge_and_refund_policy.txt",
    "plan_change_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
    "cancellation_policy.txt",
}


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


_BUNDLE = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
_SEGMENTS = pd.read_csv(os.path.join(OUT_DIR, "segments.csv")).set_index("subscriber_id")["segment_name"].to_dict()
_PRIORITY = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv")).set_index("subscriber_id")
_POLICY_COL, _ = build_policy_collection("copilot_policies", size=400, overlap=60)


def build_brief(subscriber_id: str) -> dict:
    """Builds and validates a grounded retention brief for a single subscriber using SQLite, ML model, segments, and RAG."""
    conn = sqlite3.connect(DB_PATH)
    sub_sql = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    rech_sql = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,))
    sql_agg = pd.read_sql_query(
        """
        SELECT
            s.tenure_months,
            COALESCE(SUM(CASE WHEN r.status = 'failed' AND r.recharge_date <= '2026-03-31' THEN 1 ELSE 0 END), 0) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
        """,
        conn,
        params=(subscriber_id,),
    )
    conn.close()

    tenure_months = int(sql_agg.loc[0, "tenure_months"])
    n_failed = int(sql_agg.loc[0, "n_failed_6m"])

    # Convert SQLite None to NaN before feature building & ML pipeline
    sub_sql = sub_sql.replace({None: np.nan})
    rech_sql = rech_sql.replace({None: np.nan})
    feat_row = build_features(sub_sql, rech_sql).replace({None: np.nan})
    assert int(feat_row.loc[0, "n_failed_6m"]) == n_failed

    rescored_prob = float(_BUNDLE["model"].predict_proba(feat_row[ALL_FEATURES])[:, 1][0])
    file_prob = float(_PRIORITY.loc[subscriber_id, "churn_probability"])
    assert round(rescored_prob, 4) == round(file_prob, 4), f"Mismatch for {subscriber_id}: {rescored_prob} vs {file_prob}"

    risk_band = "High" if rescored_prob >= 0.40 else ("Medium" if rescored_prob >= 0.20 else "Low")
    segment_name = _SEGMENTS[subscriber_id]

    query = f"retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges"
    hits = retrieve_from_col(_POLICY_COL, query, k=3)
    ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    sys_msg = (
        "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{ctx}"
    )

    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    for _ in range(3):
        raw = call_llm(msgs)
        try:
            brief = parser.parse(raw)
            if brief.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: {brief.subscriber_id} != {subscriber_id}")
            if brief.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: {brief.risk_band} != {risk_band}")
            if brief.policy_source not in VALID_POLICIES:
                raise ValueError(f"invalid policy_source: {brief.policy_source}")
            return {
                "facts": {
                    "subscriber_id": subscriber_id,
                    "churn_probability": round(rescored_prob, 4),
                    "risk_band": risk_band,
                    "tenure_months": tenure_months,
                    "failed_recharges_6m": n_failed,
                    "segment": segment_name,
                },
                "brief": json.loads(brief.model_dump_json()),
            }
        except (OutputParserException, ValueError) as exc:
            msgs.append({"role": "assistant", "content": raw})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    raise RuntimeError(f"Failed to produce valid retention brief for {subscriber_id}")


def main():
    print("=== PART D TASK 5: RETENTION COPILOT ===")
    mock_llm.reset()
    priority_ids = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))["subscriber_id"].tolist()

    records = [build_brief(sid) for sid in priority_ids]
    out_path = os.path.join(OUT_DIR, "retention_briefs.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    bands = pd.Series([r["brief"]["risk_band"] for r in records]).value_counts().to_dict()
    actions = pd.Series([r["brief"]["recommended_action"] for r in records]).value_counts().to_dict()
    sources = set(r["brief"]["policy_source"] for r in records)
    print(f"Valid & consistent briefs: {len(records)}/15")
    print("Risk band counts:", bands)
    print("Action counts:", actions)
    print("Policy sources:", sources)


if __name__ == "__main__":
    main()