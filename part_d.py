import glob
import json
import os
import re
from typing import Literal, Optional
import chromadb
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import call_llm, run_demos

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"


def lc_to_dicts(prompt_value) -> list[dict]:
    """Converts LangChain PromptValue messages to role/content dicts for call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role_map[m.type], "content": m.content} for m in prompt_value.to_messages()]


def invoke_llm(prompt_value) -> str:
    return call_llm(lc_to_dicts(prompt_value))


# ==========================================
# TASK 2: Prompt Design & Few-Shot Classifier
# ==========================================
VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def task2_classification():
    print("\n=== PART D TASK 2: TICKET CLASSIFICATION ===")
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage specialist. "
        "Classify the customer ticket into exactly one of these four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create any new labels."
    )
    few_blocks = "\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for _, r in examples_df.iterrows())
    few_sys = f"{zero_sys}\n\nExamples:\n{few_blocks}"

    results = {}
    for name, sys_text in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        prompt = ChatPromptTemplate.from_messages([("system", "{sys}"), ("human", "{ticket}")])
        chain = prompt | invoke_llm | StrOutputParser()
        preds = [chain.invoke({"sys": sys_text, "ticket": txt}).strip() for txt in readable["text"]]
        results[name] = preds
        valid_cnt = sum(p in VALID_LABELS for p in preds)
        correct_cnt = sum(p == t for p, t in zip(preds, readable["true_category"]))
        recovered_429 = mock_llm._state["calls"] - len(readable)
        print(f"{name:10s} | valid={valid_cnt}/{len(readable)} | correct={correct_cnt}/{len(readable)} "
              f"({correct_cnt/len(readable)*100:.2f}%) | recovered_429={recovered_429}")

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"].values,
        "true_category": readable["true_category"].values,
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_df.to_csv(os.path.join(OUT_DIR, "ticket_classification.csv"), index=False)

    wrong = readable[out_df["few_shot"].values != out_df["true_category"].values]
    print("\nTickets few-shot still misses (4):")
    for idx, row in wrong.iterrows():
        pred_lbl = out_df.loc[out_df["ticket_id"] == row["ticket_id"], "few_shot"].values[0]
        print(f"  {row['ticket_id']} | true={row['true_category']} | pred={pred_lbl} | text={row['text']}")


# ==========================================
# TASK 3: Pydantic Validated Extraction
# ==========================================
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def task3_extraction():
    print("\n=== PART D TASK 3: PYDANTIC EXTRACTION ===")
    # Three hand-made validation demos
    r_ok = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"Demo 1 (urgency='3'): coerced urgency={r_ok.urgency} (type={type(r_ok.urgency).__name__})")
    for bad_name, kwargs in [
        ("Demo 2 (urgency=9)", {"category": "billing", "urgency": 9, "wants_refund": False}),
        ("Demo 3 (category='refund')", {"category": "refund", "urgency": 3, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as e:
            err = e.errors()[0]
            print(f"{bad_name}: field={err['loc']}, type={err['type']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract ticket fields as JSON.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()

    first_ok, retry_ok, manual_cnt = 0, 0, 0
    first_fail_non_json, first_fail_schema = 0, 0
    out_lines = []

    for _, row in tickets.iterrows():
        tid = row["ticket_id"]
        txt = row["text"]
        msgs = lc_to_dicts(prompt.format_prompt(ticket_text=txt))
        status = "manual_review"
        record_obj = None
        attempts_used = 0

        for attempt in range(1, 4):  # 1 initial + up to 2 retries
            attempts_used = attempt
            raw_reply = call_llm(msgs)
            try:
                record_obj = parser.parse(raw_reply)
                status = "valid"
                if attempt == 1:
                    first_ok += 1
                else:
                    retry_ok += 1
                break
            except OutputParserException as exc:
                if attempt == 1:
                    if raw_reply.lstrip().startswith("{"):
                        first_fail_schema += 1
                    else:
                        first_fail_non_json += 1
                msgs.append({"role": "assistant", "content": raw_reply})
                msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if status == "manual_review":
            manual_cnt += 1

        out_lines.append(json.dumps({
            "ticket_id": tid,
            "status": status,
            "attempts": attempts_used,
            "record": json.loads(record_obj.model_dump_json()) if record_obj else None,
        }))

    with open(os.path.join(OUT_DIR, "ticket_extractions.jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")

    recovered_429 = mock_llm._state["calls"] - (first_ok * 1 + retry_ok * 2 + manual_cnt * 3)
    valid_records = [json.loads(l)["record"] for l in out_lines if json.loads(l)["status"] == "valid"]
    refund_true = sum(1 for r in valid_records if r["wants_refund"])
    null_sid = sum(1 for r in valid_records if r["subscriber_id"] is None)

    print(f"Outcomes: first_attempt_valid={first_ok}, valid_after_retry={retry_ok}, manual_review={manual_cnt}")
    print(f"First-attempt failures={first_fail_non_json + first_fail_schema} "
          f"(non_json={first_fail_non_json}, schema_error={first_fail_schema}) | recovered_429={recovered_429}")
    print(f"Valid records stats: wants_refund=True -> {refund_true}, null subscriber_id -> {null_sid}")


# ==========================================
# TASK 4: RAG Policy Assistant
# ==========================================
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    chunks = []
    step = size - overlap
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def build_policy_collection(name: str, size: int = 400, overlap: int = 60):
    client = chromadb.Client()
    ef = embedding_functions.ONNXMiniLM_L6_V2()
    col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"}, embedding_function=ef)

    ids, docs, metas = [], [], []
    counts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        chunks = chunk_text(txt, size=size, overlap=overlap)
        counts[fname] = len(chunks)
        for i, ch in enumerate(chunks):
            ids.append(f"{fname}__c{i}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": i})

    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, counts


def retrieve_from_col(col, query: str, k: int = 3) -> list[dict]:
    res = col.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({"source": meta["source"], "similarity": 1.0 - float(dist), "text": doc})
    return out


def task4_rag():
    print("\n=== PART D TASK 4: POLICY RAG ASSISTANT ===")
    col400, counts400 = build_policy_collection("policies_400", size=400, overlap=60)
    print(f"Total chunks (400/60)={sum(counts400.values())} | per file={counts400}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")

    # Keyword baseline
    policy_words = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            policy_words[fname] = set(re.findall(r"[a-z]+", f.read().lower())) - mock_llm.STOP

    ans_df = eval_df[eval_df["expected_file"] != ""]
    unans_df = eval_df[eval_df["expected_file"] == ""]

    top3_hits, top1_hits, kw_hits = 0, 0, 0
    ans_sims, unans_sims = [], []
    eval_rows = []
    threshold = 0.32

    mock_llm.reset()
    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        exp_fact = row["expected_fact"]

        hits = retrieve_from_col(col400, q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit3 = any(h["source"] == exp_file for h in hits) if exp_file else False

        if exp_file:
            ans_sims.append(top1_sim)
            if hit3:
                top3_hits += 1
            if top1_src == exp_file:
                top1_hits += 1
            q_words = set(re.findall(r"[a-z]+", q.lower())) - mock_llm.STOP
            kw_pick = sorted(policy_words.keys(), key=lambda fn: (-len(q_words & policy_words[fn]), fn))[0]
            if kw_pick == exp_file:
                kw_hits += 1
        else:
            unans_sims.append(top1_sim)

        # Grounded answer
        if top1_sim < threshold:
            grounded_ans = "I don't have enough information to answer that."
        else:
            ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
            grounded_ans = call_llm([
                {"role": "system", "content": "POLICY ASSISTANT. Answer using only the context below. Say you do not have enough information otherwise."},
                {"role": "user", "content": f"CONTEXT:\n{ctx}\nQUESTION:\n{q}"},
            ])

        # Ungrounded answer
        ungrounded_ans = call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": q},
        ])

        eval_rows.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": top1_src,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": hit3,
            "grounded_answer": grounded_ans,
            "ungrounded_answer": ungrounded_ans,
        })

    rag_df = pd.DataFrame(eval_rows)
    rag_df.to_csv(os.path.join(OUT_DIR, "rag_eval.csv"), index=False)

    ans_rows = rag_df[rag_df["expected_file"] != ""]
    unans_rows = rag_df[rag_df["expected_file"] == ""]
    fact_present = sum(
        row["expected_fact"].lower() in ans_rows.loc[idx, "grounded_answer"].lower()
        for idx, row in ans_df.iterrows()
    )
    fallback_ok = sum(
        ans == "I don't have enough information to answer that."
        for ans in unans_rows["grounded_answer"]
    )

    print(f"Retrieval (12 answerable): top3_hits={top3_hits}/12, top1_hits={top1_hits}/12, keyword_baseline={kw_hits}/12")
    print(f"Answerable top-1 sim: min={min(ans_sims):.3f}, max={max(ans_sims):.3f}, mean={sum(ans_sims)/len(ans_sims):.3f}")
    print(f"Unanswerable top-1 sims: {[round(s, 3) for s in unans_sims]}")
    print(f"Grounded eval: expected_fact_present={fact_present}/12, unanswerable_fallback={fallback_ok}/4")

    # Task 4(e): Chunk size comparison (200 / 30)
    col200, counts200 = build_policy_collection("policies_200", size=200, overlap=30)
    mock_llm.reset()
    top3_fact_200, ans_fact_200 = 0, 0
    for _, row in ans_df.iterrows():
        q, exp_fact = row["question"], row["expected_fact"]
        hits = retrieve_from_col(col200, q, k=3)
        if any(exp_fact.lower() in h["text"].lower() for h in hits):
            top3_fact_200 += 1
        ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        g_ans = call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer using only the context below. Say you do not have enough information otherwise."},
            {"role": "user", "content": f"CONTEXT:\n{ctx}\nQUESTION:\n{q}"},
        ])
        if exp_fact.lower() in g_ans.lower():
            ans_fact_200 += 1

    print(f"Chunk 200/30 comparison: total_chunks={sum(counts200.values())}, fact_in_top3={top3_fact_200}/12, fact_in_answer={ans_fact_200}/12")


if __name__ == "__main__":
    run_demos()
    task2_classification()
    task3_extraction()
    task4_rag()