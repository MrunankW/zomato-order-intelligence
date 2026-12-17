"""Part D (Tasks 1 & 4): Ticket triage evaluation and RAG threshold sweep."""
import json
import os
import re
import time
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.rag import RAG_CONFIG_PATH, REFUSAL_TEXT, answer_with_details
from app.retriever import CHROMA_DIR, HelpCenterRetriever
from app.triage import ALLOWED_CATEGORIES, classify_ticket, load_prompt

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def evaluate_triage_prompt(eval_df: pd.DataFrame, prompt_text: str, label: str) -> dict:
    y_true = eval_df["category"].tolist()
    preds = []
    invalid_count = 0
    t0 = time.time()

    for idx, text in enumerate(eval_df["text"].tolist(), start=1):
        res = classify_ticket(text, prompt_text)
        if not res["valid"]:
            invalid_count += 1
            preds.append("__INVALID__")
        else:
            preds.append(res["category"])
        if idx % 25 == 0 or idx == len(eval_df):
            print(f"  [{label}] {idx}/{len(eval_df)} done ({time.time() - t0:.1f}s)")

    n = len(y_true)
    correct = sum(1 for yt, yp in zip(y_true, preds) if yt == yp)
    accuracy = correct / n
    invalid_rate = invalid_count / n

    # Per-class precision & recall (invalid predictions count as misses, not true positives)
    p_arr, r_arr, _, sup_arr = precision_recall_fscore_support(
        y_true, preds, labels=ALLOWED_CATEGORIES, zero_division=0
    )
    per_class = {
        cat: {
            "precision": float(p_arr[i]),
            "recall": float(r_arr[i]),
            "support": int(sup_arr[i]),
        }
        for i, cat in enumerate(ALLOWED_CATEGORIES)
    }

    cm = confusion_matrix(y_true, preds, labels=ALLOWED_CATEGORIES).tolist()
    print(f"  [{label}] Accuracy={accuracy:.4f} ({correct}/{n}) | Invalid rate={invalid_rate:.4f} ({invalid_count}/{n})")
    return {
        "accuracy": float(accuracy),
        "correct": int(correct),
        "invalid_count": int(invalid_count),
        "invalid_rate": float(invalid_rate),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def main() -> None:
    os.makedirs("reports", exist_ok=True)

    # ------------------------------------------------------------------
    # Task 1: Disjointness assertion + Zero-Shot vs Few-Shot on 100 tickets
    # ------------------------------------------------------------------
    tickets = pd.read_csv("data/tickets.csv")
    eval_df = tickets.sample(100, random_state=42).reset_index(drop=True)
    eval_texts = set(eval_df["text"].astype(str).str.strip().tolist())

    zero_prompt = load_prompt("prompts/triage_zero_shot.txt")
    few_prompt = load_prompt("prompts/triage_few_shot.txt")

    # Extract every worked example ticket text from prompts/triage_few_shot.txt & assert disjointness
    example_texts = [
        m.strip()
        for m in re.findall(r"^Ticket:\s*(.+)$", few_prompt, flags=re.MULTILINE)
        if m.strip() != "{ticket_text}"
    ]
    assert len(example_texts) == 6, f"Expected 6 few-shot examples, found {len(example_texts)}"
    overlap = [ex for ex in example_texts if ex in eval_texts]
    assert len(overlap) == 0, f"Few-shot example leaked into evaluation sample: {overlap}"
    print(f"Few-shot disjointness assertion PASSED ({len(example_texts)} worked examples, 0 overlap with 100 eval tickets).")

    print("\nRunning Task 1 ticket triage with local Qwen2.5-0.5B-Instruct (greedy decoding)...")
    zero_metrics = evaluate_triage_prompt(eval_df, zero_prompt, "zero-shot")
    few_metrics = evaluate_triage_prompt(eval_df, few_prompt, "few-shot")

    # ------------------------------------------------------------------
    # Task 4: Similarity-threshold sweep (16 golden + 8 OOS) & Grounded Answers
    # ------------------------------------------------------------------
    with open("data/golden_set.json", "r", encoding="utf-8") as f:
        golden = json.load(f)
    with open("data/oos_questions.json", "r", encoding="utf-8") as f:
        oos = json.load(f)

    assert sum(1 for x in oos if x["domain"] == "near") >= 3, "Need at least 3 near-domain OOS questions"
    assert sum(1 for x in oos if x["domain"] == "far") >= 3, "Need at least 3 far-domain OOS questions"

    retriever = HelpCenterRetriever(chroma_dir=CHROMA_DIR)
    golden_sims = [retriever.top_dense_similarity(item["question"]) for item in golden]
    oos_sims = [retriever.top_dense_similarity(item["question"]) for item in oos]

    sweep_rows = []
    best_thresh = THRESHOLDS[0]
    best_combined = -1.0
    for th in THRESHOLDS:
        g_ans = sum(1 for s in golden_sims if s >= th)
        o_ref = sum(1 for s in oos_sims if s < th)
        combined = (g_ans + o_ref) / (len(golden) + len(oos))
        sweep_rows.append(
            {
                "threshold": th,
                "golden_answered": g_ans,
                "golden_share": g_ans / len(golden),
                "oos_refused": o_ref,
                "oos_share": o_ref / len(oos),
                "combined_rate": combined,
            }
        )
        # Strictly '>' ensures ties keep the lower threshold per brief rule
        if combined > best_combined + 1e-12:
            best_combined = combined
            best_thresh = th

    print("\n--- Task 4: Similarity Threshold Sweep ---")
    for r in sweep_rows:
        print(
            f"  th={r['threshold']:.2f} | Golden answered: {r['golden_answered']:2d}/16 ({r['golden_share']:.3f}) | "
            f"OOS refused: {r['oos_refused']}/8 ({r['oos_share']:.3f}) | Combined: {r['combined_rate']:.4f}"
        )
    print(f"Chosen threshold: {best_thresh:.2f} (combined rate = {best_combined:.4f})")

    with open(RAG_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({"threshold": best_thresh, "combined_rate": round(best_combined, 4)}, f, indent=2)

    # Verify exact refusal string on an OOS question
    oos_test = answer_with_details(oos[-1]["question"], threshold=best_thresh, retriever=retriever)
    assert oos_test["answer"] == REFUSAL_TEXT, f"Unexpected refusal text: {oos_test['answer']}"

    # Generate grounded RAG answers for all 16 golden questions
    print("\nGenerating grounded RAG answers for the 16 golden questions...")
    golden_answers = []
    for idx, item in enumerate(golden, start=1):
        res = answer_with_details(item["question"], threshold=best_thresh, retriever=retriever, top_k=3)
        res["idx"] = idx
        res["expected_doc_id"] = item["expected_doc_id"]
        golden_answers.append(res)
    print(f"Generated {len(golden_answers)} golden answers (answered={sum(1 for a in golden_answers if a['answered'])}/16).")

    with open("reports/partD_triage_rag_cache.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "few_shot_examples": example_texts,
                "zero_shot": zero_metrics,
                "few_shot": few_metrics,
                "threshold_sweep": sweep_rows,
                "chosen_threshold": best_thresh,
                "golden_answers": golden_answers,
                "oos_sims": [
                    {"id": x["id"], "domain": x["domain"], "question": x["question"], "sim": float(s)}
                    for x, s in zip(oos, oos_sims)
                ],
            },
            f,
            indent=2,
        )
    print("Saved results to reports/partD_triage_rag_cache.json and app/rag_config.json")


if __name__ == "__main__":
    main()