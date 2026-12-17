"""Part D (Tasks 2 & 3): Rebuild ChromaDB cosine index and benchmark all 4 retrievers."""
import json
import os
from app.retriever import CHROMA_DIR, HelpCenterRetriever, build_chroma_index


def find_rank(hits, expected_id):
    for idx, h in enumerate(hits, start=1):
        if h["doc_id"] == expected_id:
            return idx
    return None


def main() -> None:
    os.makedirs("reports", exist_ok=True)

    # Task 2: Rebuild persisted ChromaDB cosine index & verify invariants
    stats = build_chroma_index(chroma_dir=CHROMA_DIR)
    print(f"ChromaDB collection rebuilt -> count: {stats['collection_count']} | dim: {stats['embedding_dim']} | max_norm_err: {stats['max_norm_err']:.2e}")
    print(f"Max char length -> text alone: {stats['max_raw_len']} | indexed '<doc_id>: <text>': {stats['max_indexed_len']}")
    print(f"RecursiveCharacterTextSplitter(300) chunks -> raw: {stats['raw_chunks']} | indexed: {stats['indexed_chunks']} (1 doc = 1 chunk)")

    retriever = HelpCenterRetriever(chroma_dir=CHROMA_DIR)

    # Task 2: Metadata-filtered query demo (only refund policies: category == 'RF')
    meta_query = "How quickly do I get my money back for a missing item?"
    meta_hits = retriever.retrieve_dense(meta_query, top_k=3, where={"category": "RF"})
    assert all(h["category"] == "RF" for h in meta_hits), "Metadata filter failed!"
    print(f"\nMetadata-filtered query (category='RF'): '{meta_query}'")
    for h in meta_hits:
        print(f"  - {h['doc_id']} (sim={h['score']:.4f}, cat={h['category']}): {h['text']}")

    # Task 3: Benchmark Dense, BM25, Hybrid RRF (k=60), and Hybrid + Cross-Encoder on 16 golden questions
    with open("data/golden_set.json", "r", encoding="utf-8") as f:
        golden = json.load(f)

    methods = [
        ("dense", retriever.retrieve_dense),
        ("bm25", retriever.retrieve_bm25),
        ("hybrid", retriever.retrieve_hybrid),
        ("rerank", retriever.retrieve_rerank),
    ]

    rows = []
    for q_idx, item in enumerate(golden, start=1):
        q = item["question"]
        exp = item["expected_doc_id"]
        row = {"idx": q_idx, "question": q, "expected_doc_id": exp}
        for name, fn in methods:
            hits = fn(q, top_k=10)
            row[name] = find_rank(hits, exp)
        rows.append(row)

    summary = {}
    print("\n--- Task 3: 16 Golden Questions Retrieval Benchmark ---")
    for name, _ in methods:
        ranks = [r[name] for r in rows]
        hit3 = sum(1 for rk in ranks if rk is not None and rk <= 3) / len(ranks)
        mrr = sum((1.0 / rk) if rk is not None else 0.0 for rk in ranks) / len(ranks)
        summary[name] = {"hit_at_3": hit3, "mrr": mrr}
        print(f"  {name:8s} -> Hit Rate@3: {hit3:.4f} ({int(round(hit3*len(ranks)))}/16) | MRR: {mrr:.4f}")

    # Save benchmark details for the final Part D report script
    with open("reports/partD_retrieval_cache.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "index_stats": stats,
                "meta_query": meta_query,
                "meta_hits": meta_hits,
                "golden_ranks": rows,
                "metrics": summary,
            },
            f,
            indent=2,
        )
    print("\nSaved retrieval benchmark results to reports/partD_retrieval_cache.json")


if __name__ == "__main__":
    main()