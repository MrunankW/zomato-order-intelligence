"""Part D (Task 4) & Part E grounded RAG policy assistant with similarity guardrail."""
import json
import os
from typing import Dict, Optional
from app.llm import generate_greedy
from app.retriever import CHROMA_DIR, HelpCenterRetriever

REFUSAL_TEXT = "I don't have information about that. Please contact support."
RAG_PROMPT_PATH = "prompts/rag_answer.txt"
RAG_CONFIG_PATH = "app/rag_config.json"

_RETRIEVER: Optional[HelpCenterRetriever] = None


def get_retriever() -> HelpCenterRetriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = HelpCenterRetriever(chroma_dir=CHROMA_DIR)
    return _RETRIEVER


def load_rag_threshold(default: float = 0.40) -> float:
    if os.path.exists(RAG_CONFIG_PATH):
        with open(RAG_CONFIG_PATH, "r", encoding="utf-8") as f:
            return float(json.load(f)["threshold"])
    return default


def answer_with_details(
    question: str,
    threshold: Optional[float] = None,
    retriever: Optional[HelpCenterRetriever] = None,
    top_k: int = 3,
) -> Dict:
    """Run dense similarity guardrail, retrieve via Hybrid + Cross-Encoder, and generate answer."""
    ret = retriever or get_retriever()
    thresh = load_rag_threshold() if threshold is None else float(threshold)

    top_sim = ret.top_dense_similarity(question)
    if top_sim < thresh:
        return {
            "question": question,
            "answered": False,
            "top_dense_similarity": float(top_sim),
            "threshold": thresh,
            "retrieved_docs": [],
            "answer": REFUSAL_TEXT,
        }

    # Use Task 3 winning retriever (Hybrid RRF + Cross-Encoder rerank)
    hits = ret.retrieve_rerank(question, top_k=top_k)
    context = "\n".join(f"- {h['text']}" for h in hits)
    with open(RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
        template = f.read()
    prompt = template.format(context=context, question=question)

    generated = generate_greedy(
        user_prompt=prompt,
        system_prompt="You are a policy assistant. Answer strictly from the provided context.",
        max_new_tokens=96,
    )
    return {
        "question": question,
        "answered": True,
        "top_dense_similarity": float(top_sim),
        "threshold": thresh,
        "retrieved_docs": hits,
        "answer": generated,
    }


def answer(question: str, threshold: Optional[float] = None) -> str:
    """Required callable signature returning grounded answer or exact refusal string."""
    return answer_with_details(question, threshold=threshold)["answer"]