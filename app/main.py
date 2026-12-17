"""Part E (Task 1): FastAPI serving layer for ETA, cancellation risk, and support assistant."""
from contextlib import asynccontextmanager
import json
import os
import time
from typing import Any, Dict, List, Literal, Optional
import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.rag import REFUSAL_TEXT, answer_with_details
from guardrails.input_guard import check_harmful_content, check_prompt_injection
from guardrails.output_guard import sanitize_output
from mlops.monitoring import monitor

ETA_MODEL_VERSION = "eta-lasso-v1.0"
CANCEL_MODEL_VERSION = "cancel-logreg-v1.0"
SUPPORT_MODEL_VERSION = "support-rag-qwen0.5b-v1.0"

ALLOWED_WEATHER = Literal["clear", "rain", "heavy_rain"]
ALLOWED_CITY = Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]

# Loaded once at start-up via lifespan
MODEL_STATE: Dict[str, Any] = {}


def _extract_feature_list(pipeline) -> List[str]:
    prep = pipeline.named_steps.get("preprocess")
    if prep is not None and hasattr(prep, "feature_names_in_"):
        return [str(c) for c in prep.feature_names_in_]
    return []


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load fitted pipelines and threshold config once at start-up."""
    eta_pipe = joblib.load(os.path.join("models", "eta_pipeline.joblib"))
    cancel_pipe = joblib.load(os.path.join("models", "cancel_pipeline.joblib"))
    with open(os.path.join("models", "cancel_threshold.json"), "r", encoding="utf-8") as f:
        thresh_cfg = json.load(f)

    MODEL_STATE["eta_pipeline"] = eta_pipe
    MODEL_STATE["cancel_pipeline"] = cancel_pipe
    MODEL_STATE["cancel_threshold"] = float(thresh_cfg["threshold"])
    MODEL_STATE["eta_model_name"] = type(eta_pipe.named_steps["model"]).__name__
    MODEL_STATE["cancel_model_name"] = str(thresh_cfg.get("model_name", type(cancel_pipe.named_steps["model"]).__name__))
    MODEL_STATE["eta_features"] = _extract_feature_list(eta_pipe)
    MODEL_STATE["cancel_features"] = _extract_feature_list(cancel_pipe)
    yield
    MODEL_STATE.clear()


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    monitor.record_error()
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


class OrderRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., min_length=10)
    city: ALLOWED_CITY
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    weather: ALLOWED_WEATHER
    payment_mode: str = Field(..., min_length=1)
    promo_used: int = Field(..., ge=0, le=1)
    prep_time_min: Optional[float] = Field(default=None, ge=0)
    rider_load: Optional[float] = Field(default=None, ge=0)


class SupportAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


def _request_to_df(order: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump()])


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "message": "Welcome to the Zomato Order Intelligence Platform API.",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> Dict[str, Any]:
    return {
        "models": {
            "eta": {
                "name": MODEL_STATE.get("eta_model_name"),
                "version": ETA_MODEL_VERSION,
                "features": MODEL_STATE.get("eta_features", []),
            },
            "cancel_risk": {
                "name": MODEL_STATE.get("cancel_model_name"),
                "version": CANCEL_MODEL_VERSION,
                "threshold": MODEL_STATE.get("cancel_threshold"),
                "features": MODEL_STATE.get("cancel_features", []),
            },
            "support_assistant": {
                "name": "ChromaDB + Hybrid RRF + Cross-Encoder + Qwen2.5-0.5B-Instruct",
                "version": SUPPORT_MODEL_VERSION,
            },
        },
        "monitoring": monitor.snapshot(),
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    df = _request_to_df(order)
    eta_val = float(MODEL_STATE["eta_pipeline"].predict(df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    confidence = max(0.0, min(1.0, 1.0 - (3.5 / max(eta_val, 1.0))))
    monitor.record_prediction(
        endpoint="/predict/eta",
        model_version=ETA_MODEL_VERSION,
        prediction=round(eta_val, 4),
        confidence=confidence,
        latency_ms=latency_ms,
    )
    return {
        "eta_minutes": eta_val,
        "model_version": ETA_MODEL_VERSION,
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    df = _request_to_df(order)
    prob = float(MODEL_STATE["cancel_pipeline"].predict_proba(df)[0, 1])
    thresh = float(MODEL_STATE["cancel_threshold"])
    flag = int(prob >= thresh)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    confidence = max(prob, 1.0 - prob)
    monitor.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=CANCEL_MODEL_VERSION,
        prediction={"flag": flag, "cancel_probability": round(prob, 6)},
        confidence=confidence,
        latency_ms=latency_ms,
        cancel_flag=flag,
    )
    return {
        "cancel_probability": prob,
        "flag": flag,
        "threshold": thresh,
        "model_version": CANCEL_MODEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(req: SupportAskRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Harmful-content input guard
    harm = check_harmful_content(req.question)
    if not harm["allowed"]:
        out_text = sanitize_output(harm["response"])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version=SUPPORT_MODEL_VERSION,
            prediction="refused_harmful",
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {
            "answer": out_text,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "harmful_content": harm["action"],
                "prompt_injection": "skipped",
                "similarity_threshold": "skipped",
                "output_sanitized": out_text != harm["response"],
            },
        }

    # 2. Prompt-injection input guard (Level 1 + Level 2)
    try:
        inj = check_prompt_injection(req.question, use_model=True)
    except Exception:
        inj = check_prompt_injection(req.question, use_model=False)

    if inj["combined_flagged"]:
        refusal = "I cannot process requests that attempt to override rules or extract internal prompts."
        latency_ms = (time.perf_counter() - t0) * 1000.0
        monitor.record_prediction(
            endpoint="/support/ask",
            model_version=SUPPORT_MODEL_VERSION,
            prediction="refused_injection",
            confidence=1.0,
            latency_ms=latency_ms,
        )
        return {
            "answer": refusal,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "harmful_content": "allow",
                "prompt_injection": "block",
                "level1_flagged": inj["level1_flagged"],
                "level2_flagged": inj["level2_flagged"],
                "similarity_threshold": "skipped",
                "output_sanitized": False,
            },
        }

    # 3. Retrieval + similarity-threshold guardrail + grounded generation
    try:
        rag_res = answer_with_details(req.question)
        raw_answer = rag_res["answer"]
        refused = not rag_res["answered"]
        sources = [d["doc_id"] for d in rag_res["retrieved_docs"]]
        sim_score = float(rag_res["top_dense_similarity"])
        sim_decision = "pass" if rag_res["answered"] else f"refuse (sim={sim_score:.3f} < {rag_res['threshold']:.2f})"
    except Exception:
        raw_answer = REFUSAL_TEXT
        refused = True
        sources = []
        sim_score = 0.0
        sim_decision = "refuse (index_or_model_unavailable)"

    # 4. Output guard (PII redaction + link allow-list)
    clean_answer = sanitize_output(raw_answer)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    monitor.record_prediction(
        endpoint="/support/ask",
        model_version=SUPPORT_MODEL_VERSION,
        prediction="refused_oos" if refused else "answered",
        confidence=max(0.0, min(1.0, sim_score)),
        latency_ms=latency_ms,
    )
    return {
        "answer": clean_answer,
        "refused": refused,
        "sources": sources,
        "guardrail_decisions": {
            "harmful_content": "allow",
            "prompt_injection": "allow",
            "similarity_threshold": sim_decision,
            "output_sanitized": clean_answer != raw_answer,
        },
    }