"""Part D (Task 1) & Part E ticket triage classifier."""
import json
import re
from typing import Dict
from app.llm import generate_greedy

ALLOWED_CATEGORIES = [
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
]
ALLOWED_SET = set(ALLOWED_CATEGORIES)


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _parse_category_json(raw_output: str):
    """Parse JSON with key 'category' and validate membership in ALLOWED_SET."""
    cleaned = raw_output.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict) or "category" not in parsed:
        return None
    label = str(parsed["category"]).strip().lower()
    return label if label in ALLOWED_SET else None


def classify_ticket(text: str, prompt: str) -> Dict:
    """Classify one ticket deterministically and validate JSON + allowed label."""
    filled = (
        prompt.replace("{ticket_text}", text)
        if "{ticket_text}" in prompt
        else f"{prompt.rstrip()}\n\nTicket: {text}\nJSON:"
    )
    raw = generate_greedy(
        user_prompt=filled,
        system_prompt="You output only strict JSON with a single key named category.",
        max_new_tokens=24,
    )
    label = _parse_category_json(raw)
    return {
        "category": label,
        "valid": label is not None,
        "raw_output": raw,
    }