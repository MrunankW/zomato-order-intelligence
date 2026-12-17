"""Shared local open-source LLM loader with deterministic greedy decoding."""
import copy
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

_TOKENIZER = None
_MODEL = None


def load_local_llm(model_name: str = DEFAULT_LLM_MODEL):
    """Lazily load tokenizer and causal LM once on CPU."""
    global _TOKENIZER, _MODEL
    if _TOKENIZER is None or _MODEL is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        _MODEL = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        _MODEL.eval()
    return _TOKENIZER, _MODEL


def generate_greedy(
    user_prompt: str,
    system_prompt: str = "You are a precise, concise AI assistant.",
    max_new_tokens: int = 128,
    model_name: str = DEFAULT_LLM_MODEL,
) -> str:
    """Run deterministic greedy decoding (do_sample=False) compatible with transformers 5.x."""
    tokenizer, model = load_local_llm(model_name)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_len = inputs["input_ids"].shape[-1]

    gen_cfg = copy.deepcopy(model.generation_config)
    gen_cfg.do_sample = False
    gen_cfg.temperature = None
    gen_cfg.top_p = None
    gen_cfg.top_k = None

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            generation_config=gen_cfg,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()