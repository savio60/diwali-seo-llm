"""Thin Claude wrapper: JSON-only responses, retries, and a disk cache so re-runs cost nothing."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

DEFAULT_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
CACHE_DIR = Path(os.getenv("LLM_CACHE_DIR", ".llm_cache"))

_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic  # reads ANTHROPIC_API_KEY from env
        _client = anthropic.Anthropic()
    return _client


def extract_json(text):
    """Pull the first JSON object/array out of a model response."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError("No JSON found in model response")
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]")) + 1
    return json.loads(text[start:end])


def llm_json(prompt, system="", model=None, max_tokens=2000, retries=3, use_cache=True):
    model = model or DEFAULT_MODEL
    key = hashlib.sha256(json.dumps([model, system, prompt]).encode("utf-8")).hexdigest()
    cache_file = CACHE_DIR / f"{key}.json"
    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    last_err = None
    user_prompt = prompt
    for attempt in range(retries):
        try:
            kwargs = dict(
                model=model,
                max_tokens=max_tokens,
                temperature=0.2,
                messages=[{"role": "user", "content": user_prompt}],
            )
            if system:
                kwargs["system"] = system
            msg = _get_client().messages.create(**kwargs)
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            data = extract_json(text)
            if use_cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            return data
        except (ValueError, json.JSONDecodeError) as e:
            last_err = e
            user_prompt = prompt + "\n\nIMPORTANT: respond with valid JSON only, no prose."
        except Exception as e:  # rate limits / network
            last_err = e
            time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"LLM call failed after {retries} attempts: {last_err}")
