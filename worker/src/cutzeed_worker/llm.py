"""เรียก Claude ตัดสินเทคในโหมดไม่มีสคริปต์ + cache ผลลงดิสก์ (ไม่เสียเงินซ้ำ)"""

from __future__ import annotations

import hashlib
import json
import os

from .chunk import Chunk
from .llm_takes import (DECISION_SCHEMA, PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt,
                        candidates)

DEFAULT_MODEL = "claude-opus-5-5"
# รุ่นที่รองรับ server-side fallback (ถ้าโดนปฏิเสธ จะส่งต่อรุ่นอื่นให้เองในคำขอเดียวกัน)
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                    "claude-sonnet-5-5"}


class LLMError(RuntimeError):
    pass


def model_name(model: str | None = None) -> str:
    return model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL


def friendly_error(e: Exception) -> str | None:
    """error จากการเรียก AI → ข้อความภาษาไทยสำหรับผู้ใช้ (None = ไม่ใช่ error ของ AI)"""
    import anthropic
    if isinstance(e, anthropic.AuthenticationError):
        return "API key ใช้ไม่ได้ — เช็ค ANTHROPIC_API_KEY ใน .env"
    if isinstance(e, anthropic.RateLimitError):
        return "เรียก AI ถี่เกินไป (rate limit) — รอสักครู่แล้วลองใหม่"
    if isinstance(e, anthropic.APIStatusError):
        return f"AI ตอบกลับผิดพลาด ({e.status_code}): {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "ต่อ AI ไม่ได้ — เช็คอินเทอร์เน็ต"
    if isinstance(e, (LLMError, anthropic.AnthropicError)):
        return f"ใช้ AI ไม่ได้: {e}"
    return None


def _prepare(chunks: list[Chunk], model: str | None):
    """→ (ท่อนที่ส่ง, prompt, cache key) หรือ None ถ้าไม่มีท่อนที่มีเนื้อหา"""
    cands = candidates(chunks)
    if not cands:
        return None
    model = model_name(model)
    user = build_user_prompt(cands)
    digest = hashlib.sha256((SYSTEM_PROMPT + "\n" + user).encode("utf-8")).hexdigest()
    return cands, user, {"v": PROMPT_VERSION, "model": model, "sha256": digest}


def _read_cache(cache_path: str, key: dict) -> list[dict] | None:
    if not os.path.exists(cache_path):
        return None
    with open(cache_path, encoding="utf-8") as f:
        cache = json.load(f)
    return cache["decisions"] if cache.get("key") == key else None


def cached_decisions(chunks: list[Chunk], cache_path: str,
                     model: str | None = None) -> list[dict] | None:
    """ผลตัดสินที่เคย cache ไว้ (ไม่เรียก API) — None = ยังไม่เคยให้ AI ตัดสิน transcript/รุ่นนี้"""
    prep = _prepare(chunks, model)
    if prep is None:
        return []
    return _read_cache(cache_path, prep[2])


def decide_takes(chunks: list[Chunk], cache_path: str, model: str | None = None,
                 client=None, log=print) -> list[dict]:
    """ส่ง transcript ให้ Claude → [{idx, action, category, reason, replaced_by}] (ใช้ cache ถ้า input เดิม)
    client: ใส่ตัวปลอมตอน test ได้; None = anthropic.Anthropic() (อ่าน ANTHROPIC_API_KEY)"""
    prep = _prepare(chunks, model)
    if prep is None:
        return []
    cands, user, key = prep
    model = key["model"]
    cached = _read_cache(cache_path, key)
    if cached is not None:
        log(f"[cache] ใช้ผลตัดสินของ AI เดิม ({len(cached)} ท่อน)")
        return cached

    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    log(f"[AI] ให้ {model} ตัดสินเทค {len(cands)} ท่อน")
    extra = {}
    if model in _FALLBACK_MODELS:
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    try:
        with client.beta.messages.stream(
            model=model,
            max_tokens=64000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": DECISION_SCHEMA}},
            **extra,
        ) as stream:
            resp = stream.get_final_message()
    except TypeError as e:
        # SDK โยน TypeError เมื่อไม่มี credential เลย (ไม่ได้ตั้ง ANTHROPIC_API_KEY)
        if "authentication" in str(e).lower():
            raise LLMError("ไม่พบ API key — ใส่ ANTHROPIC_API_KEY ใน .env") from e
        raise

    if resp.stop_reason == "refusal":
        raise LLMError("AI ปฏิเสธคำขอนี้")
    if resp.stop_reason == "max_tokens":
        raise LLMError("คำตอบของ AI ยาวเกินกำหนด (max_tokens)")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        decisions = json.loads(text)["decisions"]
    except (ValueError, KeyError, TypeError) as e:
        raise LLMError(f"อ่านคำตอบของ AI ไม่ได้: {e}") from e

    usage = getattr(resp, "usage", None)
    tokens = {"input": getattr(usage, "input_tokens", None),
              "output": getattr(usage, "output_tokens", None)}
    log(f"[AI] เสร็จ (token เข้า {tokens['input']}, ออก {tokens['output']})")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"key": key, "model": getattr(resp, "model", model), "usage": tokens,
                   "decisions": decisions}, f, ensure_ascii=False, indent=1)
    return decisions
