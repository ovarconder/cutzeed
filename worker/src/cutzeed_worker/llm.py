"""เรียก Claude ตัดสินเทคในโหมดไม่มีสคริปต์ + cache ผลลงดิสก์ (ไม่เสียเงินซ้ำ)"""

from __future__ import annotations

import hashlib
import json
import os

from .chunk import Chunk
from .llm_fix import FIX_PROMPT_VERSION, FIX_SCHEMA, FIX_SYSTEM_PROMPT, build_fix_prompt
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


def _key(version: int, system: str, user: str, model: str) -> dict:
    digest = hashlib.sha256((system + "\n" + user).encode("utf-8")).hexdigest()
    return {"v": version, "model": model, "sha256": digest}


def _read_cache(cache_path: str, key: dict, field: str = "decisions"):
    if not os.path.exists(cache_path):
        return None
    with open(cache_path, encoding="utf-8") as f:
        cache = json.load(f)
    return cache.get(field) if cache.get("key") == key else None


def _call_json(system: str, user: str, schema: dict, model: str, client, log,
               progress=None) -> tuple:
    """เรียก Claude แบบ structured output → (dict ที่ parse แล้ว, ชื่อรุ่นที่ตอบ, token)
    progress(n): ระหว่าง AI เขียนคำตอบ แจ้งจำนวนรายการ ({"idx": ...}) ที่ตอบมาแล้ว"""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    extra = {}
    if model in _FALLBACK_MODELS:
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    try:
        with client.beta.messages.stream(
            model=model,
            max_tokens=64000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
            **extra,
        ) as stream:
            if progress and hasattr(stream, "text_stream"):
                progress(0)
                text_so_far, n = "", 0
                for piece in stream.text_stream:
                    text_so_far += piece
                    m = text_so_far.count('"idx"')
                    if m != n:
                        n = m
                        progress(n)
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
        data = json.loads(text)
    except ValueError as e:
        raise LLMError(f"อ่านคำตอบของ AI ไม่ได้: {e}") from e
    usage = getattr(resp, "usage", None)
    tokens = {"input": getattr(usage, "input_tokens", None),
              "output": getattr(usage, "output_tokens", None)}
    log(f"[AI] เสร็จ (token เข้า {tokens['input']}, ออก {tokens['output']})")
    return data, getattr(resp, "model", model), tokens


def _write_cache(cache_path: str, key: dict, field: str, value, model: str, tokens: dict):
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"key": key, "model": model, "usage": tokens, field: value},
                  f, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- ตัดสินเทค

def _prepare(chunks: list[Chunk], model: str | None, db=None):
    """→ (ท่อนที่ส่ง, prompt, cache key) หรือ None ถ้าไม่มีท่อนที่มีเนื้อหา"""
    cands = candidates(chunks, db)
    if not cands:
        return None
    model = model_name(model)
    user = build_user_prompt(cands)
    return cands, user, _key(PROMPT_VERSION, SYSTEM_PROMPT, user, model)


def cached_decisions(chunks: list[Chunk], cache_path: str,
                     model: str | None = None, db=None) -> list[dict] | None:
    """ผลตัดสินที่เคย cache ไว้ (ไม่เรียก API) — None = ยังไม่เคยให้ AI ตัดสิน transcript/รุ่นนี้"""
    prep = _prepare(chunks, model, db)
    if prep is None:
        return []
    return _read_cache(cache_path, prep[2])


def decide_takes(chunks: list[Chunk], cache_path: str, model: str | None = None,
                 client=None, log=print, progress=None, db=None) -> list[dict]:
    """ส่ง transcript ให้ Claude → [{idx, action, category, reason, replaced_by}] + ช่วงย่อยที่ตัด
    [{part, category, reason, replaced_by, sure}] ต่อท้ายในรายการเดียวกัน (ใช้ cache ถ้า input เดิม)
    client: ใส่ตัวปลอมตอน test ได้; None = anthropic.Anthropic() (อ่าน ANTHROPIC_API_KEY)
    db: ระดับเสียงทั้งคลิป (ใช้แบ่งช่วงย่อย) — ต้องส่งค่าเดียวกันให้ apply_decisions"""
    prep = _prepare(chunks, model, db)
    if prep is None:
        return []
    cands, user, key = prep
    cached = _read_cache(cache_path, key)
    if cached is not None:
        log(f"[cache] ใช้ผลตัดสินของ AI เดิม ({len(cached)} ท่อน)")
        return cached
    log(f"[AI] ให้ {key['model']} ตัดสินเทค {len(cands)} ท่อน")
    data, served, tokens = _call_json(SYSTEM_PROMPT, user, DECISION_SCHEMA, key["model"],
                                      client, log, progress and (lambda n: progress(n, len(cands))))
    if not isinstance(data, dict) or not isinstance(data.get("decisions"), list):
        raise LLMError("อ่านคำตอบของ AI ไม่ได้: ไม่มี decisions")
    parts = [d for d in data.get("cut_parts") or [] if isinstance(d, dict) and "part" in d]
    out = data["decisions"] + parts
    _write_cache(cache_path, key, "decisions", out, served, tokens)
    return out


# ---------------------------------------------------------------- แก้คำผิดในซับ

def _fix_prepare(chunks: list[Chunk], context: str, model: str | None, memory: str = ""):
    model = model_name(model)
    user = build_fix_prompt(chunks, context, memory)
    return user, _key(FIX_PROMPT_VERSION, FIX_SYSTEM_PROMPT, user, model)


def cached_fixes(chunks: list[Chunk], context: str, cache_path: str,
                 model: str | None = None, memory: str = "") -> list[dict] | None:
    """ผลแก้ซับที่เคย cache ไว้ (ไม่เรียก API) — None = ยังไม่เคยแก้ด้วย transcript/บริบท/รุ่นนี้"""
    return _read_cache(cache_path, _fix_prepare(chunks, context, model, memory)[1], "fixes")


def fix_subtitles(chunks: list[Chunk], context: str, cache_path: str, model: str | None = None,
                  client=None, log=print, progress=None, memory: str = "") -> list[dict]:
    """ให้ Claude แก้คำที่ถอดเสียงผิด → [{idx, text}] (คำตอบดิบ — กรองด้วย llm_fix.accept_fixes)"""
    if not any(c.text.strip() for c in chunks):
        return []
    user, key = _fix_prepare(chunks, context, model, memory)
    cached = _read_cache(cache_path, key, "fixes")
    if cached is not None:
        log(f"[cache] ใช้ผลแก้ซับของ AI เดิม ({len(cached)} ท่อน)")
        return cached
    log(f"[AI] ให้ {key['model']} แก้คำผิดในซับ")
    data, served, tokens = _call_json(FIX_SYSTEM_PROMPT, user, FIX_SCHEMA, key["model"],
                                      client, log, progress and (lambda n: progress(n, None)))
    if not isinstance(data, dict) or not isinstance(data.get("fixes"), list):
        raise LLMError("อ่านคำตอบของ AI ไม่ได้: ไม่มี fixes")
    _write_cache(cache_path, key, "fixes", data["fixes"], served, tokens)
    return data["fixes"]
