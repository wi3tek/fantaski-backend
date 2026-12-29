import asyncio
import datetime
import hashlib
import io
import json
import logging
import re
from typing import Any, Dict, List, Optional

import httpx
import pymupdf
from cachetools import TTLCache

from app.config import DEFAULT_HEADERS, settings

logger = logging.getLogger(__name__)

_SUPPORTED_LANGS = {"pl", "en", "de"}
_LANG_FULL_NAMES = {
    "pl": "Polish",
    "en": "English",
    "de": "German",
}
_MEM_CACHE: TTLCache = TTLCache(maxsize=128, ttl=6 * 3600)
_FALLBACK_CACHE: TTLCache = TTLCache(maxsize=64, ttl=300)
_KEY_LOCKS: Dict[str, asyncio.Lock] = {}


def is_media_stats_document(doc: Any) -> bool:
    if not isinstance(doc, dict):
        return False
    url = str(doc.get("url") or "").strip()
    if not url.startswith(("https://", "http://")):
        return False
    dtype = str(doc.get("type") or doc.get("name") or "").strip().lower()
    return "media" in dtype


def find_media_stats_document(session_doc: Optional[Dict[str, Any]]) -> Optional[Dict[str, str]]:
    if not isinstance(session_doc, dict):
        return None
    docs = session_doc.get("documents")
    if not isinstance(docs, list):
        return None
    for item in docs:
        if is_media_stats_document(item):
            return {
                "type": str(item.get("type") or item.get("name") or "Media Stats").strip(),
                "url": str(item.get("url") or "").strip(),
            }
    return None


def _normalize_lang(raw: Optional[str]) -> str:
    clean = str(raw or "pl").strip().lower()[:2]
    return clean if clean in _SUPPORTED_LANGS else "pl"


def _make_cache_key(url: str, lang: str) -> str:
    return hashlib.sha256(f"{url.strip()}::{lang}".encode("utf-8")).hexdigest()


def _get_key_lock(cache_key: str) -> asyncio.Lock:
    lock = _KEY_LOCKS.get(cache_key)
    if lock is None:
        if len(_KEY_LOCKS) > 256:
            _KEY_LOCKS.clear()
        lock = asyncio.Lock()
        _KEY_LOCKS[cache_key] = lock
    return lock


def _extract_pdf_text_bytes(pdf_bytes: bytes, max_chars: int = 14000) -> str:
    pdf_doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    try:
        chunks: List[str] = []
        total = 0
        for page in pdf_doc:
            page_txt = page.get_text("text") or ""
            if page_txt:
                remaining = max_chars - total
                if remaining <= 0:
                    break
                chunks.append(page_txt[:remaining])
                total += len(chunks[-1])
        return "\n".join(chunks).strip()
    finally:
        try:
            pdf_doc.close()
        except Exception:
            pass


def _fallback_extract_highlights(raw_text: str, limit: int = 6) -> Dict[str, Any]:
    lines = [
        re.sub(r"\s+", " ", ln).strip("•*- \t")
        for ln in raw_text.splitlines()
    ]
    meaningful = [
        ln for ln in lines
        if 24 <= len(ln) <= 240 and not ln.lower().startswith(("fis ", "page ", "www.", "http"))
    ]
    highlights = meaningful[:limit]
    return {
        "summary": "",
        "highlights": highlights,
        "source_mode": "raw",
    }


def _parse_gemini_json_payload(raw_output: str) -> Optional[Dict[str, Any]]:
    text = str(raw_output or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
            if text.lower().startswith("json"):
                text = text[4:].strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except ValueError:
            return None

    if not isinstance(parsed, dict):
        return None
    summary = str(parsed.get("summary") or "").strip()
    raw_hl = parsed.get("highlights")
    highlights: List[str] = []
    if isinstance(raw_hl, list):
        for item in raw_hl:
            s = str(item or "").strip()
            if s:
                highlights.append(s)
    if not highlights and not summary:
        return None
    return {
        "summary": summary,
        "highlights": highlights[:8],
        "source_mode": "ai",
    }


def _get_media_stats_model_chain() -> List[str]:
    candidates = [
        str(getattr(settings, "MEDIA_STATS_AI_MODEL", "") or "").strip(),
        str(getattr(settings, "MEDIA_STATS_FALLBACK_AI_MODEL", "") or "").strip(),
        str(getattr(settings, "AI_MODEL", "") or "").strip(),
    ]
    chain: List[str] = []
    for m in candidates:
        if m and m not in chain:
            chain.append(m)
    return chain


def _summarize_with_gemini_sync(pdf_text: str, lang: str, place: str = "") -> Optional[Dict[str, Any]]:
    api_key = str(settings.GEMINI_API_KEY or "").strip()
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        logger.warning("[MediaStats] Brak klienta google-genai: %s", exc)
        return None

    target_lang = _LANG_FULL_NAMES.get(lang, "Polish")
    prompt = f"""
You are a ski jumping analyst preparing concise trivia for fans before or during an event ({place or 'FIS Ski Jumping'}).
Read the following FIS "Media Stats" PDF text, extract the most interesting trivia, records, milestones, streaks, and notable facts, and translate everything naturally into {target_lang}.

Strict rules:
- Output ONLY valid JSON matching this schema: {{"summary": "string", "highlights": ["string", ...]}}.
- "summary": 1-2 short sentences introducing the key narrative/facts of this competition in {target_lang}.
- "highlights": 4 to 7 concise, engaging bullet items in {target_lang}. Preserve exact numbers, dates, hill sizes, wins/podium counts, and athlete names accurately.
- Never invent statistics not present in the source document. Ignore boilerplate headers/copyright/page numbers.

MEDIA STATS TEXT:
{pdf_text}
""".strip()

    client = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
    )
    for model_name in _get_media_stats_model_chain():
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=cfg,
            )
            parsed = _parse_gemini_json_payload(getattr(response, "text", "") or "")
            if parsed:
                return parsed
        except Exception as exc:
            logger.warning("[MediaStats] Błąd Gemini API (%s, %s): %s", model_name, lang, exc)
            continue
    return None


async def get_media_stats_summary(
    db,
    session_doc: Dict[str, Any],
    lang: Optional[str] = "pl",
) -> Dict[str, Any]:
    """
    Zwraca zwięzłe, przetłumaczone podsumowanie dokumentu FIS 'Media Stats' z linkiem do PDF.
    Wynik AI jest cachowany per (url, lang) w pamięci oraz w kolekcji MongoDB `media_stats_cache`
    z blokadą single-flight, aby uniknąć wielokrotnego wywoływania Gemini API.
    """
    media_doc = find_media_stats_document(session_doc)
    if not media_doc:
        return {
            "available": False,
            "doc_url": None,
            "doc_type": None,
            "summary": "",
            "highlights": [],
            "cached": False,
            "source_mode": "none",
        }

    norm_lang = _normalize_lang(lang)
    doc_url = media_doc["url"]
    cache_key = _make_cache_key(doc_url, norm_lang)

    mem_hit = _MEM_CACHE.get(cache_key)
    if isinstance(mem_hit, dict):
        return {**mem_hit, "cached": True}

    fb_hit = _FALLBACK_CACHE.get(cache_key)
    if isinstance(fb_hit, dict) and not str(settings.GEMINI_API_KEY or "").strip():
        return {**fb_hit, "cached": True}

    lock = _get_key_lock(cache_key)
    async with lock:
        mem_hit = _MEM_CACHE.get(cache_key)
        if isinstance(mem_hit, dict):
            return {**mem_hit, "cached": True}

        now_utc = datetime.datetime.now(datetime.timezone.utc)
        if db is not None:
            try:
                db_hit = await db["media_stats_cache"].find_one({"_id": cache_key})
                if isinstance(db_hit, dict) and (db_hit.get("highlights") or db_hit.get("summary")):
                    exp = db_hit.get("expires_at")
                    if exp is None or (isinstance(exp, datetime.datetime) and exp.replace(tzinfo=exp.tzinfo or datetime.timezone.utc) > now_utc):
                        payload = {
                            "available": True,
                            "doc_url": doc_url,
                            "doc_type": media_doc["type"],
                            "lang": norm_lang,
                            "summary": str(db_hit.get("summary") or ""),
                            "highlights": list(db_hit.get("highlights") or []),
                            "source_mode": str(db_hit.get("source_mode") or "ai"),
                            "cached": True,
                        }
                        _MEM_CACHE[cache_key] = payload
                        return payload
            except Exception as exc:
                logger.warning("[MediaStats] Błąd odczytu cache MongoDB: %s", exc)

        # Pobierz PDF z FIS i wyciągnij tekst
        raw_text = ""
        try:
            async with httpx.AsyncClient(headers=DEFAULT_HEADERS, follow_redirects=True, timeout=15.0) as client:
                resp = await client.get(doc_url)
                resp.raise_for_status()
                raw_text = await asyncio.to_thread(_extract_pdf_text_bytes, resp.content)
        except Exception as exc:
            logger.warning("[MediaStats] Błąd pobierania/parsowania PDF %s: %s", doc_url, exc)

        if not raw_text:
            return {
                "available": True,
                "doc_url": doc_url,
                "doc_type": media_doc["type"],
                "lang": norm_lang,
                "summary": "",
                "highlights": [],
                "source_mode": "unavailable",
                "cached": False,
            }

        place = str(session_doc.get("event_place") or "").strip()
        ai_res = await asyncio.to_thread(_summarize_with_gemini_sync, raw_text, norm_lang, place)
        if ai_res:
            payload = {
                "available": True,
                "doc_url": doc_url,
                "doc_type": media_doc["type"],
                "lang": norm_lang,
                "summary": ai_res["summary"],
                "highlights": ai_res["highlights"],
                "source_mode": "ai",
                "cached": False,
            }
            _MEM_CACHE[cache_key] = payload
            if db is not None:
                try:
                    await db["media_stats_cache"].replace_one(
                        {"_id": cache_key},
                        {
                            "_id": cache_key,
                            "url": doc_url,
                            "lang": norm_lang,
                            "session_id": str(session_doc.get("_id") or ""),
                            "summary": payload["summary"],
                            "highlights": payload["highlights"],
                            "source_mode": "ai",
                            "created_at": now_utc,
                            "expires_at": now_utc + datetime.timedelta(days=14),
                        },
                        upsert=True,
                    )
                except Exception as exc:
                    logger.warning("[MediaStats] Błąd zapisu cache MongoDB: %s", exc)
            return payload

        fallback = _fallback_extract_highlights(raw_text)
        payload = {
            "available": True,
            "doc_url": doc_url,
            "doc_type": media_doc["type"],
            "lang": norm_lang,
            "summary": fallback["summary"],
            "highlights": fallback["highlights"],
            "source_mode": "raw",
            "cached": False,
        }
        _FALLBACK_CACHE[cache_key] = payload
        return payload
