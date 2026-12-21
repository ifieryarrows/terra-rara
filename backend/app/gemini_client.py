"""Bounded, observable Google Gemini REST client for Turkish commentary translation."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import httpx

from .settings import Settings, get_settings

logger = logging.getLogger(__name__)


class GeminiError(RuntimeError):
    """Classified Gemini API failure safe to surface in logs and fallbacks."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        *,
        category: str = "network",
        model: Optional[str] = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.category = category
        self.model = model


def get_configured_gemini_key(settings: Optional[Settings] = None) -> Optional[str]:
    """Return the configured Google Gemini API key, or ``None`` if unset."""
    active_settings = settings or get_settings()
    key = getattr(active_settings, "gemini_api_key", None)
    if isinstance(key, str) and key.strip():
        return key.strip()
    return None


def _classify_status(status: int, body: str) -> str:
    lowered = body.lower()
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "model_unavailable"
    if status == 408:
        return "timeout"
    if status == 429:
        return "rate_limit"
    if 500 <= status < 600:
        return "provider_5xx"
    if status == 400 and any(
        token in lowered for token in ("thinkingconfig", "thinking_config", "thinking", "invalid argument", "invalid_argument")
    ):
        return "unsupported_thinking"
    return "network"


def _extract_candidate_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    text_parts = [
        str(part.get("text"))
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str) and not part.get("thought")
    ]
    return "\n".join(text_parts).strip()


async def create_gemini_json_completion(
    system_prompt: str,
    user_prompt: str,
    *,
    model: Optional[str] = None,
    temperature: float = 0.15,
    max_output_tokens: int = 8192,
    timeout_seconds: Optional[float] = None,
    settings: Optional[Settings] = None,
) -> tuple[str, dict[str, Any]]:
    """Call Google Gemini ``generateContent`` expecting raw JSON text output.

    Passes the API key strictly via the ``x-goog-api-key`` header (never in URL
    query parameters) and retries once without ``thinkingConfig`` if a model
    rejects that option with HTTP 400.
    """
    active_settings = settings or get_settings()
    api_key = get_configured_gemini_key(active_settings)
    if not api_key:
        raise GeminiError("Gemini API key is not configured", category="auth")

    target_model = str(model or getattr(active_settings, "gemini_translation_model", "gemini-3-flash-preview")).strip()
    base_url = str(
        getattr(active_settings, "gemini_base_url", None)
        or "https://generativelanguage.googleapis.com/v1beta"
    ).rstrip("/")
    url = f"{base_url}/models/{target_model}:generateContent"
    timeout = float(timeout_seconds or getattr(active_settings, "gemini_timeout_seconds", 35.0) or 35.0)

    gen_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
        "responseMimeType": "application/json",
    }
    if target_model.startswith("gemini-3"):
        gen_config["thinkingConfig"] = {"thinkingLevel": "minimal"}
    elif target_model.startswith("gemini-2.5"):
        gen_config["thinkingConfig"] = {"thinkingBudget": 0}
    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_config,
    }
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
        "User-Agent": "CopperMind-Backend/1.0",
    }

    response: Optional[httpx.Response] = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
        except (httpx.TimeoutException, asyncio.TimeoutError, TimeoutError) as exc:
            raise GeminiError(
                f"Gemini request timed out after {timeout}s: {exc}",
                category="timeout",
                model=target_model,
            ) from exc
        except httpx.RequestError as exc:
            raise GeminiError(
                f"Gemini network failure: {exc}",
                category="network",
                model=target_model,
            ) from exc

        if response.status_code == 200:
            break
        category = _classify_status(response.status_code, response.text)
        if attempt == 0 and category == "unsupported_thinking" and "thinkingConfig" in gen_config:
            logger.info("Retrying Gemini %s without thinkingConfig after HTTP 400", target_model)
            gen_config.pop("thinkingConfig", None)
            continue
        raise GeminiError(
            f"Gemini request failed ({response.status_code}): {response.text[:250]}",
            status_code=response.status_code,
            category=category,
            model=target_model,
        )

    assert response is not None
    try:
        data = response.json()
    except Exception as exc:
        raise GeminiError(
            f"Gemini response is not valid JSON: {response.text[:200]}",
            status_code=response.status_code,
            category="malformed_json",
            model=target_model,
        ) from exc

    text = _extract_candidate_text(data)
    if not text:
        finish_reason = None
        candidates = data.get("candidates")
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            finish_reason = candidates[0].get("finishReason")
        raise GeminiError(
            f"Gemini candidate text was empty (finishReason={finish_reason})",
            status_code=response.status_code,
            category="empty_response",
            model=target_model,
        )

    return text, data
