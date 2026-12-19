"""Turn Gemini / retrieval exceptions into short, actionable messages for the UI and CLIs."""
from __future__ import annotations

from .gemini_client import _status_code

_MODEL_HINTS = ("model not found", "is not found for api version", "not supported for generatecontent")


def friendly_error(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    lowered = message.lower()
    code = _status_code(exc)

    if code == 429 or "resource_exhausted" in lowered or "quota" in lowered or "rate limit" in lowered:
        return (
            "Gemini rate limit / quota exceeded (429). Wait a minute, or pick a lighter generation "
            f"model via GEMINI_GEN_MODEL. Details: {message}"
        )
    if code == 404 or ("model" in lowered and any(hint in lowered for hint in _MODEL_HINTS)):
        return (
            "Model not found. Check GEMINI_GEN_MODEL / GEMINI_EMBED_MODEL against the models "
            f"available in Google AI Studio. Details: {message}"
        )
    if (
        code in (401, 403)
        or "api key" in lowered
        or "api_key" in lowered
        or "unauthenticated" in lowered
        or "permission_denied" in lowered
        or "permission" in lowered
    ):
        return f"The Gemini API key looks missing or invalid. Details: {message}"
    return message
