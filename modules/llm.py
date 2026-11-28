"""Minimal Ollama helpers used by generation and chat workflows."""

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import ollama

from config.settings import MODEL_NAME, OLLAMA_HOST, OLLAMA_TIMEOUT_SECONDS, PROJECT_ROOT

logger = logging.getLogger(__name__)


class EmptyOllamaResponseError(RuntimeError):
    """Raised when Ollama returns a chat message with no text content."""


def _field(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def message_content(response: Any) -> str:
    """Extract assistant text from either SDK objects or mapping responses."""
    message = _field(response, "message", {})
    content = _field(message, "content", "")
    if content is None:
        return ""
    if not isinstance(content, str):
        raise TypeError("Ollama returned non-text message content")
    return content.strip()


def describe_ollama_error(error: Exception, model: str) -> tuple[str, str]:
    """Return a user-safe category and detail for known Ollama failures."""
    if isinstance(error, ollama.ResponseError):
        if error.status_code == 404:
            return "model_unavailable", f"Ollama does not have the configured model '{model}'."
        return "ollama_response_error", f"Ollama returned HTTP {error.status_code}: {error.error}"
    if isinstance(error, httpx.TimeoutException):
        return "ollama_timeout", f"Ollama did not complete the request within {OLLAMA_TIMEOUT_SECONDS:g} seconds."
    if isinstance(error, httpx.ConnectError):
        return "ollama_connection_error", f"Could not connect to Ollama at {OLLAMA_HOST}."
    return "ollama_request_error", f"Ollama request failed ({type(error).__name__}): {error}"


def load_prompt(filename: str, fallback: str = "") -> str:
    """Load a prompt template without making a missing file fatal."""
    prompt_path = PROJECT_ROOT / "prompts" / filename
    try:
        return prompt_path.read_text(encoding="utf-8").strip()
    except OSError:
        return fallback


def create_ollama_client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT_SECONDS)


def ollama_status() -> dict[str, Any]:
    """Return connection and installed-model information without raising."""
    try:
        client = create_ollama_client()
        response = client.list()
        models = response.get("models", []) if isinstance(response, dict) else getattr(response, "models", [])
        names = [
            model.get("name", model.get("model", ""))
            if isinstance(model, dict)
            else str(getattr(model, "model", ""))
            for model in models
        ]
        return {"available": True, "models": names, "error": None}
    except Exception as exc:
        logger.warning("Could not reach Ollama at %s: %s", OLLAMA_HOST, exc)
        return {"available": False, "models": [], "error": str(exc)}
    finally:
        if "client" in locals():
            client.close()


def chat_text(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    client: ollama.Client | None = None,
) -> str:
    active_client = client if client is not None else create_ollama_client()
    owns_client = client is None
    try:
        response = active_client.chat(
            model=model or MODEL_NAME, messages=messages
        )
    except Exception:
        logger.exception("Ollama chat request failed for model %s at %s", model or MODEL_NAME, OLLAMA_HOST)
        raise
    finally:
        if owns_client:
            active_client.close()
    content = message_content(response)
    if not content:
        raise EmptyOllamaResponseError(f"Ollama returned an empty response for model {model or MODEL_NAME}")
    return content


def chat_json(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    client: ollama.Client | None = None,
) -> dict[str, Any]:
    active_client = client if client is not None else create_ollama_client()
    owns_client = client is None
    try:
        response = active_client.chat(
            model=model or MODEL_NAME, messages=messages, format="json"
        )
    except Exception:
        logger.exception("Ollama JSON request failed for model %s at %s", model or MODEL_NAME, OLLAMA_HOST)
        raise
    finally:
        if owns_client:
            active_client.close()
    content = message_content(response)
    if not content:
        raise EmptyOllamaResponseError(f"Ollama returned an empty JSON response for model {model or MODEL_NAME}")
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("The model response must be a JSON object")
    return parsed