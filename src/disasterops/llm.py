"""Optional language model for wording only.

The model receives verified claims, never raw posts, and its draft is accepted only if
:func:`check_narrative` finds nothing wrong. Without a provider, or when a draft fails, the
plain template is used, so the system never depends on a model being available.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

from disasterops.config import Settings
from disasterops.schemas import Claim

log = logging.getLogger(__name__)

NARRATIVE_SYSTEM = (
    "You write the opening summary of a flood situation report for an incident commander. "
    "Use only the numbered claims you are given. End every sentence with the claims it uses in square brackets, "
    "for example [C1] or [C2, C3]. Copy figures exactly and never add, combine or round them. "
    "Write three to five short, plain sentences. Do not recommend actions."
)
NARRATIVE_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}


class LlmUnavailable(RuntimeError):
    """The provider could not produce a usable answer."""


def _anthropic(settings: Settings, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    try:
        import anthropic
    except ImportError as exc:
        raise LlmUnavailable("install the 'llm' extra to use Claude") from exc
    try:
        response = anthropic.Anthropic(timeout=120.0).beta.messages.create(
            model=settings.anthropic_model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as exc:
        raise LlmUnavailable("Claude rejected the credentials") from exc
    except anthropic.RateLimitError as exc:
        raise LlmUnavailable("Claude is rate limited") from exc
    except anthropic.APIStatusError as exc:
        raise LlmUnavailable(f"Claude returned status {exc.status_code}") from exc
    except (anthropic.APIConnectionError, anthropic.AnthropicError) as exc:
        raise LlmUnavailable("Claude could not be reached") from exc
    if response.stop_reason != "end_turn":
        raise LlmUnavailable(f"Claude stopped early: {response.stop_reason}")
    return json.loads("".join(block.text for block in response.content if block.type == "text"))


def _ollama(settings: Settings, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    body = {
        "model": settings.ollama_model,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    request = urllib.request.Request(
        f"{settings.ollama_url}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(json.load(response)["message"]["content"])
    except OSError as exc:
        raise LlmUnavailable("Ollama could not be reached") from exc


def ask(settings: Settings, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Send one structured request to the configured provider."""
    providers = {"anthropic": _anthropic, "ollama": _ollama}
    if settings.llm_provider not in providers:
        raise LlmUnavailable("no language model is configured")
    try:
        return providers[settings.llm_provider](settings, system, user, schema)
    except (json.JSONDecodeError, KeyError) as exc:
        raise LlmUnavailable("the model did not return valid JSON") from exc


def draft_narrative(settings: Settings, claims: list[Claim]) -> str:
    lines = "\n".join(f"{c.id}: {c.text}" for c in claims)
    return str(ask(settings, NARRATIVE_SYSTEM, f"Claims:\n{lines}", NARRATIVE_SCHEMA)["summary"]).strip()
