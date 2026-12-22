"""Single merged settings source for the agent flow and tool services.

``Utils/config.json`` merges the agent-flow settings that used to live in
``Train*/train.json`` (tool budgets, the tcrop_a image window, decoding
parameters) with the tool-service settings that used to live in
``Tools/config.json``.  Every agent-flow and tool-service consumer reads its
settings from here, so Test_agent and Train share one source of truth.

Sections
--------
``eval``
    Test_agent evaluation switch: ``mode`` is ``"base"`` (pre-RL: original
    decoding, no presence_penalty/top_k/max_tokens, tcrop_a image window off)
    or ``"rl"`` (post-RL: the same decoding profile the RL runtimes use, i.e.
    the RL validation configuration).
``agent``
    Agent-flow settings consumed by ``Utils/Langchain_Agent.py`` and the
    ``Train*/LangChain_Agent_RL.py`` runtimes (tool budgets, tcrop_a image
    window, decoding/sampling parameters, request timeout).  The RL runtimes
    always read this section; Test_agent reads it only when ``eval.mode`` is
    ``"rl"``.
``agent_eval_base``
    Pre-RL (base-model) evaluation profile used by Test_agent when
    ``eval.mode`` is ``"base"``: only the original explicit decoding argument
    (temperature 0), with the tcrop_a image window disabled
    (``recent_tcrop_a_images: 0``).
``tools``
    Tool-service settings consumed by ``Tools/Tprior``, ``Tools/Tcrop``,
    ``Tools/Service.py`` and ``Tools/Test_agent.py`` (service URLs, timeouts,
    model paths, ...).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

SCHEMA_VERSION = 1
KNOWN_SECTIONS = frozenset({"agent", "agent_eval_base", "eval", "tools"})
EVAL_MODES = frozenset({"base", "rl"})

AGENT_DEFAULTS: dict[str, Any] = {
    "max_tool_calls": 5,
    "max_tcrop_ex_calls": 1,
    "max_tcrop_ex_images": 3,
    "recent_tcrop_a_images": 6,
    "timeout": 300.0,
    "rollout_temperature": 0.9,
    "validation_temperature": 0.0,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
    "max_completion_tokens": 1024,
    "logprobs": False,
}

# Pre-RL Test_agent profile. Optional decoding keys are deliberately absent so
# ChatOpenAI omits them from the request instead of sending default values.
AGENT_EVAL_BASE_DEFAULTS: dict[str, Any] = {
    "max_tool_calls": 5,
    "max_tcrop_ex_calls": 1,
    "max_tcrop_ex_images": 3,
    "recent_tcrop_a_images": 0,
    "timeout": 300.0,
    "validation_temperature": 0.0,
}

# Tool-service keys keep their per-key fallbacks at the call sites
# (``settings.get(key, default)``), so no defaults are duplicated here.


def load_settings() -> dict[str, Any]:
    """Load and validate the merged ``Utils/config.json`` file."""
    path = CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"merged settings file not found: {path}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"merged settings must be a JSON object: {path}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version must be {SCHEMA_VERSION}")
    unknown = set(payload) - {"schema_version", *KNOWN_SECTIONS}
    if unknown:
        raise ValueError(
            f"{path}: unknown settings sections: {', '.join(sorted(unknown))}"
        )
    for section in KNOWN_SECTIONS - {"eval"}:
        value = payload.get(section, {})
        if not isinstance(value, dict):
            raise ValueError(f"{path}: section {section!r} must be an object")
    eval_section = payload.get("eval")
    if eval_section is not None and not isinstance(eval_section, dict):
        raise ValueError(f"{path}: section 'eval' must be an object")
    mode = (eval_section or {}).get("mode", "base")
    if mode not in EVAL_MODES:
        raise ValueError(
            f"{path}: eval.mode must be one of {', '.join(sorted(EVAL_MODES))}"
        )
    return payload


@cache
def agent_settings() -> dict[str, Any]:
    """RL agent-flow settings (tool budgets, image window, decoding parameters)."""
    payload = load_settings()
    return {**AGENT_DEFAULTS, **(payload.get("agent") or {})}


@cache
def agent_eval_base_settings() -> dict[str, Any]:
    """Pre-RL (base-model) evaluation profile used by Test_agent."""
    payload = load_settings()
    return {**AGENT_EVAL_BASE_DEFAULTS, **(payload.get("agent_eval_base") or {})}


@cache
def eval_mode() -> str:
    """Test_agent evaluation mode: ``"base"`` (pre-RL) or ``"rl"`` (post-RL)."""
    payload = load_settings()
    return str((payload.get("eval") or {}).get("mode", "base"))


@cache
def evaluation_agent_settings() -> dict[str, Any]:
    """Active Test_agent profile: RL params after RL, original params pre-RL."""
    if eval_mode() == "rl":
        return agent_settings()
    return agent_eval_base_settings()


@cache
def tool_settings() -> dict[str, Any]:
    """Tool-service settings (service URLs, timeouts, model paths)."""
    payload = load_settings()
    return {**(payload.get("tools") or {})}
