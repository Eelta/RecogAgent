"""Reusable prior-knowledge retrieval tool for LangChain agents."""

from __future__ import annotations

from typing import Any

import requests
from langchain.tools import tool
from pydantic import BaseModel, Field

from Utils.config import tool_settings

# Tool-service settings come from the merged Utils/config.json.
_TOOL_SETTINGS = tool_settings()


TPRIOR_TOOL_NAME = "tprior"
TPRIOR_TOOL_DESCRIPTION = (
    "Query prior product knowledge for visual inspection. Provide the product/component "
    "name and the specific missing knowledge you need. The returned text is a concise "
    "visual-inspection cheat sheet distilled from the knowledge base; it is reference "
    "knowledge only and the final diagnosis must still be based on visible image evidence."
)
TPRIOR_TIMEOUT_SECONDS = float(_TOOL_SETTINGS.get("TPRIOR_TIMEOUT_SECONDS", 10))
TPRIOR_COMPRESS_TIMEOUT_SECONDS = float(
    _TOOL_SETTINGS.get("TPRIOR_COMPRESS_TIMEOUT_SECONDS", 30)
)
QWEN3_VL_2B_MODEL_NAME = str(
    _TOOL_SETTINGS.get("QWEN3_VL_2B_MODEL_NAME", "Qwen3-VL-2B-Instruct")
)
QWEN3_VL_2B_SERVICE_URL = str(
    _TOOL_SETTINGS.get(
        "QWEN3_VL_2B_SERVICE_URL", "http://127.0.0.1:8000/v1"
    )
)
QWEN3_VL_2B_API_KEY = str(
    _TOOL_SETTINGS.get("QWEN3_VL_2B_API_KEY", "EMPTY")
)
TPRIOR_NEUTRAL_TEXT = (
    "No additional product knowledge retrieved; rely on the visible image evidence."
)
TPRIOR_CHEAT_SHEET_PROMPT = (
    "You are an industrial visual inspection expert. Compress the following retrieved "
    "knowledge into a concise visual-inspection cheat sheet for an inspection agent. "
    "Include only actionable visual cues: common defect types and their visual "
    "signatures, normal patterns / false-positive traps, and inspection focus areas. "
    "Keep it under 150 words, use short bullets, and do not mention filenames, paths, "
    "scores, or retrieval metadata.\n\n"
    "Product: {product}\nRetrieved knowledge:\n{raw_text}"
)


def default_tprior_url() -> str:
    service_url = str(_TOOL_SETTINGS.get("RECOG_SERVICE_URL", "http://127.0.0.1:8001"))
    return str(_TOOL_SETTINGS.get("TPRIOR_URL", f"{service_url.rstrip('/')}/retrieve"))


class TpriorInput(BaseModel):
    product_name: str = Field(
        min_length=1,
        description="Product or component name, e.g. 'Audio Jack'",
    )
    query: str = Field(
        min_length=1,
        description=(
            "Specific inspection-knowledge question, e.g. 'common defects and visual signatures'"
        ),
    )


def retrieve_tprior(
    query: str,
    *,
    url: str | None = None,
    timeout: float = TPRIOR_TIMEOUT_SECONDS,
) -> str:
    """Retrieve prior knowledge while keeping service failures visible to the agent."""
    try:
        response = requests.post(
            url or default_tprior_url(),
            json={"query": query},
            timeout=timeout,
        )
        response.raise_for_status()
        payload: Any = response.json()
        if not isinstance(payload, dict) or "data" not in payload:
            return "[Tprior Error] Missing data in the knowledge-service response."
        data = payload["data"]
        return data if isinstance(data, str) else str(data)
    except requests.Timeout:
        return f"[Tprior Timeout] Knowledge service exceeded {timeout:g} seconds."
    except requests.RequestException as error:
        return f"[Tprior Connection Error] {error}"
    except ValueError as error:
        return f"[Tprior Response Error] Invalid JSON response: {error}"


def _is_neutral_or_error(text: str) -> bool:
    """Detect retrieval failures / empty results that should become neutral text."""
    lowered = text.lower()
    return (
        not text.strip()
        or text.startswith("[Tprior")
        or text.startswith("[KG Service")
        or "no semantic matches" in lowered
        or "unavailable" in lowered
        or "connection error" in lowered
        or "response error" in lowered
        or "timeout" in lowered
    )


def _compress_prior_with_agent(
    raw_text: str,
    product_name: str,
    *,
    model_name: str,
    base_url: str,
    api_key: str,
    timeout: float = TPRIOR_COMPRESS_TIMEOUT_SECONDS,
    stats: dict[str, int] | None = None,
) -> str:
    """Compress raw retrieved knowledge in a separate thread via a text LLM."""
    from concurrent.futures import ThreadPoolExecutor

    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    def _run() -> str:
        llm = ChatOpenAI(
            model=model_name,
            base_url=base_url,
            api_key=api_key,
            temperature=0,
            timeout=timeout,
            max_retries=0,
        )
        response = llm.invoke(
            [
                SystemMessage(
                    content="You are an industrial visual inspection expert."
                ),
                HumanMessage(
                    content=TPRIOR_CHEAT_SHEET_PROMPT.format(
                        product=product_name,
                        raw_text=raw_text,
                    )
                ),
            ]
        )
        content = response.content
        return content if isinstance(content, str) else str(content)

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_run)
    try:
        return future.result(timeout=timeout + 5)
    except Exception as error:
        error_name = type(error).__name__.lower()
        transient = isinstance(error, (requests.ConnectionError, requests.Timeout)) or (
            "connectionerror" in error_name or "timeout" in error_name
        )
        if stats is not None and transient:
            stats["infrastructure_failure_count"] = (
                stats.get("infrastructure_failure_count", 0) + 1
            )
        return TPRIOR_NEUTRAL_TEXT
    finally:
        executor.shutdown(wait=False)


def build_tprior_tool(
    stats: dict[str, int] | None = None,
    *,
    url: str | None = None,
    timeout: float = TPRIOR_TIMEOUT_SECONDS,
    model_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    compress_timeout: float | None = None,
):
    """Build an independently instrumented Tprior tool for one agent run.

    Compression always uses Qwen3-VL-2B-Instruct with the endpoint read from
    Utils/config.json (``tools.QWEN3_VL_2B_SERVICE_URL``), so the model can
    run locally or on the remote recognition host.
    """
    stats = stats if stats is not None else {
        "call_count": 0,
        "infrastructure_failure_count": 0,
    }
    if compress_timeout is None:
        compress_timeout = TPRIOR_COMPRESS_TIMEOUT_SECONDS

    @tool(
        TPRIOR_TOOL_NAME,
        description=TPRIOR_TOOL_DESCRIPTION,
        args_schema=TpriorInput,
    )
    def tprior(product_name: str, query: str) -> str:
        stats["call_count"] = stats.get("call_count", 0) + 1
        raw = retrieve_tprior(
            f"{product_name}: {query}",
            url=url,
            timeout=timeout,
        )
        if _is_neutral_or_error(raw):
            if raw.startswith(("[Tprior Timeout]", "[Tprior Connection Error]")):
                stats["infrastructure_failure_count"] = (
                    stats.get("infrastructure_failure_count", 0) + 1
                )
            return TPRIOR_NEUTRAL_TEXT
        return _compress_prior_with_agent(
            raw,
            product_name,
            model_name=QWEN3_VL_2B_MODEL_NAME,
            base_url=QWEN3_VL_2B_SERVICE_URL,
            api_key=QWEN3_VL_2B_API_KEY,
            timeout=compress_timeout,
            stats=stats,
        )

    return tprior


if __name__ == "__main__":
    print(retrieve_tprior("Audio Jack specification and inspection steps"))
