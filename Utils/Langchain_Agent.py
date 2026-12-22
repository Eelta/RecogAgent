"""Reusable ChatOpenAI-backed LangChain agent for visual inspection.

All agent-flow settings (tool budgets, the tcrop_a image window, decoding
parameters) are read from ``Utils/config.json`` via ``Utils/config.py``.
The former ``Train*/train.json`` ``agent`` section (plus the sampling keys of
its ``train`` section and ``runtime.timeout``) and ``Tools/config.json`` were
merged into that single settings file, so Test_agent and Train share one source
of truth for the agent flow.

Test_agent evaluates in one of two profiles: ``eval.mode="base"`` (pre-RL,
original decoding without penalties and without the tcrop_a image window) or
``eval.mode="rl"`` (post-RL, the RL validation decoding profile).  The RL
runtimes always use the ``agent`` profile.
"""

import base64
import io
import uuid
from collections.abc import Iterable, Mapping
from typing import Annotated, Any

from langchain.agents import create_agent
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    PrivateStateAttr,
)
from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.channels.untracked_value import UntrackedValue
from pydantic import BaseModel, Field, ValidationError, model_validator
from typing_extensions import NotRequired

from Utils.config import agent_settings

SYSTEM_PROMPT = "You are an industrial visual inspection expert. Inspect all supplied images and return only the requested structured response. For a normal image, use is_anomaly=false, defect_type=null, and regions=[]. For a defective image, provide at least one region. Every region must contain bbox=[xmin,ymin,xmax,ymax] in normalized 0-1000 coordinates, and description must not be empty. "
USER_PROMPT_TEMPLATE = (
    "Inspect the industrial defects of product '{product_name}' in this image, "
    "Report the diagnosis, confidence, defect type, and defect regions."
)
USER_PROMPT = USER_PROMPT_TEMPLATE
DEFAULT_MODEL_NAME = "Qwen3-VL-8B-Instruct-FP8"
# Legacy fallbacks; the authoritative values live in Utils/config.json
# (agent.timeout, agent.max_tool_calls, ...).
DEFAULT_API_TIMEOUT_SECONDS = 25
DEFAULT_API_MAX_RETRIES = 3
PARALLEL_TOOL_CALLS = False
ENABLE_THINKING = False
USER_TEXT_CONTENT_TYPE = "text"
USER_IMAGE_CONTENT_TYPE = "image_url"

# Agent-flow settings, read once from Utils/config.json so every consumer
# (Test_agent and Train) sees identical values.
_AGENT_SETTINGS = agent_settings()
AGENT_TOOL_CALL_LIMIT = int(_AGENT_SETTINGS["max_tool_calls"])
TCROP_EX_TOOL_CALL_LIMIT = int(_AGENT_SETTINGS["max_tcrop_ex_calls"])
RECENT_TCROP_A_IMAGES = int(_AGENT_SETTINGS["recent_tcrop_a_images"])
AGENT_VALIDATION_TEMPERATURE = float(_AGENT_SETTINGS["validation_temperature"])

# Tool-call limits are enforced by LangChain middleware, not just prompt text.
FORCE_FINAL_ANSWER_INSTRUCTION = (
    "The inspection tool budget is exhausted. Do not request any more inspection "
    "tools. Use the original image and all observations already present in the "
    "conversation, then immediately submit the required InspectionAnswer "
    "structured response. Do not explain the budget or the process."
)


class InspectionToolBudgetState(AgentState[Any]):
    inspection_tool_call_counts: NotRequired[
        Annotated[dict[str, int], UntrackedValue, PrivateStateAttr]
    ]


class FinalizeInspectionOnToolBudget(AgentMiddleware):
    """Remove inspection tools at budget exhaustion but keep response_format.

    LangChain adds the structured-output tool after middleware has modified
    ``request.tools``. Consequently an empty inspection-tool list still lets the
    model submit ``InspectionAnswer`` while preventing another crop/prior loop.
    """

    state_schema = InspectionToolBudgetState

    def __init__(
        self,
        *,
        tool_names,
        total_limit=AGENT_TOOL_CALL_LIMIT,
        per_tool_limits=None,
    ):
        self.tool_names = frozenset(str(name) for name in tool_names)
        self.total_limit = int(total_limit)
        self.per_tool_limits = {
            str(name): int(value) for name, value in (per_tool_limits or {}).items()
        }
        if self.total_limit < 0 or any(
            value < 0 for value in self.per_tool_limits.values()
        ):
            raise ValueError("inspection tool-call limits must be non-negative")

    @staticmethod
    def _request_tool_name(tool):
        if isinstance(tool, dict):
            function = tool.get("function")
            if isinstance(function, dict) and function.get("name"):
                return str(function["name"])
            return str(tool.get("name") or "")
        return str(getattr(tool, "name", ""))

    def _counts(self, state):
        raw = state.get("inspection_tool_call_counts", {}) if state else {}
        return {str(name): int(value) for name, value in raw.items()}

    def _limited_request(self, request):
        counts = self._counts(request.state)
        total = sum(counts.get(name, 0) for name in self.tool_names)
        force_final = total >= self.total_limit
        blocked = {
            name
            for name, limit in self.per_tool_limits.items()
            if counts.get(name, 0) >= limit
        }
        if not force_final and not blocked:
            return request
        available_tools = (
            []
            if force_final
            else [
                tool
                for tool in request.tools
                if self._request_tool_name(tool) not in blocked
            ]
        )
        existing = request.system_message.content if request.system_message else ""
        if not isinstance(existing, str):
            existing = str(existing)
        if force_final:
            instruction = FORCE_FINAL_ANSWER_INSTRUCTION
        else:
            names = ", ".join(sorted(blocked))
            instruction = (
                f"The following inspection tools have reached their call limit and "
                f"are no longer available: {names}. Use another available tool or "
                "submit the required InspectionAnswer structured response."
            )
        return request.override(
            tools=available_tools,
            tool_choice=None,
            system_message=SystemMessage(content=f"{existing}\n\n{instruction}"),
        )

    def wrap_model_call(self, request: ModelRequest, handler):
        return handler(self._limited_request(request))

    async def awrap_model_call(self, request: ModelRequest, handler):
        return await handler(self._limited_request(request))

    def after_model(self, state, runtime):
        messages = state.get("messages", [])
        if not messages or not isinstance(messages[-1], AIMessage):
            return None
        calls = [
            call
            for call in messages[-1].tool_calls
            if str(call.get("name")) in self.tool_names
        ]
        if not calls:
            return None
        counts = self._counts(state)
        for call in calls:
            name = str(call["name"])
            counts[name] = counts.get(name, 0) + 1
        return {"inspection_tool_call_counts": counts}

    async def aafter_model(self, state, runtime):
        return self.after_model(state, runtime)


def content_image_urls(value: Any) -> Iterable[str]:
    """Yield OpenAI/LangChain image URLs from one message content value."""
    if not isinstance(value, list):
        return
    for block in value:
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type == "image_url":
            image_url = block.get("image_url")
            if isinstance(image_url, Mapping):
                url = image_url.get("url")
            else:
                url = image_url
        elif block_type in {"image", "input_image"}:
            url = block.get("url") or block.get("image_url") or block.get("image")
            if isinstance(url, Mapping):
                url = url.get("url")
        else:
            continue
        if isinstance(url, str):
            yield url


def _retain_recent_tcrop_a_images(
    messages: list[Any], max_images: int
) -> tuple[list[Any], int]:
    """Strip old tcrop_a image blocks while preserving tool-message structure."""
    remaining = max_images
    removed = 0
    updated = list(messages)
    for index in range(len(updated) - 1, -1, -1):
        message = updated[index]
        if (
            getattr(message, "type", None) != "tool"
            or getattr(message, "name", None) != "tcrop_a"
        ):
            continue
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        kept_reversed: list[Any] = []
        removed_from_message = 0
        for block in reversed(content):
            is_image = bool(list(content_image_urls([block])))
            if not is_image or remaining > 0:
                kept_reversed.append(block)
                if is_image:
                    remaining -= 1
            else:
                removed += 1
                removed_from_message += 1
        if removed_from_message:
            retained = list(reversed(kept_reversed))
            retained.append(
                {
                    "type": "text",
                    "text": (
                        f"{removed_from_message} older tcrop_a crop image(s) "
                        "were omitted; only the most recent crops are retained."
                    ),
                }
            )
            updated[index] = message.model_copy(update={"content": retained})
    return updated, removed


class RecentTcropAImagesMiddleware(AgentMiddleware):
    """Keep only the most recent ``max_images`` tcrop_a crop images visible.

    Before each model call the middleware strips older tcrop_a image blocks
    from tool messages (keeping text blocks and tool structure) and appends a
    short text note so the model knows crops were omitted. This bounds the
    multimodal token usage of long crop/zoom loops.
    """

    def __init__(self, max_images: int = RECENT_TCROP_A_IMAGES):
        if max_images < 1:
            raise ValueError("recent_tcrop_a_images must be positive")
        self.max_images = int(max_images)

    def _limited_request(self, request):
        messages, removed = _retain_recent_tcrop_a_images(
            request.messages, self.max_images
        )
        if removed:
            return request.override(messages=messages)
        return request

    def wrap_model_call(self, request: ModelRequest, handler):
        return handler(self._limited_request(request))

    async def awrap_model_call(self, request: ModelRequest, handler):
        return await handler(self._limited_request(request))


class InspectionRegion(BaseModel):
    bbox: list[float] = Field(
        min_length=4,
        max_length=4,
        description="[xmin, ymin, xmax, ymax], normalized to 0-1000 in the original",
    )
    description: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_bbox(self):
        xmin, ymin, xmax, ymax = self.bbox
        if not (0 <= xmin < xmax <= 1000 and 0 <= ymin < ymax <= 1000):
            raise ValueError("bbox must be ordered and within 0-1000")
        return self


class InspectionAnswer(BaseModel):
    is_anomaly: bool
    confidence: float = Field(ge=0.0, le=1.0)
    defect_type: str | None
    regions: list[InspectionRegion]

    @model_validator(mode="after")
    def validate_conclusion(self):
        if self.is_anomaly and (not self.defect_type or not self.regions):
            raise ValueError(
                "an anomaly requires a defect type and at least one region"
            )
        if not self.is_anomaly and (self.defect_type is not None or self.regions):
            raise ValueError("a normal result requires defect_type=null and regions=[]")
        return self


class InvalidAgentOutputError(ValueError):
    """Raised when LangChain does not produce the declared response model."""


def image_to_data_url(image):
    """Encode a PIL image using the multimodal format expected by ChatOpenAI."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _decode_kwargs(
    settings: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build ChatOpenAI kwargs for one agent-settings profile.

    Optional sampling arguments are emitted only when their keys exist in the
    selected profile. This lets the base profile reproduce the old request
    exactly instead of explicitly sending server-default values.
    """
    values: dict[str, Any] = {
        "temperature": float(
            settings.get("validation_temperature", AGENT_VALIDATION_TEMPERATURE)
        ),
        "model_kwargs": {"parallel_tool_calls": PARALLEL_TOOL_CALLS},
        "extra_body": {"enable_thinking": ENABLE_THINKING},
    }
    if "top_p" in settings:
        values["top_p"] = float(settings["top_p"])
    if "presence_penalty" in settings:
        values["presence_penalty"] = float(settings["presence_penalty"])
    if "logprobs" in settings:
        values["logprobs"] = bool(settings["logprobs"])
    max_tokens = settings.get("max_completion_tokens")
    if max_tokens is not None:
        values["max_tokens"] = int(max_tokens)
    top_k = settings.get("top_k")
    if top_k is not None and int(top_k) > 0:
        values["extra_body"]["top_k"] = int(top_k)
    if overrides:
        values.update(overrides)
    return values


def agent_llm_kwargs(
    overrides: Mapping[str, Any] | None = None,
    *,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """ChatOpenAI-compatible decoding kwargs for one agent-settings profile.

    ``settings`` defaults to the RL ``agent`` section of Utils/config.json
    (the values the RL runtimes use); Test_agent passes the active evaluation
    profile via ``evaluation_agent_settings()``. Pass ``overrides`` to replace
    individual keys, e.g. the GRPO rollout temperature or ``logprobs=True``.
    """
    source = settings if settings is not None else _AGENT_SETTINGS
    return _decode_kwargs(source, overrides)


def agent_recursion_limit() -> int:
    """LangGraph recursion limit derived from the tool budget (single source).

    Each tool round traverses the model, ``after_model`` middleware and tools
    nodes. Keep additional steps for the final structured response.
    """
    return AGENT_TOOL_CALL_LIMIT * 3 + 6


def build_langchain_agent(
    tools=None,
    *,
    model_name=DEFAULT_MODEL_NAME,
    base_url,
    api_key,
    timeout: float | None = None,
    max_retries=DEFAULT_API_MAX_RETRIES,
    middleware=None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    presence_penalty: float | None = None,
    max_tokens: int | None = None,
    logprobs: bool | None = None,
    recent_tcrop_a_images: int | None = None,
    settings: Mapping[str, Any] | None = None,
):
    """Build a structured visual-inspection agent with zero or more tools.

    Decoding parameters default to one agent-settings profile: ``settings``
    if provided (Test_agent passes ``evaluation_agent_settings()``), otherwise
    the RL ``agent`` section of Utils/config.json.  Pass explicit values to
    override them.  When tools are present the builder automatically adds
    ``FinalizeInspectionOnToolBudget`` (total tool budget, tcrop_ex limit)
    and, when ``tcrop_a`` is among the tools and the profile's
    ``recent_tcrop_a_images`` is positive, ``RecentTcropAImagesMiddleware``
    (only the most recent crops stay visible; ``0`` disables the window).
    Middleware instances passed by the caller are kept and never duplicated.
    """
    source = settings if settings is not None else _AGENT_SETTINGS
    kwargs = _decode_kwargs(source)
    if temperature is not None:
        kwargs["temperature"] = temperature
    if top_p is not None:
        kwargs["top_p"] = top_p
    if top_k is not None:
        if int(top_k) > 0:
            kwargs["extra_body"]["top_k"] = int(top_k)
        else:
            kwargs["extra_body"].pop("top_k", None)
    if presence_penalty is not None:
        kwargs["presence_penalty"] = presence_penalty
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if logprobs is not None:
        kwargs["logprobs"] = logprobs
    model = ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        timeout=(
            float(source.get("timeout", DEFAULT_API_TIMEOUT_SECONDS))
            if timeout is None
            else timeout
        ),
        max_retries=max_retries,
        **kwargs,
    )
    agent_middleware = list(middleware) if middleware is not None else []
    if tools:
        total_limit = int(source.get("max_tool_calls", AGENT_TOOL_CALL_LIMIT))
        ex_limit = int(source.get("max_tcrop_ex_calls", TCROP_EX_TOOL_CALL_LIMIT))
        window = (
            int(source.get("recent_tcrop_a_images") or 0)
            if recent_tcrop_a_images is None
            else recent_tcrop_a_images
        )
        if not any(
            isinstance(m, FinalizeInspectionOnToolBudget) for m in agent_middleware
        ):
            agent_middleware.append(
                FinalizeInspectionOnToolBudget(
                    tool_names=[getattr(tool, "name", "") for tool in tools],
                    total_limit=total_limit,
                    per_tool_limits={"tcrop_ex": ex_limit},
                )
            )
        if window > 0 and any(
            getattr(tool, "name", "") == "tcrop_a" for tool in tools
        ):
            if not any(
                isinstance(m, RecentTcropAImagesMiddleware) for m in agent_middleware
            ):
                agent_middleware.append(RecentTcropAImagesMiddleware(window))
    return create_agent(
        model=model,
        tools=list(tools or []),
        system_prompt=SYSTEM_PROMPT,
        response_format=InspectionAnswer,
        middleware=agent_middleware,
    )


def run_langchain_agent(
    agent,
    images,
    prompt=USER_PROMPT,
    product_name=None,
    *,
    config: Mapping[str, Any] | None = None,
):
    """Invoke an agent with prompt and images, returning a validated answer.

    The invocation uses a fresh thread id and the recursion limit derived from
    the configured tool budget (``agent_recursion_limit``); ``config`` may
    override either key. If ``prompt`` contains the ``{product_name}``
    placeholder, it is formatted with ``product_name``; otherwise the prompt is
    used as-is.
    """
    if product_name and "{product_name}" in prompt:
        prompt = prompt.format(product_name=product_name)
    content = [{"type": USER_TEXT_CONTENT_TYPE, "text": prompt}]
    content.extend(
        {
            "type": USER_IMAGE_CONTENT_TYPE,
            "image_url": {"url": image_to_data_url(image)},
        }
        for image in images
    )
    invoke_config: dict[str, Any] = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "recursion_limit": agent_recursion_limit(),
    }
    if config:
        invoke_config.update(config)
    state = agent.invoke(
        {"messages": [{"role": "user", "content": content}]},
        config=invoke_config,
    )
    answer = state.get("structured_response")
    if answer is None:
        raise InvalidAgentOutputError(
            "LangChain agent did not return a structured_response"
        )
    try:
        return InspectionAnswer.model_validate(answer)
    except ValidationError as error:
        raise InvalidAgentOutputError(str(error)) from error
