"""LangChain-backed streaming chat model: the one place a vendor is named.

Satisfies `app.application.chat.ports.ChatModel`. Everything LangChain knows how
to do - provider resolution, tool binding, chunk accumulation - stops at this
file, so the agent graph above it never imports `langchain` and never learns
which company answered.
"""

import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages import ToolCall as LangChainToolCall
from langchain_core.runnables import Runnable
from loguru import logger
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter
from tenacity.wait import wait_base

from app.application.chat.models import ChatMessage, ModelChunk, TokenUsage, ToolCall
from app.application.chat.provider_errors import ProviderTimeoutError, is_auth_failure
from app.application.chat.tools.base import ToolSpec

_DEFAULT_RETRY_WAIT = wait_exponential_jitter(initial=1, max=8)
"""Module-level singleton so it isn't rebuilt on every call to the default."""


def _timed_out(error: BaseException) -> bool:
    """True when the call ran out of time, wherever the SDK wrapped it.

    OpenAI-compatible SDKs send through httpx and keep its timeout as the cause
    of their own error class, so the chain is walked rather than the top type.
    """
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, httpx.TimeoutException | TimeoutError):
            return True
        current = current.__cause__
    return False


def _to_langchain_message(message: ChatMessage) -> BaseMessage:
    """Translate one of our turns into the shape LangChain expects."""
    if message.role == "system":
        return SystemMessage(content=message.content)
    if message.role == "user":
        return HumanMessage(content=message.content)
    if message.role == "tool":
        # A tool result that cannot be paired back to its request is rejected by
        # every provider, so the id is not optional in practice.
        return ToolMessage(content=message.content, tool_call_id=message.tool_call_id or "")

    tool_calls: list[LangChainToolCall] = [
        LangChainToolCall(id=call.id, name=call.name, args=dict(call.arguments))
        for call in message.tool_calls
    ]
    return AIMessage(content=message.content, tool_calls=tool_calls)


def _to_langchain_tool(spec: ToolSpec) -> dict[str, Any]:
    """Translate a `ToolSpec` into the OpenAI-style dict `bind_tools` understands."""
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def build_chat_model(
    *,
    provider: str,
    model: str,
    api_key: str,
    max_tokens: int,
    request_timeout_seconds: float,
) -> BaseChatModel:
    """Build one provider chat model with this app's timeout and retry settings."""
    built = init_chat_model(
        f"{provider}:{model}",
        api_key=api_key,
        max_tokens=max_tokens,
        # Required, not defaulted: left out, the OpenAI client waits
        # 600 s, which is how a stalled provider held a slot for ten
        # minutes.
        timeout=request_timeout_seconds,
        # `LangChainChatModel.stream` owns retries. The client's own two would
        # run inside each of ours, so one call could wait nine timeouts.
        max_retries=0,
    )
    if not isinstance(built, BaseChatModel):
        # `init_chat_model` returns a late-bound configurable wrapper when
        # asked for one. We never ask, and callers rely on `bind_tools`, so
        # refuse loudly rather than fail per request.
        raise RuntimeError(f"Provider {provider!r} did not return a usable chat model")
    return built


class LangChainChatModel:
    """
    Streams tool-calling turns from any provider `init_chat_model` can resolve.

    One `BaseChatModel` is built per configured model name at startup: building
    one per request would re-create an HTTP client on every message. The provider
    is a plain string ("groq", "openai", "anthropic", ...), so changing vendor is
    an environment change rather than a code change.
    """

    def __init__(
        self,
        *,
        provider: str,
        models: Sequence[str],
        api_key: str,
        max_tokens: int,
        request_timeout_seconds: float,
        retry_attempts: int = 3,
        retry_wait: wait_base = _DEFAULT_RETRY_WAIT,
        wrap_model: Callable[[BaseChatModel], BaseChatModel] | None = None,
    ) -> None:
        if not models:
            raise ValueError("At least one model name must be configured")

        self._models: dict[str, BaseChatModel] = {}
        for name in models:
            built = build_chat_model(
                provider=provider,
                model=name,
                api_key=api_key,
                max_tokens=max_tokens,
                request_timeout_seconds=request_timeout_seconds,
            )
            # The wrap reads Flagsmith per call; `None` keeps the adapter vendor-free.
            self._models[name] = wrap_model(built) if wrap_model else built

        self._retry_attempts = retry_attempts
        self._retry_wait = retry_wait

        logger.info(f"Chat models ready via {provider!r}: {', '.join(self._models)}")

    async def stream(
        self,
        *,
        model: str,
        temperature: float,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        config: Any | None = None,
    ) -> AsyncIterator[ModelChunk]:
        """Yield text deltas as they arrive, then any tool calls the turn asked for."""
        runnable = self._runnable(model=model, temperature=temperature, tools=tools)
        payload = [_to_langchain_message(message) for message in messages]

        # Tool call arguments arrive split across many chunks - a provider will
        # happily send `{"que`, `ry": "wh`, `at"}` as three deltas - so nothing
        # can be parsed until the stream ends. `AIMessageChunk.__add__` is what
        # reassembles them; reading `.tool_calls` before the end sees fragments.
        accumulated: AIMessageChunk | None = None

        # A dropped connection or a 429/5xx before the first token is a
        # provider hiccup worth one silent retry; a failure after tokens have
        # already reached the caller is not retryable - the SSE stream is
        # already in flight, and replaying it would duplicate text the client
        # rendered. `started` gates the predicate on that boundary rather than
        # on exception type, which keeps this generic across whatever provider
        # `init_chat_model` resolved.
        started = False

        def _retryable(error: BaseException) -> bool:
            # A rejected key returns the same 401 on every attempt. Retrying
            # only spends the backoff before failing anyway.
            if is_auth_failure(str(error)):
                logger.error(f"Provider rejected our credentials for model {model}")
                return False
            return not started

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._retry_attempts),
                wait=self._retry_wait,
                retry=retry_if_exception(_retryable),
                reraise=True,
            ):
                with attempt:
                    accumulated = None
                    async for chunk in runnable.astream(payload, config=config):
                        if not isinstance(chunk, AIMessageChunk):
                            continue
                        accumulated = chunk if accumulated is None else accumulated + chunk

                        text = str(chunk.text)
                        if text:
                            started = True
                            # `model_construct` skips validation: this runs
                            # once per token, on data we just built ourselves.
                            yield ModelChunk.model_construct(text=text)
        except Exception as error:
            logger.warning(f"Chat stream failed for model {model}: {error}")
            if _timed_out(error):
                raise ProviderTimeoutError(f"Model {model} did not answer in time") from error
            raise RuntimeError(f"Completion provider failed: {error}") from error

        requested = self._tool_calls(accumulated)
        if requested:
            logger.debug(f"Model {model} asked for {len(requested)} tool call(s)")
            yield ModelChunk(tool_calls=requested)

        usage = self._usage(accumulated, model=model)
        if usage is not None:
            yield ModelChunk(usage=usage)

    @staticmethod
    def _usage(accumulated: AIMessageChunk | None, *, model: str) -> TokenUsage | None:
        """Read what the provider reported, if it reported anything at all.

        Absence has to stay absence: not every provider fills in
        `usage_metadata`, and a fabricated zero would look identical to "the
        model really used no tokens" downstream, in a cost report. Reading it
        is best-effort by design - a malformed dict here must not cost a reply
        that has already streamed successfully.
        """
        if accumulated is None:
            return None
        try:
            reported = accumulated.usage_metadata
            if reported is None:
                return None
            answered_by = accumulated.response_metadata.get("model_name")
            return TokenUsage(
                prompt_tokens=reported.get("input_tokens", 0),
                completion_tokens=reported.get("output_tokens", 0),
                model=str(answered_by) if answered_by else None,
            )
        except Exception as error:  # noqa: BLE001
            logger.debug(f"Could not read usage for model {model}: {error}")
            return None

    def _runnable(
        self,
        *,
        model: str,
        temperature: float,
        tools: Sequence[ToolSpec],
    ) -> Runnable[Any, BaseMessage]:
        chat_model = self._models.get(model)
        if chat_model is None:
            available = ", ".join(self._models) or "none"
            raise ValueError(f"Unknown model {model!r}. Configured models: {available}.")

        # Binding an empty tool list is not the same as binding none: some
        # providers reject `tools: []` outright.
        bound: Runnable[Any, BaseMessage] = (
            chat_model.bind_tools([_to_langchain_tool(spec) for spec in tools])
            if tools
            else chat_model
        )
        return bound.bind(temperature=temperature)

    @staticmethod
    def _tool_calls(accumulated: AIMessageChunk | None) -> tuple[ToolCall, ...]:
        """Read the reassembled calls off the finished turn, in our own shape."""
        if accumulated is None:
            return ()
        return tuple(
            ToolCall(
                # Some providers omit the id on a single-call turn, and a tool
                # result with no id to pair against is unusable downstream.
                id=call.get("id") or uuid.uuid4().hex,
                name=call["name"],
                arguments=dict(call.get("args") or {}),
            )
            for call in accumulated.tool_calls
        )

    async def aclose(self) -> None:
        """Nothing to release: `init_chat_model` clients own no long-lived socket."""
        return None
