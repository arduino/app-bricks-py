# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

from dataclasses import dataclass
from typing import Any
from collections.abc import AsyncIterator, Iterator

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from .utils import logger

# Standard OpenAI Responses API streaming events that carry reasoning text.
# - ``response.reasoning_text.delta`` is emitted by models that expose the raw
#   chain-of-thought (e.g. gpt-oss and llama.cpp).
# - ``response.reasoning_summary_text.delta`` is emitted by OpenAI's proprietary
#   reasoning models, which only expose a summary of the reasoning.
_REASONING_DELTA_EVENTS = (
    "response.reasoning_text.delta",
    "response.reasoning_summary_text.delta",
)

_RETRY_WITH_PREFILL = "_retry_with_prefill_after_tool"


@dataclass
class _ResponsesStreamState:
    """Mutable cross-chunk state for Responses API streaming conversion.

    Carries the indices the langchain-openai converter threads through
    successive chunks, so a single conversion helper can be shared between the
    sync and async streaming loops.
    """

    schema: Any = None
    is_first_chunk: bool = True
    current_index: int = -1
    current_output_index: int = -1
    current_sub_index: int = -1
    has_reasoning: bool = False


class ChatOpenAIReasoning(ChatOpenAI):
    """A ``ChatOpenAI`` subclass that surfaces streamed reasoning tokens.

    The langchain-openai Responses API parser only recognizes OpenAI's
    ``response.reasoning_summary_text.delta`` events and silently drops the
    standard ``response.reasoning_text.delta`` events emitted by reasoning
    models such as gpt-oss and llama.cpp. As a result, reasoning tokens are lost
    when streaming through the stock client.

    This subclass intercepts both reasoning delta events during streaming and
    exposes their text via ``additional_kwargs['reasoning_content']`` on the
    yielded message chunks, mirroring the DeepSeek convention. All other events
    are delegated to the standard langchain-openai converter, so regular content
    and tool calls behave exactly as before.

    The reasoning block of a message assembled from a stream stays without its
    text, and llama.cpp rejects such a block when the message is sent back
    (``item['content'] is empty``). When a request is built, the text is put
    into the block.

    Some models on llama.cpp, such as Gemma 4, can end their turn right after a
    tool result without answering. With ``prefill_after_tool`` set, an answer to
    a tool result that has no text and no tool calls is requested once more,
    with that text as a closed reasoning block at the end of the conversation
    (llama.cpp ``continue_final_message``), so the model writes its answer after
    it. The synchronous ``invoke`` and ``stream`` paths do this, on Chat
    Completions and on the Responses API.

    When the Responses API is not in use (the default Chat Completions path) and
    ``prefill_after_tool`` is not set, this class behaves identically to ``ChatOpenAI``.
    """

    prefill_after_tool: str | None = None

    def _get_request_payload(
        self,
        input_: LanguageModelInput,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Builds the request payload: streamed reasoning goes inside its blocks, and a request sent again ends with the reasoning prefill.

        Args:
            input_ (LanguageModelInput): The conversation to send.
            stop (list[str] | None): Stop sequences.
            **kwargs: Request parameters. The internal retry keyword is consumed here and never sent.

        Returns:
            dict[str, Any]: The payload, with ``messages`` for Chat Completions or ``input`` for the Responses API.
        """
        retry_with_prefill = kwargs.pop(_RETRY_WITH_PREFILL, False)
        messages = [_with_streamed_reasoning(message) for message in self._convert_input(input_).to_messages()]
        payload: dict[str, Any] = super()._get_request_payload(messages, stop=stop, **kwargs)
        if not retry_with_prefill:
            return payload
        if "messages" in payload:
            payload["messages"] = [*payload["messages"], {"role": "assistant", "content": "", "reasoning_content": self.prefill_after_tool}]
        else:
            prefill = {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": self.prefill_after_tool}]}
            payload["input"] = [*payload["input"], prefill]
        payload["extra_body"] = {**(payload.get("extra_body") or {}), "continue_final_message": "content", "add_generation_prompt": False}
        return payload

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Generates the answer, sending the request again with the reasoning prefill when the answer to a tool result is empty.

        Args:
            messages (list[BaseMessage]): The conversation.
            stop (list[str] | None): Stop sequences.
            run_manager (CallbackManagerForLLMRun | None): The callback manager of the run.
            **kwargs: Request parameters.

        Returns:
            ChatResult: The answer, or the answer to the request sent again.
        """
        result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        if not self._can_retry_with_prefill(messages) or _has_answer(result.generations[0].message):
            return result
        logger.debug("Empty answer to a tool result, sending the request again with the reasoning prefill.")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs, **{_RETRY_WITH_PREFILL: True})

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Streams the answer, sending the request again with the reasoning prefill when the answer to a tool result is empty.

        While the answer to a tool result is still undecided, chunks without answer text or tool call are
        held back; reasoning chunks pass at once. The held chunks are released with the first chunk that
        carries answer text or a tool call, and dropped when the stream ends without one.

        Args:
            messages (list[BaseMessage]): The conversation.
            stop (list[str] | None): Stop sequences.
            run_manager (CallbackManagerForLLMRun | None): The callback manager of the run.
            **kwargs: Request parameters.

        Yields:
            ChatGenerationChunk: The chunks of the answer, or of the answer to the request sent again.
        """
        if not self._can_retry_with_prefill(messages):
            yield from self._stream_once(messages, stop, run_manager, **kwargs)
            return

        held: list[ChatGenerationChunk] = []
        answering = False
        for chunk in self._stream_once(messages, stop, run_manager, **kwargs):
            if answering or "reasoning_content" in chunk.message.additional_kwargs:
                yield chunk
            elif _has_answer(chunk.message):
                answering = True
                yield from held
                yield chunk
            else:
                held.append(chunk)

        if not answering:
            logger.debug("Empty answer to a tool result, streaming the request again with the reasoning prefill.")
            yield from self._stream_once(messages, stop, run_manager, **kwargs, **{_RETRY_WITH_PREFILL: True})

    def _stream_once(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None,
        run_manager: CallbackManagerForLLMRun | None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Streams one request, through our reasoning-aware Responses streaming when applicable."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            yield from self._stream_responses(messages, stop, run_manager, **kwargs)
        else:
            yield from super()._stream(messages, stop, run_manager, **kwargs)

    def _can_retry_with_prefill(self, messages: list[BaseMessage]) -> bool:
        """Tells whether an empty answer to these messages is requested again with the reasoning prefill."""
        return bool(self.prefill_after_tool) and bool(messages) and isinstance(messages[-1], ToolMessage)

    def _stream_responses(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream Responses API output, surfacing reasoning delta events.

        This mirrors ``BaseChatOpenAI._stream_responses`` but adds handling for
        the reasoning delta events, which are otherwise ignored by the
        langchain-openai converter. The per-event conversion is shared with the
        async variant via ``_convert_responses_stream_chunk``.
        """
        import openai

        # Stock langchain-openai drops response.reasoning_text.delta, so this mirror uses its private helpers.
        from langchain_openai.chat_models import base as _oai_base

        self._ensure_sync_client_available()
        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)

        try:
            if self.include_response_headers:
                raw_context_manager = self.root_client.with_raw_response.responses.create(**payload)
                context_manager = raw_context_manager.parse()
                headers = {"headers": dict(raw_context_manager.headers)}
            else:
                context_manager = self.root_client.responses.create(**payload)
                headers = {}
            state = _ResponsesStreamState(schema=kwargs.get("response_format"))

            with context_manager as response:
                for chunk in response:
                    generation_chunk = self._convert_responses_stream_chunk(chunk, state, headers)
                    if generation_chunk is None:
                        continue
                    if run_manager:
                        run_manager.on_llm_new_token(generation_chunk.text, chunk=generation_chunk)
                    yield generation_chunk
        except openai.BadRequestError as e:
            _oai_base._handle_openai_bad_request(e)  # pyright: ignore[reportPrivateUsage]
        except openai.APIError as e:
            _oai_base._handle_openai_api_error(e)  # pyright: ignore[reportPrivateUsage]

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        """Route to our reasoning-aware async Responses streaming when applicable."""
        if self._use_responses_api({**kwargs, **self.model_kwargs}):
            async for chunk in self._astream_responses(*args, **kwargs):
                yield chunk
        else:
            async for chunk in super()._astream(*args, **kwargs):
                yield chunk

    async def _astream_responses(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Async counterpart of ``_stream_responses``, surfacing reasoning deltas."""
        import openai
        from langchain_openai.chat_models import base as _oai_base

        kwargs["stream"] = True
        payload = self._get_request_payload(messages, stop=stop, **kwargs)

        try:
            if self.include_response_headers:
                raw_context_manager = await self.root_async_client.with_raw_response.responses.create(**payload)
                context_manager = raw_context_manager.parse()
                headers = {"headers": dict(raw_context_manager.headers)}
            else:
                context_manager = await self.root_async_client.responses.create(**payload)
                headers = {}
            state = _ResponsesStreamState(schema=kwargs.get("response_format"))

            async with context_manager as response:
                async for chunk in response:
                    generation_chunk = self._convert_responses_stream_chunk(chunk, state, headers)
                    if generation_chunk is None:
                        continue
                    if run_manager:
                        await run_manager.on_llm_new_token(generation_chunk.text, chunk=generation_chunk)
                    yield generation_chunk
        except openai.BadRequestError as e:
            _oai_base._handle_openai_bad_request(e)  # pyright: ignore[reportPrivateUsage]
        except openai.APIError as e:
            _oai_base._handle_openai_api_error(e)  # pyright: ignore[reportPrivateUsage]

    def _convert_responses_stream_chunk(
        self,
        chunk: Any,  # noqa: ANN401
        state: _ResponsesStreamState,
        headers: dict[str, Any],
    ) -> ChatGenerationChunk | None:
        """Convert one raw Responses API event into a ``ChatGenerationChunk``.

        Reasoning delta events are surfaced via
        ``additional_kwargs['reasoning_content']``; every other event is
        delegated to the stock langchain-openai converter. Returns ``None`` when
        the event yields no chunk (and should be skipped). ``state`` is mutated
        in place to thread the converter's cross-chunk indices.
        """
        from langchain_openai.chat_models import base as _oai_base

        if getattr(chunk, "type", None) in _REASONING_DELTA_EVENTS:
            delta = getattr(chunk, "delta", "") or ""
            if not delta:
                return None
            state.is_first_chunk = False
            return ChatGenerationChunk(message=AIMessageChunk(content="", additional_kwargs={"reasoning_content": delta}))

        metadata = headers if state.is_first_chunk else {}
        (
            state.current_index,
            state.current_output_index,
            state.current_sub_index,
            generation_chunk,
        ) = _oai_base._convert_responses_chunk_to_generation_chunk(  # pyright: ignore[reportPrivateUsage]
            chunk,
            state.current_index,
            state.current_output_index,
            state.current_sub_index,
            schema=state.schema,
            metadata=metadata,
            has_reasoning=state.has_reasoning,
            output_version=self.output_version,
        )
        if generation_chunk:
            state.is_first_chunk = False
            if "reasoning" in generation_chunk.message.additional_kwargs:
                state.has_reasoning = True
        return generation_chunk


def _with_streamed_reasoning(message: BaseMessage) -> BaseMessage:
    """Puts the reasoning text a message collected while streaming into its empty reasoning block.

    Args:
        message (BaseMessage): A message of the conversation.

    Returns:
        BaseMessage: The message itself when it has no reasoning block with an empty ``content``. Otherwise a
            copy where the first such block holds the text of ``additional_kwargs['reasoning_content']`` and the
            others are removed; all of them are removed when the message has no reasoning text.
    """
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message
    text = message.additional_kwargs.get("reasoning_content")
    content: list[str | dict[str, Any]] = []
    for block in message.content:
        if isinstance(block, dict) and block.get("type") == "reasoning" and block.get("content") == []:
            if not text:
                continue
            block = {**block, "content": [{"type": "reasoning_text", "text": text}]}
            text = None
        content.append(block)
    return message if content == message.content else message.model_copy(update={"content": content})


def _has_answer(message: BaseMessage) -> bool:
    """Tells whether a message, or a streamed chunk of one, carries answer text or a tool call.

    Args:
        message (BaseMessage): The message or chunk.

    Returns:
        bool: True if it has text other than whitespace, a tool call (one with malformed arguments included)
            or a fragment of one.
    """
    if isinstance(message, AIMessageChunk) and message.tool_call_chunks:
        return True
    if isinstance(message, AIMessage) and (message.tool_calls or message.invalid_tool_calls):
        return True
    return bool(message.text.strip())
