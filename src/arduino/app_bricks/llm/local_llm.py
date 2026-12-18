# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable

import importlib
import time
from typing import Any, NoReturn, Self, cast

from arduino.app_bricks.cloud_llm import CloudLLM, CloudModelProvider, ReasoningEffort
from arduino.app_bricks.cloud_llm.cloud_llm import DEFAULT_MEMORY, ContextFullPolicy, ContextLengthExceededError, ToolLike
from arduino.app_bricks.cloud_llm.memory import MessagePersistence
from arduino.app_utils import Logger, brick
from arduino.app_internal.core import resolve_address, get_brick_config, get_brick_configured_model, load_model_list

from openai import OpenAI, APIConnectionError, APIError, BadRequestError
from collections.abc import Iterator, Sequence

# The local runners speak the OpenAI API. Its LangChain client and the resources of the OpenAI client, which both load
# on the first construction otherwise, are imported with the brick, so that a launcher preloading it holds them for every fork
for _module in ("arduino.app_bricks.cloud_llm.reasoning", "openai.resources"):
    importlib.import_module(_module)

logger = Logger("LargeLanguageModel")

# The local models runner lives in a sibling container that may still be starting up when the
# brick is constructed. Connection errors on the model listing are therefore retried before giving up.
LIST_MODELS_MAX_ATTEMPTS = 10
LIST_MODELS_RETRY_DELAY_S = 1.0

# llama.cpp server errors on multimodal requests: the model has no encoder for the input
# ("image input is not supported", "audio input is not supported"), or the encoder failed
# while processing it.
MEDIA_NOT_SUPPORTED = "input is not supported"
MEDIA_ENCODE_FAILURE = "failed to process mtmd chunk"

# llama.cpp server error type for a request longer than the context window. The error body
# carries the request tokens (n_prompt_tokens) and the context size (n_ctx).
CONTEXT_SIZE_EXCEEDED = "exceed_context_size_error"

# OpenAI error code for the same rejection, which the Genie runner answers with. The error
# body carries no sizes.
CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"

# Local runners don't check the API key, but the OpenAI clients require one.
_RUNNER_API_KEY = "api_key"

PREFILL_AFTER_TOOL = "I'll use the tool result and answer in the user's language."


def _requires_prefill_after_tool(model_id: str) -> bool:
    """Tells whether the models catalog flags a model with ``requires_prefill_after_tool``.

    Args:
        model_id (str): The catalog id of the model, with its runner prefix (e.g. "llamacpp:gemma-4-E2B_q4_0-it").

    Returns:
        bool: True if the catalog lists the model with the flag, False when the catalog or the model is missing.
    """
    models = load_model_list()
    entry = models.get(model_id) if models else None
    return bool(entry and entry.metadata.get("requires_prefill_after_tool"))


@brick
class LargeLanguageModel(CloudLLM):
    """A Brick for interacting with locally-based Large Language Models (LLMs).

    It provides a simplified, unified interface for chatting with models like Qwenm, LLama,
    Gemma. It supports both synchronous 'one-shot' responses and streaming output,
    with optional conversational memory.

    On the UNO Q the model runs on the CPU with one thread per core, the fastest setting as long as the
    rest of the app is light on the CPU. An app that keeps another CPU-heavy task busy while the model
    answers (for example object detection or video encoding on every camera frame) sets `LLAMA_ARG_THREADS`
    to `3` in the `variables` of the Brick in `app.yaml`: one core is left to that task, and the model
    answers faster than with four threads that share a core with it. The value applies to the whole
    llama.cpp runner, so an app with more than one Brick on a `llamacpp:` model sets it on each of them.
    """

    _logger = logger

    _CONTEXT_LENGTH_HINT = (
        "Send a shorter message, or make room in the memory with clear_memory()."
        " On a llamacpp: model, LLAMA_ARG_CTX_SIZE in the variables of the Brick in app.yaml sets a larger context window."
    )

    GENIE_MODEL = "genie"
    LLAMACPP_MODEL = "llamacpp"

    def __init__(
        self,
        system_prompt: str = "",
        temperature: float | None = 0.7,
        max_tokens: int = 512,
        timeout: int | None = None,
        tools: Sequence[ToolLike] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initializes the LargeLanguageModel brick with the specified provider and configuration.

        Args:
            model (str): The specific model name or identifier to use (e.g., "genie:qwen3_4b_instruct_2507").
                If not provided, model will be determined from app configuration or default brick configuration.
            system_prompt (str): A system-level instruction that defines the AI's persona
                and constraints (e.g., "You are a helpful assistant"). Defaults to empty.
            temperature (Optional[float]): The sampling temperature between 0.0 and 1.0.
                Higher values make output more random/creative; lower values make it more
                deterministic. Defaults to 0.7.
            max_tokens (int): The maximum number of tokens to generate in the response.
                Defaults to 512.
            timeout (Optional[int]): The maximum duration in seconds to wait for a response before
                timing out. Defaults to None.
            tools (Sequence[ToolLike]): BaseTool objects (from @tool or MCPClient.get_tools()) or plain
                callables (auto-wrapped into tools). Defaults to None.
            **kwargs: Additional arguments passed to the model constructor

        Raises:
            ValueError: If `api_key` is not provided (empty string).
        """

        host = "localhost"
        port = 0

        host = resolve_address(host)
        if not host:
            raise RuntimeError("Host address resolution failed for local LLM runner.")

        if model is None:
            logger.info("No model specified in constructor. Attempting to retrieve from app configuration or default brick configuration...")
            brick_config = get_brick_config(self.__class__)
            # app.yaml override first, then the brick default (model_by_boards or model)
            model = get_brick_configured_model(brick_config.get("id") if brick_config else None, brick_config=brick_config)
            logger.info(f"Using model: '{model}'.")
        else:
            logger.debug(f"Forcing use of model: '{model}'.")

        if "base_url" in kwargs:
            base_url = kwargs.pop("base_url")

            if base_url is None or base_url.strip() == "":
                raise ValueError("Empty or wrongly configured 'base_url'")

        if not model or not model.strip():
            raise ValueError("Model name must be provided either via constructor or configuration.")

        else:
            if model.startswith(self.GENIE_MODEL):
                port = 9001
                host = "genie-models-runner"
            elif model.startswith(self.LLAMACPP_MODEL):
                port = 9999
                host = "llamacpp-models-runner"
            else:
                raise ValueError(f"Unsupported local model type: {model}")

            base_url = f"http://{host}:{port}/v1"

        local_model_name = model
        if _requires_prefill_after_tool(local_model_name):
            kwargs.setdefault("prefill_after_tool", PREFILL_AFTER_TOOL)
        if model.startswith(self.GENIE_MODEL) or model.startswith(self.LLAMACPP_MODEL):
            model = model.split(":")[-1]  # Extract model name without provider prefix

        logger.info(f"Initializing brick with model '{model}' at {base_url}")

        # Force OpenAI provider for local LLMs to force ChatCompletion APIs
        plain_model_name = model
        model = f"{CloudModelProvider.OPENAI}:{model}"

        super().__init__(
            api_key=_RUNNER_API_KEY,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            timeout=timeout,
            tools=tools,
            base_url=base_url,
            max_tokens=max_tokens,
            **kwargs,
        )
        self._model_name = local_model_name
        self._runner_host = host
        self._runner_base_url = base_url

        available_models = self.list_models()
        if plain_model_name not in available_models:
            logger.error(
                f"Model '{plain_model_name}' not found among locally available models: {available_models}."
                + " Please download the model or configure it correctly."
            )

    def list_models(self) -> list[str]:
        """Returns a list of supported local model identifiers.

        Note: LargeLanguageModel supports an OpenAI-compatible API. This method queries the available models
        directly from the local server through the OpenAI client.

        Returns:
            List[str]: A list of supported model names (e.g., ["qwen2.5-7b"]).
        """
        # The LangChain OpenAI wrapper exposes no method to list models, so the underlying
        # OpenAI client is used directly here.
        for attempt in range(1, LIST_MODELS_MAX_ATTEMPTS + 1):
            try:
                # Retries are handled here (not by the OpenAI client) so the runner has time to come up.
                with OpenAI(base_url=self._runner_base_url, api_key=_RUNNER_API_KEY, max_retries=0) as openai_client:
                    models_response = openai_client.models.list()
                    return [model.id for model in models_response.data]
            except APIConnectionError as e:
                if attempt >= LIST_MODELS_MAX_ATTEMPTS:
                    logger.warning(f"Failed to list models after {attempt} attempts: {e}")
                    return []
                logger.debug(f"Models runner not reachable yet (attempt {attempt}/{LIST_MODELS_MAX_ATTEMPTS}): {e}. Retrying...")
                time.sleep(LIST_MODELS_RETRY_DELAY_S)
            except Exception as e:
                logger.warning(f"Failed to list models: {e}")
                return []
        return []

    def with_memory(
        self,
        max_messages: int = DEFAULT_MEMORY,
        persistence: bool | MessagePersistence | None = None,
        on_context_full: ContextFullPolicy = "drop_oldest",
    ) -> Self:
        """Enables conversational memory for this instance.

        Configures the Brick to retain a window of previous messages, allowing the
        AI to maintain context across multiple interactions. An optional persistence
        backend stores the history so it can resume across restarts.

        A turn enters the memory once the model has answered it. When a request does not
        fit in the context window of the model, the memory makes room as `on_context_full`
        says and the request is sent again; the new message is never cut. The persistence
        backend keeps the whole conversation either way.

        Args:
            max_messages (int): The maximum number of messages.
            persistence (bool | MessagePersistence | None): Optional persistence backend.
                `None`/`False` for in-memory only, `True` for a default
                `SQLMessagePersistence`, or any `MessagePersistence` instance for full
                control.
            on_context_full (ContextFullPolicy): What the memory does when a request does not
                fit in the context window. `"drop_oldest"` (default) drops the oldest whole
                turns, down to about half of the context window (half of the text of the memory
                on a `genie:` model, whose runner reports no sizes), so that the next turns fit as
                well; a warning is logged. `"raise"` keeps the memory and raises
                `ContextLengthExceededError`. A callable takes the messages of the memory window
                (oldest first, without the system prompt) and returns fewer messages to keep in
                their place, for example a summary of the oldest turns followed by the newest
                ones; the result must still be a valid conversation, starting with a user message.

        Returns:
            Self: The current instance, allowing for method chaining.

        Raises:
            ValueError: If `on_context_full` is neither `"drop_oldest"`, `"raise"` nor a callable.
        """
        return super().with_memory(max_messages=max_messages, persistence=persistence, on_context_full=on_context_full)

    def get_client(self) -> BaseChatModel | Runnable[LanguageModelInput, AIMessage]:
        """Returns the underlying LangChain model instance.

        This allows for advanced users to access the full capabilities of the model
        directly, such as calling `generate()` or `stream()` with custom message formats.

        Returns:
            BaseChatModel | Runnable[LanguageModelInput, AIMessage]: The LangChain chat model
                used internally, or the `Runnable` binding it to the registered tools.
        """
        return self._model

    @staticmethod
    def _is_model_load_failure(server_msg: str) -> bool:
        """Tells whether a server error message reports a failure while loading the model.

        Args:
            server_msg (str): The error message returned by the local models runner.

        Returns:
            bool: True if the runner failed to load the model.
        """
        return "failed to load" in (server_msg or "").lower()

    def _as_context_length_error(self, e: Exception) -> ContextLengthExceededError | None:
        """Tells whether the model rejected a request as longer than its context window.

        The llama.cpp runner answers such a request with its own error type and reports the
        tokens of the request and the size of the context window. The Genie runner answers
        it with the OpenAI error code and reports no sizes.

        Args:
            e (Exception): The error a request raised.

        Returns:
            ContextLengthExceededError | None: The error that stands for `e`, or None when `e` is another failure.
        """
        if not (isinstance(e, APIError) and (e.type == CONTEXT_SIZE_EXCEEDED or e.code == CONTEXT_LENGTH_EXCEEDED)):
            return super()._as_context_length_error(e)
        error_body: object = e.body
        body = cast(dict[str, object], error_body) if isinstance(error_body, dict) else {}
        prompt_tokens, context_size = body.get("n_prompt_tokens"), body.get("n_ctx")
        return self._context_length_error(
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            context_size=context_size if isinstance(context_size, int) else None,
        )

    def _handle_api_error(self, ilogger: Logger, e: Exception) -> NoReturn:
        """Handles OpenAI API errors by logging details and raising RuntimeError.

        Args:
            ilogger (Logger): The logger instance to use for logging errors.
            e: The exception to handle (BadRequestError or APIError)

        Raises:
            RuntimeError: Always raises with detailed error message and chained original exception
        """
        if isinstance(e, BadRequestError):
            error_msg = f"Bad request: {e.message if hasattr(e, 'message') else str(e)}"
            ilogger.error(error_msg)
            if hasattr(e, "response") and hasattr(e.response, "json"):
                try:
                    error_detail = e.response.json()
                    ilogger.error(f"Error details: {error_detail}")
                except Exception:
                    pass
            raise RuntimeError(error_msg) from e
        elif isinstance(e, APIError):
            server_msg = e.message if hasattr(e, "message") else str(e)
            # The stub types the body code as str, but runners send it as a JSON number
            if str(e.code) == "503":
                error_msg = f"Cannot load model due to a potential memory exhaustion on NPU sessions. message={server_msg}"
            elif self._is_model_load_failure(server_msg):
                ilogger.error(f"Model runner reported a load failure: status_code={e.code}, message={server_msg}")
                error_msg = (
                    f"Could not load model '{self._model_name}'."
                    f" This could be due to a potential memory exhaustion on NPU sessions or unsupported model type."
                    f" Please check the logs of the models runner '{getattr(self, '_runner_host', 'unknown')}' for details."
                )
            elif MEDIA_NOT_SUPPORTED in (server_msg or "").lower():
                error_msg = f"Model '{self._model_name}' does not accept this kind of input: {server_msg}"
            elif MEDIA_ENCODE_FAILURE in (server_msg or "").lower():
                error_msg = (
                    f"Model '{self._model_name}' could not encode the image or audio input."
                    f" This could be due to a memory exhaustion on NPU sessions while running the multimodal encoder."
                    f" Please check the logs of the models runner '{getattr(self, '_runner_host', 'unknown')}' for details."
                )
            else:
                error_msg = f"Error: status_code={e.code}, message={server_msg}"
            ilogger.error(error_msg)
            raise RuntimeError(error_msg) from e
        else:
            raise

    def init(self) -> None:
        """Initializes the internal chain for the LLM.

        This method can be called before any chat or streaming operations.
        Pre load the model to ensure it's ready for use. If the model is not responsive or misconfigured,
        this method will raise a RuntimeError.

        Raises:
            RuntimeError: If initialization fails due to misconfiguration or API errors.
        """
        try:
            # Canary call to force the model load and ensure the runner is responsive.
            self._base_model.invoke([HumanMessage(content="ping")], max_tokens=1)
        except (BadRequestError, APIError) as e:
            self._handle_api_error(logger, e)

    def chat(
        self,
        message: str,
        images: Sequence[str | bytes] | None = None,
        reasoning_effort: ReasoningEffort | str | int | None = None,
    ) -> str:
        """Sends a message to the AI and blocks until the complete response is received.

        This method automatically manages conversation history if memory is enabled.

        Args:
            message (str): The input text prompt from the user.
            images (Sequence[str | bytes] | None): Optional sequence of image file paths or raw bytes to include in the prompt.
                None (default) sends a text-only message.
            reasoning_effort (ReasoningEffort | str | int | None): Optional effort level or token budget,
                as in `CloudLLM.chat`. None (default) keeps the default behavior; support depends on the local runner.

        Returns:
            str: The complete text response generated by the AI.

        Raises:
            ContextLengthExceededError: If the request does not fit in the context window of the model.
            RuntimeError: If the internal chain is not initialized or if the API request fails.
            ValueError: If `reasoning_effort` is not a supported level or budget.
            TypeError: If `reasoning_effort` is not a ReasoningEffort, str, int, or None.
        """
        try:
            return self._strip_think(super()._chat_invoke(message=message, images=images, reasoning_effort=reasoning_effort))
        except (BadRequestError, APIError) as e:
            self._handle_api_error(logger, e)

    def chat_stream(self, message: str, images: Sequence[str | bytes] | None = None) -> Iterator[str]:
        """Sends a message to the AI and yields response tokens as they are generated.

        This allows for processing or displaying the response in real-time (streaming).
        The generation can be interrupted by calling `stop_stream()`.

        Args:
            message (str): The input text prompt from the user.
            images (Sequence[str | bytes] | None): Optional sequence of image file paths or raw bytes to include in the prompt.
                None (default) sends a text-only message.

        Yields:
            str: Chunks of text (tokens) from the AI response.

        Raises:
            ContextLengthExceededError: If the request does not fit in the context window of the model.
            RuntimeError: If the internal chain is not initialized or if the API request fails.
            AlreadyGenerating: If a streaming session is already active.
        """
        yield from self._filter_think(super().chat_stream(message=message, images=images))

    @staticmethod
    def _strip_think(message: str) -> str:
        """Removes a leading ``<think>...</think>`` block from a complete response.

        Args:
            message (str): The full response text.

        Returns:
            str: The answer after the thinking block, or the message unchanged when the tags are not closed.
        """
        if "<think>" in message and "</think>" in message:
            splitted_message = message.split("<think>")[1].split("</think>")
            if len(splitted_message) > 1:
                return splitted_message[1]  # Extract actual content
        return message

    @staticmethod
    def _filter_think(chunks: Iterator[str]) -> Iterator[str]:
        """Drops the ``<think>...</think>`` block from a streamed response.

        Args:
            chunks (Iterator[str]): The streamed text chunks.

        Yields:
            str: The chunks of the answer, without the thinking block.
        """
        in_thinking = False
        for chunk in chunks:
            if in_thinking:
                if "</think>" in chunk:
                    in_thinking = False
                    chunk = chunk.split("</think>")[-1]  # Take content after </think>
                    if chunk.strip() != "":
                        yield chunk
                continue

            if "<think>" in chunk:
                in_thinking = True
                continue  # Skip the <think> tag itself
            else:
                yield chunk

    def _handle_stream_error(self, e: Exception) -> None:
        if isinstance(e, (BadRequestError, APIError)):
            self._handle_api_error(logger, e)

        super()._handle_stream_error(e)

    def stop_stream(self) -> None:
        """Signals the active streaming generation to stop.

        This sets an internal flag that causes the `chat_stream` iterator to break
        early. It has no effect if no stream is currently running.
        """
        super().stop_stream()

    def clear_memory(self) -> None:
        """Clears the conversational memory history.

        Resets the stored context. This is useful for starting a new conversation
        topic without previous context interfering. Only applies if memory is enabled.
        """
        super().clear_memory()
