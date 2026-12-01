# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for the CloudLLM chat/stream orchestration.

The underlying LangChain chat model is replaced with a scripted fake, so these
tests exercise the brick's own logic (provider routing, the tool-call loop,
streaming, multimodal input and error handling) without any network access or
provider SDK behavior. The fake is the single mock seam: it implements just the
slice of the BaseChatModel surface the brick relies on (`invoke`, `stream`,
`bind_tools`).
"""

import base64
import inspect
from types import SimpleNamespace

import pytest
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

import arduino.app_bricks.cloud_llm.cloud_llm as cloud_llm_module
from arduino.app_bricks.cloud_llm import CloudLLM, CloudModel, ContextLengthExceededError, tool
from arduino.app_bricks.cloud_llm.cloud_llm import AlreadyGenerating, model_factory


# --- Fakes & helpers ---------------------------------------------------------


class FakeChatModel:
    """Scriptable stand-in for a LangChain BaseChatModel."""

    def __init__(self):
        self._invoke_queue: list = []
        self._stream_queue: list = []
        self.invoke_inputs: list = []
        self.stream_inputs: list = []
        self.bound_tools = None

    def queue_invoke(self, *messages):
        """Script the responses returned by successive `invoke` calls."""
        self._invoke_queue.extend(messages)
        return self

    def queue_stream(self, *chunk_batches):
        """Script the chunk batches yielded by successive `stream` calls."""
        self._stream_queue.extend(chunk_batches)
        return self

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, input, config=None):
        self.invoke_inputs.append(input)
        return self._invoke_queue.pop(0)

    def stream(self, input, config=None):
        self.stream_inputs.append(list(input))
        yield from self._stream_queue.pop(0)


def _text_chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(content=text, tool_calls=[])


def _chunk(content) -> SimpleNamespace:
    """A streamed chunk carrying `content` verbatim (a string or a list of content blocks)."""
    return SimpleNamespace(content=content, tool_calls=[])


# The `content` shapes real providers emit while streaming. Anything but a bare string
# must be flattened to answer text before `chat_stream` yields it.
CONTENT_SHAPES = [
    pytest.param(lambda text: text, id="string"),
    pytest.param(lambda text: [{"type": "text", "text": text, "index": 0}], id="gemini-blocks"),
    pytest.param(lambda text: [{"type": "text", "text": text}], id="anthropic-blocks"),
    pytest.param(lambda text: [{"type": "text", "text": text, "annotations": [], "index": 0}], id="openai-responses-blocks"),
    pytest.param(lambda text: [text], id="bare-string-blocks"),
    pytest.param(lambda text: [{"type": "text", "text": text[:1], "index": 0}, {"type": "text", "text": text[1:], "index": 1}], id="split-blocks"),
]


def _assert_plain_text(chunks: list) -> None:
    """Fails when any yielded chunk is not a bare `str` (e.g. a raw block list/dict)."""
    assert all(type(c) is str for c in chunks), f"chat_stream must yield plain strings, got {chunks!r}"


def _tool_chunk(name: str, args: dict, call_id: str) -> SimpleNamespace:
    return SimpleNamespace(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def _tool_call_delta(name: str = None, args: str = "", call_id: str = None, index: int = 0) -> AIMessageChunk:
    """One streamed tool-call delta, as providers emit them: the arguments JSON arrives in fragments."""
    return AIMessageChunk(
        content="",
        tool_call_chunks=[{"name": name, "args": args, "id": call_id, "index": index, "type": "tool_call_chunk"}],
    )


def _tool_message(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@pytest.fixture
def fake_model():
    return FakeChatModel()


@pytest.fixture
def make_llm(fake_model, monkeypatch):
    """Build a real CloudLLM whose underlying model is the scripted fake."""

    def _make(**kwargs):
        monkeypatch.setattr(cloud_llm_module, "model_factory", lambda *a, **k: fake_model)
        kwargs.setdefault("api_key", "test-key")
        kwargs.setdefault("model", "openai:gpt-test")
        return CloudLLM(**kwargs)

    return _make


# --- model_factory routing ---------------------------------------------------


@pytest.mark.parametrize(
    "model_name, provider_path, expected_model",
    [
        (CloudModel.ANTHROPIC_CLAUDE, "langchain_anthropic.ChatAnthropic", str(CloudModel.ANTHROPIC_CLAUDE)),
        ("anthropic:claude-x", "langchain_anthropic.ChatAnthropic", "claude-x"),
        (CloudModel.OPENAI_GPT, "arduino.app_bricks.cloud_llm.reasoning.ChatOpenAIReasoning", str(CloudModel.OPENAI_GPT)),
        ("openai:gpt-x", "arduino.app_bricks.cloud_llm.reasoning.ChatOpenAIReasoning", "gpt-x"),
        (CloudModel.GOOGLE_GEMINI, "langchain_google_genai.ChatGoogleGenerativeAI", str(CloudModel.GOOGLE_GEMINI)),
        ("google:gemini-x", "langchain_google_genai.ChatGoogleGenerativeAI", "gemini-x"),
    ],
)
def test_model_factory_routes_to_provider(monkeypatch, model_name, provider_path, expected_model):
    captured = {}

    def fake_ctor(**kwargs):
        captured.update(kwargs)
        return "CHAT_MODEL"

    monkeypatch.setattr(provider_path, fake_ctor)

    result = model_factory(model_name, api_key="k", temperature=0.1)

    assert result == "CHAT_MODEL"
    # ChatAnthropic declares its model field under the `model_name` alias
    assert captured.get("model", captured.get("model_name")) == expected_model
    assert captured["api_key"] == "k"


def test_model_factory_defaults_to_openai_when_base_url_and_no_prefix(monkeypatch):
    captured = {}

    def fake_ctor(model, **kwargs):
        captured["model"] = model
        captured["kwargs"] = kwargs
        return "OAI"

    monkeypatch.setattr("arduino.app_bricks.cloud_llm.reasoning.ChatOpenAIReasoning", fake_ctor)

    result = model_factory("local-model", base_url="http://localhost:1234", api_key="k")

    assert result == "OAI"
    assert captured["model"] == "local-model"
    assert captured["kwargs"]["base_url"] == "http://localhost:1234"


def test_model_factory_rejects_unknown_model_without_prefix():
    with pytest.raises(ValueError, match="Model not supported"):
        model_factory("mystery-model", api_key="k")


# --- construction ------------------------------------------------------------


def test_init_omits_temperature_when_none(monkeypatch):
    # The default temperature is None and must NOT be forwarded to the provider, so
    # each SDK uses its own default (and models that deprecated/rejected the field are
    # not sent it, e.g. Anthropic Sonnet 5+ or Gemini which rejects a None temperature).
    captured = {}

    def fake_factory(model, **kwargs):
        captured.update(kwargs)
        return FakeChatModel()

    monkeypatch.setattr(cloud_llm_module, "model_factory", fake_factory)

    CloudLLM(api_key="k", model="openai:gpt-x")

    assert "temperature" not in captured


def test_init_forwards_temperature_when_set(monkeypatch):
    captured = {}

    def fake_factory(model, **kwargs):
        captured.update(kwargs)
        return FakeChatModel()

    monkeypatch.setattr(cloud_llm_module, "model_factory", fake_factory)

    CloudLLM(api_key="k", model="openai:gpt-x", temperature=0.2)

    assert captured["temperature"] == 0.2


def test_init_forwards_temperature_zero(monkeypatch):
    # 0.0 is falsy but is a deliberate choice (greedy decoding, the VLM brick default):
    # the forwarding check must be `is not None`, never truthiness, or 0.0 would be
    # silently dropped and the provider default (e.g. llama-server's 0.8) would win.
    captured = {}

    def fake_factory(model, **kwargs):
        captured.update(kwargs)
        return FakeChatModel()

    monkeypatch.setattr(cloud_llm_module, "model_factory", fake_factory)

    CloudLLM(api_key="k", model="openai:gpt-x", temperature=0.0)

    assert captured["temperature"] == 0.0


def test_init_does_not_forward_reasoning_effort_to_base_model(monkeypatch):
    # reasoning_effort must NEVER be forwarded to the base model: on OpenAI it is sent as a
    # raw chat-completions field and breaks tool calling. It is stored as a default instead.
    captured = {}

    def fake_factory(model, **kwargs):
        captured.update(kwargs)
        return FakeChatModel()

    monkeypatch.setattr(cloud_llm_module, "model_factory", fake_factory)

    llm = CloudLLM(api_key="k", model="openai:gpt-x", reasoning_effort="medium")

    assert "reasoning_effort" not in captured
    assert llm._reasoning_effort_default == "medium"


def test_chat_uses_constructor_reasoning_effort_default(make_llm, monkeypatch):
    # A default effort configured on the brick routes chat() through the reasoning model.
    llm = make_llm(reasoning_effort="low")
    used = {}
    reasoning_fake = FakeChatModel().queue_invoke(AIMessage(content="ok"))

    def fake_get(effort):
        used["effort"] = effort
        return reasoning_fake

    monkeypatch.setattr(llm, "_get_reasoning_model", fake_get)

    assert llm.chat("hi") == "ok"
    assert used["effort"] == "low"


def test_chat_per_call_reasoning_effort_overrides_default(make_llm, monkeypatch):
    llm = make_llm(reasoning_effort="low")
    used = {}
    reasoning_fake = FakeChatModel().queue_invoke(AIMessage(content="ok"))

    def fake_get(effort):
        used["effort"] = effort
        return reasoning_fake

    monkeypatch.setattr(llm, "_get_reasoning_model", fake_get)

    llm.chat("hi", reasoning_effort="high")

    assert used["effort"] == "high"


def test_chat_without_reasoning_effort_default_uses_base_model(make_llm, fake_model):
    # No default and no per-call effort -> base model is used and nothing is added.
    llm = make_llm()
    fake_model.queue_invoke(AIMessage(content="base"))

    assert llm.chat("hi") == "base"


def test_init_openai_with_tools_stays_on_chat_completions():
    # Binding tools must NOT move the model to the Responses API: local runners (genie,
    # llama.cpp) only serve /v1/chat/completions and answer 404 on /v1/responses.
    @tool
    def get_weather(location: str) -> str:
        """Get the weather."""
        return "sunny"

    llm = CloudLLM(model=f"openai:{CloudModel.OPENAI_GPT}", api_key="x", tools=[get_weather])

    inner = getattr(llm._model, "bound", llm._model)
    assert inner._use_responses_api({}) is False
    assert inner.use_responses_api is None
    assert inner.output_version != "responses/v1"


def test_init_openai_without_tools_uses_chat_completions():
    # Without tools the base model is left on the default (chat completions) path.
    llm = CloudLLM(model=f"openai:{CloudModel.OPENAI_GPT}", api_key="x")

    assert llm._model._use_responses_api({}) is False


def test_init_with_tools_keeps_the_base_model_unbound_for_the_reasoning_flow():
    # `_get_reasoning_model` derives its client from `_base_model`, so that reference must
    # stay the plain, unbound model even when tools are bound to `_model`.
    @tool
    def get_weather(location: str) -> str:
        """Get the weather."""
        return "sunny"

    llm = CloudLLM(model=f"openai:{CloudModel.OPENAI_GPT}", api_key="x", tools=[get_weather])

    assert llm._base_model is not llm._model
    assert getattr(llm._base_model, "bound", None) is None
    assert llm._base_model._use_responses_api({}) is False


def test_reasoning_model_uses_responses_api_with_tools_bound():
    # Reasoning still needs the Responses API, and the reasoning client binds the tools itself.
    @tool
    def get_weather(location: str) -> str:
        """Get the weather."""
        return "sunny"

    llm = CloudLLM(model=f"openai:{CloudModel.OPENAI_GPT}", api_key="x", tools=[get_weather])

    reasoning_model = llm._get_reasoning_model("high")

    inner = getattr(reasoning_model, "bound", reasoning_model)
    assert inner._use_responses_api({}) is True
    assert getattr(reasoning_model, "bound", None) is not None, "tools must be bound to the reasoning client"


@pytest.mark.parametrize("model", ["openai:gpt-x", "anthropic:claude-x", "google:gemini-x"])
def test_init_requires_api_key_for_provider_prefixed_models(model):
    with pytest.raises(ValueError, match="API key is required"):
        CloudLLM(api_key="", model=model)


@pytest.mark.parametrize("model", list(CloudModel))
def test_init_requires_api_key_for_cloud_model_constants(model):
    with pytest.raises(ValueError, match="API key is required"):
        CloudLLM(api_key="", model=model)


def test_init_allows_empty_key_for_unprefixed_model(make_llm, fake_model):
    # Unprefixed identifiers (e.g. local/ollama-style) do not require a key.
    llm = make_llm(api_key="", model="local-model")
    assert llm.get_client() is fake_model


def test_init_binds_tools_to_model(make_llm, fake_model):
    @tool
    def ping() -> str:
        """Ping."""
        return "pong"

    make_llm(tools=[ping])
    assert fake_model.bound_tools == [ping]


# --- chat (blocking) ---------------------------------------------------------


def test_chat_returns_text_response(make_llm, fake_model):
    fake_model.queue_invoke(AIMessage(content="Hello there."))
    llm = make_llm()
    assert llm.chat("hi") == "Hello there."


def test_chat_normalizes_block_content_to_text(make_llm, fake_model):
    fake_model.queue_invoke(AIMessage(content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]))
    llm = make_llm()
    assert llm.chat("hi") == "ab"


def test_chat_runs_tool_calls_then_returns_final_answer(make_llm, fake_model):
    seen = []

    @tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        seen.append(city)
        return f"sunny in {city}"

    fake_model.queue_invoke(
        _tool_message("get_weather", {"city": "Turin"}, "call-1"),
        AIMessage(content="It's sunny in Turin."),
    )
    llm = make_llm(tools=[get_weather])

    assert llm.chat("weather in Turin?") == "It's sunny in Turin."
    assert seen == ["Turin"]


# The tool exchange (the assistant message holding the tool calls plus the tool results)
# must stay in the conversation history. Collapsing it into the final answer rewrites past
# turns, and local runners that keep session state diff the next request against what they
# already processed: the genie runner answers `400 No new messages to process` on the turn
# that follows a tool call.


def test_chat_records_the_tool_exchange_in_history(make_llm, fake_model):
    @tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        return f"sunny in {city}"

    fake_model.queue_invoke(
        _tool_message("get_weather", {"city": "Turin"}, "call-1"),
        AIMessage(content="It's sunny in Turin."),
    )
    llm = make_llm(tools=[get_weather])

    llm.chat("weather in Turin?")

    history = llm._history.get_messages()
    assert [type(m).__name__ for m in history] == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert [tc["id"] for tc in history[1].tool_calls] == ["call-1"]
    assert history[2].tool_call_id == "call-1"
    assert history[2].content == "sunny in Turin"
    assert history[3].content == "It's sunny in Turin."


def test_chat_next_turn_resends_the_recorded_tool_exchange(make_llm, fake_model):
    @tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        return f"sunny in {city}"

    fake_model.queue_invoke(
        _tool_message("get_weather", {"city": "Turin"}, "call-1"),
        AIMessage(content="It's sunny in Turin."),
        AIMessage(content="You're welcome."),
    )
    llm = make_llm(tools=[get_weather])

    llm.chat("weather in Turin?")
    llm.chat("thanks")

    sent = fake_model.invoke_inputs[-1]
    assert [type(m).__name__ for m in sent] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
        "AIMessage",
        "HumanMessage",
    ]


def test_chat_keeps_anthropic_thinking_within_the_turn_but_not_in_history(make_llm, fake_model):
    # Anthropic needs the thinking block back while the tool loop of its turn runs, but binds
    # it to the conversation: once the memory window moves it would be rejected on replay.
    @tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        return f"sunny in {city}"

    thinking = {"type": "thinking", "thinking": "", "signature": "sig-1"}
    tool_use = {"type": "tool_use", "id": "call-1", "name": "get_weather", "input": {"city": "Turin"}}
    fake_model.queue_invoke(
        AIMessage(
            content=[thinking, tool_use],
            tool_calls=[{"name": "get_weather", "args": {"city": "Turin"}, "id": "call-1", "type": "tool_call"}],
            response_metadata={"model_provider": "anthropic"},
        ),
        AIMessage(content=[thinking, {"type": "text", "text": "It's sunny in Turin."}], response_metadata={"model_provider": "anthropic"}),
        AIMessage(content="You're welcome."),
    )
    llm = make_llm(tools=[get_weather])

    assert llm.chat("weather in Turin?") == "It's sunny in Turin."
    llm.chat("thanks")

    # Same turn: the tool-call message goes back with its thinking block.
    assert fake_model.invoke_inputs[1][1].content == [thinking, tool_use]
    # Next turn: the history replays both assistant messages without it.
    next_turn = fake_model.invoke_inputs[2]
    assert next_turn[1].content == [tool_use]
    assert [tc["id"] for tc in next_turn[1].tool_calls] == ["call-1"]
    assert next_turn[3].content == [{"type": "text", "text": "It's sunny in Turin."}]


def test_chat_raises_when_tool_loop_limit_exceeded(make_llm, fake_model):
    @tool
    def loop_tool(x: int) -> str:
        """A tool that never lets the model settle."""
        return "again"

    fake_model.queue_invoke(*[_tool_message("loop_tool", {"x": 1}, f"c{i}") for i in range(5)])
    llm = make_llm(tools=[loop_tool], max_tool_loops=2)

    with pytest.raises(RuntimeError, match="Too many consecutive tool-call loops"):
        llm.chat("go")


def test_chat_raises_on_empty_response(make_llm, fake_model):
    fake_model.queue_invoke(None)
    llm = make_llm()

    with pytest.raises(RuntimeError, match="Received empty response"):
        llm.chat("hi")


def test_chat_with_images_sends_multimodal_message_image_first(make_llm, fake_model):
    # The image parts must precede the text part: content parts are rendered in
    # order by the chat template, and vision models are trained on image-first
    # prompts. Text-first makes small local VLMs (e.g. SmolVLM2 on llama.cpp)
    # ignore the instruction and fall back to generic image captioning.
    fake_model.queue_invoke(AIMessage(content="ok"))
    llm = make_llm()

    llm.chat("describe", images=[b"\x00\x01"])

    human = fake_model.invoke_inputs[-1][-1]
    assert isinstance(human, HumanMessage)
    assert human.content[0]["type"] == "image_url"
    assert human.content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert human.content[1] == {"type": "text", "text": "describe"}


def test_chat_with_multiple_images_keeps_all_images_before_the_text(make_llm, fake_model):
    fake_model.queue_invoke(AIMessage(content="ok"))
    llm = make_llm()

    llm.chat("compare", images=[b"\x00", b"\x01", b"\x02"])

    human = fake_model.invoke_inputs[-1][-1]
    assert [part["type"] for part in human.content] == ["image_url", "image_url", "image_url", "text"]
    assert human.content[-1] == {"type": "text", "text": "compare"}


# --- chat_stream -------------------------------------------------------------


def test_chat_stream_yields_tokens_and_records_history(make_llm, fake_model):
    fake_model.queue_stream([_text_chunk("Hel"), _text_chunk("lo")])
    llm = make_llm()

    assert list(llm.chat_stream("hi")) == ["Hel", "lo"]

    history = llm._history.get_messages()
    assert isinstance(history[-1], AIMessage)
    assert history[-1].content == "Hello"


def test_chat_stream_stops_when_requested(make_llm, fake_model):
    fake_model.queue_stream([_text_chunk("a"), _text_chunk("b"), _text_chunk("c")])
    llm = make_llm()

    gen = llm.chat_stream("hi")
    assert next(gen) == "a"
    llm.stop_stream()
    assert list(gen) == []


def test_chat_stream_rejects_concurrent_generation(make_llm, fake_model):
    fake_model.queue_stream([_text_chunk("a"), _text_chunk("b")])
    llm = make_llm()

    gen = llm.chat_stream("hi")
    next(gen)  # begin streaming, marking a generation in progress

    with pytest.raises(AlreadyGenerating):
        list(llm.chat_stream("again"))


def test_chat_stream_processes_tool_calls(make_llm, fake_model):
    seen = []

    @tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        seen.append(city)
        return f"sunny in {city}"

    fake_model.queue_stream(
        [_tool_chunk("get_weather", {"city": "Rome"}, "c1")],
        [_text_chunk("Rome is sunny.")],
    )
    llm = make_llm(tools=[get_weather])

    assert "".join(llm.chat_stream("weather in Rome?")) == "Rome is sunny."
    assert seen == ["Rome"]


# --- chat_stream contract: streamed tool calls must be reassembled -------------
#
# A streamed tool call arrives as several deltas: the first carries the name and an
# empty arguments string, the following ones carry fragments of the arguments JSON.
# Reading `tool_calls` off a single delta yields partially parsed args (`{}` for the
# first one), so the chunks must be merged before the tool is dispatched.


def test_chat_stream_assembles_tool_call_arguments_split_across_chunks(make_llm, fake_model):
    seen = []

    @tool
    def get_current_weather(location: str) -> str:
        """Return the weather for a location."""
        seen.append(location)
        return f"sunny in {location}"

    fake_model.queue_stream(
        [
            _tool_call_delta(name="get_current_weather", args="", call_id="c1"),
            _tool_call_delta(args='{"loca'),
            _tool_call_delta(args='tion": "Rome"}'),
        ],
        [_text_chunk("Rome is sunny.")],
    )
    llm = make_llm(tools=[get_current_weather])

    assert "".join(llm.chat_stream("weather in Rome?")) == "Rome is sunny."
    assert seen == ["Rome"], "each delta must not be dispatched as a tool call of its own"


def test_chat_stream_assembles_parallel_tool_calls_by_index(make_llm, fake_model):
    seen = []

    @tool
    def get_current_weather(location: str) -> str:
        """Return the weather for a location."""
        seen.append(location)
        return f"sunny in {location}"

    fake_model.queue_stream(
        [
            _tool_call_delta(name="get_current_weather", args="", call_id="c1", index=0),
            _tool_call_delta(name="get_current_weather", args="", call_id="c2", index=1),
            _tool_call_delta(args='{"location": "Rome"}', index=0),
            _tool_call_delta(args='{"location": "Turin"}', index=1),
        ],
        [_text_chunk("Both are sunny.")],
    )
    llm = make_llm(tools=[get_current_weather])

    assert "".join(llm.chat_stream("weather in Rome and Turin?")) == "Both are sunny."
    assert seen == ["Rome", "Turin"]


def test_chat_stream_runs_tool_calls_of_a_complete_message(make_llm, fake_model):
    # Models that do not stream natively (e.g. `disable_streaming="tool_calling"`) yield one
    # complete message instead of chunks.
    seen = []

    @tool
    def get_current_weather(location: str) -> str:
        """Return the weather for a location."""
        seen.append(location)
        return f"sunny in {location}"

    fake_model.queue_stream(
        [_tool_message("get_current_weather", {"location": "Rome"}, "c1")],
        [_text_chunk("Rome is sunny.")],
    )
    llm = make_llm(tools=[get_current_weather])

    assert "".join(llm.chat_stream("weather in Rome?")) == "Rome is sunny."
    assert seen == ["Rome"]


def test_chat_stream_sends_the_tool_call_message_before_the_tool_results(make_llm, fake_model):
    # Providers reject tool results that are not preceded by the assistant message
    # holding the matching tool_calls.
    @tool
    def get_current_weather(location: str) -> str:
        """Return the weather for a location."""
        return f"sunny in {location}"

    fake_model.queue_stream(
        [
            _tool_call_delta(name="get_current_weather", args="", call_id="c1"),
            _tool_call_delta(args='{"location": "Rome"}'),
        ],
        [_text_chunk("Rome is sunny.")],
    )
    llm = make_llm(tools=[get_current_weather])

    list(llm.chat_stream("weather in Rome?"))

    follow_up = fake_model.stream_inputs[1]
    assert isinstance(follow_up[-1], ToolMessage)
    assert follow_up[-1].tool_call_id == "c1"
    assert [tc["id"] for tc in follow_up[-2].tool_calls] == ["c1"]


def test_chat_stream_records_the_tool_exchange_in_history(make_llm, fake_model):
    @tool
    def get_current_weather(location: str) -> str:
        """Return the weather for a location."""
        return f"sunny in {location}"

    fake_model.queue_stream(
        [_tool_call_delta(name="get_current_weather", args='{"location": "Rome"}', call_id="c1")],
        [_text_chunk("Rome is sunny.")],
    )
    llm = make_llm(tools=[get_current_weather])

    list(llm.chat_stream("weather in Rome?"))

    history = llm._history.get_messages()
    assert [m.type for m in history] == ["human", "ai", "tool", "ai"]
    assert [tc["id"] for tc in history[1].tool_calls] == ["c1"]
    assert history[2].tool_call_id == "c1"
    assert history[3].content == "Rome is sunny."


def test_chat_stream_does_not_duplicate_text_streamed_with_the_tool_call(make_llm, fake_model):
    # Text emitted alongside the tool call already belongs to the recorded assistant
    # message: the final answer message must not repeat it.
    @tool
    def get_current_weather(location: str) -> str:
        """Return the weather for a location."""
        return f"sunny in {location}"

    fake_model.queue_stream(
        [
            AIMessageChunk(
                content="Let me check. ",
                tool_call_chunks=[{"name": "get_current_weather", "args": '{"location": "Rome"}', "id": "c1", "index": 0, "type": "tool_call_chunk"}],
            )
        ],
        [_text_chunk("Rome is sunny.")],
    )
    llm = make_llm(tools=[get_current_weather])

    assert "".join(llm.chat_stream("weather in Rome?")) == "Let me check. Rome is sunny."

    history = llm._history.get_messages()
    assert history[1].content == "Let me check. "
    assert history[-1].content == "Rome is sunny."


def test_chat_stream_raises_when_tool_loop_limit_exceeded(make_llm, fake_model):
    @tool
    def loop_tool(x: int) -> str:
        """A tool that never lets the model settle."""
        return "again"

    fake_model.queue_stream(*[[_tool_call_delta(name="loop_tool", args='{"x": 1}', call_id=f"c{i}")] for i in range(5)])
    llm = make_llm(tools=[loop_tool], max_tool_loops=2)

    with pytest.raises(RuntimeError, match="Too many consecutive tool-call loops"):
        list(llm.chat_stream("go"))


# --- chat_stream contract: plain text, chat completions -----------------------
#
# `chat_stream` is documented as an `Iterator[str]` of answer text. Two things must
# never happen again:
#   1. leaking a provider's raw content-block structure (list of dicts) to the caller,
#   2. routing the stream through the reasoning client / Responses API.


@pytest.mark.parametrize("as_content", CONTENT_SHAPES)
def test_chat_stream_yields_plain_text_for_every_provider_content_shape(make_llm, fake_model, as_content):
    fake_model.queue_stream([_chunk(as_content("Hel")), _chunk(as_content("lo"))])
    llm = make_llm()

    out = list(llm.chat_stream("hi"))

    assert out == ["Hel", "lo"]
    _assert_plain_text(out)


@pytest.mark.parametrize("as_content", CONTENT_SHAPES)
def test_chat_stream_records_plain_text_history_for_every_content_shape(make_llm, fake_model, as_content):
    # The `finally` block joins the accumulated chunks: non-flattened content would
    # either raise TypeError here or persist block dicts into the conversation history.
    fake_model.queue_stream([_chunk(as_content("Hel")), _chunk(as_content("lo"))])
    llm = make_llm()

    list(llm.chat_stream("hi"))

    recorded = llm._history.get_messages()[-1]
    assert isinstance(recorded, AIMessage)
    assert recorded.content == "Hello"
    assert type(recorded.content) is str


@pytest.mark.parametrize("as_content", CONTENT_SHAPES)
def test_chat_stream_yields_plain_text_after_tool_calls(make_llm, fake_model, as_content):
    # The second stream (after tool results) is a separate loop and must flatten too.
    @tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        return f"sunny in {city}"

    fake_model.queue_stream(
        [_tool_chunk("get_weather", {"city": "Rome"}, "c1")],
        [_chunk(as_content("Rome is sunny."))],
    )
    llm = make_llm(tools=[get_weather])

    out = list(llm.chat_stream("weather in Rome?"))

    assert out == ["Rome is sunny."]
    _assert_plain_text(out)


@pytest.mark.parametrize(
    "blocks",
    [
        pytest.param([{"type": "thinking", "thinking": "hmm", "index": 0}], id="anthropic-gemini-thinking"),
        pytest.param([{"type": "reasoning", "summary": [{"type": "summary_text", "text": "hmm"}]}], id="openai-reasoning"),
    ],
)
def test_chat_stream_drops_reasoning_blocks(make_llm, fake_model, blocks):
    """Chain-of-thought is exclusive to `chat_stream_reasoning`; `chat_stream` yields answers only."""
    fake_model.queue_stream([_chunk(blocks), _chunk("Hello")])
    llm = make_llm()

    assert list(llm.chat_stream("hi")) == ["Hello"]


def test_chat_stream_keeps_only_text_from_mixed_blocks(make_llm, fake_model):
    # A single chunk can carry reasoning and answer blocks together.
    fake_model.queue_stream([
        _chunk([
            {"type": "thinking", "thinking": "hmm", "index": 0},
            {"type": "text", "text": "Hello", "index": 1},
        ])
    ])
    llm = make_llm()

    assert list(llm.chat_stream("hi")) == ["Hello"]


def test_chat_stream_skips_chunks_without_text(make_llm, fake_model):
    # Empty strings, empty block lists and text-less blocks must not surface as chunks.
    fake_model.queue_stream([
        _chunk(""),
        _chunk([]),
        _chunk([{"type": "text", "text": "", "index": 0}]),
        _chunk("Hello"),
    ])
    llm = make_llm()

    assert list(llm.chat_stream("hi")) == ["Hello"]


@pytest.mark.parametrize("effort", ["high", "minimal", 1024, -1, 0])
def test_chat_stream_never_uses_the_reasoning_client(make_llm, fake_model, monkeypatch, effort):
    """A `reasoning_effort` on the brick must not move `chat_stream` off chat completions."""
    monkeypatch.setattr(
        CloudLLM,
        "_get_reasoning_model",
        lambda self, reasoning_effort=None: pytest.fail("chat_stream must not route through the reasoning client"),
    )
    fake_model.queue_stream([_text_chunk("Hel"), _text_chunk("lo")])
    llm = make_llm(reasoning_effort=effort)

    assert list(llm.chat_stream("hi")) == ["Hel", "lo"]


def test_chat_stream_never_uses_the_reasoning_client_after_tool_calls(make_llm, fake_model, monkeypatch):
    @tool
    def get_weather(city: str) -> str:
        """Return the weather for a city."""
        return f"sunny in {city}"

    monkeypatch.setattr(
        CloudLLM,
        "_get_reasoning_model",
        lambda self, reasoning_effort=None: pytest.fail("chat_stream must not route through the reasoning client"),
    )
    fake_model.queue_stream(
        [_tool_chunk("get_weather", {"city": "Rome"}, "c1")],
        [_text_chunk("Rome is sunny.")],
    )
    llm = make_llm(reasoning_effort="high", tools=[get_weather])

    assert list(llm.chat_stream("weather in Rome?")) == ["Rome is sunny."]


def test_chat_stream_has_no_reasoning_effort_parameter():
    # Guards the public signature: reasoning is opt-in through `chat_stream_reasoning`.
    assert "reasoning_effort" not in inspect.signature(CloudLLM.chat_stream).parameters


# --- image encoding ----------------------------------------------------------


def test_image_to_base64_from_bytes():
    llm = CloudLLM.__new__(CloudLLM)
    assert llm._image_to_base64(b"\x00\x01\x02") == base64.b64encode(b"\x00\x01\x02").decode()


def test_image_to_base64_reads_file(tmp_path):
    path = tmp_path / "img.bin"
    path.write_bytes(b"hello-bytes")
    llm = CloudLLM.__new__(CloudLLM)
    assert llm._image_to_base64(str(path)) == base64.b64encode(b"hello-bytes").decode()


def test_image_to_base64_missing_path_raises():
    llm = CloudLLM.__new__(CloudLLM)
    with pytest.raises(FileNotFoundError):
        llm._image_to_base64("/no/such/file.jpg")


# --- misc surface ------------------------------------------------------------


def test_get_client_returns_underlying_model(make_llm, fake_model):
    assert make_llm().get_client() is fake_model


def test_clear_memory_empties_history(make_llm, fake_model):
    fake_model.queue_invoke(AIMessage(content="hi"))
    llm = make_llm()

    llm.chat("hello")
    assert llm._history.get_messages()

    llm.clear_memory()
    assert llm._history.get_messages() == []


# --- Context window overflow --------------------------------------------------
# The provider integrations of LangChain raise ContextOverflowError for a request longer than
# the context window. The brick raises ContextLengthExceededError and leaves the memory as it
# was, so the next turn does not resend the message that did not fit.


def _overflow(*_args, **_kwargs):
    raise ContextOverflowError("prompt is too long: 250000 tokens > 200000 maximum")


def test_chat_raises_context_length_exceeded_and_records_nothing(make_llm, fake_model, monkeypatch):
    monkeypatch.setattr(fake_model, "invoke", _overflow)
    llm = make_llm()

    with pytest.raises(ContextLengthExceededError) as excinfo:
        llm.chat("a very long message")

    assert "clear_memory()" in excinfo.value.hint
    assert excinfo.value.prompt_tokens is None
    assert llm._history.get_messages() == []


def test_chat_stream_raises_context_length_exceeded_and_records_nothing(make_llm, fake_model, monkeypatch):
    monkeypatch.setattr(fake_model, "stream", _overflow)
    llm = make_llm()

    with pytest.raises(ContextLengthExceededError):
        list(llm.chat_stream("a very long message"))

    assert llm._history.get_messages() == []


def test_chat_without_sizes_drops_the_oldest_half_of_the_memory_and_retries(make_llm, fake_model, monkeypatch):
    # The provider reports no sizes: the memory drops the turns holding half of its text
    sent = []
    answers = iter([ContextOverflowError("prompt is too long"), AIMessage(content="answer")])

    def invoke(input, config=None):
        sent.append([m.content for m in input if isinstance(m, HumanMessage)])
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fake_model, "invoke", invoke)
    llm = make_llm()
    for i in range(4):
        llm._history.add_messages([HumanMessage(content=f"q{i}"), AIMessage(content=f"a{i}")])

    assert llm.chat("new") == "answer"

    assert sent == [["q0", "q1", "q2", "q3", "new"], ["q2", "q3", "new"]]
