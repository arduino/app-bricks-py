# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Guards the retry of `ChatOpenAIReasoning` when the answer to a tool result comes back empty.

Gemma 4 on llama.cpp can end its turn right after a tool result: llama.cpp counts the token that opens a tool
response among the end-of-generation tokens, so the answer is empty. Measured on the VENTUNO Q with bricks
0.14.0rc4 (2026-12-16), about one answer to a tool result in three came back empty with Gemma 4 E2B and E4B,
and sending the request again once, ended by the plan sentence as a closed reasoning block, recovered all of
them. The fake llama.cpp below records the request bodies exactly as they leave the OpenAI client.
"""

import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI

from arduino.app_bricks.cloud_llm.reasoning import ChatOpenAIReasoning

MODEL = "gemma-4-E2B_q4_0-it"
SENTENCE = "I'll use the tool result and answer in the user's language."
ANSWER = "Il tempo a Torino è attualmente di 8°C e piovoso."
PREFILL_MESSAGE = {"role": "assistant", "content": "", "reasoning_content": SENTENCE}
PREFILL_ITEM = {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": SENTENCE}]}
WEATHER_CALL = {"name": "get_current_weather", "args": {"location": "Turin"}, "id": "call_1", "type": "tool_call"}
AFTER_TOOL = [
    HumanMessage("Che tempo fa a Torino?"),
    AIMessage(content="", tool_calls=[WEATHER_CALL]),
    ToolMessage("The current weather in Turin is 8°C and rainy.", tool_call_id="call_1"),
]


class FakeLlamaCpp:
    """Answers each request with the next scripted reply and records the JSON bodies it receives."""

    def __init__(self, *replies: httpx.Response):
        self.replies = list(replies)
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return self.replies.pop(0)


def completion(content: str = "", tool_calls: list[dict] | None = None, reasoning_content: str | None = None) -> httpx.Response:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": MODEL,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
        },
    )


def sse(events: list[dict], done: bool = True) -> httpx.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + ("data: [DONE]\n\n" if done else "")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def completion_stream(*deltas: dict) -> httpx.Response:
    chunks = [{"role": "assistant", "content": None}, *deltas]
    events = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": MODEL,
            "choices": [{"index": 0, "delta": d, "finish_reason": None}],
        }
        for d in chunks
    ]
    events.append({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": MODEL,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })
    return sse(events)


def response(text: str, reasoning: str | None = None) -> httpx.Response:
    output: list[dict] = []
    if reasoning:
        output.append({"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": reasoning}]})
    output.append({
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
    return httpx.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "status": "completed",
            "model": MODEL,
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 122, "output_tokens": 12, "total_tokens": 134},
        },
    )


def response_stream(*events: dict) -> httpx.Response:
    return sse([{"sequence_number": i, **event} for i, event in enumerate(events)], done=False)


def reasoning_delta(text: str) -> dict:
    return {"type": "response.reasoning_text.delta", "item_id": "rs_1", "output_index": 0, "content_index": 0, "delta": text}


def text_delta(text: str) -> dict:
    return {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 1, "content_index": 0, "delta": text, "logprobs": []}


def client(server: FakeLlamaCpp, cls: type[ChatOpenAI] = ChatOpenAIReasoning, **kwargs) -> ChatOpenAI:
    return cls(
        model=MODEL,
        api_key="api_key",
        base_url="http://llamacpp-models-runner:9999/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(server)),
        **kwargs,
    )


def responses_client(server: FakeLlamaCpp, **kwargs) -> ChatOpenAI:
    return client(server, use_responses_api=True, output_version="responses/v1", prefill_after_tool=SENTENCE, **kwargs)


# --- Chat Completions, invoke ------------------------------------------------


@pytest.mark.parametrize("empty", ["", "\n"], ids=["empty string", "newline"])
def test_empty_answer_to_a_tool_result_is_requested_again_with_the_reasoning_prefill(empty):
    server = FakeLlamaCpp(completion(empty), completion(ANSWER, reasoning_content=SENTENCE))

    reply = client(server, prefill_after_tool=SENTENCE).invoke(AFTER_TOOL)

    assert reply.text == ANSWER
    first, retry = server.bodies
    assert retry["messages"] == [*first["messages"], PREFILL_MESSAGE]
    assert retry["continue_final_message"] == "content"
    assert retry["add_generation_prompt"] is False
    assert "continue_final_message" not in first


def test_request_is_sent_again_only_once():
    server = FakeLlamaCpp(completion(""), completion(""))

    reply = client(server, prefill_after_tool=SENTENCE).invoke(AFTER_TOOL)

    assert reply.text == ""
    assert len(server.bodies) == 2


@pytest.mark.parametrize(
    ("prefill", "conversation", "answer"),
    [
        (None, AFTER_TOOL, completion("")),
        (SENTENCE, [HumanMessage("Che tempo fa a Torino?")], completion("")),
        (
            SENTENCE,
            AFTER_TOOL,
            completion(tool_calls=[{"id": "call_2", "type": "function", "function": {"name": "get_current_weather", "arguments": "{}"}}]),
        ),
        (
            SENTENCE,
            AFTER_TOOL,
            completion(tool_calls=[{"id": "call_2", "type": "function", "function": {"name": "set_led_color", "arguments": '{"color": "red"'}}]),
        ),
        (SENTENCE, AFTER_TOOL, completion(ANSWER)),
    ],
    ids=[
        "prefill not set",
        "last message not a tool result",
        "answer with a tool call",
        "answer with a tool call whose arguments are not valid JSON",
        "answer with text",
    ],
)
def test_request_is_not_sent_again(prefill, conversation, answer):
    server = FakeLlamaCpp(answer)

    client(server, prefill_after_tool=prefill).invoke(conversation)

    assert len(server.bodies) == 1


def test_payload_without_prefill_is_the_one_of_the_stock_client():
    ours, stock = FakeLlamaCpp(completion("")), FakeLlamaCpp(completion(""))

    client(ours).invoke(AFTER_TOOL)
    client(stock, cls=ChatOpenAI).invoke(AFTER_TOOL)

    assert ours.bodies == stock.bodies


# --- Responses API, invoke ---------------------------------------------------


def test_responses_retry_ends_the_input_with_a_reasoning_item_and_keeps_extra_body():
    budget = {"thinking_budget_tokens": 128, "chat_template_kwargs": {"enable_thinking": True}}
    server = FakeLlamaCpp(response(""), response(ANSWER, reasoning=SENTENCE))

    reply = responses_client(server, extra_body=budget).invoke(AFTER_TOOL)

    assert reply.text == ANSWER
    first, retry = server.bodies
    assert retry["input"] == [*first["input"], PREFILL_ITEM]
    assert retry["continue_final_message"] == "content"
    assert retry["add_generation_prompt"] is False
    assert retry["thinking_budget_tokens"] == 128
    assert retry["chat_template_kwargs"] == {"enable_thinking": True}


# --- Chat Completions, stream ------------------------------------------------


def test_empty_stream_is_replaced_by_the_stream_of_the_request_sent_again():
    server = FakeLlamaCpp(completion_stream({"content": "\n"}), completion_stream({"content": "Il tempo a Torino"}, {"content": " è piovoso."}))

    texts = [chunk.text for chunk in client(server, prefill_after_tool=SENTENCE).stream(AFTER_TOOL)]

    assert "".join(texts) == "Il tempo a Torino è piovoso."
    assert server.bodies[1]["messages"][-1] == PREFILL_MESSAGE
    assert server.bodies[1]["stream"] is True


@pytest.mark.parametrize(
    "deltas",
    [
        [{"content": "\n"}, {"content": "Il tempo"}, {"content": " a Torino è piovoso."}],
        [
            {"tool_calls": [{"index": 0, "id": "call_2", "type": "function", "function": {"name": "get_current_weather", "arguments": ""}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": '{"location": "Turin"}'}}]},
        ],
    ],
    ids=["text after a newline", "tool call"],
)
def test_stream_with_an_answer_is_unchanged(deltas):
    ours, stock = FakeLlamaCpp(completion_stream(*deltas)), FakeLlamaCpp(completion_stream(*deltas))

    our_chunks = list(client(ours, prefill_after_tool=SENTENCE).stream(AFTER_TOOL))
    stock_chunks = list(client(stock, cls=ChatOpenAI).stream(AFTER_TOOL))

    assert len(ours.bodies) == 1
    assert [(c.text, c.tool_call_chunks) for c in our_chunks] == [(c.text, c.tool_call_chunks) for c in stock_chunks]


# --- Responses API, stream ---------------------------------------------------


def test_reasoning_chunks_pass_before_the_answer_is_decided():
    server = FakeLlamaCpp(response_stream(reasoning_delta("The user asks the weather.")), response_stream(text_delta("Il tempo a Torino è piovoso.")))

    chunks = list(responses_client(server).stream(AFTER_TOOL))

    assert [c.additional_kwargs.get("reasoning_content") for c in chunks if c.additional_kwargs.get("reasoning_content")] == [
        "The user asks the weather."
    ]
    assert "".join(c.text for c in chunks) == "Il tempo a Torino è piovoso."
    assert server.bodies[1]["input"][-1] == PREFILL_ITEM
