# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Guards what `ChatOpenAIReasoning` sends back to llama.cpp for a turn it streamed with reasoning before a tool call.

On the Responses API llama.cpp opens a reasoning item with an empty `content` and streams its text as deltas.
The client collects the deltas in `additional_kwargs['reasoning_content']`, so the block of the assembled message
stays empty, and llama.cpp answers `400 item['content'] is empty` when the brick sends that message back with
the tool result. Measured on the VENTUNO Q with bricks 0.14.0rc4 (2026-12-16) through `chat_stream_reasoning`:
2 conversations out of 180 failed that way with Gemma 4 E2B at the `low` effort, where the model rarely reasons.
The stream below has the events of llama.cpp's `server-task.cpp`.
"""

import functools
import operator

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, message_chunk_to_message

from .test_reasoning_prefill_after_tool import FakeLlamaCpp, client, reasoning_delta, response, response_stream

REASONING = "The user wants the temperature."
QUESTION = HumanMessage("Leggi la temperatura.")
EMPTY_REASONING_BLOCK = {"id": "rs_1", "summary": [], "type": "reasoning", "content": [], "status": "in_progress", "index": 0}
CALL_BLOCK = {"type": "function_call", "name": "read_temperature", "arguments": "{}", "call_id": "call_1", "id": "fc_1", "index": 1}
TEMPERATURE_CALL = {"name": "read_temperature", "args": {}, "id": "call_1", "type": "tool_call"}


def streamed_turn_with_reasoning_and_a_tool_call():
    reasoning_item = {"id": "rs_1", "summary": [], "type": "reasoning", "content": [], "encrypted_content": "", "status": "in_progress"}
    call_item = {"id": "fc_1", "arguments": "", "call_id": "call_1", "name": "read_temperature", "type": "function_call", "status": "in_progress"}
    return response_stream(
        {"type": "response.output_item.added", "output_index": 0, "item": reasoning_item},
        reasoning_delta("The user wants"),
        reasoning_delta(" the temperature."),
        {"type": "response.output_item.added", "output_index": 1, "item": call_item},
        {"type": "response.function_call_arguments.delta", "delta": "{}", "item_id": "fc_1", "output_index": 1},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "id": "rs_1",
                "summary": [],
                "type": "reasoning",
                "content": [{"text": REASONING, "type": "reasoning_text"}],
                "encrypted_content": "",
            },
        },
        {"type": "response.output_item.done", "output_index": 1, "item": {**call_item, "arguments": "{}", "status": "completed"}},
    )


def responses_client(server: FakeLlamaCpp):
    return client(server, use_responses_api=True, output_version="responses/v1")


def reasoning_items(body: dict) -> list[dict]:
    return [item for item in body["input"] if item.get("type") == "reasoning"]


def test_reasoning_streamed_before_a_tool_call_is_sent_back_inside_its_block():
    server = FakeLlamaCpp(streamed_turn_with_reasoning_and_a_tool_call(), response("La temperatura è di 23.5 gradi."))
    model = responses_client(server)

    turn = message_chunk_to_message(functools.reduce(operator.add, model.stream([QUESTION])))
    model.invoke([QUESTION, turn, ToolMessage("23.5", tool_call_id=turn.tool_calls[0]["id"])])

    assert [block["content"] for block in turn.content if block["type"] == "reasoning"] == [[]], "the assembled block now carries its text"
    assert [item["content"] for item in reasoning_items(server.bodies[1])] == [[{"type": "reasoning_text", "text": REASONING}]]
    assert [item["name"] for item in server.bodies[1]["input"] if item.get("type") == "function_call"] == ["read_temperature"]


def test_empty_reasoning_block_without_text_is_not_sent_back():
    server = FakeLlamaCpp(response("La temperatura è di 23.5 gradi."))
    turn = AIMessage(content=[EMPTY_REASONING_BLOCK, CALL_BLOCK], tool_calls=[TEMPERATURE_CALL])

    responses_client(server).invoke([QUESTION, turn, ToolMessage("23.5", tool_call_id="call_1")])

    assert reasoning_items(server.bodies[0]) == []
    assert [item["name"] for item in server.bodies[0]["input"] if item.get("type") == "function_call"] == ["read_temperature"]


def test_reasoning_block_without_a_content_list_is_sent_back_as_it_is():
    server = FakeLlamaCpp(response("La temperatura è di 23.5 gradi."))
    summary = [{"type": "summary_text", "text": "Reading the sensor."}]
    turn = AIMessage(
        content=[{"id": "rs_1", "summary": summary, "type": "reasoning", "index": 0}, CALL_BLOCK],
        additional_kwargs={"reasoning_content": "Reading the sensor."},
        tool_calls=[TEMPERATURE_CALL],
    )

    responses_client(server).invoke([QUESTION, turn, ToolMessage("23.5", tool_call_id="call_1")])

    assert reasoning_items(server.bodies[0]) == [{"id": "rs_1", "summary": summary, "type": "reasoning"}]
