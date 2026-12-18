# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Guards how `LargeLanguageModel` turns on the retry with the reasoning prefill for the models flagged in the catalog.

A model whose catalog entry carries `requires_prefill_after_tool: true` gets the plan sentence on its client, so an
empty answer to a tool result is requested once more. Any other model, a model missing from the catalog and a missing
catalog leave the client as it is. The retry itself is guarded in tests/arduino/app_bricks/cloud_llm.
"""

from types import SimpleNamespace

import pytest

import arduino.app_bricks.llm.local_llm as local_llm_module
from arduino.app_bricks.llm.local_llm import PREFILL_AFTER_TOOL, LargeLanguageModel
from arduino.app_internal.core.module import ModelEntry

GEMMA = "llamacpp:gemma-4-E2B_q4_0-it"
QWEN = "llamacpp:Qwen3.5-0.8B-Q4_0"


class FakeOpenAI:
    """Stand-in for the OpenAI client the brick uses to list the runner models."""

    def __init__(self, **kwargs):
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=GEMMA.split(":")[-1])]))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def catalog(monkeypatch) -> dict:
    """Serves a catalog where Gemma 4 E2B carries the flag and Qwen3.5 does not."""
    models = {
        GEMMA: ModelEntry(model_id=GEMMA, metadata={"requires_prefill_after_tool": True, "model_size_mb": 3195}),
        QWEN: ModelEntry(model_id=QWEN, metadata={"model_size_mb": 509}),
    }
    monkeypatch.setattr(local_llm_module, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(local_llm_module, "load_model_list", lambda: models)
    return models


def get_weather(city: str) -> str:
    """Returns the weather in a city."""
    return f"Sunny in {city}"


def test_flagged_model_gets_the_plan_sentence_on_every_client(catalog):
    llm = LargeLanguageModel(model=GEMMA, tools=[get_weather])

    assert llm._base_model.prefill_after_tool == PREFILL_AFTER_TOOL
    assert llm._model.bound.prefill_after_tool == PREFILL_AFTER_TOOL
    assert llm._get_reasoning_model("low").bound.prefill_after_tool == PREFILL_AFTER_TOOL


@pytest.mark.parametrize("model", [QWEN, "llamacpp:custom-gemma-4"], ids=["not flagged", "not in the catalog"])
def test_other_models_get_no_prefill(catalog, model):
    assert LargeLanguageModel(model=model)._base_model.prefill_after_tool is None


def test_missing_catalog_turns_the_prefill_off(catalog, monkeypatch):
    monkeypatch.setattr(local_llm_module, "load_model_list", lambda: None)

    assert LargeLanguageModel(model=GEMMA)._base_model.prefill_after_tool is None


def test_prefill_passed_by_the_app_wins_over_the_catalog(catalog):
    assert LargeLanguageModel(model=GEMMA, prefill_after_tool="Custom plan.")._base_model.prefill_after_tool == "Custom plan."
