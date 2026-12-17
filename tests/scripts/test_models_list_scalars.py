# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Guards on the shipped models list.

``models/models-*.yaml`` is copied verbatim into the wheel by the build backend, so a
YAML quirk here reaches every consumer of the library. The one that bit us: the
Norwegian language code ``no`` is a YAML 1.1 boolean, so an unquoted ``- no`` became
``False`` in the Whisper language list.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_LIST_FILES = sorted((REPO_ROOT / "models").glob("models-*.yaml"))
PARAMETER_COUNT = re.compile(r"\d+(\.\d+)?[KMB]")
HW_ACCELERATION_BACKENDS = {"cpu", "qnn", "genie", "llama.cpp"}
# Model id prefixes that pin the backend: these models, and only these, run on it.
BACKEND_OF_PREFIX = {"genie:": "genie", "llamacpp:": "llama.cpp"}


def _catalog_metadata() -> list[tuple[str, dict]]:
    data = yaml.safe_load((REPO_ROOT / "models" / "models-list.yaml").read_text(encoding="utf-8"))
    return [(model_id, model.get("metadata") or {}) for entry in data["models"] for model_id, model in entry.items()]


def _scalars_in_lists(node: object, trail: str = "") -> list[tuple[str, object]]:
    """Every scalar that sits directly inside a list, with a readable path."""
    found: list[tuple[str, object]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            found += _scalars_in_lists(value, f"{trail}.{key}" if trail else str(key))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            if isinstance(item, (dict, list)):
                found += _scalars_in_lists(item, f"{trail}[{index}]")
            else:
                found.append((f"{trail}[{index}]", item))
    return found


def test_models_list_files_exist():
    assert MODELS_LIST_FILES, "no models/models-*.yaml found — the build would fail too"


@pytest.mark.parametrize("path", MODELS_LIST_FILES, ids=lambda p: p.name)
def test_list_entries_are_never_coerced_scalars(path: Path):
    """No list item may parse as a bool, int, float or None.

    These lists hold language codes, board names and brick ids, which are all strings.
    Anything else means YAML coerced a bare word such as ``no``, ``yes``, ``on`` or
    ``off``. Quote the value to fix it.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))

    coerced = [(where, value) for where, value in _scalars_in_lists(data) if not isinstance(value, str)]

    listed = ", ".join(f"{where} = {value!r}" for where, value in coerced)
    assert not coerced, f"quote these values in {path.name}: {listed}"


@pytest.mark.parametrize("path", MODELS_LIST_FILES, ids=lambda p: p.name)
def test_language_lists_keep_norwegian_as_a_string(path: Path):
    """The regression that motivated the guard above, pinned explicitly."""
    for where, value in _scalars_in_lists(yaml.safe_load(path.read_text(encoding="utf-8"))):
        if "supported_languages" in where:
            assert value is not False, f"{where} is the Norwegian code 'no' read as a boolean"


@pytest.mark.parametrize(("model_id", "metadata"), _catalog_metadata(), ids=[model_id for model_id, _ in _catalog_metadata()])
def test_a_declared_parameter_count_is_a_quoted_count(model_id: str, metadata: dict):
    """``metadata.model_parameters``, when declared, is the nominal size of the model (the figure
    its publisher states, or the count of its architecture when none is stated), as a string: a
    number with a K, M or B suffix such as "878K", "244M" or "0.8B"."""
    if "model_parameters" not in metadata:
        return
    value = metadata["model_parameters"]

    assert isinstance(value, str) and PARAMETER_COUNT.fullmatch(value), (
        f'{model_id}: metadata.model_parameters must be a quoted count such as "878K", "244M" or "0.8B", got {value!r}'
    )


@pytest.mark.parametrize(("model_id", "metadata"), _catalog_metadata(), ids=[model_id for model_id, _ in _catalog_metadata()])
def test_every_model_declares_its_hw_acceleration_backend(model_id: str, metadata: dict):
    """``metadata.hw_acceleration_backend`` is always present and is one of "cpu", "qnn", "genie"
    or "llama.cpp"; every ``genie:`` model, and only those, runs on "genie", and every
    ``llamacpp:`` model, and only those, runs on "llama.cpp"."""
    backend = metadata.get("hw_acceleration_backend")

    assert backend in HW_ACCELERATION_BACKENDS, (
        f"{model_id}: metadata.hw_acceleration_backend must be one of {sorted(HW_ACCELERATION_BACKENDS)}, got {backend!r}"
    )
    for prefix, prefix_backend in BACKEND_OF_PREFIX.items():
        assert (backend == prefix_backend) == model_id.startswith(prefix), f"{model_id}: backend {backend!r} does not match the model id prefix"
