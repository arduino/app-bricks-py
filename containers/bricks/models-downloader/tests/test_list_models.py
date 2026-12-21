# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for ``list_models.py``."""

import json
import os

import pytest
import yaml

import list_models
from common.download_marker import write_marker
from common.model_metadata import METADATA_NAME, write_metadata


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_gguf(path, size_bytes=1024):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * size_bytes)


def _write_metadata_file(directory, text):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, METADATA_NAME), "w") as f:
        f.write(text)


def _record_install(repo_dir, origin, files, model_id="llamacpp:whatever"):
    """The ".arduino_metadata.yaml" record a download of *files* leaves in *repo_dir*."""
    write_metadata(
        str(repo_dir),
        "hf-handler",
        env={},
        models_list_path="",
        identity={"model_id": model_id, "model_origin": origin},
        files=files,
    )


# --------------------------------------------------------------------------- #
# get_model_subdir
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "repository, expected",
    [
        ("/var/lib/arduino-app-cli/models/audio-analytics/tts", "audio-analytics/tts"),
        ("/var/lib/arduino-app-cli/models/genai", "genai"),
        ("models/genai", "genai"),
        ("models/audio-analytics/asr", "audio-analytics/asr"),
        ("llamacpp", "llamacpp"),
        ("edge-impulse", "edge-impulse"),
        ("", ""),
    ],
)
def test_get_model_subdir(repository, expected):
    assert list_models.get_model_subdir(repository) == expected


# --------------------------------------------------------------------------- #
# build_model_directory
# --------------------------------------------------------------------------- #
def test_build_model_directory_full():
    variables = {
        "model_name": "yolo",
        "model_type": "object_detection",
        "quantization": "w8a8",
        "chipset": "qcs6490",
    }
    assert list_models.build_model_directory(variables) == "yolo-object_detection-w8a8-qcs6490"


def test_build_model_directory_incomplete_returns_empty():
    assert list_models.build_model_directory({"model_name": "yolo"}) == ""
    assert list_models.build_model_directory({}) == ""


# --------------------------------------------------------------------------- #
# get_dir_size_mb
# --------------------------------------------------------------------------- #
def test_get_dir_size_mb_file(tmp_path):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"\0" * (2 * 1024 * 1024))  # 2 MB
    assert list_models.get_dir_size_mb(str(f)) == 2.0


def test_get_dir_size_mb_directory(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"\0" * (1024 * 1024))
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.bin").write_bytes(b"\0" * (1024 * 1024))
    assert list_models.get_dir_size_mb(str(tmp_path)) == 2.0


def test_get_dir_size_mb_missing_returns_none(tmp_path):
    assert list_models.get_dir_size_mb(str(tmp_path / "nope")) is None


# --------------------------------------------------------------------------- #
# check_model_exists
# --------------------------------------------------------------------------- #
def test_check_model_exists_no_model_directory():
    exists, path = list_models.check_model_exists({"model_directory": ""}, "/models")
    assert exists is False
    assert path == ""


def test_check_model_exists_exact_match(tmp_path):
    base = tmp_path / "models"
    model_dir = base / "edge-impulse" / "my-model"
    model_dir.mkdir(parents=True)
    (model_dir / "my-model.eim").write_bytes(b"\0")
    model_info = {"model_directory": "my-model", "models_repository": "edge-impulse"}
    exists, path = list_models.check_model_exists(model_info, str(base))
    assert exists is True
    assert path == os.path.join(str(base), "edge-impulse", "my-model")


def test_check_model_exists_fuzzy_underscore_match(tmp_path):
    base = tmp_path / "models"
    # On disk the folder uses underscores; the YAML model_directory uses hyphens.
    model_dir = base / "my_model_proxy"
    model_dir.mkdir(parents=True)
    (model_dir / "weights.bin").write_bytes(b"\0")
    model_info = {"model_directory": "my-model", "models_repository": ""}
    exists, path = list_models.check_model_exists(model_info, str(base))
    assert exists is True
    assert path.endswith("my_model_proxy")


def test_check_model_exists_missing(tmp_path):
    base = tmp_path / "models"
    base.mkdir()
    model_info = {"model_directory": "absent", "models_repository": ""}
    exists, path = list_models.check_model_exists(model_info, str(base))
    assert exists is False


# --------------------------------------------------------------------------- #
# model_is_downloading
# --------------------------------------------------------------------------- #
def test_model_is_downloading_marker_present(tmp_path):
    base = tmp_path / "models"
    model_dir = base / "llamacpp" / "google" / "gemma-gguf"
    model_dir.mkdir(parents=True)
    write_marker(str(model_dir), handler="hf-handler")
    model_info = {"model_directory": "google/gemma-gguf", "models_repository": "llamacpp"}
    data = list_models.model_is_downloading(model_info, str(base))
    assert data is not None
    assert data["status"] == "downloading"


def test_model_is_downloading_absent(tmp_path):
    base = tmp_path / "models"
    (base / "llamacpp" / "google" / "gemma-gguf").mkdir(parents=True)
    model_info = {"model_directory": "google/gemma-gguf", "models_repository": "llamacpp"}
    assert list_models.model_is_downloading(model_info, str(base)) is None


# --------------------------------------------------------------------------- #
# llamacpp_name_from_marker
# --------------------------------------------------------------------------- #
def test_name_from_marker_gguf_url():
    marker = {"model_url": "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/main/gemma-4-E2B_q4_0-it.gguf"}
    assert list_models.llamacpp_name_from_marker(marker, "/models/x") == "gemma-4-E2B_q4_0-it"


def test_name_from_marker_non_gguf_url():
    marker = {"model_url": "https://example.com/path/some-model"}
    assert list_models.llamacpp_name_from_marker(marker, "/models/x") == "some-model"


def test_name_from_marker_model_directory_fallback():
    marker = {"model_directory": "google/gemma-4-E2B-it-qat-q4_0-gguf"}
    assert list_models.llamacpp_name_from_marker(marker, "/models/x") == "gemma-4-E2B-it-qat-q4_0-gguf"


def test_name_from_marker_root_fallback():
    marker = {}
    root = os.path.join("models", "llamacpp", "leftover")
    assert list_models.llamacpp_name_from_marker(marker, root) == "leftover"


# --------------------------------------------------------------------------- #
# find_llamacpp_models
# --------------------------------------------------------------------------- #
def test_find_llamacpp_single_model(tmp_path):
    """An ad-hoc model (user-configured record) is named by its path — stable, and
    unique by construction."""
    base = tmp_path / "models"
    repo = base / "llamacpp" / "repo"
    _make_gguf(str(repo / "model-a.gguf"))
    _record_install(repo, "user", ["model-a.gguf"])
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    entry = results[0]
    assert entry["id"] == "llamacpp:repo/model-a"
    assert entry["name"] == "repo/model-a"
    assert entry["handler"] == "hf-handler"
    assert entry["installed"] is True
    assert entry["downloading"] is False
    assert "mmproj" not in entry


def test_find_llamacpp_recordless_model_keeps_its_stem_name(tmp_path):
    """The fallback: a GGUF with no download record is an out-of-the-box model."""
    base = tmp_path / "models"
    _make_gguf(str(base / "llamacpp" / "repo" / "model-a.gguf"))
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    assert results[0]["id"] == "llamacpp:model-a"
    assert results[0]["name"] == "model-a"


def test_find_llamacpp_builtin_record_keeps_its_stem_name(tmp_path):
    """A curated download serves under the stem its fixed entry id uses."""
    base = tmp_path / "models"
    repo = base / "llamacpp" / "repo"
    _make_gguf(str(repo / "model-a.gguf"))
    _record_install(repo, "built_in", ["model-a.gguf"], model_id="llamacpp:model-a")
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    assert results[0]["id"] == "llamacpp:model-a"
    assert results[0]["name"] == "model-a"


def test_find_llamacpp_lists_a_gguf_with_a_projector_as_two_models(tmp_path):
    base = tmp_path / "models"
    repo = base / "llamacpp" / "moondream" / "moondream2-gguf"
    _make_gguf(str(repo / "moondream2-text-model-f16.gguf"), size_bytes=1024 * 1024)
    _make_gguf(str(repo / "moondream2-mmproj-f16.gguf"), size_bytes=512 * 1024)
    results = list_models.find_llamacpp_models(str(base))
    # The mmproj file is never a model of its own: it makes the GGUF's multimodal model.
    text, multimodal = results
    assert text["name"] == "moondream2-text-model-f16"
    assert "mmproj" not in text
    assert text["disk_size_mb"] == 1.0
    assert multimodal["name"] == "moondream2-text-model-f16-multimodal"
    assert multimodal["path"] == text["path"]
    assert multimodal["mmproj"].endswith("moondream2-mmproj-f16.gguf")
    # disk size is the sum of both files (1 MB + 0.5 MB).
    assert multimodal["disk_size_mb"] == 1.5


def test_find_llamacpp_downloading_marker(tmp_path):
    base = tmp_path / "models"
    repo = base / "llamacpp" / "repo" / "model-gguf"
    _make_gguf(str(repo / "model-b.gguf"))
    write_marker(str(repo), handler="hf-handler")
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    assert results[0]["installed"] is False
    assert results[0]["downloading"] is True


def test_find_llamacpp_empty_folder_with_marker(tmp_path):
    base = tmp_path / "models"
    repo = base / "llamacpp" / "google" / "gemma-4-E2B-it-qat-q4_0-gguf"
    repo.mkdir(parents=True)
    write_marker(
        str(repo),
        handler="hf-handler",
        model_url="https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/main/gemma-4-E2B_q4_0-it.gguf",
    )
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    entry = results[0]
    # Ad-hoc pending download: the .gguf filename from the marker url, qualified by
    # location — the same id the finished install will get.
    assert entry["id"] == "llamacpp:google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it"
    assert entry["name"] == "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it"
    assert entry["installed"] is False
    assert entry["downloading"] is True


def test_marker_covers_only_the_files_it_names():
    marker = {"file_patterns": ["*Q3_K_S*.gguf"]}
    assert list_models.marker_covers_file(marker, "Qwen3-0.6B-Q3_K_S.gguf") is True
    assert list_models.marker_covers_file(marker, "Qwen3-0.6B-Q4_0.gguf") is False
    # No field (another handler, or a marker written before it existed): the whole folder.
    assert list_models.marker_covers_file({}, "Qwen3-0.6B-Q4_0.gguf") is True
    assert list_models.marker_covers_file({"file_patterns": "*.gguf"}, "Qwen3-0.6B-Q4_0.gguf") is True


def test_marker_covers_a_file_whose_quantization_is_lowercase():
    """The download of "*Q4_0*.gguf" fetches "...-q4_0.gguf": that file is the one pending."""
    marker = {"file_patterns": ["*Q4_0*.gguf"]}
    assert list_models.marker_covers_file(marker, "minerva-7b-instruct-v1.0-q4_0.gguf") is True
    assert list_models.marker_covers_file(marker, "minerva-7b-instruct-v1.0-q8_0.gguf") is False


def test_find_llamacpp_marker_leaves_another_quantization_installed(tmp_path):
    """One repository directory holds every quantization downloaded from that repository."""
    base = tmp_path / "models"
    repo = base / "llamacpp" / "unsloth" / "Qwen3-0.6B-GGUF"
    _make_gguf(str(repo / "Qwen3-0.6B-Q4_0.gguf"))
    _record_install(repo, "user", ["Qwen3-0.6B-Q4_0.gguf"])
    write_marker(
        str(repo),
        handler="hf-handler",
        model_url="https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q3_K_S.gguf",
        file_patterns=["*Q3_K_S*.gguf"],
    )

    results = {entry["id"]: entry for entry in list_models.find_llamacpp_models(str(base))}
    installed = results["llamacpp:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0"]
    assert installed["installed"] is True
    assert installed["downloading"] is False
    # The one on its way is still surfaced from the marker, next to the installed one.
    pending = results["llamacpp:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q3_K_S"]
    assert pending["installed"] is False
    assert pending["downloading"] is True


def test_find_llamacpp_marker_for_a_gguf_on_disk_lists_it_once(tmp_path):
    base = tmp_path / "models"
    repo = base / "llamacpp" / "unsloth" / "Qwen3-0.6B-GGUF"
    _make_gguf(str(repo / "Qwen3-0.6B-Q3_K_S.gguf"))
    write_marker(str(repo), handler="hf-handler", file_patterns=["*Q3_K_S*.gguf"])

    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    assert results[0]["id"] == "llamacpp:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q3_K_S"
    assert results[0]["downloading"] is True


def test_find_llamacpp_no_directory(tmp_path):
    assert list_models.find_llamacpp_models(str(tmp_path / "models")) == []


# --------------------------------------------------------------------------- #
# get_model_info
# --------------------------------------------------------------------------- #
def test_get_model_info_platform_entry():
    entry = {
        "llamacpp:gemma-4-E2B_q4_0-it": {
            "name": "Gemma 4 E2B",
            "supported_boards": ["ventunoq"],
            "metadata": {"model_size_mb": 3430},
            "deployment": {
                "handler": "hf-handler",
                "platforms": [
                    {
                        "ventunoq": {
                            "variables": {
                                "model_url": "https://hf/repo/gemma.gguf",
                                "models_repository": "llamacpp",
                                "model_directory": "google/gemma-4-E2B-it-qat-q4_0-gguf",
                            }
                        }
                    }
                ],
            },
        }
    }
    results = list_models.get_model_info(entry)
    assert len(results) == 1
    info = results[0]
    assert info["id"] == "llamacpp:gemma-4-E2B_q4_0-it"
    assert info["name"] == "Gemma 4 E2B"
    assert info["handler"] == "hf-handler"
    assert info["model_directory"] == "google/gemma-4-E2B-it-qat-q4_0-gguf"
    assert info["models_repository"] == "llamacpp"
    assert info["model_size_mb"] == 3430
    assert info["pre_loaded"] is False


def test_get_model_info_pre_loaded():
    entry = {
        "builtin:asr": {
            "name": "Builtin ASR",
            "deployment": {"handler": "asr-handler", "pre-loaded": True},
        }
    }
    results = list_models.get_model_info(entry)
    assert len(results) == 1
    assert results[0]["pre_loaded"] is True
    assert results[0]["handler"] == "asr-handler"


def test_get_model_info_no_deployment_skipped():
    entry = {"x:y": {"name": "No deployment"}}
    assert list_models.get_model_info(entry) == []


# --------------------------------------------------------------------------- #
# main() integration
# --------------------------------------------------------------------------- #
SAMPLE_YAML = """\
models:
 - "llamacpp:gemma-4-E2B_q4_0-it":
    name: "Gemma 4 E2B"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "hf-handler"
      platforms:
        - ventunoq:
            variables:
              model_url: "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/main/gemma-4-E2B_q4_0-it.gguf"
              models_repository: "llamacpp"
              model_directory: "google/gemma-4-E2B-it-qat-q4_0-gguf"
    metadata:
      model_size_mb: 3430
 - "ei:other-model":
    name: "Other"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "ei-handler"
      platforms:
        - ventunoq:
            variables:
              models_repository: "models/edge-impulse"
              model_name: "other-model.eim"
"""


def _run_main(monkeypatch, capsys, tmp_path, yaml_text, extra_args=None):
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(yaml_text)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    argv = [
        "list_models.py",
        "--models-dir",
        str(models_dir),
        "--model-list",
        str(yaml_path),
        "--json",
    ]
    if extra_args:
        argv.extend(extra_args)
    monkeypatch.setattr("sys.argv", argv)
    list_models.main()
    out = capsys.readouterr().out
    return models_dir, json.loads(out)["models"]


def test_main_dedup_merges_filesystem_into_yaml(monkeypatch, capsys, tmp_path):
    """A llamacpp gguf on disk must not duplicate its models-list.yaml entry."""
    models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    # Place the gguf the YAML path check can't resolve (nested model_directory).
    _make_gguf(str(models_dir / "llamacpp" / "google" / "gemma-4-E2B-it-qat-q4_0-gguf" / "gemma-4-E2B_q4_0-it.gguf"))

    list_models._SEARCH_DIR_CACHE.clear()
    models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)

    gemma = [m for m in models if m["id"] == "llamacpp:gemma-4-E2B_q4_0-it"]
    assert len(gemma) == 1
    entry = gemma[0]
    # Canonical YAML metadata is kept...
    assert entry["name"] == "Gemma 4 E2B"
    assert entry["handler"] == "hf-handler"
    assert entry["model_size_mb"] == 3430
    # ...with filesystem-derived installed status.
    assert entry["installed"] is True
    assert entry["downloading"] is False
    assert entry["path"].endswith("gemma-4-E2B_q4_0-it.gguf")


def test_main_not_installed_when_no_files(monkeypatch, capsys, tmp_path):
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    gemma = [m for m in models if m["id"] == "llamacpp:gemma-4-E2B_q4_0-it"]
    assert len(gemma) == 1
    assert gemma[0]["installed"] is False


# --------------------------------------------------------------------------- #
# _has_model_content
# --------------------------------------------------------------------------- #
def test_check_model_exists_ignores_metadata_only_dir(tmp_path):
    base = tmp_path / "models"
    _write_metadata_file(str(base / "edge-impulse" / "my-model"), "handler: ei-handler\n")
    model_info = {"model_directory": "my-model", "models_repository": "edge-impulse"}
    exists, _path = list_models.check_model_exists(model_info, str(base))
    assert exists is False


def test_check_model_exists_ignores_marker_only_dir(tmp_path):
    base = tmp_path / "models"
    model_dir = base / "edge-impulse" / "my-model"
    model_dir.mkdir(parents=True)
    write_marker(str(model_dir), handler="ei-handler")
    model_info = {"model_directory": "my-model", "models_repository": "edge-impulse"}
    exists, _path = list_models.check_model_exists(model_info, str(base))
    assert exists is False


def test_check_model_exists_matches_a_file(tmp_path):
    base = tmp_path / "models"
    base.mkdir()
    (base / "model.eim").write_bytes(b"\0")
    model_info = {"model_directory": "model.eim", "models_repository": ""}
    exists, _path = list_models.check_model_exists(model_info, str(base))
    assert exists is True


# --------------------------------------------------------------------------- #
# model_metadata / outdated_fields
# --------------------------------------------------------------------------- #
AI_HUB_INFO = {
    "id": "genie:x",
    "model_directory": "qwen-genie-w4a16",
    "models_repository": "models/audio-analytics/tts",
    "variables": {"model_directory": "qwen-genie-w4a16", "version": "0.57.1"},
}


def test_model_metadata_reads_from_nested_repository(tmp_path):
    base = tmp_path / "models"
    _write_metadata_file(str(base / "audio-analytics" / "tts" / "qwen-genie-w4a16"), "models:\n- model_id: genie:x\n")
    data = list_models.model_metadata(AI_HUB_INFO, str(base))
    assert data["model_id"] == "genie:x"


def test_model_metadata_absent_returns_none(tmp_path):
    assert list_models.model_metadata(AI_HUB_INFO, str(tmp_path / "models")) is None


def test_model_metadata_falls_back_to_the_matched_path(tmp_path):
    base = tmp_path / "models"
    # The folder on disk carries a "_proxy" suffix, so the canonical path misses it.
    matched = base / "qwen_genie_w4a16_proxy"
    _write_metadata_file(str(matched), "models:\n- model_id: genie:fuzzy\n")
    model_info = {"id": "genie:fuzzy", "model_directory": "qwen-genie-w4a16", "models_repository": ""}
    data = list_models.model_metadata(model_info, str(base), path=str(matched))
    assert data["model_id"] == "genie:fuzzy"


def test_outdated_fields_detects_changed_variables():
    metadata = {"inputs": {"model_directory": "qwen-genie-w4a16", "version": "0.51.0"}}
    assert list_models.outdated_fields(AI_HUB_INFO, metadata) == ["version"]


def test_outdated_fields_empty_when_inputs_match():
    metadata = {"inputs": {"model_directory": "qwen-genie-w4a16", "version": "0.57.1"}}
    assert list_models.outdated_fields(AI_HUB_INFO, metadata) == []


def test_outdated_fields_reports_missing_inputs():
    assert list_models.outdated_fields(AI_HUB_INFO, {}) == ["model_directory", "version"]


# --------------------------------------------------------------------------- #
# main(): download_metadata and the outdated flag
# --------------------------------------------------------------------------- #
GEMMA_REPO = ("llamacpp", "google", "gemma-4-E2B-it-qat-q4_0-gguf")

CURRENT_METADATA = """\
models:
- downloaded_at: '2026-08-03T09:41:12Z'
  handler: hf-handler
  model_id: llamacpp:gemma-4-E2B_q4_0-it
  model_origin: built_in
  files:
  - gemma-4-E2B_q4_0-it.gguf
  inputs:
    model_url: "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/main/gemma-4-E2B_q4_0-it.gguf"
    models_repository: llamacpp
    model_directory: google/gemma-4-E2B-it-qat-q4_0-gguf
"""


def _install_gemma(models_dir, metadata_text=None):
    repo = os.path.join(str(models_dir), *GEMMA_REPO)
    _make_gguf(os.path.join(repo, "gemma-4-E2B_q4_0-it.gguf"))
    if metadata_text is not None:
        _write_metadata_file(repo, metadata_text)
    return repo


def _gemma_entry(models):
    entries = [m for m in models if m["id"] == "llamacpp:gemma-4-E2B_q4_0-it"]
    assert len(entries) == 1
    return entries[0]


def test_main_surfaces_download_metadata(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _install_gemma(models_dir, CURRENT_METADATA)

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is True
    assert entry["download_metadata"]["model_id"] == "llamacpp:gemma-4-E2B_q4_0-it"
    assert entry["download_metadata"]["inputs"]["models_repository"] == "llamacpp"
    # The declaration is unchanged since the download.
    assert entry["outdated"] is False
    assert "outdated_fields" not in entry


def test_main_flags_outdated_when_inputs_differ(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    # Downloaded from a different (older) revision than the YAML now declares.
    _install_gemma(models_dir, CURRENT_METADATA.replace("/blob/main/", "/blob/0ldsha/"))

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is True
    assert entry["outdated"] is True
    assert entry["outdated_fields"] == ["model_url"]


def test_main_no_metadata_key_when_absent(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _install_gemma(models_dir)

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is True
    # A legacy install: unknown, not "up to date".
    assert "download_metadata" not in entry
    assert "outdated" not in entry


def test_main_corrupt_metadata_is_ignored(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _install_gemma(models_dir, "a: b: c\n")

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is True
    assert "download_metadata" not in entry


def test_main_never_emits_internal_variables(monkeypatch, capsys, tmp_path):
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    assert all("variables" not in m for m in models)


def test_main_lists_an_unlisted_model_with_its_metadata(monkeypatch, capsys, tmp_path):
    """A Hugging Face model downloaded ad hoc, with no models-list.yaml entry.

    Any repository can be pulled by --model-key / --model-repo-id / --model-url, so
    the listing must surface it from the filesystem, carry its record, and say
    nothing about whether it is outdated (there is no declaration to compare to).
    """
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    repo = os.path.join(str(models_dir), "llamacpp", "TheBloke", "Mistral-7B-Instruct-v0.2-GGUF")
    _make_gguf(os.path.join(repo, "mistral.Q4_0.gguf"))
    _write_metadata_file(
        repo,
        "models:\n- handler: hf-handler\n  model_id: llamacpp:mistral.Q4_0\n  model_origin: user\n  files: [mistral.Q4_0.gguf]\n",
    )

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entries = [m for m in models if m["id"] == "llamacpp:TheBloke/Mistral-7B-Instruct-v0.2-GGUF/mistral.Q4_0"]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["installed"] is True
    assert entry["model_origin"] == "user"
    assert entry["download_metadata"]["model_origin"] == "user"
    assert "outdated" not in entry
    # The models-list.yaml entries are unaffected.
    assert _gemma_entry(models)["installed"] is False


# --------------------------------------------------------------------------- #
# model_origin
# --------------------------------------------------------------------------- #
def test_main_marks_declared_models_as_builtin(monkeypatch, capsys, tmp_path):
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    assert models
    assert all(m["model_origin"] == "built_in" for m in models)


def test_main_keeps_builtin_origin_after_the_filesystem_merge(monkeypatch, capsys, tmp_path):
    """A declared model found on disk stays curated; the merge must not relabel it."""
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _install_gemma(models_dir, CURRENT_METADATA)

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is True
    assert entry["model_origin"] == "built_in"


def test_main_pre_loaded_models_are_builtin(monkeypatch, capsys, tmp_path):
    yaml_text = 'models:\n - "builtin:asr":\n    name: "Builtin ASR"\n    deployment:\n      handler: "ai-hub-handler"\n      pre-loaded: true\n'
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, yaml_text)
    assert models[0]["model_origin"] == "built_in"


def test_find_llamacpp_models_are_user(tmp_path):
    base = tmp_path / "models"
    _make_gguf(os.path.join(str(base), "llamacpp", "TheBloke", "Mistral-GGUF", "mistral.Q4_0.gguf"))
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    assert results[0]["model_origin"] == "user"


def test_table_shows_the_origin_column(monkeypatch, capsys, tmp_path):
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    monkeypatch.setattr("sys.argv", ["list_models.py", "--models-dir", str(models_dir), "--model-list", str(yaml_path)])
    list_models.main()
    out = capsys.readouterr().out
    assert "ORIGIN" in out
    assert "built_in" in out


# --------------------------------------------------------------------------- #
# runtime and model_publisher
# --------------------------------------------------------------------------- #
SOURCE_YAML = (
    SAMPLE_YAML
    + """\
 - "ei:aihub-based":
    name: "EI project built on an AI Hub model"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "ei-handler"
      platforms:
        - ventunoq:
            variables:
              models_repository: "edge-impulse"
              model_name: "aihub-based.eim"
    metadata:
      model_publisher: "qualcomm-ai-hub"
 - "genie:qwen":
    name: "Qwen"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "ai-hub-handler"
      platforms:
        - ventunoq:
            variables:
              model_type: "genie"
              model_name: "qwen"
              models_repository: "genai"
 - "pose-estimation":
    name: "PoseNet"
    deployment:
      handler: "ai-hub-handler"
      pre-loaded: true
 - "face-detection":
    name: "Face detection"
    deployment:
      handler: "ei-handler"
      pre-loaded: true
"""
)


def _by_id(models):
    return {m["id"]: m for m in models}


def test_main_reports_runtime_and_publisher_per_handler(monkeypatch, capsys, tmp_path):
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SOURCE_YAML)
    by_id = _by_id(models)
    expected = {
        "llamacpp:gemma-4-E2B_q4_0-it": ("llamacpp", "google"),
        "ei:other-model": ("edge-impulse-sdk", "edge-impulse"),
        "ei:aihub-based": ("edge-impulse-sdk", "qualcomm-ai-hub"),
        "genie:qwen": ("qnn", "qualcomm-ai-hub"),
        "pose-estimation": ("qnn", "qualcomm-ai-hub"),
        "face-detection": ("edge-impulse-sdk", "edge-impulse"),
    }
    assert {model_id: (by_id[model_id]["runtime"], by_id[model_id]["model_publisher"]) for model_id in expected} == expected


def test_main_merge_keeps_the_declared_publisher(monkeypatch, capsys, tmp_path):
    """A curated GGUF found on disk keeps the publisher its declaration gives."""
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _install_gemma(models_dir, CURRENT_METADATA)

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is True
    assert (entry["runtime"], entry["model_publisher"]) == ("llamacpp", "google")


def test_find_llamacpp_publisher_from_the_record(tmp_path):
    """An ad-hoc download is published by the owner of the repository it came from."""
    base = tmp_path / "models"
    repo = os.path.join(str(base), "llamacpp", "custom-dir")
    _make_gguf(os.path.join(repo, "Qwen3-8B-Q8_0.gguf"))
    _write_metadata_file(
        repo,
        "models:\n- handler: hf-handler\n  model_id: llamacpp:x\n  model_origin: user\n  files: [Qwen3-8B-Q8_0.gguf]\n"
        "  inputs:\n    model_url: Qwen/Qwen3-8B-GGUF:Q8_0\n    model_directory: custom-dir\n",
    )
    [entry] = list_models.find_llamacpp_models(str(base))
    assert (entry["runtime"], entry["model_publisher"]) == ("llamacpp", "Qwen")


def test_find_llamacpp_publisher_from_the_location_without_record(tmp_path):
    base = tmp_path / "models"
    _make_gguf(os.path.join(str(base), "llamacpp", "unsloth", "gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_0.gguf"))
    [entry] = list_models.find_llamacpp_models(str(base))
    assert (entry["runtime"], entry["model_publisher"]) == ("llamacpp", "unsloth")


def test_find_llamacpp_publisher_of_a_pending_download_from_its_marker(tmp_path):
    base = tmp_path / "models"
    repo = os.path.join(str(base), "llamacpp", "some-dir")
    write_marker(
        repo, handler="hf-handler", models_repository="llamacpp", model_url="https://huggingface.co/TheBloke/Mistral-GGUF/blob/main/mistral.Q4_0.gguf"
    )
    [entry] = list_models.find_llamacpp_models(str(base))
    assert entry["downloading"] is True
    assert (entry["runtime"], entry["model_publisher"]) == ("llamacpp", "TheBloke")


def test_find_llamacpp_canonical_repository_has_no_publisher(tmp_path):
    base = tmp_path / "models"
    _make_gguf(os.path.join(str(base), "llamacpp", "gpt2", "gpt2-Q4_0.gguf"))
    [entry] = list_models.find_llamacpp_models(str(base))
    assert entry["model_publisher"] is None


def test_find_llamacpp_attaches_metadata(tmp_path):
    base = tmp_path / "models"
    repo = os.path.join(str(base), *GEMMA_REPO)
    _make_gguf(os.path.join(repo, "gemma-4-E2B_q4_0-it.gguf"))
    _write_metadata_file(repo, CURRENT_METADATA)
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    assert results[0]["download_metadata"]["handler"] == "hf-handler"


def test_find_llamacpp_attaches_metadata_to_marker_only_entry(tmp_path):
    base = tmp_path / "models"
    repo = base.joinpath(*GEMMA_REPO)
    repo.mkdir(parents=True)
    write_marker(str(repo), handler="hf-handler", model_url="https://hf/repo/gemma-4-E2B_q4_0-it.gguf")
    _write_metadata_file(str(repo), CURRENT_METADATA)
    results = list_models.find_llamacpp_models(str(base))
    assert len(results) == 1
    assert results[0]["downloading"] is True
    assert results[0]["download_metadata"]["handler"] == "hf-handler"


# --------------------------------------------------------------------------- #
# Several quantizations sharing one repository directory, each with its record
# --------------------------------------------------------------------------- #
def _write_quant_record(repo, quantization, files, model_id=None):
    """A record the way hf_downloader writes one: merged, naming its files."""
    write_metadata(
        repo,
        "hf-handler",
        env={"model_url": f"unsloth/Qwen3-0.6B-GGUF:{quantization}", "models_repository": "llamacpp"},
        models_list_path="",
        fallback_model_id=model_id or f"llamacpp:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-{quantization}",
        files=files,
    )


def test_find_llamacpp_attaches_each_quantizations_own_record(tmp_path):
    """Two quantizations in one repository directory: each entry must carry the
    record of its own download, not whichever download happened last."""
    base = tmp_path / "models"
    repo = os.path.join(str(base), "llamacpp", "unsloth", "Qwen3-0.6B-GGUF")
    _make_gguf(os.path.join(repo, "Qwen3-0.6B-Q4_0.gguf"))
    _make_gguf(os.path.join(repo, "Qwen3-0.6B-Q8_0.gguf"))
    _write_quant_record(repo, "Q4_0", ["Qwen3-0.6B-Q4_0.gguf"])
    _write_quant_record(repo, "Q8_0", ["Qwen3-0.6B-Q8_0.gguf"])

    results = {entry["id"]: entry for entry in list_models.find_llamacpp_models(str(base))}

    for quantization in ("Q4_0", "Q8_0"):
        entry = results[f"llamacpp:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-{quantization}"]
        assert entry["download_metadata"]["files"] == [f"Qwen3-0.6B-{quantization}.gguf"]
        assert entry["download_metadata"]["inputs"]["model_url"].endswith(f":{quantization}")


def test_find_llamacpp_does_not_borrow_a_siblings_record(tmp_path):
    """A quantization the records do not claim (installed by an older downloader,
    say) is unknown — reporting a sibling's record would misdescribe it."""
    base = tmp_path / "models"
    repo = os.path.join(str(base), "llamacpp", "unsloth", "Qwen3-0.6B-GGUF")
    _make_gguf(os.path.join(repo, "Qwen3-0.6B-Q4_0.gguf"))
    _make_gguf(os.path.join(repo, "Qwen3-0.6B-Q8_0.gguf"))
    _write_quant_record(repo, "Q4_0", ["Qwen3-0.6B-Q4_0.gguf"])

    results = {entry["id"]: entry for entry in list_models.find_llamacpp_models(str(base))}

    assert "download_metadata" in results["llamacpp:unsloth/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0"]
    # Unclaimed means unrecorded: out-of-the-box treatment — stem name, no record.
    assert "download_metadata" not in results["llamacpp:Qwen3-0.6B-Q8_0"]


def test_model_metadata_picks_the_entrys_own_record(tmp_path):
    """Two curated entries share the repository directory; each reads its own record."""
    base = tmp_path / "models"
    repo = os.path.join(str(base), "llamacpp", "unsloth", "Qwen3-0.6B-GGUF")
    _write_quant_record(repo, "Q4_0", ["Qwen3-0.6B-Q4_0.gguf"], model_id="llamacpp:entry-q4")
    _write_quant_record(repo, "Q8_0", ["Qwen3-0.6B-Q8_0.gguf"], model_id="llamacpp:entry-q8")
    model_info = {"model_directory": "unsloth/Qwen3-0.6B-GGUF", "models_repository": "llamacpp"}

    q4 = list_models.model_metadata(dict(model_info, id="llamacpp:entry-q4"), str(base))
    assert q4["files"] == ["Qwen3-0.6B-Q4_0.gguf"]
    q8 = list_models.model_metadata(dict(model_info, id="llamacpp:entry-q8"), str(base))
    assert q8["files"] == ["Qwen3-0.6B-Q8_0.gguf"]
    # An entry none of the records name gets no record — never a sibling's, whose
    # inputs would flag this model as outdated against the wrong download.
    assert list_models.model_metadata(dict(model_info, id="llamacpp:entry-q2"), str(base)) is None


def test_main_supported_board_filter(monkeypatch, capsys, tmp_path):
    yaml_text = (
        SAMPLE_YAML
        + """\
 - "ei:unoq-only":
    name: "Uno Q only"
    supported_boards: ["unoq"]
    deployment:
      handler: "ei-handler"
      platforms:
        - unoq:
            variables:
              models_repository: "models/edge-impulse"
              model_name: "unoq-only.eim"
"""
    )
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, yaml_text, extra_args=["--supported-board", "ventunoq"])
    ids = {m["id"] for m in models}
    assert "ei:unoq-only" not in ids
    assert "llamacpp:gemma-4-E2B_q4_0-it" in ids


def test_main_installed_only_filter(monkeypatch, capsys, tmp_path):
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _make_gguf(str(models_dir / "llamacpp" / "google" / "gemma-4-E2B-it-qat-q4_0-gguf" / "gemma-4-E2B_q4_0-it.gguf"))
    monkeypatch.setattr(
        "sys.argv",
        [
            "list_models.py",
            "--models-dir",
            str(models_dir),
            "--model-list",
            str(yaml_path),
            "--json",
            "--installed-only",
        ],
    )
    list_models.main()
    models = json.loads(capsys.readouterr().out)["models"]
    assert models
    assert all(m["installed"] for m in models)


# --------------------------------------------------------------------------- #
# Identical GGUF file names from different repositories
# --------------------------------------------------------------------------- #
def test_find_llamacpp_same_file_name_in_two_repos_lists_two_models(tmp_path):
    """Two repositories publishing the same file name are two models, not one.

    Each gets a path-qualified id with its own path, size and download record —
    the file-stem id would alias them, and delete/status/size would act on
    whichever file happened to win.
    """
    base = tmp_path / "models"
    unsloth = base / "llamacpp" / "unsloth" / "SmolLM2-GGUF"
    bartowski = base / "llamacpp" / "bartowski" / "SmolLM2-GGUF"
    _make_gguf(str(unsloth / "SmolLM2-Q4_K_M.gguf"), size_bytes=1024 * 1024)
    _make_gguf(str(bartowski / "SmolLM2-Q4_K_M.gguf"), size_bytes=2 * 1024 * 1024)
    _write_metadata_file(
        str(unsloth),
        "models:\n- model_origin: user\n  files: [SmolLM2-Q4_K_M.gguf]\n  inputs:\n    model_url: llamacpp:unsloth/SmolLM2-GGUF:Q4_K_M\n",
    )
    _write_metadata_file(
        str(bartowski),
        "models:\n- model_origin: user\n  files: [SmolLM2-Q4_K_M.gguf]\n  inputs:\n    model_url: llamacpp:bartowski/SmolLM2-GGUF:Q4_K_M\n",
    )

    results = {entry["id"]: entry for entry in list_models.find_llamacpp_models(str(base))}

    assert set(results) == {
        "llamacpp:unsloth/SmolLM2-GGUF/SmolLM2-Q4_K_M",
        "llamacpp:bartowski/SmolLM2-GGUF/SmolLM2-Q4_K_M",
    }
    for owner, size in (("unsloth", 1.0), ("bartowski", 2.0)):
        entry = results[f"llamacpp:{owner}/SmolLM2-GGUF/SmolLM2-Q4_K_M"]
        assert entry["path"].endswith(f"{owner}/SmolLM2-GGUF/SmolLM2-Q4_K_M.gguf")
        assert entry["disk_size_mb"] == size
        # Each entry carries its own download record, never the other repository's.
        assert owner in entry["download_metadata"]["inputs"]["model_url"]


def test_main_lists_same_named_ad_hoc_downloads_separately(monkeypatch, capsys, tmp_path):
    """The reported bug: two ad-hoc downloads sharing a file name merged into one entry."""
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _make_gguf(str(models_dir / "llamacpp" / "unsloth" / "SmolLM2-GGUF" / "SmolLM2-Q4_K_M.gguf"))
    _make_gguf(str(models_dir / "llamacpp" / "bartowski" / "SmolLM2-GGUF" / "SmolLM2-Q4_K_M.gguf"))
    _record_install(models_dir / "llamacpp" / "unsloth" / "SmolLM2-GGUF", "user", ["SmolLM2-Q4_K_M.gguf"])
    _record_install(models_dir / "llamacpp" / "bartowski" / "SmolLM2-GGUF", "user", ["SmolLM2-Q4_K_M.gguf"])

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    smol = sorted(m["id"] for m in models if "SmolLM2" in m["id"])
    assert smol == [
        "llamacpp:bartowski/SmolLM2-GGUF/SmolLM2-Q4_K_M",
        "llamacpp:unsloth/SmolLM2-GGUF/SmolLM2-Q4_K_M",
    ]


def test_main_ad_hoc_download_cannot_masquerade_as_a_declared_model(monkeypatch, capsys, tmp_path):
    """A file named like a curated model, from another repository, is not that model.

    The declared entry stays not-installed and the ad-hoc file is listed under a
    path-qualified id: merging them would let delete/status act on the wrong files.
    """
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _make_gguf(str(models_dir / "llamacpp" / "bartowski" / "gemma-clone-GGUF" / "gemma-4-E2B_q4_0-it.gguf"))

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    assert _gemma_entry(models)["installed"] is False
    clones = [m for m in models if m["id"] == "llamacpp:bartowski/gemma-clone-GGUF/gemma-4-E2B_q4_0-it"]
    assert len(clones) == 1
    assert clones[0]["installed"] is True
    assert clones[0]["model_origin"] == "user"


def test_main_declared_model_merges_next_to_its_same_named_clone(monkeypatch, capsys, tmp_path):
    """With both the declared file and a same-named clone on disk, each keeps its identity."""
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _install_gemma(models_dir)
    _make_gguf(str(models_dir / "llamacpp" / "bartowski" / "gemma-clone-GGUF" / "gemma-4-E2B_q4_0-it.gguf"))

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    gemma = _gemma_entry(models)
    assert gemma["installed"] is True
    assert gemma["path"].endswith("google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf")
    clones = [m for m in models if m["id"] == "llamacpp:bartowski/gemma-clone-GGUF/gemma-4-E2B_q4_0-it"]
    assert len(clones) == 1


def test_main_merges_a_pending_declared_download_by_location(monkeypatch, capsys, tmp_path):
    """A curated download in progress (marker, no GGUF yet) folds into its entry."""
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    repo = os.path.join(str(models_dir), *GEMMA_REPO)
    os.makedirs(repo)
    write_marker(
        str(repo),
        handler="hf-handler",
        model_url="https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/main/gemma-4-E2B_q4_0-it.gguf",
    )

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is False
    assert entry["downloading"] is True
    assert entry["model_origin"] == "built_in"


def test_main_never_emits_location_keys(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    _install_gemma(models_dir)
    _make_gguf(str(models_dir / "llamacpp" / "TheBloke" / "Mistral-GGUF" / "mistral.Q4_0.gguf"))

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    assert all(not key.startswith("_") for m in models for key in m)


def test_main_supports_promoting_an_ad_hoc_model_to_the_curated_list(monkeypatch, capsys, tmp_path):
    """An ad-hoc install adopted by a later catalog release becomes that curated model.

    Nothing on the board changes — the same files and record are re-read against the
    new catalog: the entry lists as installed under its curated id (the old path
    id disappears), and the recorded inputs, made against no declaration, flag it
    outdated so the host can offer the pinned re-download.
    """
    promoted_yaml = (
        SAMPLE_YAML
        + """\
 - "llamacpp:SmolLM2-135M-Instruct-Q4_K_M":
    name: "SmolLM2 135M"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "hf-handler"
      platforms:
        - ventunoq:
            variables:
              model_url: "https://huggingface.co/unsloth/SmolLM2-135M-Instruct-GGUF/blob/pinned0sha/SmolLM2-135M-Instruct-Q4_K_M.gguf"
              models_repository: "llamacpp"
              model_directory: "unsloth/SmolLM2-135M-Instruct-GGUF"
"""
    )
    # Release N: downloaded ad hoc, no catalog entry.
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    repo = models_dir / "llamacpp" / "unsloth" / "SmolLM2-135M-Instruct-GGUF"
    _make_gguf(str(repo / "SmolLM2-135M-Instruct-Q4_K_M.gguf"))
    _write_metadata_file(
        str(repo),
        "models:\n"
        "- model_origin: user\n"
        "  model_id: llamacpp:unsloth/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct-Q4_K_M\n"
        "  files: [SmolLM2-135M-Instruct-Q4_K_M.gguf]\n"
        "  inputs:\n"
        "    model_url: llamacpp:unsloth/SmolLM2-135M-Instruct-GGUF:Q4_K_M\n"
        "    models_repository: llamacpp\n"
        "    model_directory: unsloth/SmolLM2-135M-Instruct-GGUF\n",
    )
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    assert [m["id"] for m in models if "SmolLM2" in m["id"]] == ["llamacpp:unsloth/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct-Q4_K_M"]

    # Release N+1: the catalog now declares the same location.
    list_models._SEARCH_DIR_CACHE.clear()
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, promoted_yaml)
    smol = [m for m in models if "SmolLM2" in m["id"]]
    assert len(smol) == 1
    entry = smol[0]
    assert entry["id"] == "llamacpp:SmolLM2-135M-Instruct-Q4_K_M"
    assert entry["model_origin"] == "built_in"
    assert entry["installed"] is True
    # Downloaded with the ad-hoc inputs, not the pinned URL the entry declares.
    assert entry["outdated"] is True
    assert entry["outdated_fields"] == ["model_url"]


MULTI_BOARD_YAML = """\
models:
 - "llamacpp:multi-Q4_0":
    name: "Multi board"
    supported_boards: ["ventunoq", "unoq"]
    deployment:
      handler: "hf-handler"
      platforms:
        - ventunoq:
            variables:
              model_url: "https://huggingface.co/org/multi-gguf/blob/ventunosha/multi-Q4_0.gguf"
              models_repository: "llamacpp"
              model_directory: "org/multi-gguf"
        - unoq:
            variables:
              model_url: "https://huggingface.co/org/multi-gguf/blob/unosha/multi-Q4_0.gguf"
              models_repository: "llamacpp"
              model_directory: "org/multi-gguf"
"""


def test_main_lists_a_multi_platform_entry_once(monkeypatch, capsys, tmp_path):
    """An entry declaring several board platforms is one model, not one row per board."""
    models_dir, models = _run_main(monkeypatch, capsys, tmp_path, MULTI_BOARD_YAML)
    assert [m["id"] for m in models] == ["llamacpp:multi-Q4_0"]

    # And the single row is the one the filesystem merge updates.
    _make_gguf(str(models_dir / "llamacpp" / "org" / "multi-gguf" / "multi-Q4_0.gguf"))
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, MULTI_BOARD_YAML)
    assert len(models) == 1
    assert models[0]["installed"] is True


def test_main_dedup_prefers_the_platform_of_the_listed_board(monkeypatch, capsys, tmp_path):
    """When per-board variables differ, the outdated check must use this board's."""
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, MULTI_BOARD_YAML)
    repo = models_dir / "llamacpp" / "org" / "multi-gguf"
    _make_gguf(str(repo / "multi-Q4_0.gguf"))
    # Downloaded from the revision the unoq platform declares.
    _write_metadata_file(
        str(repo),
        "models:\n"
        "- model_id: llamacpp:multi-Q4_0\n"
        "  files: [multi-Q4_0.gguf]\n"
        "  inputs:\n"
        '    model_url: "https://huggingface.co/org/multi-gguf/blob/unosha/multi-Q4_0.gguf"\n'
        "    models_repository: llamacpp\n"
        "    model_directory: org/multi-gguf\n",
    )

    monkeypatch.setenv("BOARD_NAME", "unoq")
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, MULTI_BOARD_YAML)
    assert models[0]["outdated"] is False

    monkeypatch.setenv("BOARD_NAME", "ventunoq")
    list_models._SEARCH_DIR_CACHE.clear()
    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, MULTI_BOARD_YAML)
    assert models[0]["outdated"] is True
    assert models[0]["outdated_fields"] == ["model_url"]


def test_gguf_basename():
    url = "https://huggingface.co/org/repo/blob/main/model-Q4_0.gguf"
    assert list_models.gguf_basename(url) == "model-Q4_0.gguf"
    assert list_models.gguf_basename(url + "?download=true") == "model-Q4_0.gguf"
    # A compact key pins a file only when its quantization field names one.
    assert list_models.gguf_basename("llamacpp:org/repo:model-Q4_0.gguf") == "model-Q4_0.gguf"
    assert list_models.gguf_basename("llamacpp:org/repo:Q4_K_M") is None
    assert list_models.gguf_basename("org/repo") is None
    assert list_models.gguf_basename("") is None


def test_main_missing_yaml_exits(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        ["list_models.py", "--model-list", str(tmp_path / "nope.yaml"), "--json"],
    )
    with pytest.raises(SystemExit) as exc:
        list_models.main()
    assert exc.value.code == 1


# --------------------------------------------------------------------------- #
# size_mb: one size on every entry, whatever the handler and the state
# --------------------------------------------------------------------------- #
MIB = 1024 * 1024

SIZE_YAML = (
    SOURCE_YAML
    + """\
 - "ei:installed":
    name: "Installed EI model"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "ei-handler"
      platforms:
        - ventunoq:
            variables:
              models_repository: "edge-impulse"
              model_name: "installed.eim"
    metadata:
      model_size_mb: 99
 - "ei:downloading":
    name: "EI model being downloaded"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "ei-handler"
      platforms:
        - ventunoq:
            variables:
              models_repository: "edge-impulse"
              model_name: "downloading.eim"
    metadata:
      model_size_mb: 42
"""
)


def _size_fixture(models_dir):
    """One model per state: installed / downloading / absent, curated / ad hoc."""
    ei = os.path.join(str(models_dir), "edge-impulse")
    _make_gguf(os.path.join(ei, "installed", "installed.eim"), size_bytes=2 * MIB)
    _make_gguf(os.path.join(ei, "downloading", "downloading.eim"), size_bytes=MIB // 2)  # partial
    write_marker(os.path.join(ei, "downloading"), handler="ei-handler")
    # Ad-hoc Hugging Face models: one installed, one whose download has not landed a file yet.
    _make_gguf(os.path.join(str(models_dir), "llamacpp", "TheBloke", "Mistral-GGUF", "mistral.Q4_0.gguf"), size_bytes=3 * MIB)
    write_marker(
        os.path.join(str(models_dir), "llamacpp", "unsloth", "Qwen3-0.6B-GGUF"),
        handler="hf-handler",
        model_url="unsloth/Qwen3-0.6B-GGUF:Q4_0",
        file_patterns=["*Q4_0*.gguf"],
        size_mb=380.5,
    )


def test_main_every_entry_has_size_mb(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SIZE_YAML)
    _size_fixture(models_dir)
    list_models._SEARCH_DIR_CACHE.clear()

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SIZE_YAML)

    assert models
    assert all("size_mb" in m for m in models)
    by_id = _by_id(models)
    # Installed: what it measures on disk, not what the catalog declares.
    assert by_id["ei:installed"]["size_mb"] == 2.0
    assert by_id["ei:installed"]["disk_size_mb"] == 2.0
    # Downloading: the declared size; the partial file is not measured at all.
    assert by_id["ei:downloading"]["size_mb"] == 42.0
    assert isinstance(by_id["ei:downloading"]["size_mb"], float)
    assert "disk_size_mb" not in by_id["ei:downloading"]
    # Absent and pre-loaded: the declared size.
    assert by_id["llamacpp:gemma-4-E2B_q4_0-it"]["size_mb"] == 3430.0
    # Undeclared and absent: nothing to tell, and still the key is there.
    assert by_id["pose-estimation"]["size_mb"] is None
    # Ad hoc: measured once installed, and the marker's expected size before that.
    assert by_id["llamacpp:mistral.Q4_0"]["size_mb"] == 3.0
    pending = [m for m in models if m.get("downloading") and m["model_origin"] == "user"]
    assert [m["size_mb"] for m in pending] == [380.5]


def test_main_merged_curated_gguf_reports_what_it_measures(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    repo = _install_gemma(models_dir, CURRENT_METADATA)
    _make_gguf(os.path.join(repo, "gemma-4-E2B_q4_0-it.gguf"), size_bytes=5 * MIB)

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    entry = _gemma_entry(models)
    assert entry["installed"] is True
    assert entry["size_mb"] == entry["disk_size_mb"] == 5.0
    assert entry["model_size_mb"] == 3430  # the declaration is still reported alongside


def test_find_llamacpp_gguf_and_mmproj_size_matches_the_download_event(tmp_path):
    """The drift test: the size the HF downloader reports on completion is the listing's."""
    from hugging_face.hf_downloader import downloaded_size_mb

    base = tmp_path / "models"
    repo = base / "llamacpp" / "org" / "vlm-GGUF"
    files = [str(repo / "vlm-Q4_0.gguf"), str(repo / "mmproj-F16.gguf")]
    _make_gguf(files[0], size_bytes=3 * 1024 + 1)  # sizes chosen so per-file rounding would drift
    _make_gguf(files[1], size_bytes=3 * 1024 + 1)

    _text, multimodal = list_models.find_llamacpp_models(str(base))
    assert multimodal["size_mb"] == multimodal["disk_size_mb"] == downloaded_size_mb(files) == 0.01


def test_table_shows_size_mb(monkeypatch, capsys, tmp_path):
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    monkeypatch.setattr("sys.argv", ["list_models.py", "--models-dir", str(models_dir), "--model-list", str(yaml_path)])
    list_models.main()
    assert "3430.00" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# handler: always a handler models-handlers.yaml defines
# --------------------------------------------------------------------------- #
REPO_MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "models"))
MODELS_HANDLERS = os.path.join(REPO_MODELS_DIR, "models-handlers.yaml")


def _defined_handlers():
    import yaml

    with open(MODELS_HANDLERS, encoding="utf-8") as f:
        return {name for item in yaml.safe_load(f)["handlers"] for name in item}


@pytest.mark.skipif(not os.path.isfile(MODELS_HANDLERS), reason="models/models-handlers.yaml not available")
def test_main_reports_only_handlers_models_handlers_defines(monkeypatch, capsys, tmp_path):
    """The host runs an entry's actions through its handler: a GGUF found on disk is
    an hf-handler model, never an undefined "llamacpp" handler."""
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SIZE_YAML)
    _size_fixture(models_dir)
    list_models._SEARCH_DIR_CACHE.clear()

    _models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SIZE_YAML)

    assert {m["handler"] for m in models if m["model_origin"] == "user"} == {"hf-handler"}
    assert {m["handler"] for m in models} <= _defined_handlers()


@pytest.mark.skipif(not os.path.isfile(MODELS_HANDLERS), reason="models/models-handlers.yaml not available")
def test_catalog_declares_only_defined_handlers():
    entries = list_models.load_models_list(os.path.join(REPO_MODELS_DIR, "models-list.yaml"))
    declared = {data["deployment"]["handler"] for entry in entries for data in entry.values() if data.get("deployment")}
    assert declared <= _defined_handlers()


# --------------------------------------------------------------------------- #
# The materialized listing: models.yaml in the models root
# --------------------------------------------------------------------------- #
def _gemma_path(models_dir):
    return models_dir / "llamacpp" / "google" / "gemma-4-E2B-it-qat-q4_0-gguf" / "gemma-4-E2B_q4_0-it.gguf"


def test_write_materializes_the_printed_listing(monkeypatch, capsys, tmp_path):
    """The file holds the models the list action prints, as YAML under its header."""
    models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML, ["--write"])

    text = (models_dir / list_models.LISTING_NAME).read_text()
    assert text.startswith("# Written by the Arduino models-downloader")
    assert yaml.safe_load(text) == {"bricks_release_version": None, "models": models}
    assert not (models_dir / f"{list_models.LISTING_NAME}.tmp").exists()


@pytest.mark.parametrize("version", ["0.14.0", "1.0", "dev-model-list-cache"])
def test_listing_names_the_release_that_wrote_it(monkeypatch, tmp_path, version):
    """Every release rewrites the one file from its own catalog, and says which release it is."""
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    listing = models_dir / list_models.LISTING_NAME

    monkeypatch.setenv(list_models.RELEASE_VERSION_ENV, "0.13.0")
    list_models.refresh_listing(str(models_dir), str(yaml_path))
    monkeypatch.setenv(list_models.RELEASE_VERSION_ENV, version)
    list_models.refresh_listing(str(models_dir), str(yaml_path))

    written = yaml.safe_load(listing.read_text())
    # Leading, so a reader can tell the release before the models, and a string even
    # when it reads as a number.
    assert list(written) == ["bricks_release_version", "models"]
    assert written["bricks_release_version"] == version


def test_listing_written_outside_the_image_names_no_release(monkeypatch, tmp_path):
    """An empty version is no release, like an unset one: it matches none."""
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setenv(list_models.RELEASE_VERSION_ENV, "")

    list_models.refresh_listing(str(models_dir), str(yaml_path))

    assert yaml.safe_load((models_dir / list_models.LISTING_NAME).read_text())["bricks_release_version"] is None


def test_write_ignores_the_installed_filters(monkeypatch, capsys, tmp_path):
    """The file always holds every model: readers filter it themselves."""
    models_dir, models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML, ["--write", "--installed-only"])

    assert models == []
    written = yaml.safe_load((models_dir / list_models.LISTING_NAME).read_text())["models"]
    assert {m["id"] for m in written} == {"llamacpp:gemma-4-E2B_q4_0-it", "ei:other-model"}


def test_listing_without_write_leaves_no_file(monkeypatch, capsys, tmp_path):
    models_dir, _models = _run_main(monkeypatch, capsys, tmp_path, SAMPLE_YAML)
    assert not (models_dir / list_models.LISTING_NAME).exists()


def test_refresh_writes_the_listing_of_board_name_and_prints_nothing(monkeypatch, capsys, tmp_path):
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setenv("BOARD_NAME", "unoq")  # supported by neither entry
    monkeypatch.setattr("sys.argv", ["list_models.py", "--models-dir", str(models_dir), "--model-list", str(yaml_path), "--refresh"])

    list_models.main()

    assert capsys.readouterr().out == ""
    assert yaml.safe_load((models_dir / list_models.LISTING_NAME).read_text()) == {"bricks_release_version": None, "models": []}


def test_refresh_sees_what_changed_since_the_previous_build(tmp_path):
    """One process refreshes at the start and at the end of a download: no stale scan."""
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    list_models.refresh_listing(str(models_dir), str(yaml_path))
    _make_gguf(str(_gemma_path(models_dir)))
    list_models.refresh_listing(str(models_dir), str(yaml_path))

    written = yaml.safe_load((models_dir / list_models.LISTING_NAME).read_text())["models"]
    (gemma,) = [m for m in written if m["id"] == "llamacpp:gemma-4-E2B_q4_0-it"]
    assert gemma["installed"] is True


@pytest.mark.parametrize("missing", ["models_dir", "yaml_path"])
def test_refresh_writes_nothing_outside_the_container(tmp_path, missing):
    yaml_path = tmp_path / "models-list.yaml"
    models_dir = tmp_path / "models"
    if missing != "yaml_path":
        yaml_path.write_text(SAMPLE_YAML)
    if missing != "models_dir":
        models_dir.mkdir()

    assert list_models.refresh_listing(str(models_dir), str(yaml_path)) is None
    assert not (models_dir / list_models.LISTING_NAME).exists()


def test_refresh_never_fails_the_action(monkeypatch, capsys, tmp_path):
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    def _boom(*_args):
        raise OSError("read-only file system")

    monkeypatch.setattr(list_models, "write_listing", _boom)

    assert list_models.refresh_listing(str(models_dir), str(yaml_path)) is None
    captured = capsys.readouterr()
    assert captured.out == ""
    (event,) = [json.loads(line) for line in captured.err.splitlines()]
    assert event["event"] == "info"
    assert "read-only file system" in event["description"]


def test_a_listing_that_cannot_be_written_on_a_full_disk_leaves_nothing_behind(capsys, tmp_path, full_disk):
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    assert list_models.refresh_listing(str(models_dir), str(yaml_path)) is None

    assert sorted(p.name for p in models_dir.iterdir()) == [list_models.LISTING_LOCK_NAME]
    assert "No space left on device" in capsys.readouterr().err


def test_refresh_at_exit_registers_once(exit_refreshes):
    list_models.refresh_listing_at_exit()
    list_models.refresh_listing_at_exit()
    assert exit_refreshes == [list_models.refresh_listing]


def test_writer_waits_for_a_reader_holding_the_lock(tmp_path):
    """A reader's shared lock on the lock file keeps the listing from changing under it."""
    import fcntl
    import threading

    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    listing = models_dir / list_models.LISTING_NAME

    with open(models_dir / list_models.LISTING_LOCK_NAME, "a") as reader_lock:
        fcntl.flock(reader_lock, fcntl.LOCK_SH)
        writer = threading.Thread(target=list_models.refresh_listing, args=(str(models_dir), str(yaml_path)))
        writer.start()
        writer.join(timeout=0.5)
        assert writer.is_alive()
        assert not listing.exists()
    writer.join(timeout=5)

    assert not writer.is_alive()
    assert listing.is_file()


def test_refresh_from_a_handler_container_writes_what_the_list_action_writes(monkeypatch, capsys, tmp_path):
    """A handler sees the root at /models-root: the file still reads as listed from /models."""
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    root = tmp_path / "models-root"
    _make_gguf(str(_gemma_path(root)))
    _make_gguf(str(root / "llamacpp" / "org" / "repo" / "m-Q4_0.gguf"))
    _make_gguf(str(root / "llamacpp" / "org" / "repo" / "mmproj-BF16.gguf"))

    list_models.refresh_listing(str(root), str(yaml_path))
    refreshed = (root / list_models.LISTING_NAME).read_text()

    monkeypatch.setattr("sys.argv", ["list_models.py", "--models-dir", str(root), "--model-list", str(yaml_path), "--json", "--write"])
    list_models.main()
    capsys.readouterr()
    listed = (root / list_models.LISTING_NAME).read_text().replace(str(root), "/models")

    assert refreshed == listed
    paths = [m[k] for m in yaml.safe_load(refreshed)["models"] for k in ("path", "mmproj") if k in m]
    assert paths and all(p.startswith("/models/llamacpp/") for p in paths)


def test_refresh_writes_into_the_models_root_mount_never_into_models(monkeypatch, tmp_path):
    """In a handler container /models is one repository: --refresh reads /models-root only."""
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(SAMPLE_YAML)
    root = tmp_path / "models-root"
    root.mkdir()
    repository = tmp_path / "models"
    repository.mkdir()
    monkeypatch.setattr(list_models, "MODELS_ROOT_DIR", str(root))
    monkeypatch.setattr(list_models, "MODELS_BASE_DIR", str(repository))
    monkeypatch.setattr("sys.argv", ["list_models.py", "--model-list", str(yaml_path), "--refresh"])

    list_models.main()

    assert (root / list_models.LISTING_NAME).is_file()
    assert not (repository / list_models.LISTING_NAME).exists()


# --------------------------------------------------------------------------- #
# The text and the multimodal model of one GGUF
#
# The catalog declares gemma-4-E4B twice on the same file: the text model, and the
# multimodal model that adds the projector. Each is installed, downloading or absent
# on its own, and each merges into its own entry.
# --------------------------------------------------------------------------- #
E4B_DIR = "google/gemma-4-E4B-it-qat-q4_0-gguf"
E4B_TEXT = "gemma-4-E4B_q4_0-it.gguf"
E4B_MMPROJ = "gemma-4-E4B-it-mmproj.gguf"
E4B_TEXT_URL = f"https://huggingface.co/{E4B_DIR}/blob/e998672c/{E4B_TEXT}"
E4B_MMPROJ_URL = f"https://huggingface.co/{E4B_DIR}/blob/4b4a2c1d/{E4B_MMPROJ}"
E4B_TEXT_ID = "llamacpp:gemma-4-E4B_q4_0-it"
E4B_MULTIMODAL_ID = "llamacpp:gemma-4-E4B_q4_0-it-multimodal"

E4B_YAML = f"""\
models:
 - "{E4B_TEXT_ID}":
    name: "Gemma 4 E4B"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "hf-handler"
      platforms:
        - ventunoq:
            variables:
              model_url: "{E4B_TEXT_URL}"
              models_repository: "llamacpp"
              model_directory: "{E4B_DIR}"
    metadata:
      model_size_mb: 4917
 - "{E4B_MULTIMODAL_ID}":
    name: "Gemma 4 E4B Multimodal"
    supported_boards: ["ventunoq"]
    deployment:
      handler: "hf-handler"
      platforms:
        - ventunoq:
            variables:
              model_url: "{E4B_TEXT_URL}"
              model_mmproj_url: "{E4B_MMPROJ_URL}"
              models_repository: "llamacpp"
              model_directory: "{E4B_DIR}"
    metadata:
      model_size_mb: 5862
"""


def _e4b_listing(tmp_path, *files, records=(), marker_patterns=None):
    """List a models root holding *files* of the E4B repository, its *records* and marker."""
    yaml_path = tmp_path / "models-list.yaml"
    yaml_path.write_text(E4B_YAML)
    models_dir = tmp_path / "models"
    repo = models_dir / "llamacpp" / E4B_DIR
    repo.mkdir(parents=True)
    for name in files:
        _make_gguf(str(repo / name), size_bytes=1024 * 1024)
    for model_id, record_files, env in records:
        write_metadata(
            str(repo), "hf-handler", env=env, models_list_path="", identity={"model_id": model_id, "model_origin": "built_in"}, files=record_files
        )
    if marker_patterns is not None:
        write_marker(
            str(repo),
            handler="hf-handler",
            models_repository="llamacpp",
            model_directory=E4B_DIR,
            model_url=E4B_TEXT_URL,
            file_patterns=marker_patterns,
        )
    return {m["id"]: m for m in list_models.build_listing(str(models_dir), str(yaml_path), "ventunoq")}


E4B_TEXT_ENV = {"model_url": E4B_TEXT_URL, "models_repository": "llamacpp", "model_directory": E4B_DIR}
E4B_MULTIMODAL_ENV = {**E4B_TEXT_ENV, "model_mmproj_url": E4B_MMPROJ_URL}
E4B_TEXT_RECORD = (E4B_TEXT_ID, [E4B_TEXT], E4B_TEXT_ENV)
E4B_MULTIMODAL_RECORD = (E4B_MULTIMODAL_ID, [E4B_MMPROJ, E4B_TEXT], E4B_MULTIMODAL_ENV)


def test_the_text_model_alone_does_not_install_the_multimodal_one(tmp_path):
    listed = _e4b_listing(tmp_path, E4B_TEXT, records=[E4B_TEXT_RECORD])

    assert listed[E4B_TEXT_ID]["installed"] is True
    assert listed[E4B_MULTIMODAL_ID]["installed"] is False
    assert set(listed) == {E4B_TEXT_ID, E4B_MULTIMODAL_ID}


def test_both_models_of_one_gguf_are_installed_each_with_its_own_record(tmp_path):
    """The reported bug: the multimodal model never read as installed, because the
    one GGUF was matched to the text entry only."""
    listed = _e4b_listing(tmp_path, E4B_TEXT, E4B_MMPROJ, records=[E4B_TEXT_RECORD, E4B_MULTIMODAL_RECORD])

    text, multimodal = listed[E4B_TEXT_ID], listed[E4B_MULTIMODAL_ID]
    assert set(listed) == {E4B_TEXT_ID, E4B_MULTIMODAL_ID}
    assert text["installed"] is multimodal["installed"] is True
    assert text["path"] == multimodal["path"]
    assert "mmproj" not in text
    assert multimodal["mmproj"].endswith(E4B_MMPROJ)
    assert text["disk_size_mb"] == 1.0
    assert multimodal["disk_size_mb"] == 2.0
    assert text["download_metadata"]["model_id"] == E4B_TEXT_ID
    assert multimodal["download_metadata"]["model_id"] == E4B_MULTIMODAL_ID
    assert text["outdated"] is multimodal["outdated"] is False


def test_a_projector_fetched_over_the_text_model_leaves_it_installed(tmp_path):
    """Only the projector is in flight: the text model stays usable throughout."""
    listed = _e4b_listing(tmp_path, E4B_TEXT, records=[E4B_TEXT_RECORD], marker_patterns=[E4B_MMPROJ])

    assert listed[E4B_TEXT_ID]["installed"] is True
    assert listed[E4B_TEXT_ID]["downloading"] is False
    assert listed[E4B_MULTIMODAL_ID]["installed"] is False
    assert listed[E4B_MULTIMODAL_ID]["downloading"] is True


def test_a_fresh_multimodal_download_reads_as_the_multimodal_model_downloading(tmp_path):
    listed = _e4b_listing(tmp_path, marker_patterns=[E4B_TEXT, E4B_MMPROJ])

    assert listed[E4B_MULTIMODAL_ID]["downloading"] is True
    assert listed[E4B_TEXT_ID]["installed"] is False


def test_the_text_model_deleted_while_the_multimodal_stays_is_not_installed(tmp_path):
    """Its GGUF is still there, needed by the multimodal model, but the records say only
    the multimodal one was downloaded: the listing must not say the text model is."""
    listed = _e4b_listing(tmp_path, E4B_TEXT, E4B_MMPROJ, records=[E4B_MULTIMODAL_RECORD])

    text, multimodal = listed[E4B_TEXT_ID], listed[E4B_MULTIMODAL_ID]
    assert text["installed"] is False
    assert "disk_size_mb" not in text
    assert text["size_mb"] == 4917.0  # the declared size, as for any model not installed
    assert "download_metadata" not in text
    assert multimodal["installed"] is True
    assert multimodal["download_metadata"]["model_id"] == E4B_MULTIMODAL_ID


def test_a_projector_next_to_the_text_model_does_not_install_the_multimodal_one(tmp_path):
    """The projector is on disk (copied by hand) but only the text model was downloaded."""
    listed = _e4b_listing(tmp_path, E4B_TEXT, E4B_MMPROJ, records=[E4B_TEXT_RECORD])

    assert listed[E4B_TEXT_ID]["installed"] is True
    assert listed[E4B_MULTIMODAL_ID]["installed"] is False
    assert "download_metadata" not in listed[E4B_MULTIMODAL_ID]


def test_a_record_from_before_the_split_installs_both_models(tmp_path):
    """Both files under the text id, as the boards downloaded before the catalog split."""
    listed = _e4b_listing(tmp_path, E4B_TEXT, E4B_MMPROJ, records=[(E4B_TEXT_ID, [E4B_TEXT, E4B_MMPROJ], E4B_MULTIMODAL_ENV)])

    assert listed[E4B_TEXT_ID]["installed"] is True
    assert listed[E4B_TEXT_ID]["download_metadata"]["model_id"] == E4B_TEXT_ID
    assert listed[E4B_MULTIMODAL_ID]["installed"] is True


def test_a_gguf_without_records_is_installed_by_its_files(tmp_path):
    listed = _e4b_listing(tmp_path, E4B_TEXT, E4B_MMPROJ)

    assert listed[E4B_TEXT_ID]["installed"] is True
    assert listed[E4B_MULTIMODAL_ID]["installed"] is True


def test_an_ad_hoc_gguf_with_a_projector_lists_as_its_two_models(tmp_path):
    """The ids match what the downloader reports for the same files (fallback_model_id)."""
    from hugging_face.hf_downloader import fallback_model_id

    base = tmp_path / "models"
    repo = base / "llamacpp" / "unsloth" / "gemma-GGUF"
    files = [str(repo / "gemma-Q4_0.gguf"), str(repo / "mmproj-F16.gguf")]
    for path in files:
        _make_gguf(path)
    write_metadata(str(repo), "hf-handler", env={}, models_list_path="", fallback_model_id="x", files=["gemma-Q4_0.gguf", "mmproj-F16.gguf"])

    listed = [m["id"] for m in list_models.find_llamacpp_models(str(base))]

    assert listed == ["llamacpp:unsloth/gemma-GGUF/gemma-Q4_0", "llamacpp:unsloth/gemma-GGUF/gemma-Q4_0-multimodal"]
    assert fallback_model_id("", files, str(base / "llamacpp")) == listed[1]
