# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Tests for the Hugging Face downloader.

The downloader replaces huggingface_hub's terminal progress bars with a stream of JSON
events, which only works as long as ``JsonProgress`` keeps satisfying the hooks
huggingface_hub looks for. A library upgrade already broke this once, so the contract is
tested explicitly here. The rest covers the local filesystem bookkeeping: what counts as
an installed model, and what the delete path leaves behind.
"""

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from huggingface_hub.hf_api import RepoFile
from huggingface_hub.errors import (
    DisabledRepoError,
    GatedRepoError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from common.download_marker import MARKER_NAME, read_marker
from common.gguf_naming import GgufDeclaration
from common.model_metadata import METADATA_NAME, metadata_records, read_metadata
from hugging_face import hf_downloader
from hugging_face.hf_downloader import (
    unfinished_files,
    BOARD_MMPROJ_QUANTIZATIONS,
    BOARD_QUANTIZATIONS,
    DEFAULT_MMPROJ_QUANTIZATIONS,
    DEFAULT_QUANTIZATIONS,
    JsonProgress,
    default_mmproj_quantizations,
    default_quantizations,
    parameter_count_b,
    delete_matched_files,
    discard_incomplete_download,
    download_matched_files,
    downloaded_size_mb,
    fallback_model_id,
    generate_models_ini,
    gguf_pattern,
    has_model_content,
    identify_download,
    interrupted_patterns,
    is_hf_url,
    is_installed,
    list_repo_matches,
    matches_pattern,
    matching_files,
    names_quantization,
    narrow_to_installed,
    narrow_to_published,
    no_match_error,
    parse_hf_url,
    parse_mmproj_key,
    parse_model_key,
    prune_emptied_repo_dir,
    public_repo_files,
    repo_url_as_key,
    resolve_model_source,
    unsupported_quantization,
    source_patterns,
    validate_hub_source,
    validate_repo_id,
)


def read_events(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]


def test_emits_start_and_completion_events(capsys):
    bar = JsonProgress(desc="model.gguf", total=100, unit="B")
    bar.update(100)
    bar.close()

    events = read_events(capsys)
    # No "update" in between: it is throttled to one event per EMIT_INTERVAL.
    assert [e["event"] for e in events] == ["start", "complete"]
    assert events[-1] == {
        "event": "complete",
        "description": "model.gguf",
        "current": 100,
        "total": 100,
        "unit": "B",
        "percentage": "100.0%",
    }


def test_emits_throttled_update_events(monkeypatch, capsys):
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)
    bar = JsonProgress(desc="model.gguf", total=100, unit="B")
    bar.update(25)
    bar.update(25)

    events = read_events(capsys)
    assert [e["event"] for e in events] == ["start", "update", "update"]
    assert [e["percentage"] for e in events] == ["0.0%", "25.0%", "50.0%"]


def test_incomplete_transfer_does_not_report_completion(capsys):
    bar = JsonProgress(desc="model.gguf", total=100, unit="B")
    bar.update(40)
    bar.close()

    assert [e["event"] for e in read_events(capsys)] == ["start"]


@pytest.mark.parametrize(
    "desc",
    ["model.gguf: reconstructing file", "model.gguf: downloading bytes", "model.gguf: "],
)
def test_description_drops_progress_bar_decorations(desc, capsys):
    JsonProgress(desc=desc, total=100, unit="B")

    assert read_events(capsys)[0]["description"] == "model.gguf"


def test_network_bytes_drive_progress_while_disk_writes_lag(monkeypatch, capsys):
    """Xet flushes to disk in bursts, so progress must follow the network counter.

    Reporting only bytes written to disk leaves the percentage frozen at 0% for tens of MB.
    """
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)
    bar = JsonProgress(desc="model.gguf", total=100, unit="B")
    read_events(capsys)  # drop the "start" event

    bar.update_transfer(40)
    bar.set_transfer_postfix_str("1.00MB/s")

    assert bar.n == 0  # nothing written to disk yet
    assert read_events(capsys) == [
        {
            "event": "update",
            "description": "model.gguf",
            "current": 40,
            "total": 100,
            "unit": "B",
            "percentage": "40.0%",
        }
    ]


def test_progress_never_exceeds_the_file_size(monkeypatch, capsys):
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)
    bar = JsonProgress(desc="model.gguf", total=100, unit="B")
    read_events(capsys)

    bar.update_transfer(150)

    assert read_events(capsys)[-1]["percentage"] == "100.0%"


def test_completion_follows_disk_writes_not_the_network(monkeypatch, capsys):
    """Cached Xet chunks make network bytes end below the file size: they cannot signal the end."""
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)
    bar = JsonProgress(desc="model.gguf", total=100, unit="B")
    bar.update_transfer(60)
    bar.update(100)  # all bytes flushed to disk
    bar.close()

    events = read_events(capsys)
    assert events[-1]["event"] == "complete"
    assert events[-1]["current"] == 100


def test_xet_download_routes_both_counters_into_a_single_bar():
    """The Xet downloader must not fall back to its own bar for network transfer.

    huggingface_hub reports Xet downloads with two bars and honours ``tqdm_class`` for the
    reconstruction one only -- unless the class also implements ``update_transfer``, in
    which case both counters share one object. Without that hook a real progress bar is
    printed to the terminal alongside the JSON events.
    """
    reporting = pytest.importorskip("huggingface_hub.utils._xet_progress_reporting")
    if not hasattr(reporting, "XetDownloadProgressReporter"):
        pytest.skip("huggingface_hub predates the dual-bar Xet reporter")

    reporter = reporting.XetDownloadProgressReporter(
        reconstruction_desc="model.gguf: reconstructing file",
        transfer_desc="model.gguf: downloading bytes",
        total=100,
        log_level=20,
        tqdm_class=JsonProgress,
    )
    try:
        assert isinstance(reporter.reconstruction_bar, JsonProgress)
        assert reporter.transfer_bar is reporter.reconstruction_bar
    finally:
        reporter.close()


def _fetch(desc, size, steps=2):
    """Download a file the way huggingface_hub reports it: one bar, updated, closed."""
    bar = JsonProgress(desc=desc, total=size, unit="B")
    for _ in range(steps):
        bar.update(size // steps)
    bar.close()


def test_the_files_of_one_transfer_report_one_progress(monkeypatch, capsys):
    """A GGUF and its projector: one bar each in huggingface_hub, one 0-100% for the host."""
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)

    with JsonProgress.one_transfer(150):
        _fetch("model.gguf", 100)
        _fetch("mmproj.gguf", 50)

    events = read_events(capsys)
    assert [(e["event"], e["description"], e["current"]) for e in events] == [
        ("start", "model.gguf", 0),
        ("update", "model.gguf", 50),
        ("update", "model.gguf", 100),
        ("start", "mmproj.gguf", 100),
        ("update", "mmproj.gguf", 125),
        ("update", "mmproj.gguf", 150),
        ("complete", "mmproj.gguf", 150),
    ]
    assert {e["total"] for e in events} == {150}


def test_a_transfer_reports_no_more_than_its_expected_size(monkeypatch, capsys):
    """The expected size comes from the Hub listing: the files may outweigh it."""
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)

    with JsonProgress.one_transfer(120):
        _fetch("model.gguf", 100)
        _fetch("mmproj.gguf", 50)

    assert [e["percentage"] for e in read_events(capsys)][-3:] == ["100.0%", "100.0%", "100.0%"]


def test_a_failed_transfer_reports_no_completion(monkeypatch, capsys):
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)

    with pytest.raises(OSError), JsonProgress.one_transfer(150):
        _fetch("model.gguf", 100)
        raise OSError("connection reset")

    assert "complete" not in [e["event"] for e in read_events(capsys)]
    # ... and the files downloaded after it are reported on their own again.
    _fetch("other.gguf", 10)
    assert [(e["event"], e["total"]) for e in read_events(capsys)][-1] == ("complete", 10)


@pytest.mark.parametrize("total", [None, 0])
def test_a_transfer_of_unknown_size_reports_file_by_file(total, capsys):
    with JsonProgress.one_transfer(total):
        _fetch("model.gguf", 100)
        _fetch("mmproj.gguf", 50)

    events = read_events(capsys)
    assert [(e["event"], e["total"]) for e in events] == [("start", 100), ("complete", 100), ("start", 50), ("complete", 50)]


@pytest.mark.parametrize(
    ("path", "pattern", "expected"),
    [
        ("model-Q4_0.gguf", "*Q4_0*.gguf", True),
        ("UD-Q4_0/model-Q4_0.gguf", "*Q4_0*.gguf", True),  # nested per-quantization folder
        ("mmproj-F16.gguf", "*mmproj*", True),
        ("model-Q4_0.gguf", "*Q8_0*.gguf", False),
    ],
)
def test_matches_pattern(path, pattern, expected):
    assert matches_pattern(path, pattern) is expected


# --------------------------------------------------------------------------- #
# parse_model_key
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("key", "expected"),
    [
        # One field: a bare repository, quantization defaults to Q4_0.
        ("unsloth/Qwen3-0.6B-GGUF", ("", "unsloth/Qwen3-0.6B-GGUF", "Q4_0", None)),
        # Two fields: no model_type, llama.cpp's "-hf <repo>:<quant>" form.
        ("Qwen/Qwen3-8B-GGUF:Q8_0", ("", "Qwen/Qwen3-8B-GGUF", "Q8_0", None)),
        ("unsloth/gemma-4-E2B-it-GGUF:Q4_0", ("", "unsloth/gemma-4-E2B-it-GGUF", "Q4_0", None)),
        # Three fields: the historical form, still accepted.
        ("llamacpp:Qwen/Qwen3-8B-GGUF:Q8_0", ("llamacpp", "Qwen/Qwen3-8B-GGUF", "Q8_0", None)),
        # Three fields starting with a repository: a model_type never holds a slash.
        ("unsloth/gemma-4-E4B-it-GGUF:Q4_0:BF16", ("", "unsloth/gemma-4-E4B-it-GGUF", "Q4_0", "BF16")),
        # Four fields: with an mmproj quantization.
        ("llamacpp:unsloth/gemma-4-E4B-it-GGUF:Q4_0:BF16", ("llamacpp", "unsloth/gemma-4-E4B-it-GGUF", "Q4_0", "BF16")),
        # A trailing empty mmproj field means "no mmproj".
        ("llamacpp:org/repo:Q4_0:", ("llamacpp", "org/repo", "Q4_0", None)),
        # Repos without an org are fine: the field count decides, not the "/".
        ("bert-base-uncased:Q8_0", ("", "bert-base-uncased", "Q8_0", None)),
    ],
)
def test_parse_model_key(key, expected):
    assert parse_model_key(key) == expected


def test_parse_model_key_rejects_too_many_fields():
    with pytest.raises(ValueError, match="Invalid model key"):
        parse_model_key("llamacpp:org/repo:Q4_0:BF16:extra")


@pytest.mark.parametrize("key", ["", ":Q4_0"])
def test_parse_model_key_rejects_empty_repo_id(key):
    with pytest.raises(ValueError, match="repo_id cannot be empty"):
        parse_model_key(key)


def test_parse_model_key_rejects_empty_quantization():
    with pytest.raises(ValueError, match="quantization cannot be empty"):
        parse_model_key("org/repo:")


# --------------------------------------------------------------------------- #
# is_hf_url / gguf_pattern
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("https://huggingface.co/org/repo/blob/main/m.gguf", True),
        ("http://huggingface.co/org/repo/blob/main/m.gguf", True),
        ("Qwen/Qwen3-8B-GGUF:Q8_0", False),
        ("llamacpp:Qwen/Qwen3-8B-GGUF:Q8_0", False),
    ],
)
def test_is_hf_url(spec, expected):
    assert is_hf_url(spec) is expected


@pytest.mark.parametrize(
    ("spec", "mmproj", "expected"),
    [
        # A bare quantization is widened and anchored to .gguf.
        ("Q4_0", False, "*Q4_0*.gguf"),
        ("Q4_0", True, "*mmproj*Q4_0*.gguf"),
        # A full file name pins one specific file.
        ("gemma-4-E2B-it-Q4_0.gguf", False, "gemma-4-E2B-it-Q4_0.gguf"),
        ("mmproj-F16.gguf", True, "mmproj-F16.gguf"),
        # An explicit glob is left alone.
        ("*UD-Q4_0*", False, "*UD-Q4_0*"),
    ],
)
def test_gguf_pattern(spec, mmproj, expected):
    assert gguf_pattern(spec, mmproj=mmproj) == expected


# --------------------------------------------------------------------------- #
# parse_hf_url — the model URL is host configuration, so it is validated
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        # The canonical form, as models-list.yaml writes it.
        (
            "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/blob/f0b45be0aac41bd6a100a4b5734cad5f67255bfb/gemma-3-1b-it-Q4_0.gguf",
            ("unsloth/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_0.gguf", "f0b45be0aac41bd6a100a4b5734cad5f67255bfb"),
        ),
        # /resolve/ is the download path of the same file.
        (
            "https://huggingface.co/org/repo/resolve/main/model.gguf",
            ("org/repo", "model.gguf", "main"),
        ),
        # A repository without an owner: canonical models live at the root of the Hub.
        (
            "https://huggingface.co/bert-base-uncased/resolve/main/model.gguf",
            ("bert-base-uncased", "model.gguf", "main"),
        ),
        # Files nested in a per-quantization folder.
        (
            "https://huggingface.co/org/repo/blob/main/UD-Q4_0/model-Q4_0.gguf",
            ("org/repo", "UD-Q4_0/model-Q4_0.gguf", "main"),
        ),
        # What the Hub's own download button produces, and a fragment: neither names the file.
        (
            "https://huggingface.co/org/repo/resolve/main/model.gguf?download=true#anchor",
            ("org/repo", "model.gguf", "main"),
        ),
        # Percent escapes are decoded, so the file name matches what the repository holds.
        (
            "https://huggingface.co/org/repo/resolve/main/model%20final.gguf",
            ("org/repo", "model final.gguf", "main"),
        ),
        # The host is case-insensitive, as hosts are.
        (
            "https://HuggingFace.CO/org/repo/resolve/main/model.gguf",
            ("org/repo", "model.gguf", "main"),
        ),
    ],
)
def test_parse_hf_url_accepts_canonical_urls(url, expected):
    assert parse_hf_url(url) == expected


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        # Another host entirely.
        ("https://example.com/org/repo/resolve/main/model.gguf", "not huggingface.co"),
        # A lookalike domain that a prefix match would have accepted.
        ("https://huggingface.co.example.com/org/repo/resolve/main/model.gguf", "not huggingface.co"),
        # Credentials, which put the real host after the '@'.
        ("https://huggingface.co@example.com/org/repo/resolve/main/model.gguf", "not huggingface.co"),
        # A port on the right host still is not the Hub.
        ("https://huggingface.co:8443/org/repo/resolve/main/model.gguf", "not huggingface.co"),
        # Schemes that are not an HTTP download.
        ("file:///etc/passwd", "Unsupported scheme"),
        ("ftp://huggingface.co/org/repo/resolve/main/model.gguf", "Unsupported scheme"),
        # Hub sections that are not model repositories.
        ("https://huggingface.co/datasets/org/repo/resolve/main/model.gguf", "not a model repository owner"),
        ("https://huggingface.co/spaces/org/repo/resolve/main/model.gguf", "not a model repository owner"),
        # Shapes that do not name a repository, a revision and a file.
        ("https://huggingface.co/org/repo", "does not name a repository"),
        ("https://huggingface.co/org/repo/blob/main", "does not name a repository"),
        ("https://huggingface.co/org/repo/tree/main/model.gguf", "does not name a repository"),
        ("https://huggingface.co/a/b/c/resolve/main/model.gguf", "does not name a repository"),
        # A revision no Hub ref could be named.
        ("https://huggingface.co/org/repo/resolve/-main/model.gguf", "is not a branch, tag or commit sha"),
        # Formats this downloader cannot install.
        ("https://huggingface.co/org/repo/resolve/main/README.md", "is not a GGUF file"),
        ("https://huggingface.co/org/repo/resolve/main/model.safetensors", "is not a GGUF file"),
    ],
)
def test_parse_hf_url_rejects_anything_else(url, reason):
    with pytest.raises(ValueError, match="Invalid Hugging Face URL") as excinfo:
        parse_hf_url(url)
    assert reason in str(excinfo.value)


@pytest.mark.parametrize(
    "url",
    [
        # A traversing file path would be written outside the output directory.
        "https://huggingface.co/org/repo/resolve/main/../../../etc/cron.d/x.gguf",
        # The same, hidden in percent escapes: the check runs on the decoded path.
        "https://huggingface.co/org/repo/resolve/main/%2e%2e/%2e%2e/etc/x.gguf",
        # A backslash is a directory separator once the path reaches a Windows host.
        "https://huggingface.co/org/repo/resolve/main/..\\..\\x.gguf",
    ],
)
def test_parse_hf_url_rejects_paths_that_escape_the_output_directory(url):
    with pytest.raises(ValueError, match="Invalid Hugging Face URL"):
        parse_hf_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/-org/repo/resolve/main/model.gguf",
        "https://huggingface.co/org/.repo/resolve/main/model.gguf",
        "https://huggingface.co/o%2Frg/repo/resolve/main/model.gguf",
    ],
)
def test_parse_hf_url_rejects_repo_ids_the_hub_could_not_have_issued(url):
    with pytest.raises(ValueError, match="Invalid Hugging Face (URL|repository id)"):
        parse_hf_url(url)


# --------------------------------------------------------------------------- #
# validate_repo_id — also guards the directory the repo id becomes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("repo_id", ["unsloth/Qwen3-0.6B-GGUF", "bert-base-uncased", "org/repo.v2", "a/b_c-d.e"])
def test_validate_repo_id_accepts_hub_names(repo_id):
    assert validate_repo_id(repo_id) is None


@pytest.mark.parametrize(
    "repo_id",
    [
        "../../etc",  # would escape the models directory --delete removes
        "..",
        "org/repo/extra",
        "org/",
        "/repo",
        "-org/repo",
        "org/re po",
        "org/repo\nid",
        "a" * 97,
    ],
)
def test_validate_repo_id_rejects_everything_else(repo_id):
    with pytest.raises(ValueError, match="Invalid Hugging Face repository id"):
        validate_repo_id(repo_id)


def test_parse_model_key_rejects_a_traversing_repo_id():
    """The key syntax reaches the same directory the URL syntax does."""
    with pytest.raises(ValueError, match="Invalid Hugging Face repository id"):
        parse_model_key("../../../etc:Q4_0")


# --------------------------------------------------------------------------- #
# resolve_model_source — one input, two syntaxes
# --------------------------------------------------------------------------- #
GEMMA_URL = "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/1894d1fc/gemma-4-E2B_q4_0-it.gguf"


def test_resolve_url_syntax():
    source = resolve_model_source(GEMMA_URL)
    assert source["repo_id"] == "google/gemma-4-E2B-it-qat-q4_0-gguf"
    assert source["url_filename"] == "gemma-4-E2B_q4_0-it.gguf"
    assert source["url_revision"] == "1894d1fc"
    # The basename doubles as the pattern, so check/delete/info behave as for a key.
    assert source["allow_pattern"] == "gemma-4-E2B_q4_0-it.gguf"
    assert source["mmproj_allow_pattern"] is None


def test_resolve_url_syntax_with_mmproj_url():
    source = resolve_model_source(GEMMA_URL, "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/1894d1fc/mmproj-BF16.gguf")
    assert source["mmproj_url_filename"] == "mmproj-BF16.gguf"
    assert source["mmproj_url_revision"] == "1894d1fc"
    assert source["mmproj_allow_pattern"] == "mmproj-BF16.gguf"


def test_resolve_key_syntax_llamacpp_style():
    source = resolve_model_source("Qwen/Qwen3-8B-GGUF:Q8_0")
    assert source["repo_id"] == "Qwen/Qwen3-8B-GGUF"
    assert source["allow_pattern"] == "*Q8_0*.gguf"
    # No URL was given, so the single-file download path stays off.
    assert source["url_filename"] is None
    assert source["url_revision"] is None


def test_resolve_key_syntax_with_model_type_and_mmproj():
    source = resolve_model_source("llamacpp:unsloth/gemma-4-E4B-it-GGUF:Q4_0:BF16")
    assert source["model_type"] == "llamacpp"
    assert source["repo_id"] == "unsloth/gemma-4-E4B-it-GGUF"
    assert source["allow_pattern"] == "*Q4_0*.gguf"
    assert source["mmproj_allow_pattern"] == "*mmproj*BF16*.gguf"


def test_resolve_key_syntax_pins_an_exact_file_name():
    """What the removed --model-repo-id/--model-name pair used to be for."""
    source = resolve_model_source("unsloth/gemma-4-E2B-it-GGUF:gemma-4-E2B-it-Q4_0.gguf")
    assert source["repo_id"] == "unsloth/gemma-4-E2B-it-GGUF"
    assert source["allow_pattern"] == "gemma-4-E2B-it-Q4_0.gguf"


def test_resolve_rejects_an_empty_model_url():
    with pytest.raises(ValueError, match="model_url is required"):
        resolve_model_source("")


def test_resolve_bare_repo_id_defaults_the_quantization():
    source = resolve_model_source("unsloth/Qwen3-0.6B-GGUF")
    assert source["repo_id"] == "unsloth/Qwen3-0.6B-GGUF"
    assert source["quantization"] == "Q4_0"
    assert source["allow_pattern"] == "*Q4_0*.gguf"
    # Flagged so main() can report the substitution rather than applying it silently.
    assert source["quantization_defaulted"] is True


@pytest.mark.parametrize(
    "key",
    [
        "Qwen/Qwen3-8B-GGUF:Q8_0",
        "llamacpp:Qwen/Qwen3-8B-GGUF:Q8_0",
        "llamacpp:Qwen/Qwen3-8B-GGUF:Q8_0:BF16",
    ],
)
def test_resolve_does_not_flag_an_explicit_quantization(key):
    assert resolve_model_source(key)["quantization_defaulted"] is False


def test_resolve_url_syntax_never_flags_a_default():
    source = resolve_model_source(GEMMA_URL)
    assert source["quantization_defaulted"] is False
    assert source["quantization"] is None


def test_resolve_rejects_a_non_hf_url():
    with pytest.raises(ValueError, match="Invalid Hugging Face URL"):
        resolve_model_source("https://example.com/some/file.gguf")


def test_resolve_rejects_an_mmproj_url_from_another_repository():
    """The mmproj is fetched from the model's repository, so a second one cannot be honoured."""
    with pytest.raises(ValueError, match="Both files must live in the same Hugging Face repository"):
        resolve_model_source(GEMMA_URL, "https://huggingface.co/other/repo/blob/main/mmproj-BF16.gguf")


# --------------------------------------------------------------------------- #
# validate_hub_source — what the URL points at, not just how it is written
# --------------------------------------------------------------------------- #
class _FakeResponse:
    """The minimum ``HfHubHTTPError`` reads off a response to build itself."""

    headers: dict = {}
    request = None


def _hub_error(error_class):
    return error_class("hub says no", response=_FakeResponse())


class _FakeSibling:
    def __init__(self, rfilename):
        self.rfilename = rfilename


class _FakeModelInfo:
    def __init__(self, files=(), private=False, gated=False, disabled=False):
        self.siblings = [_FakeSibling(name) for name in files]
        self.private = private
        self.gated = gated
        self.disabled = disabled


def fake_hub(monkeypatch, info=None, error=None):
    """Replace HfApi with a stub, and return the log of model_info() calls it received."""
    calls: list[dict] = []

    class _FakeApi:
        def model_info(self, repo_id, *, revision=None, token=None):
            calls.append({"repo_id": repo_id, "revision": revision, "token": token})
            if error is not None:
                raise error
            return info

    monkeypatch.setattr("hugging_face.hf_downloader.HfApi", _FakeApi)
    return calls


def test_validate_hub_source_accepts_a_public_file(monkeypatch):
    calls = fake_hub(monkeypatch, _FakeModelInfo(files=["gemma-4-E2B_q4_0-it.gguf", "README.md"]))

    assert validate_hub_source(resolve_model_source(GEMMA_URL)) is None
    assert calls == [{"repo_id": "google/gemma-4-E2B-it-qat-q4_0-gguf", "revision": "1894d1fc", "token": False}]


def test_validate_hub_source_asks_anonymously_unless_a_token_is_given(monkeypatch):
    """A token lying around in the environment must not make a private repo downloadable."""
    calls = fake_hub(monkeypatch, _FakeModelInfo(files=["m-Q4_0.gguf"]))

    validate_hub_source(resolve_model_source("org/repo:Q4_0"))
    assert calls[-1]["token"] is False
    # The compact key downloads from the default branch, so no revision is pinned.
    assert calls[-1]["revision"] is None

    validate_hub_source(resolve_model_source("org/repo:Q4_0"), token="hf_explicit")
    assert calls[-1]["token"] == "hf_explicit"


@pytest.mark.parametrize(
    ("error_class", "reason", "code"),
    [
        (GatedRepoError, "is gated", "model_private_or_gated"),
        (RepositoryNotFoundError, "does not exist, or is not public", "model_not_found"),
        (RevisionNotFoundError, "Revision '1894d1fc' does not exist", "model_not_found"),
        (DisabledRepoError, "has been disabled", "model_disabled"),
    ],
)
def test_validate_hub_source_reports_why_a_repo_cannot_be_used(monkeypatch, error_class, reason, code):
    fake_hub(monkeypatch, error=_hub_error(error_class))

    with pytest.raises(ValueError, match=reason) as excinfo:
        validate_hub_source(resolve_model_source(GEMMA_URL))
    assert excinfo.value.code == code


def test_validate_hub_source_without_a_token_rejects_a_gated_repo(monkeypatch):
    """A gated repository shows its listing to anyone, and serves its files to no one
    anonymous: refused, saying a token would open it."""
    fake_hub(monkeypatch, _FakeModelInfo(files=["gemma-4-E2B_q4_0-it.gguf"], gated="manual"))

    with pytest.raises(ValueError, match="is gated.*hf_token") as excinfo:
        validate_hub_source(resolve_model_source(GEMMA_URL))
    assert excinfo.value.code == "model_private_or_gated"


def test_validate_hub_source_without_a_token_names_the_token_for_a_repo_it_cannot_see(monkeypatch):
    fake_hub(monkeypatch, error=_hub_error(RepositoryNotFoundError))

    with pytest.raises(ValueError, match="does not exist, or is not public.*hf_token"):
        validate_hub_source(resolve_model_source(GEMMA_URL))


@pytest.mark.parametrize("flag", [{"private": True}, {"gated": "manual"}], ids=["private", "gated"])
def test_validate_hub_source_with_a_token_accepts_the_repos_it_opens(monkeypatch, flag):
    """The token is the operator's own access: their private repositories, and the gated
    ones whose conditions they accepted, are model sources like any public one."""
    fake_hub(monkeypatch, _FakeModelInfo(files=["gemma-4-E2B_q4_0-it.gguf"], **flag))

    assert validate_hub_source(resolve_model_source(GEMMA_URL), token="hf_explicit") is None


def test_validate_hub_source_with_a_token_blames_the_token_for_a_repo_it_cannot_see(monkeypatch):
    fake_hub(monkeypatch, error=_hub_error(RepositoryNotFoundError))

    with pytest.raises(ValueError, match="does not exist, or the hf_token cannot read it") as excinfo:
        validate_hub_source(resolve_model_source(GEMMA_URL), token="hf_explicit")
    assert excinfo.value.code == "model_not_found"


def test_validate_hub_source_rejects_a_disabled_repo_even_with_a_token(monkeypatch):
    fake_hub(monkeypatch, _FakeModelInfo(files=["gemma-4-E2B_q4_0-it.gguf"], disabled=True))

    with pytest.raises(ValueError, match="has been disabled") as excinfo:
        validate_hub_source(resolve_model_source(GEMMA_URL), token="hf_explicit")
    assert excinfo.value.code == "model_disabled"


# --------------------------------------------------------------------------- #
# The handler scripts pass the hf_token variable on only when it is set
# --------------------------------------------------------------------------- #
HF_SCRIPTS_DIR = Path(hf_downloader.__file__).parent


def _run_hf_script(tmp_path, script, **env):
    """Run a handler script with a stub ``python`` that prints the arguments it gets."""
    import subprocess

    stub_dir = tmp_path / "bin"
    stub_dir.mkdir(exist_ok=True)
    stub = stub_dir / "python"
    stub.write_text('#!/bin/sh\nfor arg in "$@"; do echo "$arg"; done\n')
    stub.chmod(0o755)
    run_env = {"PATH": f"{stub_dir}{os.pathsep}{os.environ['PATH']}", "model_url": "org/repo:Q4_0", **env}
    result = subprocess.run(["bash", str(HF_SCRIPTS_DIR / script)], env=run_env, capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


@pytest.mark.skipif(sys.platform == "win32", reason="the handler scripts run in the Linux container")
@pytest.mark.parametrize("script", ["hf_model_downloader.sh", "hf_model_info.sh"])
def test_a_set_hf_token_reaches_the_downloader(tmp_path, script):
    args = _run_hf_script(tmp_path, script, hf_token="hf_secret")

    assert args[args.index("--hf-token") + 1] == "hf_secret"


@pytest.mark.skipif(sys.platform == "win32", reason="the handler scripts run in the Linux container")
@pytest.mark.parametrize("script", ["hf_model_downloader.sh", "hf_model_info.sh"])
@pytest.mark.parametrize("token", [None, ""], ids=["unset", "empty"])
def test_without_an_hf_token_the_downloader_runs_anonymously(tmp_path, script, token):
    env = {} if token is None else {"hf_token": token}

    args = _run_hf_script(tmp_path, script, **env)

    assert "--hf-token" not in args
    assert args[args.index("--model-url") + 1] == "org/repo:Q4_0"


def test_validate_hub_source_reports_an_unreachable_hub_without_blaming_the_url(monkeypatch):
    fake_hub(monkeypatch, error=OSError("no network"))

    with pytest.raises(ValueError, match="Could not verify Hugging Face repository 'google/") as excinfo:
        validate_hub_source(resolve_model_source(GEMMA_URL))
    assert excinfo.value.code == "hub_unreachable"


def test_validate_hub_source_lists_alternatives_for_a_file_that_is_not_there(monkeypatch):
    fake_hub(monkeypatch, _FakeModelInfo(files=["gemma-4-E2B_q8_0-it.gguf", "README.md"]))

    with pytest.raises(ValueError, match="Available GGUF files: gemma-4-E2B_q8_0-it.gguf") as excinfo:
        validate_hub_source(resolve_model_source(GEMMA_URL))
    assert "at revision '1894d1fc'" in str(excinfo.value)
    assert excinfo.value.code == "model_not_found"


def test_validate_hub_source_names_a_repo_without_gguf_files(monkeypatch):
    fake_hub(monkeypatch, _FakeModelInfo(files=["model.safetensors", "README.md"]))

    with pytest.raises(ValueError, match="contains no GGUF files at all") as excinfo:
        validate_hub_source(resolve_model_source(GEMMA_URL))
    assert excinfo.value.code == "no_compatible_file"


def test_validate_hub_source_checks_the_mmproj_file_too(monkeypatch):
    fake_hub(monkeypatch, _FakeModelInfo(files=["gemma-4-E2B_q4_0-it.gguf"]))
    source = resolve_model_source(
        GEMMA_URL,
        "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/1894d1fc/mmproj-BF16.gguf",
    )

    with pytest.raises(ValueError, match="File 'mmproj-BF16.gguf' does not exist"):
        validate_hub_source(source)


def test_validate_hub_source_looks_up_a_second_revision_only_when_it_differs(monkeypatch):
    calls = fake_hub(monkeypatch, _FakeModelInfo(files=["gemma-4-E2B_q4_0-it.gguf", "mmproj-BF16.gguf"]))
    source = resolve_model_source(
        GEMMA_URL,
        "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/main/mmproj-BF16.gguf",
    )

    validate_hub_source(source)
    assert [call["revision"] for call in calls] == ["1894d1fc", "main"]


def test_public_repo_files_returns_the_repo_listing(monkeypatch):
    fake_hub(monkeypatch, _FakeModelInfo(files=["a.gguf", "sub/b.gguf"]))

    assert public_repo_files("org/repo") == {"a.gguf", "sub/b.gguf"}


# --------------------------------------------------------------------------- #
# fallback_model_id
# --------------------------------------------------------------------------- #
def _place_gguf(models_dir, rel_path):
    """Create an empty GGUF at models_dir/rel_path and return its absolute path."""
    path = models_dir / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0")
    return str(path)


def test_fallback_model_id_is_the_path_qualified_name(tmp_path):
    """An ad-hoc download is named by its repository-qualified path, from birth.

    Stable for the whole life of the install, and never shared with a same-named
    file from another repository.
    """
    gguf = _place_gguf(tmp_path, "TheBloke/Mistral-GGUF/mistral.Q4_0.gguf")
    assert fallback_model_id("", [gguf], str(tmp_path)) == "llamacpp:TheBloke/Mistral-GGUF/mistral.Q4_0"


def test_fallback_model_id_uses_the_key_model_type_as_namespace(tmp_path):
    gguf = _place_gguf(tmp_path, "org/repo/m-Q8_0.gguf")
    assert fallback_model_id("llamacpp", [gguf], str(tmp_path)) == "llamacpp:org/repo/m-Q8_0"


def test_fallback_model_id_names_a_download_with_a_projector_as_its_multimodal_model(tmp_path):
    """The mmproj never names the model, but fetching one installs the GGUF's multimodal
    model, which the listing and models.ini name with the suffix."""
    files = [
        _place_gguf(tmp_path, "org/repo/mmproj-BF16.gguf"),
        _place_gguf(tmp_path, "org/repo/model-Q4_0.gguf"),
    ]
    assert fallback_model_id("", files, str(tmp_path)) == "llamacpp:org/repo/model-Q4_0-multimodal"


def test_fallback_model_id_without_any_gguf(tmp_path):
    assert fallback_model_id("", [], str(tmp_path)) is None
    mmproj = _place_gguf(tmp_path, "org/repo/mmproj-BF16.gguf")
    assert fallback_model_id("", [mmproj], str(tmp_path)) is None


def test_fallback_model_id_ignores_the_catalog(tmp_path, monkeypatch):
    """The fallback names the user-configured record being written, and a
    user-configured model is named by its path even at a location the catalog
    declares: the record, not the location, decides the name everywhere."""
    monkeypatch.setattr(
        hf_downloader, "catalog_gguf_declarations", lambda *a, **k: [GgufDeclaration("org/repo", "model-Q4_0.gguf", "llamacpp:model-Q4_0")]
    )
    gguf = _place_gguf(tmp_path, "org/repo/model-Q4_0.gguf")
    assert fallback_model_id("", [gguf], str(tmp_path)) == "llamacpp:org/repo/model-Q4_0"


def _record_install(models_dir, repo, origin, files, model_id="llamacpp:whatever"):
    """The ".arduino_metadata.yaml" record a download of *files* leaves in *repo*."""
    hf_downloader.write_metadata(
        str(Path(models_dir) / repo),
        "hf-handler",
        env={},
        models_list_path="",
        identity={"model_id": model_id, "model_origin": origin},
        files=files,
    )


def test_fallback_model_id_matches_what_the_listing_derives(tmp_path):
    """The record and the listing must agree on what to call an ad-hoc download.

    Including when two repositories publish the same file name: the downloader sees
    the llamacpp directory as its models root, the listing sees its parent.
    """
    import list_models

    models_dir = tmp_path / "llamacpp"
    first = _place_gguf(models_dir, "TheBloke/Mistral-GGUF/mistral.Q4_0.gguf")
    _record_install(models_dir, "TheBloke/Mistral-GGUF", "user", ["mistral.Q4_0.gguf"])

    listed = list_models.find_llamacpp_models(str(tmp_path))
    assert len(listed) == 1
    assert fallback_model_id("", [first], str(models_dir)) == listed[0]["id"]

    second = _place_gguf(models_dir, "bartowski/Mistral-GGUF/mistral.Q4_0.gguf")
    _record_install(models_dir, "bartowski/Mistral-GGUF", "user", ["mistral.Q4_0.gguf"])
    listed = {entry["path"]: entry["id"] for entry in list_models.find_llamacpp_models(str(tmp_path))}
    assert fallback_model_id("", [first], str(models_dir)) == listed[first]
    assert fallback_model_id("", [second], str(models_dir)) == listed[second]


def _gemma_catalog(tmp_path, mmproj_url=None):
    """A catalog declaring gemma-4-E4B as models-list.yaml does: the text model, and the
    multimodal one with *mmproj_url* as its projector, pinned to its file by default."""
    variables = {"models_repository": "llamacpp", "model_directory": GEMMA_REPO, "model_url": GEMMA_TEXT_URL}
    entries = {GEMMA_TEXT_ID: variables, GEMMA_MULTIMODAL_ID: {**variables, "model_mmproj_url": mmproj_url or GEMMA_MMPROJ_URL}}
    catalog = tmp_path / "models-list.yaml"
    catalog.write_text(
        yaml.safe_dump({
            "models": [
                {model_id: {"deployment": {"handler": "hf-handler", "platforms": [{"ventunoq": {"variables": declared}}]}}}
                for model_id, declared in entries.items()
            ]
        })
    )
    return str(catalog), variables


def test_a_catalog_gguf_declared_multimodal_is_the_multimodal_entry_of_the_catalog(tmp_path):
    """The text entry's variables all match, but the request is for the model with its projector."""
    import list_models

    models_dir = tmp_path / "llamacpp"
    files = [_place_gguf(models_dir, f"{GEMMA_REPO}/{name}") for name in (GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE)]
    catalog, variables = _gemma_catalog(tmp_path)
    source = resolve_model_source(GEMMA_TEXT_URL, "auto")

    identity = identify_download({**variables, "model_mmproj_url": "auto"}, source, files, str(models_dir), catalog)

    assert identity == {"model_id": GEMMA_MULTIMODAL_ID, "model_origin": "built_in"}
    # The id the host is told is the one the listing gives the same files, over the text model too.
    _record_install(models_dir, GEMMA_REPO, "built_in", [GEMMA_TEXT_FILE], GEMMA_TEXT_ID)
    _record_install(models_dir, GEMMA_REPO, "built_in", [GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE], identity["model_id"])
    listed = {entry["id"]: entry["installed"] for entry in list_models.find_llamacpp_models(str(tmp_path))}
    assert listed == {GEMMA_TEXT_ID: True, GEMMA_MULTIMODAL_ID: True}


def test_a_catalog_entry_leaving_its_projector_to_auto_is_identified_by_its_own_variables(tmp_path):
    models_dir = tmp_path / "llamacpp"
    files = [_place_gguf(models_dir, f"{GEMMA_REPO}/{name}") for name in (GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE)]
    catalog, variables = _gemma_catalog(tmp_path, mmproj_url="auto")
    env = {**variables, "model_mmproj_url": "auto"}

    identity = identify_download(env, resolve_model_source(GEMMA_TEXT_URL, "auto"), files, str(models_dir), catalog)

    assert identity == {"model_id": GEMMA_MULTIMODAL_ID, "model_origin": "built_in"}


def test_a_catalog_gguf_is_identified_by_its_own_entry_when_the_variables_name_it(tmp_path):
    models_dir = tmp_path / "llamacpp"
    text = _place_gguf(models_dir, f"{GEMMA_REPO}/{GEMMA_TEXT_FILE}")
    projector = _place_gguf(models_dir, f"{GEMMA_REPO}/{GEMMA_MMPROJ_FILE}")
    catalog, variables = _gemma_catalog(tmp_path)

    alone = identify_download(variables, resolve_model_source(GEMMA_TEXT_URL), [text], str(models_dir), catalog)
    pinned = identify_download(
        {**variables, "model_mmproj_url": GEMMA_MMPROJ_URL},
        resolve_model_source(GEMMA_TEXT_URL, GEMMA_MMPROJ_URL),
        [text, projector],
        str(models_dir),
        catalog,
    )

    assert alone["model_id"] == GEMMA_TEXT_ID
    assert pinned["model_id"] == GEMMA_MULTIMODAL_ID


def test_a_gguf_the_catalog_does_not_declare_keeps_its_fallback_id(tmp_path):
    models_dir = tmp_path / "llamacpp"
    files = [_place_gguf(models_dir, f"org/repo/{name}") for name in ("model-Q4_0.gguf", "mmproj-F16.gguf")]
    catalog, _variables = _gemma_catalog(tmp_path)
    env = {"models_repository": "llamacpp", "model_directory": "org/repo", "model_url": "org/repo:Q4_0", "model_mmproj_url": "auto"}

    identity = identify_download(env, resolve_model_source("org/repo:Q4_0", "auto"), files, str(models_dir), catalog)

    assert identity == {"model_id": "llamacpp:org/repo/model-Q4_0-multimodal", "model_origin": "user"}


# --------------------------------------------------------------------------- #
# generate_models_ini
# --------------------------------------------------------------------------- #
def _read_models_ini(models_dir):
    import configparser

    config = configparser.ConfigParser()
    config.read(models_dir / "models.ini")
    return config


def test_models_ini_names_curated_files_by_stem_and_ad_hoc_files_by_path(tmp_path, capsys):
    """Curated installs serve under the stem their fixed id uses; ad-hoc under their
    path — both read from the download record, no catalog involved."""
    _place_gguf(tmp_path, "moondream/moondream2-gguf/moondream2-f16.gguf")
    _place_gguf(tmp_path, "moondream/moondream2-gguf/moondream2-mmproj-f16.gguf")
    _place_gguf(tmp_path, "unsloth/Qwen3-GGUF/Qwen3-Q4_0.gguf")
    _record_install(tmp_path, "moondream/moondream2-gguf", "built_in", ["moondream2-f16.gguf", "moondream2-mmproj-f16.gguf"])
    _record_install(tmp_path, "unsloth/Qwen3-GGUF", "user", ["Qwen3-Q4_0.gguf"])

    generate_models_ini(tmp_path)

    config = _read_models_ini(tmp_path)
    assert sorted(config.sections()) == ["moondream2-f16", "moondream2-f16-multimodal", "unsloth/Qwen3-GGUF/Qwen3-Q4_0"]
    assert config["moondream2-f16"]["model"].endswith("moondream2-f16.gguf")


def test_models_ini_serves_a_gguf_with_a_projector_as_two_models(tmp_path, capsys):
    """The text model loads the GGUF alone; its multimodal model loads it with the projector."""
    _place_gguf(tmp_path, f"{GEMMA_REPO}/{GEMMA_TEXT_FILE}")
    _place_gguf(tmp_path, f"{GEMMA_REPO}/{GEMMA_MMPROJ_FILE}")

    generate_models_ini(tmp_path)

    config = _read_models_ini(tmp_path)
    assert sorted(config.sections()) == ["gemma-4-E4B_q4_0-it", "gemma-4-E4B_q4_0-it-multimodal"]
    assert dict(config["gemma-4-E4B_q4_0-it"]) == {"model": (tmp_path / GEMMA_REPO / GEMMA_TEXT_FILE).as_posix()}
    assert dict(config["gemma-4-E4B_q4_0-it-multimodal"]) == {
        "model": (tmp_path / GEMMA_REPO / GEMMA_TEXT_FILE).as_posix(),
        "mmproj": (tmp_path / GEMMA_REPO / GEMMA_MMPROJ_FILE).as_posix(),
    }


def test_models_ini_names_a_recordless_file_by_its_stem(tmp_path, capsys):
    """The fallback: a GGUF with no download record is an out-of-the-box model."""
    _place_gguf(tmp_path, "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf")

    generate_models_ini(tmp_path)

    assert _read_models_ini(tmp_path).sections() == ["gemma-4-E2B_q4_0-it"]


def test_models_ini_keeps_a_section_per_repository_for_a_shared_file_name(tmp_path, capsys):
    """Two repositories publishing the same file name: neither may shadow the other."""
    _place_gguf(tmp_path, "unsloth/SmolLM2-GGUF/SmolLM2-Q4_K_M.gguf")
    _place_gguf(tmp_path, "bartowski/SmolLM2-GGUF/SmolLM2-Q4_K_M.gguf")
    _record_install(tmp_path, "unsloth/SmolLM2-GGUF", "user", ["SmolLM2-Q4_K_M.gguf"])
    _record_install(tmp_path, "bartowski/SmolLM2-GGUF", "user", ["SmolLM2-Q4_K_M.gguf"])

    generate_models_ini(tmp_path)

    config = _read_models_ini(tmp_path)
    assert sorted(config.sections()) == [
        "bartowski/SmolLM2-GGUF/SmolLM2-Q4_K_M",
        "unsloth/SmolLM2-GGUF/SmolLM2-Q4_K_M",
    ]
    for section in config.sections():
        assert config[section]["model"].endswith(f"{section}.gguf")


def test_models_ini_keeps_the_curated_stem_next_to_a_same_named_impostor(tmp_path, capsys):
    """A file named like a curated model, from another repository, never answers to its name."""
    _place_gguf(tmp_path, "google/gemma-gguf/gemma-Q4_0.gguf")
    _place_gguf(tmp_path, "bartowski/gemma-clone-GGUF/gemma-Q4_0.gguf")
    _record_install(tmp_path, "google/gemma-gguf", "built_in", ["gemma-Q4_0.gguf"], model_id="llamacpp:gemma-Q4_0")
    _record_install(tmp_path, "bartowski/gemma-clone-GGUF", "user", ["gemma-Q4_0.gguf"])

    generate_models_ini(tmp_path)

    config = _read_models_ini(tmp_path)
    assert sorted(config.sections()) == ["bartowski/gemma-clone-GGUF/gemma-Q4_0", "gemma-Q4_0"]
    # The curated name serves the curated file, whatever else is installed.
    assert config["gemma-Q4_0"]["model"].endswith("google/gemma-gguf/gemma-Q4_0.gguf")


def test_models_ini_ad_hoc_names_are_stable_across_regenerations(tmp_path, capsys):
    """models.ini is regenerated on every download and delete; ad-hoc names never move."""
    _place_gguf(tmp_path, "unsloth/SmolLM2-GGUF/SmolLM2-Q4_K_M.gguf")
    duplicate = tmp_path / "bartowski/SmolLM2-GGUF/SmolLM2-Q4_K_M.gguf"
    _place_gguf(tmp_path, "bartowski/SmolLM2-GGUF/SmolLM2-Q4_K_M.gguf")
    _record_install(tmp_path, "unsloth/SmolLM2-GGUF", "user", ["SmolLM2-Q4_K_M.gguf"])
    _record_install(tmp_path, "bartowski/SmolLM2-GGUF", "user", ["SmolLM2-Q4_K_M.gguf"])

    generate_models_ini(tmp_path)
    duplicate.unlink()
    generate_models_ini(tmp_path)

    assert _read_models_ini(tmp_path).sections() == ["unsloth/SmolLM2-GGUF/SmolLM2-Q4_K_M"]


# --------------------------------------------------------------------------- #
# backfill_ootb_records: recordless models get a record from the catalog
# --------------------------------------------------------------------------- #
BACKFILL_MODELS_LIST = """\
models:
 - "llamacpp:gemma-4-E2B_q4_0-it":
    name: "Gemma 4 E2B"
    deployment:
      handler: "hf-handler"
      platforms:
        - ventunoq:
            variables:
              model_url: "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/ventunosha/gemma-4-E2B_q4_0-it.gguf"
              models_repository: "llamacpp"
              model_directory: "google/gemma-4-E2B-it-qat-q4_0-gguf"
        - unoq:
            variables:
              model_url: "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/unosha/gemma-4-E2B_q4_0-it.gguf"
              models_repository: "llamacpp"
              model_directory: "google/gemma-4-E2B-it-qat-q4_0-gguf"
"""

BACKFILL_MULTIMODAL_ENTRY = """\
 - "llamacpp:gemma-4-E2B_q4_0-it-multimodal":
    name: "Gemma 4 E2B Multimodal"
    deployment:
      handler: "hf-handler"
      platforms:
        - ventunoq:
            variables:
              model_url: "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/ventunosha/gemma-4-E2B_q4_0-it.gguf"
              model_mmproj_url: "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/ventunosha/gemma-4-E2B-it-mmproj.gguf"
              models_repository: "llamacpp"
              model_directory: "google/gemma-4-E2B-it-qat-q4_0-gguf"
"""


def _backfill_models_list(tmp_path) -> str:
    path = tmp_path / "models-list.yaml"
    path.write_text(BACKFILL_MODELS_LIST)
    return str(path)


def test_backfill_records_an_ootb_model_from_the_catalog(tmp_path, monkeypatch, capsys):
    """A recordless GGUF at a declared location — flashed with the OS, not downloaded —
    gets a built_in record naming its entry, with the board platform's variables as
    inputs, so it reads as an install of the current catalog."""
    monkeypatch.setenv("BOARD_NAME", "unoq")
    models_dir = tmp_path / "models"
    _place_gguf(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf")
    _place_gguf(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf/mmproj-F16.gguf")

    hf_downloader.backfill_ootb_records(models_dir, _backfill_models_list(tmp_path))

    records = metadata_records(read_metadata(str(models_dir / "google" / "gemma-4-E2B-it-qat-q4_0-gguf")))
    assert len(records) == 1
    record = records[0]
    assert record["model_id"] == "llamacpp:gemma-4-E2B_q4_0-it"
    assert record["model_origin"] == "built_in"
    assert record["handler"] == "hf-handler"
    # The text model is the GGUF alone: the projector is its multimodal model's.
    assert record["files"] == ["gemma-4-E2B_q4_0-it.gguf"]
    # The unoq platform's variables, so the outdated check compares this board's.
    assert "unosha" in record["inputs"]["model_url"]
    assert any(e["description"].startswith("Recorded out-of-the-box model") for e in read_events(capsys))


def test_backfill_records_the_text_and_the_multimodal_model_of_an_ootb_gguf(tmp_path, monkeypatch):
    monkeypatch.setenv("BOARD_NAME", "ventunoq")
    models_dir = tmp_path / "models"
    _place_gguf(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf")
    _place_gguf(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B-it-mmproj.gguf")
    catalog = tmp_path / "models-list.yaml"
    catalog.write_text(BACKFILL_MODELS_LIST + BACKFILL_MULTIMODAL_ENTRY)

    hf_downloader.backfill_ootb_records(models_dir, str(catalog))

    records = metadata_records(read_metadata(str(models_dir / "google" / "gemma-4-E2B-it-qat-q4_0-gguf")))
    assert [(r["model_id"], r["files"]) for r in records] == [
        ("llamacpp:gemma-4-E2B_q4_0-it", ["gemma-4-E2B_q4_0-it.gguf"]),
        ("llamacpp:gemma-4-E2B_q4_0-it-multimodal", ["gemma-4-E2B_q4_0-it.gguf", "gemma-4-E2B-it-mmproj.gguf"]),
    ]
    assert "model_mmproj_url" in records[1]["inputs"]


def test_backfill_leaves_recorded_and_undeclared_files_alone(tmp_path, monkeypatch):
    """A backfill never rewrites history, and an undeclared recordless file stays
    out of the box: there is nothing known to record about it."""
    models_dir = tmp_path / "models"
    # Already recorded (an ad-hoc download that happens to sit at the declared spot).
    _place_gguf(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf")
    _record_install(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf", "user", ["gemma-4-E2B_q4_0-it.gguf"])
    # Not declared by any entry.
    stray_repo = models_dir / "TheBloke" / "Mistral-GGUF"
    _place_gguf(models_dir, "TheBloke/Mistral-GGUF/mistral.Q4_0.gguf")

    hf_downloader.backfill_ootb_records(models_dir, _backfill_models_list(tmp_path))

    records = metadata_records(read_metadata(str(models_dir / "google" / "gemma-4-E2B-it-qat-q4_0-gguf")))
    assert [r["model_origin"] for r in records] == ["user"]
    assert not (stray_repo / METADATA_NAME).exists()


def test_backfill_is_a_noop_without_a_catalog(tmp_path):
    models_dir = tmp_path / "models"
    _place_gguf(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf")

    hf_downloader.backfill_ootb_records(models_dir, str(tmp_path / "missing.yaml"))

    assert not (models_dir / "google" / "gemma-4-E2B-it-qat-q4_0-gguf" / METADATA_NAME).exists()


def test_generate_models_ini_backfills_the_scan(tmp_path, capsys):
    """End to end: the scan that regenerates models.ini records the OOTB model and
    serves it under its curated stem."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _place_gguf(models_dir, "google/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf")

    generate_models_ini(models_dir, _backfill_models_list(tmp_path))

    assert _read_models_ini(models_dir).sections() == ["gemma-4-E2B_q4_0-it"]
    record = metadata_records(read_metadata(str(models_dir / "google" / "gemma-4-E2B-it-qat-q4_0-gguf")))[0]
    assert record["model_id"] == "llamacpp:gemma-4-E2B_q4_0-it"
    assert record["model_origin"] == "built_in"


# --------------------------------------------------------------------------- #
# no_match_error
# --------------------------------------------------------------------------- #
class _RepoFile:
    """Stand-in for huggingface_hub's RepoFile, which only needs a .path here."""

    def __init__(self, path):
        self.path = path


def test_no_match_error_lists_the_available_gguf_files(monkeypatch):
    files = [_RepoFile("Qwen3-0.6B-Q8_0.gguf"), _RepoFile("Qwen3-0.6B-BF16.gguf")]
    monkeypatch.setattr("hugging_face.hf_downloader.list_repo_matches", lambda *a, **k: files)
    error = no_match_error("unsloth/Qwen3-0.6B-GGUF", "*Q4_0*.gguf")
    assert error.code == "model_not_found"
    message = str(error)
    assert "No file matching '*Q4_0*.gguf' found in repository 'unsloth/Qwen3-0.6B-GGUF'" in message
    # Sorted, so the caller can see what to ask for instead.
    assert "Available GGUF files: Qwen3-0.6B-BF16.gguf, Qwen3-0.6B-Q8_0.gguf" in message


def test_no_match_error_when_the_repo_has_no_gguf(monkeypatch):
    monkeypatch.setattr("hugging_face.hf_downloader.list_repo_matches", lambda *a, **k: [])
    error = no_match_error("org/repo", "*Q4_0*.gguf")
    assert "contains no GGUF files at all" in str(error)
    assert error.code == "no_compatible_file"


def test_no_match_error_degrades_when_the_hub_is_unreachable(monkeypatch):
    def _boom(*_a, **_k):
        raise OSError("no network")

    monkeypatch.setattr("hugging_face.hf_downloader.list_repo_matches", _boom)
    error = no_match_error("org/repo", "*Q4_0*.gguf")
    assert str(error) == "No file matching '*Q4_0*.gguf' found in repository 'org/repo'."
    assert error.code == "model_not_found"


def test_download_matched_files_reports_what_is_available(monkeypatch):
    """A defaulted Q4_0 that the repo does not carry must fail actionably."""

    def _list(_repo_id, patterns, **_kwargs):
        # Nothing matches the requested quantization; the repo does hold a Q8_0.
        return [] if "Q4_0" in patterns[0] else [_RepoFile("m-Q8_0.gguf")]

    monkeypatch.setattr("hugging_face.hf_downloader.list_repo_matches", _list)
    with pytest.raises(FileNotFoundError, match="Available GGUF files: m-Q8_0.gguf"):
        download_matched_files("org/repo", "*Q4_0*.gguf", "/tmp/out", JsonProgress)


# --------------------------------------------------------------------------- #
# has_model_content
# --------------------------------------------------------------------------- #
def _repo_dir(tmp_path):
    repo = tmp_path / "llamacpp" / "google" / "gemma-4-E2B-it-qat-q4_0-gguf"
    repo.mkdir(parents=True)
    return repo


def test_has_model_content_with_gguf(tmp_path):
    repo = _repo_dir(tmp_path)
    (repo / "gemma-4-E2B_q4_0-it.gguf").write_bytes(b"\0")
    assert has_model_content(str(repo)) is True


def test_has_model_content_ignores_metadata_only_dir(tmp_path):
    repo = _repo_dir(tmp_path)
    (repo / METADATA_NAME).write_text("handler: hf-handler\n")
    assert has_model_content(str(repo)) is False


def test_has_model_content_ignores_marker_only_dir(tmp_path):
    repo = _repo_dir(tmp_path)
    (repo / ".download").write_text("{}")
    assert has_model_content(str(repo)) is False


def test_has_model_content_ignores_cache_only_dir(tmp_path):
    repo = _repo_dir(tmp_path)
    (repo / ".cache").mkdir()
    (repo / ".cache" / "blob").write_bytes(b"\0")
    assert has_model_content(str(repo)) is False


def test_has_model_content_empty_or_missing_dir(tmp_path):
    assert has_model_content(str(_repo_dir(tmp_path))) is False
    assert has_model_content(str(tmp_path / "absent")) is False


# --------------------------------------------------------------------------- #
# delete + prune
# --------------------------------------------------------------------------- #
def test_delete_removes_metadata_and_prunes_repo_dir(tmp_path):
    base = tmp_path / "models"
    repo = base / "google" / "gemma-4-E2B-it-qat-q4_0-gguf"
    repo.mkdir(parents=True)
    (repo / "gemma-4-E2B_q4_0-it.gguf").write_bytes(b"\0")
    (repo / METADATA_NAME).write_text("handler: hf-handler\n")

    delete_matched_files(str(repo), str(base), "gemma-4-E2B_q4_0-it.gguf")
    # The metadata record kept the repo directory alive; the prune drops it.
    assert repo.is_dir()
    assert prune_emptied_repo_dir(str(repo), str(base)) is True
    assert not repo.exists()
    # The now-empty org directory goes too, but never the /models mount.
    assert not (base / "google").exists()
    assert base.is_dir()


def test_prune_keeps_dir_when_a_sibling_gguf_remains(tmp_path):
    base = tmp_path / "models"
    repo = base / "unsloth" / "gemma-3-1b-it-GGUF"
    repo.mkdir(parents=True)
    (repo / "gemma-3-1b-it-Q4_0.gguf").write_bytes(b"\0")
    (repo / "gemma-3-1b-it-Q8_0.gguf").write_bytes(b"\0")
    (repo / METADATA_NAME).write_text("handler: hf-handler\n")

    delete_matched_files(str(repo), str(base), "gemma-3-1b-it-Q4_0.gguf")
    assert prune_emptied_repo_dir(str(repo), str(base)) is False
    assert (repo / "gemma-3-1b-it-Q8_0.gguf").is_file()
    assert (repo / METADATA_NAME).is_file()


def test_prune_is_a_noop_for_a_missing_dir(tmp_path):
    assert prune_emptied_repo_dir(str(tmp_path / "absent"), str(tmp_path)) is False
    assert os.path.isdir(tmp_path)


# --------------------------------------------------------------------------- #
# quantizations sharing a repository directory
#
# One Hugging Face repository publishes many quantizations and they all land in the same
# <output-dir>/<repo-id>, so "is this model installed" and "what does an interrupted
# download throw away" can only be answered against the files the request names.
# --------------------------------------------------------------------------- #
def _qwen_repo(tmp_path, *files):
    """Build a repo directory holding *files*; return the models mount and that directory."""
    models_dir = tmp_path / "models" / "llamacpp"
    repo = models_dir / "unsloth" / "Qwen3-0.6B-GGUF"
    repo.mkdir(parents=True)
    for name in files:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
    return models_dir, repo


def test_matching_files_selects_only_the_requested_quantization(tmp_path):
    _models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-Q3_K_S.gguf")
    assert [p.name for p in matching_files(str(repo), ["*Q3_K_S*.gguf"])] == ["Qwen3-0.6B-Q3_K_S.gguf"]


def test_matching_files_ignores_bookkeeping_and_cache_entries(tmp_path):
    _models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", ".cache/huggingface/download/x.Q4_0.gguf")
    (repo / MARKER_NAME).write_text("{}")
    assert [p.name for p in matching_files(str(repo), ["*"])] == ["Qwen3-0.6B-Q4_0.gguf"]


def test_matching_files_finds_a_quantization_kept_in_its_own_folder(tmp_path):
    """Some repos nest their files per quantization, which the pattern matches as a path."""
    _models_dir, repo = _qwen_repo(tmp_path, "Q3_K_S/model.gguf")
    assert [p.name for p in matching_files(str(repo), ["*Q3_K_S*.gguf"])] == ["model.gguf"]


def test_is_installed_ignores_another_quantization_of_the_same_repo(tmp_path):
    _models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")
    assert is_installed(str(repo), ["*Q4_0*.gguf"]) is True
    assert is_installed(str(repo), ["*Q3_K_S*.gguf"]) is False


def test_is_installed_requires_the_mmproj_file_too(tmp_path):
    _models_dir, repo = _qwen_repo(tmp_path, "model-Q4_0.gguf")
    patterns = ["*Q4_0*.gguf", "*mmproj*BF16*.gguf"]
    assert is_installed(str(repo), patterns) is False
    (repo / "mmproj-BF16.gguf").write_bytes(b"\0")
    assert is_installed(str(repo), patterns) is True


def test_a_model_pattern_never_selects_the_projector_of_the_same_quantization(tmp_path):
    """'*Q8_0*.gguf' matches 'mmproj-m-Q8_0.gguf' too, which is not the model it asks for."""
    _models_dir, repo = _qwen_repo(tmp_path, "mmproj-m-Q8_0.gguf")
    assert is_installed(str(repo), ["*Q8_0*.gguf"]) is False

    (repo / "m-Q8_0.gguf").write_bytes(b"\0")
    assert [p.name for p in matching_files(str(repo), ["*Q8_0*.gguf"])] == ["m-Q8_0.gguf"]
    assert [p.name for p in matching_files(str(repo), ["*Q8_0*.gguf", "*mmproj*Q8_0*.gguf"])] == ["m-Q8_0.gguf", "mmproj-m-Q8_0.gguf"]


def test_source_patterns_covers_the_model_and_its_mmproj():
    assert source_patterns(resolve_model_source("unsloth/Qwen3-0.6B-GGUF:Q3_K_S")) == ["*Q3_K_S*.gguf"]
    source = resolve_model_source("llamacpp:unsloth/gemma-4-E4B-it-GGUF:Q4_0:BF16")
    assert source_patterns(source) == ["*Q4_0*.gguf", "*mmproj*BF16*.gguf"]


def test_discard_removes_the_repo_dir_when_it_holds_nothing_else(tmp_path):
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q3_K_S.gguf")
    (repo / MARKER_NAME).write_text("{}")

    discard_incomplete_download(str(repo), str(models_dir), ["*Q3_K_S*.gguf"])
    assert not repo.exists()
    # The emptied owner directory goes too, but never the models mount.
    assert not repo.parent.exists()
    assert models_dir.is_dir()


def test_discard_keeps_a_sibling_quantization(tmp_path):
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", ".cache/huggingface/download/partial.incomplete")
    (repo / MARKER_NAME).write_text("{}")
    (repo / METADATA_NAME).write_text("handler: hf-handler\n")

    discard_incomplete_download(str(repo), str(models_dir), ["*Q3_K_S*.gguf"])
    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()
    assert (repo / METADATA_NAME).is_file()
    # The partial bytes go, and so does the marker that would flag the survivor.
    assert not (repo / ".cache").exists()
    assert not (repo / MARKER_NAME).exists()


def test_discard_drops_a_requested_file_that_landed_before_the_kill(tmp_path):
    """A file being there does not mean the killed process finished writing it."""
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-Q3_K_S.gguf")
    discard_incomplete_download(str(repo), str(models_dir), ["*Q3_K_S*.gguf"])
    assert not (repo / "Qwen3-0.6B-Q3_K_S.gguf").exists()
    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()


# --------------------------------------------------------------------------- #
# main(): a second quantization into an occupied repository directory
# --------------------------------------------------------------------------- #
def _run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["hf_downloader.py", *argv])
    hf_downloader.main()


@pytest.fixture
def stub_download(monkeypatch):
    """Stub the Hub out: record the patterns asked for, and create the files they name.

    The returned list is what distinguishes a real download from an early return.
    """
    requested: list[str] = []

    def _download(_repo_id, allow_pattern, output_dir, _tqdm_class, ignore_pattern=None, verbose=False):
        requested.append(allow_pattern)
        Path(output_dir, allow_pattern.replace("*", "")).write_bytes(b"\0")

    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "download_matched_files", _download)
    monkeypatch.setattr(hf_downloader, "expected_size_bytes", lambda *args, **kwargs: None)
    return requested


def test_download_adds_a_quantization_next_to_the_one_already_there(tmp_path, monkeypatch, stub_download, capsys):
    """The reported bug: a repo directory holding Q4_0 must not answer for Q3_K_S."""
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")

    _run_main(monkeypatch, "--model-url", "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert stub_download == ["*Q3_K_S*.gguf"]
    assert (repo / "Q3_K_S.gguf").is_file()
    # The quantization that was already installed is untouched, and no marker is left.
    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()
    assert not (repo / MARKER_NAME).exists()
    # Only the file this run asked for is reported as downloaded.
    ggufs = [a for event in read_events(capsys) for a in event.get("artifacts", []) if a.endswith(".gguf")]
    assert [os.path.basename(a) for a in ggufs] == ["Q3_K_S.gguf"]


def test_download_skips_the_quantization_that_is_already_installed(tmp_path, monkeypatch, stub_download, capsys):
    models_dir, _repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))

    assert stub_download == []
    descriptions = [event["description"] for event in read_events(capsys)]
    assert any(d.startswith("Model exists:") and "Qwen3-0.6B-Q4_0.gguf" in d for d in descriptions)


def test_download_marker_names_the_files_it_is_downloading(tmp_path, monkeypatch, stub_download):
    """The marker is per repository, so it has to say which quantization it stands for."""
    models_dir, repo = _qwen_repo(tmp_path)
    seen: list[dict] = []
    monkeypatch.setattr(
        hf_downloader,
        "download_matched_files",
        lambda *args, **kwargs: seen.append(read_marker(str(repo / MARKER_NAME))),
    )

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert seen[0]["file_patterns"] == ["*Q3_K_S*.gguf"]


def test_a_failed_download_does_not_take_the_installed_quantization_with_it(tmp_path, monkeypatch, stub_download):
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")

    def _boom(*_args, **_kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr(hf_downloader, "download_matched_files", _boom)
    with pytest.raises(OSError, match="connection reset"):
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()
    assert not (repo / MARKER_NAME).exists()


def test_an_interrupted_download_is_retried_without_losing_a_sibling(tmp_path, monkeypatch, stub_download, capsys):
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")
    (repo / MARKER_NAME).write_text("{}")

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert stub_download == ["*Q3_K_S*.gguf"]
    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()
    descriptions = [event["description"] for event in read_events(capsys)]
    assert "Removing incomplete previous download: unsloth/Qwen3-0.6B-GGUF" in descriptions


def test_a_stale_marker_does_not_destroy_the_installed_quantization(tmp_path, monkeypatch, stub_download, capsys):
    """Requesting Q4_0 while a killed Q3_K_S left its marker behind must not delete Q4_0.

    The cleanup has to go by what the marker says was in flight, not by what the caller
    is asking for — otherwise it wipes a complete model, and on an offline board the
    re-download that was supposed to follow never happens.
    """
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")
    (repo / MARKER_NAME).write_text(json.dumps({"status": "downloading", "file_patterns": ["*Q3_K_S*.gguf"]}))

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))

    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()
    # Installed and complete: nothing to download, and the stale marker is cleared.
    assert stub_download == []
    assert not (repo / MARKER_NAME).exists()
    descriptions = [event["description"] for event in read_events(capsys)]
    assert any(d.startswith("Model exists:") and "Qwen3-0.6B-Q4_0.gguf" in d for d in descriptions)


def test_a_stale_marker_still_discards_its_own_partial_files(tmp_path, monkeypatch, stub_download):
    """The other half: what the marker does name is scratch and goes, siblings and all."""
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-Q3_K_S.gguf")
    (repo / MARKER_NAME).write_text(json.dumps({"status": "downloading", "file_patterns": ["*Q3_K_S*.gguf"]}))

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert stub_download == ["*Q3_K_S*.gguf"]
    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()


def test_a_stop_before_the_record_discards_the_landed_file(tmp_path, monkeypatch, stub_download):
    """A stop after the transfer but before the record is written leaves nothing behind.

    Seen on a board: the file landed, the stop came while the download was being
    finished, and a complete but unrecorded file stayed with its marker — ignored by the
    listing, impossible to delete through the API, and reported installed by --check.
    """
    models_dir, repo = _qwen_repo(tmp_path)

    def interrupted_write(*args, **kwargs):
        raise KeyboardInterrupt("received signal 15")

    monkeypatch.setattr(hf_downloader, "write_metadata", interrupted_write)
    with pytest.raises(KeyboardInterrupt):
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert stub_download == ["*Q3_K_S*.gguf"]
    assert not (repo / "Q3_K_S.gguf").exists(), "an unrecorded file is not an install"
    assert not (repo / MARKER_NAME).exists()


def test_a_stop_before_the_record_keeps_a_sibling(tmp_path, monkeypatch, stub_download):
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")

    def interrupted_write(*args, **kwargs):
        raise KeyboardInterrupt("received signal 15")

    monkeypatch.setattr(hf_downloader, "write_metadata", interrupted_write)
    with pytest.raises(KeyboardInterrupt):
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert not (repo / "Q3_K_S.gguf").exists()
    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file(), "the quantization installed before is untouched"


def test_a_stop_after_the_record_keeps_the_install(tmp_path, monkeypatch, stub_download):
    """Once recorded the file is an install: a stop while the rest finishes keeps it."""
    models_dir, repo = _qwen_repo(tmp_path)

    def interrupted_ini(*args, **kwargs):
        raise KeyboardInterrupt("received signal 15")

    monkeypatch.setattr(hf_downloader, "generate_models_ini", interrupted_ini)
    with pytest.raises(KeyboardInterrupt):
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert (repo / "Q3_K_S.gguf").is_file()
    assert (repo / METADATA_NAME).is_file()


def test_interrupted_patterns_reads_what_the_marker_recorded(tmp_path):
    marker = tmp_path / MARKER_NAME
    marker.write_text(json.dumps({"file_patterns": ["*Q3_K_S*.gguf"]}))
    assert interrupted_patterns(marker) == ["*Q3_K_S*.gguf"]

    # No field, unusable field, or no marker at all: nothing is known to be scratch.
    marker.write_text("{}")
    assert interrupted_patterns(marker) == []
    marker.write_text(json.dumps({"file_patterns": "*.gguf"}))
    assert interrupted_patterns(marker) == []
    assert interrupted_patterns(tmp_path / "absent") == []


def test_check_answers_for_the_requested_quantization_only(tmp_path, monkeypatch, capsys):
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")

    # Installed, even though the repository directory carries a marker for another file.
    (repo / MARKER_NAME).write_text("{}")
    _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))
    assert read_events(capsys)[-1] == {"event": "info", "description": "Model exists: *Q4_0*.gguf", "downloading": False, "size_mb": 0.0}

    # The quantization the marker stands for is the one still on its way.
    _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))
    assert read_events(capsys)[-1]["downloading"] is True

    # Without a marker, a quantization that is not there is simply missing.
    (repo / MARKER_NAME).unlink()
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))
    assert read_events(capsys)[-1] == {"event": "error", "description": "Model does not exist: *Q3_K_S*.gguf", "downloading": False}


def test_check_does_not_call_a_file_its_stopped_download_left_installed(tmp_path, monkeypatch, capsys):
    """Seen on a board: a download stopped after its file landed, before the record.

    The file is complete, the marker names it, no record covers it: the listing ignores
    it and the API cannot delete it. --check used to answer "Model exists", which made
    the host refuse every new download of it; it is a download still in progress.
    """
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q3_K_S.gguf")
    (repo / MARKER_NAME).write_text(json.dumps({"status": "downloading", "file_patterns": ["*Q3_K_S*.gguf"]}))

    _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert read_events(capsys)[-1] == {
        "event": "info",
        "description": "Model downloading: unsloth/Qwen3-0.6B-GGUF",
        "downloading": True,
    }


def test_check_calls_a_recorded_file_installed_despite_its_marker(tmp_path, monkeypatch, capsys):
    """A stop after the record but before the marker went: the record makes it an install."""
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q3_K_S.gguf")
    (repo / MARKER_NAME).write_text(json.dumps({"status": "downloading", "file_patterns": ["*Q3_K_S*.gguf"]}))
    (repo / METADATA_NAME).write_text("models:\n  - handler: hf-handler\n    files:\n      - Qwen3-0.6B-Q3_K_S.gguf\n")

    _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert read_events(capsys)[-1]["description"] == "Model exists: *Q3_K_S*.gguf"


def test_check_leaves_an_unrecorded_sibling_installed(tmp_path, monkeypatch, capsys):
    """The marker names Q3_K_S only: an unrecorded Q4_0 installed before is not its leftover."""
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-Q3_K_S.gguf")
    (repo / MARKER_NAME).write_text(json.dumps({"status": "downloading", "file_patterns": ["*Q3_K_S*.gguf"]}))

    _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))

    assert read_events(capsys)[-1]["description"] == "Model exists: *Q4_0*.gguf"


def test_unfinished_files_needs_a_marker_naming_them(tmp_path):
    _models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q3_K_S.gguf")
    patterns = ["*Q3_K_S*.gguf"]

    # No marker, or a legacy one naming no patterns: nothing is known to be unfinished.
    assert unfinished_files(str(repo), patterns) == []
    (repo / MARKER_NAME).write_text("{}")
    assert unfinished_files(str(repo), patterns) == []

    (repo / MARKER_NAME).write_text(json.dumps({"file_patterns": patterns}))
    assert [p.name for p in unfinished_files(str(repo), patterns)] == ["Qwen3-0.6B-Q3_K_S.gguf"]


# --------------------------------------------------------------------------- #
# main(): quantizations llama.cpp cannot load are refused before downloading
# --------------------------------------------------------------------------- #
BARTOWSKI_URL = "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-{}.gguf"


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (BARTOWSKI_URL.format("Q4_0_4_4"), "Q4_0_4_4"),
        (BARTOWSKI_URL.format("Q4_0_4_8"), "Q4_0_4_8"),
        (BARTOWSKI_URL.format("Q4_0_8_4"), "Q4_0_8_4"),
        (BARTOWSKI_URL.format("Q4_0_8_8"), "Q4_0_8_8"),
        ("bartowski/Llama-3.2-3B-Instruct-GGUF:q4_0_4_4", "Q4_0_4_4"),
        (BARTOWSKI_URL.format("Q4_0"), None),
        ("bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_0", None),
        (None, None),
    ],
)
def test_unsupported_quantization(spec, expected):
    assert unsupported_quantization(spec) == expected


@pytest.mark.parametrize(
    "argv",
    [
        ["--model-url", BARTOWSKI_URL.format("Q4_0_4_4")],
        ["--model-url", "bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_0_8_8"],
        [
            "--model-url",
            GEMMA_URL,
            "--model-mmproj-url",
            "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/1894d1fc/mmproj-Q4_0_4_8.gguf",
        ],
        ["--info", "--model-url", BARTOWSKI_URL.format("Q4_0_4_4")],
    ],
)
def test_unsupported_quantization_is_refused_before_downloading(tmp_path, monkeypatch, stub_download, capsys, argv):
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, *argv, "--output-dir", str(tmp_path))

    assert exc.value.code == 1
    event = read_events(capsys)[-1]
    assert event["description"].startswith("Cannot download model. Not supported quantization: Q4_0_")
    assert event["code"] == "model_incompatible"
    assert stub_download == []


BARTOWSKI_FILES = [f"Llama-3.2-3B-Instruct-{q}.gguf" for q in ("Q4_0", "Q4_0_4_4", "Q4_0_4_8", "Q4_0_8_8", "Q8_0")]


class _FakeHfApi:
    """Stand-in for HfApi whose tree is *BARTOWSKI_FILES*, as real RepoFile objects."""

    def list_repo_tree(self, **_kwargs):
        return [RepoFile(path=path, size=1, oid="0") for path in BARTOWSKI_FILES]


def test_list_repo_matches_skips_unsupported_quantizations(monkeypatch):
    """The bartowski case: "*Q4_0*.gguf" matches Q4_0_4_4, Q4_0_4_8 and Q4_0_8_8 too."""
    monkeypatch.setattr(hf_downloader, "HfApi", _FakeHfApi)
    matched = [f.path for f in list_repo_matches("bartowski/Llama-3.2-3B-Instruct-GGUF", ["*Q4_0*.gguf"])]
    assert matched == ["Llama-3.2-3B-Instruct-Q4_0.gguf"]


@pytest.mark.parametrize("model_url", ["bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_0", "bartowski/Llama-3.2-3B-Instruct-GGUF"])
def test_q4_0_download_leaves_the_repacked_variants_out(tmp_path, monkeypatch, model_url):
    """Asked for, or defaulted to, Q4_0 fetches the one Q4_0 file, not its repacked siblings."""
    fetched: list[str] = []

    def _hf_hub_download(repo_id, filename, local_dir, tqdm_class):
        fetched.append(filename)
        Path(local_dir, filename).write_bytes(b"GGUF")

    monkeypatch.delenv("BOARD_NAME", raising=False)
    monkeypatch.setattr(hf_downloader, "HfApi", _FakeHfApi)
    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "hf_hub_download", _hf_hub_download)

    _run_main(monkeypatch, "--model-url", model_url, "--output-dir", str(tmp_path))
    assert fetched == ["Llama-3.2-3B-Instruct-Q4_0.gguf"]


def test_narrow_to_published_does_not_settle_on_a_repacked_q4_0(monkeypatch):
    """A repository whose only Q4_0-named files are repacked ones publishes no Q4_0."""
    monkeypatch.delenv("BOARD_NAME", raising=False)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-3B-Q4_0_4_4.gguf", "m-3B-Q8_0.gguf"))
    source = resolve_model_source("org/m-3B-GGUF")
    narrow_to_published(source)
    assert source["quantization"] == "Q8_0"


def test_a_repacked_q4_0_on_disk_is_not_an_installed_q4_0(tmp_path):
    """A Q4_0_4_4 downloaded before the filter must not answer --check for Q4_0."""
    repo = tmp_path / "org" / "m-3B-GGUF"
    repo.mkdir(parents=True)
    (repo / "m-3B-Q4_0_4_4.gguf").write_bytes(b"GGUF")

    assert not is_installed(str(repo), ["*Q4_0*.gguf"])
    source = resolve_model_source("org/m-3B-GGUF")
    assert narrow_to_installed(source, str(repo)) is None


def test_unsupported_quantization_can_still_be_deleted(tmp_path, monkeypatch):
    """A model downloaded before the check existed must stay removable."""
    repo = tmp_path / "bartowski" / "Llama-3.2-3B-Instruct-GGUF"
    repo.mkdir(parents=True)
    (repo / "Llama-3.2-3B-Instruct-Q4_0_4_4.gguf").write_bytes(b"GGUF")

    _run_main(monkeypatch, "--delete", "--model-url", BARTOWSKI_URL.format("Q4_0_4_4"), "--output-dir", str(tmp_path))
    assert not (repo / "Llama-3.2-3B-Instruct-Q4_0_4_4.gguf").exists()


# --------------------------------------------------------------------------- #
# main(): the metadata record is required for an installed model
# --------------------------------------------------------------------------- #
def test_download_writes_the_metadata_record(tmp_path, monkeypatch, stub_download):
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))

    repo = models_dir / "unsloth" / "Qwen3-0.6B-GGUF"
    assert (repo / METADATA_NAME).is_file()
    assert not (repo / MARKER_NAME).exists()


def test_download_fails_when_the_record_cannot_be_written(tmp_path, monkeypatch, stub_download, capsys):
    """The host deletes an ad-hoc model by the recorded inputs, so a download whose
    record cannot be written must fail and be retried, never leave an unmanageable
    install. The kept ".download" marker is what makes the next run discard and retry.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(hf_downloader, "write_metadata", lambda *args, **kwargs: None)

    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))

    assert exc.value.code == 1
    event = read_events(capsys)[-1]
    assert event["event"] == "error"
    # Nothing the user can act on: no code, so the host reports an internal error.
    assert "code" not in event
    assert (models_dir / "unsloth" / "Qwen3-0.6B-GGUF" / MARKER_NAME).is_file()


def test_each_quantization_keeps_its_own_metadata_record(tmp_path, monkeypatch, stub_download):
    """Two quantizations of one repository: the second record joins the first
    instead of overwriting it, each naming the files its download fetched."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))
    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    data = read_metadata(str(models_dir / "unsloth" / "Qwen3-0.6B-GGUF"))
    # The records are the whole file: no top-level record that could misread as
    # "the" model of a directory holding two.
    assert list(data) == ["models"]
    records = metadata_records(data)
    assert [r["files"] for r in records] == [["Q4_0.gguf"], ["Q3_K_S.gguf"]]
    assert [r["model_id"] for r in records] == [
        "llamacpp:unsloth/Qwen3-0.6B-GGUF/Q4_0",
        "llamacpp:unsloth/Qwen3-0.6B-GGUF/Q3_K_S",
    ]


def test_delete_drops_only_the_deleted_quantizations_record(tmp_path, monkeypatch, stub_download):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    repo = models_dir / "unsloth" / "Qwen3-0.6B-GGUF"
    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))
    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    _run_main(monkeypatch, "--delete", "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q4_0", "--output-dir", str(models_dir))

    assert not (repo / "Q4_0.gguf").exists()
    assert (repo / "Q3_K_S.gguf").is_file()
    data = read_metadata(str(repo))
    records = metadata_records(data)
    assert [r["files"] for r in records] == [["Q3_K_S.gguf"]]
    assert [r["model_id"] for r in records] == ["llamacpp:unsloth/Qwen3-0.6B-GGUF/Q3_K_S"]


# --------------------------------------------------------------------------- #
# main(): a multimodal model over its installed text model
#
# The catalog declares gemma-4-E4B twice on the same GGUF: text only, and multimodal
# with the projector next to it. Installing the multimodal one after the text one only
# has the projector left to fetch, and must leave the text model installed and recorded
# whatever happens to that fetch.
# --------------------------------------------------------------------------- #
GEMMA_REPO = "google/gemma-4-E4B-it-qat-q4_0-gguf"
GEMMA_TEXT_FILE = "gemma-4-E4B_q4_0-it.gguf"
GEMMA_MMPROJ_FILE = "gemma-4-E4B-it-mmproj.gguf"
GEMMA_TEXT_URL = f"https://huggingface.co/{GEMMA_REPO}/blob/e998672c8018dd704e347d3b6843c112547244d1/{GEMMA_TEXT_FILE}"
GEMMA_MMPROJ_URL = f"https://huggingface.co/{GEMMA_REPO}/blob/4b4a2c1d584be7264f87aac328a1bc739ce81b6c/{GEMMA_MMPROJ_FILE}"
GEMMA_TEXT_ID = "llamacpp:gemma-4-E4B_q4_0-it"
GEMMA_MULTIMODAL_ID = "llamacpp:gemma-4-E4B_q4_0-it-multimodal"


@pytest.fixture
def stub_hub_download(monkeypatch):
    """Stub the Hub out for the URL syntax: record each file fetched, and create it."""
    fetched: list[str] = []

    def _download(*, repo_id, filename, local_dir, revision=None, tqdm_class=None):
        fetched.append(filename)
        Path(local_dir, filename).write_bytes(b"\0")

    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "hf_hub_download", _download)
    monkeypatch.setattr(hf_downloader, "expected_size_bytes", lambda *args, **kwargs: None)
    return fetched


def _download_gemma(monkeypatch, models_dir, *, multimodal):
    """Run the download the catalog declares for one of the two gemma-4-E4B entries.

    The entry is named by the ``model_id`` variable, which the record honours before
    any catalog lookup: the image's models-list.yaml is not there to match against.
    """
    monkeypatch.setenv("model_id", GEMMA_MULTIMODAL_ID if multimodal else GEMMA_TEXT_ID)
    argv = ["--model-url", GEMMA_TEXT_URL, "--output-dir", str(models_dir)]
    if multimodal:
        argv += ["--model-mmproj-url", GEMMA_MMPROJ_URL]
    _run_main(monkeypatch, *argv)


def test_multimodal_download_fetches_only_the_projector_over_the_installed_model(tmp_path, monkeypatch, stub_hub_download):
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)

    _download_gemma(monkeypatch, models_dir, multimodal=True)

    assert stub_hub_download == [GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE]
    repo = models_dir / GEMMA_REPO
    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert (repo / GEMMA_MMPROJ_FILE).is_file()
    assert not (repo / MARKER_NAME).exists()


def test_multimodal_download_without_the_model_fetches_both(tmp_path, monkeypatch, stub_hub_download):
    _download_gemma(monkeypatch, tmp_path / "models", multimodal=True)

    assert stub_hub_download == [GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE]


def test_multimodal_download_reports_one_progress_for_both_files(tmp_path, monkeypatch, capsys):
    """The reported bug: the progress ran to 100% on the GGUF, then again on the projector."""
    sizes = {GEMMA_TEXT_FILE: 300, GEMMA_MMPROJ_FILE: 100}

    def _download(*, repo_id, filename, local_dir, revision=None, tqdm_class=None):
        _fetch(f"{filename}: reconstructing file", sizes[filename])
        Path(local_dir, filename).write_bytes(b"\0")

    def _listing(_repo_id, patterns, ignore_pattern=None, **_kwargs):
        return [_SizedRepoFile(path, size) for path, size in sizes.items() if any(matches_pattern(path, p) for p in patterns)]

    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "hf_hub_download", _download)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _listing)
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)

    _download_gemma(monkeypatch, tmp_path / "models", multimodal=True)

    progress = [e for e in read_events(capsys) if "percentage" in e]
    percentages = [float(e["percentage"].rstrip("%")) for e in progress]
    assert percentages == sorted(percentages), "the progress went backwards"
    assert [e["event"] for e in progress].count("complete") == 1
    assert progress[-1] == {**progress[-1], "event": "complete", "current": 400, "total": 400}


def test_projector_download_marker_names_only_the_projector(tmp_path, monkeypatch, stub_hub_download):
    """The marker is what the listing reads as "downloading": the installed text model
    must keep reading as installed while its projector is fetched next to it."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    repo = models_dir / GEMMA_REPO
    seen: list[dict] = []

    def _download(*, repo_id, filename, local_dir, revision=None, tqdm_class=None):
        seen.append(read_marker(str(repo / MARKER_NAME)))
        Path(local_dir, filename).write_bytes(b"\0")

    monkeypatch.setattr(hf_downloader, "hf_hub_download", _download)
    _download_gemma(monkeypatch, models_dir, multimodal=True)

    assert [marker["file_patterns"] for marker in seen] == [[GEMMA_MMPROJ_FILE]]


def test_a_failed_projector_download_keeps_the_installed_model(tmp_path, monkeypatch, stub_hub_download):
    """The reported bug: a projector fetch that fails took the text model down with it."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    repo = models_dir / GEMMA_REPO

    def _boom(**_kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr(hf_downloader, "hf_hub_download", _boom)
    with pytest.raises(OSError, match="connection reset"):
        _download_gemma(monkeypatch, models_dir, multimodal=True)

    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert not (repo / GEMMA_MMPROJ_FILE).exists()
    assert not (repo / MARKER_NAME).exists()
    assert [r["model_id"] for r in metadata_records(read_metadata(str(repo)))] == [GEMMA_TEXT_ID]


def test_an_interrupted_projector_download_keeps_the_installed_model(tmp_path, monkeypatch, stub_hub_download):
    """A run killed while fetching the projector leaves its marker; the next run cleans
    up what that marker names, which must not be the text model."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    repo = models_dir / GEMMA_REPO
    discard = hf_downloader.discard_incomplete_download

    def _killed(**_kwargs):
        raise KeyboardInterrupt("received signal 9")

    # A SIGKILL mid-transfer: none of the run's own cleanup gets to run.
    monkeypatch.setattr(hf_downloader, "hf_hub_download", _killed)
    monkeypatch.setattr(hf_downloader, "discard_incomplete_download", lambda *args, **kwargs: None)
    with pytest.raises(KeyboardInterrupt):
        _download_gemma(monkeypatch, models_dir, multimodal=True)
    assert (repo / MARKER_NAME).is_file()

    # The next request for the text model finds the marker that run left behind.
    monkeypatch.setattr(hf_downloader, "discard_incomplete_download", discard)
    fetched: list[str] = []
    monkeypatch.setattr(hf_downloader, "hf_hub_download", lambda **kwargs: fetched.append(kwargs["filename"]))
    _download_gemma(monkeypatch, models_dir, multimodal=False)

    assert fetched == [], "the text model is installed: nothing to fetch"
    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert not (repo / MARKER_NAME).exists()


def test_multimodal_download_keeps_the_text_models_record(tmp_path, monkeypatch, stub_hub_download):
    """Both entries are installed on one GGUF, and each keeps its own record."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)

    _download_gemma(monkeypatch, models_dir, multimodal=True)

    records = metadata_records(read_metadata(str(models_dir / GEMMA_REPO)))
    assert [(r["model_id"], r["files"]) for r in records] == [
        (GEMMA_TEXT_ID, [GEMMA_TEXT_FILE]),
        (GEMMA_MULTIMODAL_ID, [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE]),
    ]


def test_multimodal_download_reports_the_whole_model(tmp_path, monkeypatch, stub_hub_download, capsys):
    """Only the projector is fetched, but the model installed is both files."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    read_events(capsys)

    _download_gemma(monkeypatch, models_dir, multimodal=True)

    done = read_events(capsys)[-1]
    assert done["description"].startswith("Downloaded to:")
    assert done["model_id"] == GEMMA_MULTIMODAL_ID
    assert sorted(os.path.basename(a) for a in done["artifacts"]) == [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE]


def test_key_syntax_fetches_only_the_missing_projector(tmp_path, monkeypatch, stub_download):
    """The same rule for a compact key: the installed quantization is not fetched again."""
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf")

    _run_main(monkeypatch, "--model-url", "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0:mmproj-F16.gguf", "--output-dir", str(models_dir))

    assert stub_download == ["mmproj-F16.gguf"]
    assert (repo / "Qwen3-0.6B-Q4_0.gguf").is_file()


def _delete_gemma(monkeypatch, models_dir, *, multimodal):
    argv = ["--delete", "--model-url", GEMMA_TEXT_URL, "--output-dir", str(models_dir)]
    if multimodal:
        argv += ["--model-mmproj-url", GEMMA_MMPROJ_URL]
    _run_main(monkeypatch, *argv)


def _gemma_records(models_dir):
    return [(r["model_id"], r["files"]) for r in metadata_records(read_metadata(str(models_dir / GEMMA_REPO)))]


def test_deleting_the_multimodal_model_keeps_the_text_model_that_was_downloaded(tmp_path, monkeypatch, stub_hub_download):
    """Both entries were downloaded: the multimodal delete takes only the projector."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    _download_gemma(monkeypatch, models_dir, multimodal=True)

    _delete_gemma(monkeypatch, models_dir, multimodal=True)

    repo = models_dir / GEMMA_REPO
    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert not (repo / GEMMA_MMPROJ_FILE).exists()
    assert _gemma_records(models_dir) == [(GEMMA_TEXT_ID, [GEMMA_TEXT_FILE])]


def test_deleting_the_multimodal_model_alone_removes_both_files(tmp_path, monkeypatch, stub_hub_download):
    """Only the multimodal entry was downloaded: nothing else needs the GGUF."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=True)

    _delete_gemma(monkeypatch, models_dir, multimodal=True)

    assert not (models_dir / GEMMA_REPO).exists()


def test_deleting_the_text_model_keeps_the_files_the_multimodal_model_needs(tmp_path, monkeypatch, stub_hub_download):
    """The multimodal model loads the same GGUF: the text delete removes nothing but its record."""
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    _download_gemma(monkeypatch, models_dir, multimodal=True)

    _delete_gemma(monkeypatch, models_dir, multimodal=False)

    repo = models_dir / GEMMA_REPO
    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert (repo / GEMMA_MMPROJ_FILE).is_file()
    assert _gemma_records(models_dir) == [(GEMMA_MULTIMODAL_ID, [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE])]


def test_deleting_the_text_model_alone_removes_its_file(tmp_path, monkeypatch, stub_hub_download):
    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)

    _delete_gemma(monkeypatch, models_dir, multimodal=False)

    assert not (models_dir / GEMMA_REPO).exists()


def _gemma_both_models(monkeypatch, models_dir):
    """The text and the multimodal gemma-4-E4B installed side by side; returns the repository directory."""
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    _download_gemma(monkeypatch, models_dir, multimodal=True)
    return models_dir / GEMMA_REPO


def _temporary_files(models_dir):
    return sorted(p.name for p in models_dir.rglob("*.tmp"))


def test_both_models_of_a_gguf_can_be_deleted_from_a_full_disk(tmp_path, monkeypatch, stub_hub_download, capsys, full_disk):
    """Deleting the text model removes only its record, since the multimodal model
    uses the same GGUF. Deleting the multimodal model then removes both files."""
    models_dir = tmp_path / "models"
    full_disk.full = False
    repo = _gemma_both_models(monkeypatch, models_dir)
    full_disk.full = True

    _delete_gemma(monkeypatch, models_dir, multimodal=False)

    assert full_disk.full
    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert (repo / GEMMA_MMPROJ_FILE).is_file()
    assert _gemma_records(models_dir) == [(GEMMA_MULTIMODAL_ID, [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE])]
    assert sorted(_read_models_ini(models_dir).sections()) == ["gemma-4-E4B_q4_0-it", "gemma-4-E4B_q4_0-it-multimodal"]

    _delete_gemma(monkeypatch, models_dir, multimodal=True)

    assert not repo.exists()
    assert _read_models_ini(models_dir).sections() == []
    assert _temporary_files(models_dir) == []
    assert [e for e in read_events(capsys) if e["event"] == "error"] == []


def test_deleting_the_multimodal_model_from_a_full_disk_frees_the_projector(tmp_path, monkeypatch, stub_hub_download, full_disk):
    """The record is rewritten before any file is deleted, so with the disk still full."""
    models_dir = tmp_path / "models"
    full_disk.full = False
    repo = _gemma_both_models(monkeypatch, models_dir)
    full_disk.full = True

    _delete_gemma(monkeypatch, models_dir, multimodal=True)

    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert not (repo / GEMMA_MMPROJ_FILE).exists()
    assert _gemma_records(models_dir) == [(GEMMA_TEXT_ID, [GEMMA_TEXT_FILE])]
    assert _read_models_ini(models_dir).sections() == ["gemma-4-E4B_q4_0-it"]
    assert _temporary_files(models_dir) == []


@pytest.mark.parametrize("multimodal_first", [False, True], ids=["text-first", "multimodal-first"])
def test_a_download_recorded_before_the_split_can_be_deleted_from_a_full_disk(tmp_path, monkeypatch, stub_hub_download, full_disk, multimodal_first):
    """Old downloads have one record for both models. Deleting the text model renames
    the record to the multimodal id, which makes it a few bytes longer."""
    models_dir = tmp_path / "models"
    full_disk.full = False
    monkeypatch.setenv("model_id", GEMMA_TEXT_ID)
    _run_main(monkeypatch, "--model-url", GEMMA_TEXT_URL, "--model-mmproj-url", GEMMA_MMPROJ_URL, "--output-dir", str(models_dir))
    repo = models_dir / GEMMA_REPO
    full_disk.full = True

    _delete_gemma(monkeypatch, models_dir, multimodal=multimodal_first)

    if multimodal_first:
        assert not (repo / GEMMA_MMPROJ_FILE).exists()
        assert _gemma_records(models_dir) == [(GEMMA_TEXT_ID, [GEMMA_TEXT_FILE])]
    else:
        assert full_disk.full
        assert _gemma_records(models_dir) == [(GEMMA_MULTIMODAL_ID, [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE])]

    _delete_gemma(monkeypatch, models_dir, multimodal=not multimodal_first)

    assert not repo.exists()
    assert _temporary_files(models_dir) == []


def test_a_delete_keeps_the_models_ini_it_cannot_rewrite(tmp_path, monkeypatch, stub_hub_download, capsys, full_disk):
    """The delete succeeds and the old models.ini stays when the new one cannot be written."""
    models_dir = tmp_path / "models"
    full_disk.full = False
    _gemma_both_models(monkeypatch, models_dir)
    (models_dir / "models.ini").write_text("")
    full_disk.full = True

    _delete_gemma(monkeypatch, models_dir, multimodal=False)

    assert (models_dir / "models.ini").read_text() == ""
    assert _temporary_files(models_dir) == []
    assert _gemma_records(models_dir) == [(GEMMA_MULTIMODAL_ID, [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE])]
    events = read_events(capsys)
    assert any(e["description"].startswith("Could not write models.ini") for e in events)
    assert [e for e in events if e["event"] == "error"] == []


def test_deleting_the_multimodal_model_recorded_before_the_split_keeps_the_text_model(tmp_path, monkeypatch, stub_hub_download):
    """A download from before the catalog split recorded both files under the text
    model's id (the shape found on the boards): it counts as both models."""
    models_dir = tmp_path / "models"
    monkeypatch.setenv("model_id", GEMMA_TEXT_ID)
    _run_main(monkeypatch, "--model-url", GEMMA_TEXT_URL, "--model-mmproj-url", GEMMA_MMPROJ_URL, "--output-dir", str(models_dir))
    assert _gemma_records(models_dir) == [(GEMMA_TEXT_ID, [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE])]

    _delete_gemma(monkeypatch, models_dir, multimodal=True)

    repo = models_dir / GEMMA_REPO
    assert (repo / GEMMA_TEXT_FILE).is_file()
    assert not (repo / GEMMA_MMPROJ_FILE).exists()
    assert _gemma_records(models_dir) == [(GEMMA_TEXT_ID, [GEMMA_TEXT_FILE])]


def test_deleting_one_multimodal_quantization_keeps_the_projector_another_one_uses(tmp_path, monkeypatch, stub_download):
    """Quantizations of a repository share the projector: it stays while a recorded
    multimodal sibling is installed."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    repo = models_dir / "unsloth" / "Qwen3-0.6B-GGUF"
    _run_main(monkeypatch, "--model-url", "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0:F16", "--output-dir", str(models_dir))
    _run_main(monkeypatch, "--model-url", "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q8_0:F16", "--output-dir", str(models_dir))
    assert stub_download == ["*Q4_0*.gguf", "*mmproj*F16*.gguf", "*Q8_0*.gguf"]

    _run_main(monkeypatch, "--delete", "--model-url", "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0:F16", "--output-dir", str(models_dir))

    assert not (repo / "Q4_0.gguf").exists()
    assert (repo / "Q8_0.gguf").is_file()
    assert (repo / "mmprojF16.gguf").is_file()
    assert [r["files"] for r in metadata_records(read_metadata(str(repo)))] == [["Q8_0.gguf", "mmprojF16.gguf"]]


def test_asking_for_the_installed_files_again_records_the_missing_model(tmp_path, monkeypatch, stub_hub_download, exit_refreshes):
    """The projector is already next to the recorded text model (copied by hand, or
    left by a sibling): the multimodal download fetches nothing, records it, and
    refreshes the listing that now has one more installed model."""
    import list_models

    models_dir = tmp_path / "models"
    _download_gemma(monkeypatch, models_dir, multimodal=False)
    (models_dir / GEMMA_REPO / GEMMA_MMPROJ_FILE).write_bytes(b"\0")
    exit_refreshes.clear()
    monkeypatch.setattr(list_models, "_REFRESH_AT_EXIT", False)

    _download_gemma(monkeypatch, models_dir, multimodal=True)

    assert stub_hub_download == [GEMMA_TEXT_FILE]
    assert _gemma_records(models_dir) == [
        (GEMMA_TEXT_ID, [GEMMA_TEXT_FILE]),
        (GEMMA_MULTIMODAL_ID, [GEMMA_MMPROJ_FILE, GEMMA_TEXT_FILE]),
    ]
    assert len(exit_refreshes) == 1


# --------------------------------------------------------------------------- #
# downloaded_size_mb
# --------------------------------------------------------------------------- #
def test_downloaded_size_mb_sums_the_files_like_the_listing(tmp_path):
    main = tmp_path / "model-Q4_0.gguf"
    main.write_bytes(b"\0" * (2 * 1024 * 1024))
    mmproj = tmp_path / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"\0" * (1024 * 1024))

    assert downloaded_size_mb([str(main), str(mmproj)]) == 3.0


def test_downloaded_size_mb_without_files_or_with_unreadable_ones(tmp_path):
    assert downloaded_size_mb([]) is None
    assert downloaded_size_mb([str(tmp_path / "gone.gguf")]) is None


# --------------------------------------------------------------------------- #
# main(): the completion events name and size the model
# --------------------------------------------------------------------------- #
def test_download_event_reports_the_model_id_and_size(tmp_path, monkeypatch, stub_download, capsys):
    """The host learns the id and size on completion, instead of re-deriving them or
    running a listing container right after a multi-GB transfer. The id is the one
    the listing derives for the same file: path-qualified for an ad-hoc download.
    """
    import list_models

    base = tmp_path / "models"
    models_dir = base / "llamacpp"
    models_dir.mkdir(parents=True)

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    done = read_events(capsys)[-1]
    assert done["description"].startswith("Downloaded to:")
    assert done["model_id"] == "llamacpp:unsloth/Qwen3-0.6B-GGUF/Q3_K_S"
    assert done["size_mb"] == 0.0  # the stub writes a 1-byte file
    listed = list_models.find_llamacpp_models(str(base))
    assert [m["id"] for m in listed] == [done["model_id"]]


def test_download_event_reports_the_recorded_id_not_the_location(tmp_path, monkeypatch, stub_download, capsys):
    """A file landing where the catalog declares some entry is not thereby that
    entry: the identity comes from the download's own record, so a request the
    models-list variables do not match stays user-configured and path-named."""
    monkeypatch.setattr(
        hf_downloader, "catalog_gguf_declarations", lambda *a, **k: [GgufDeclaration("unsloth/Qwen3-0.6B-GGUF", None, "llamacpp:Qwen3-0.6B-Q3_K_S")]
    )
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert read_events(capsys)[-1]["model_id"] == "llamacpp:unsloth/Qwen3-0.6B-GGUF/Q3_K_S"


def test_already_installed_request_reports_the_same_identity(tmp_path, monkeypatch, stub_download, capsys):
    """Asking again for an installed model returns its id and size without a transfer."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))
    downloaded_event = read_events(capsys)[-1]

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    exists_event = read_events(capsys)[-1]
    assert exists_event["description"].startswith("Model exists:")
    assert stub_download == ["*Q3_K_S*.gguf"]  # the second run transferred nothing
    assert exists_event["model_id"] == downloaded_event["model_id"]
    assert exists_event["size_mb"] == downloaded_event["size_mb"]
    assert exists_event["artifacts"] == downloaded_event["artifacts"]


# --------------------------------------------------------------------------- #
# A defaulted quantization falls back; a requested one does not
# --------------------------------------------------------------------------- #
def _repo_holding(*paths):
    """Stub ``list_repo_matches`` with a repository publishing exactly *paths*."""

    def _list(_repo_id, patterns, ignore_pattern=None, **_kwargs):
        files = [_RepoFile(path) for path in paths]
        matched = [f for f in files if any(matches_pattern(f.path, p) for p in patterns)]
        if ignore_pattern:
            matched = [f for f in matched if not matches_pattern(f.path, ignore_pattern)]
        return matched

    return _list


def _unreachable_hub(*_args, **_kwargs):
    raise AssertionError("the Hub must not be consulted here")


def test_the_fallback_order_is_the_one_the_runners_want():
    """Pinned deliberately: the order decides what a bare repository downloads."""
    assert DEFAULT_QUANTIZATIONS == ("Q4_0", "Q8_0", "IQ4_NL", "Q4_K_M", "Q4_K_S")


def test_the_unoq_orders_are_the_ones_that_board_runs_well():
    """Pinned deliberately: they decide what a bare repository downloads there.

    Q8_0 first up to 1B and Q4_0 first above it; IQ4_NL is nobody's first choice on
    UnoQ, only the last resort for a repository that publishes nothing better. No K
    quant in either order — those are far slower there than the plain formats.
    """
    assert BOARD_QUANTIZATIONS["unoq"].small == ("Q8_0", "Q4_0", "IQ4_NL")
    assert BOARD_QUANTIZATIONS["unoq"].large == ("Q4_0", "Q8_0", "IQ4_NL")


@pytest.mark.parametrize(
    "repo_id, expected",
    [
        ("unsloth/SmolLM2-135M-Instruct-GGUF", 0.135),
        ("unsloth/Qwen3-0.6B-GGUF", 0.6),
        ("unsloth/gemma-3-1b-it-GGUF", 1.0),  # lowercase, as plenty of repositories write it
        ("unsloth/Qwen3.5-0.8B-GGUF", 0.8),  # the version is not a size: no unit after it
        ("google/gemma-4-E2B-it-qat-q4_0-gguf", 2.0),  # a MatFormer's effective size
        ("Qwen/Qwen2.5-7B-Instruct-1M-GGUF", 7.0),  # 1M is the context, and the smaller number
        ("TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF", 7.0),
        ("unsloth/Llama-3.2-3B-Instruct-GGUF", 3.0),
        ("someone/Llama-3-8B-4bit-GGUF", 8.0),  # "4bit" is a tag, not four billion
        ("microsoft/phi-4-mini-instruct-gguf", None),  # says nothing about its size
    ],
)
def test_parameter_count_b_reads_the_size_out_of_the_name(repo_id, expected):
    assert parameter_count_b(repo_id) == expected


@pytest.mark.parametrize("board", ["unoq", "UnoQ"])
def test_unoq_takes_q8_0_first_for_a_model_up_to_1b(monkeypatch, board):
    monkeypatch.setenv("BOARD_NAME", board)
    source = resolve_model_source("unsloth/SmolLM2-135M-Instruct-GGUF")
    assert source["quantization"] == "Q8_0"
    assert source["allow_pattern"] == "*Q8_0*.gguf"
    assert source["quantization_fallbacks"] == ["Q4_0", "IQ4_NL"]


def test_unoq_takes_q4_0_first_above_1b(monkeypatch):
    """The 8-bit download stops fitting up there, and Q4_0 is what the runner wants."""
    monkeypatch.setenv("BOARD_NAME", "unoq")
    source = resolve_model_source("unsloth/Qwen3-4B-GGUF")
    assert source["quantization"] == "Q4_0"
    assert source["quantization_fallbacks"] == ["Q8_0", "IQ4_NL"]


def test_1b_itself_is_small(monkeypatch):
    """The threshold includes its own size: a 1B model still gets Q8_0."""
    monkeypatch.setenv("BOARD_NAME", "unoq")
    assert default_quantizations("unsloth/gemma-3-1b-it-GGUF")[0] == "Q8_0"
    assert default_quantizations("unsloth/Llama-3.2-1.5B-GGUF")[0] == "Q4_0"


def test_a_repository_that_does_not_say_its_size_gets_the_larger_order(monkeypatch):
    """4 bits is the affordable guess: an 8-bit download of an unknown model may not fit."""
    monkeypatch.setenv("BOARD_NAME", "unoq")
    assert default_quantizations("microsoft/phi-4-mini-instruct-gguf") == BOARD_QUANTIZATIONS["unoq"].large


@pytest.mark.parametrize("board", ["", "ventunoq"])
def test_a_board_without_an_override_keeps_the_general_order(monkeypatch, board):
    monkeypatch.setenv("BOARD_NAME", board)
    assert default_quantizations("unsloth/SmolLM2-135M-Instruct-GGUF") == DEFAULT_QUANTIZATIONS
    assert default_quantizations("unsloth/Qwen3-4B-GGUF") == DEFAULT_QUANTIZATIONS


def test_a_requested_quantization_is_not_reordered_by_the_board(monkeypatch):
    """The override moves the default, never a choice the caller made."""
    monkeypatch.setenv("BOARD_NAME", "unoq")
    source = resolve_model_source("unsloth/SmolLM2-135M-Instruct-GGUF:Q4_0")
    assert source["quantization"] == "Q4_0"
    assert source["quantization_fallbacks"] == []


def test_a_bare_repository_carries_the_fallbacks_after_its_first_choice():
    source = resolve_model_source("unsloth/SmolLM2-135M-Instruct-GGUF")
    assert source["quantization"] == "Q4_0"
    assert source["allow_pattern"] == "*Q4_0*.gguf"
    assert source["quantization_fallbacks"] == ["Q8_0", "IQ4_NL", "Q4_K_M", "Q4_K_S"]


@pytest.mark.parametrize(
    "model_url",
    [
        "unsloth/Qwen3-0.6B-GGUF:Q4_0",  # the same quantization, but asked for
        "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q3_K_S",
        "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q4_0.gguf",
    ],
)
def test_a_requested_quantization_has_no_fallbacks(model_url):
    """Handing back a file the caller did not ask for is worse than failing."""
    assert resolve_model_source(model_url)["quantization_fallbacks"] == []


def test_narrow_to_published_keeps_the_first_choice_when_the_repo_has_it(monkeypatch, capsys):
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-Q8_0.gguf"))
    source = resolve_model_source("unsloth/Qwen3-0.6B-GGUF")

    narrow_to_published(source)
    assert source["quantization"] == "Q4_0"
    assert source["allow_pattern"] == "*Q4_0*.gguf"
    # Nothing to report: the caller is getting the quantization they were told about.
    assert read_events(capsys) == []


def test_narrow_to_published_takes_the_next_candidate_in_order(monkeypatch, capsys):
    """The SmolLM2 case: no Q4_0, but a Q8_0 and a Q4_K_M - Q8_0 comes first."""
    monkeypatch.setattr(
        hf_downloader,
        "list_repo_matches",
        _repo_holding("SmolLM2-135M-Instruct-Q8_0.gguf", "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
    )
    source = resolve_model_source("unsloth/SmolLM2-135M-Instruct-GGUF")

    narrow_to_published(source)
    assert source["quantization"] == "Q8_0"
    assert source["allow_pattern"] == "*Q8_0*.gguf"
    # The substitution is reported, and the fallbacks are spent: one answer from here on.
    assert "publishes no Q4_0 model, using Q8_0 instead" in read_events(capsys)[0]["description"]
    assert source["quantization_fallbacks"] == []


def test_narrow_to_published_prefers_q8_0_over_iq4_nl(monkeypatch):
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-Q8_0.gguf", "m-IQ4_NL.gguf", "m-Q4_K_S.gguf"))
    source = resolve_model_source("org/repo")
    narrow_to_published(source)
    assert source["quantization"] == "Q8_0"


def test_narrow_to_published_ignores_an_mmproj_only_match(monkeypatch):
    """A repo whose only Q8_0 file is the projector does not publish a Q8_0 model."""
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("mmproj-Q8_0.gguf", "m-Q4_K_M.gguf"))
    source = resolve_model_source("org/repo")
    narrow_to_published(source)
    assert source["quantization"] == "Q4_K_M"


def test_narrow_to_published_names_every_candidate_when_none_is_published(monkeypatch):
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-Q2_K.gguf", "m-F16.gguf"))
    with pytest.raises(FileNotFoundError) as excinfo:
        narrow_to_published(resolve_model_source("org/repo"))
    message = str(excinfo.value)
    assert "No file matching any of '*Q4_0*.gguf', '*Q8_0*.gguf', '*IQ4_NL*.gguf'" in message
    assert "Available GGUF files: m-F16.gguf, m-Q2_K.gguf" in message


def test_narrow_to_published_leaves_a_requested_quantization_alone(monkeypatch):
    """No fallbacks, no listing call: the pattern stands or the download fails on it."""
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)
    source = resolve_model_source("unsloth/Qwen3-0.6B-GGUF:Q3_K_S")
    narrow_to_published(source)
    assert source["allow_pattern"] == "*Q3_K_S*.gguf"


def test_narrow_to_installed_prefers_what_is_already_on_disk(tmp_path, monkeypatch, capsys):
    """A fallback fetched earlier stays the model: re-choosing it would re-download it."""
    _models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q8_0.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)
    source = resolve_model_source("unsloth/Qwen3-0.6B-GGUF")

    assert narrow_to_installed(source, str(repo)) == "Q8_0"
    assert source["allow_pattern"] == "*Q8_0*.gguf"
    assert "using the Q8_0 already installed" in read_events(capsys)[0]["description"]


def test_narrow_to_installed_keeps_the_first_choice_when_nothing_is_there(tmp_path):
    _models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q2_K.gguf")
    source = resolve_model_source("unsloth/Qwen3-0.6B-GGUF")

    assert narrow_to_installed(source, str(repo)) is None
    assert source["allow_pattern"] == "*Q4_0*.gguf"


def test_download_of_a_bare_repository_falls_back_to_what_it_publishes(tmp_path, monkeypatch, stub_download, capsys):
    models_dir, repo = _qwen_repo(tmp_path)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("Qwen3-0.6B-Q8_0.gguf"))

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))

    assert stub_download == ["*Q8_0*.gguf"]
    assert (repo / "Q8_0.gguf").is_file()
    assert not (repo / MARKER_NAME).exists()
    descriptions = [event["description"] for event in read_events(capsys)]
    assert any("publishes no Q4_0 model, using Q8_0 instead" in d for d in descriptions)


def test_download_of_a_bare_repository_fails_before_writing_anything(tmp_path, monkeypatch, stub_download, capsys):
    """Exhausted fallbacks are a wrong model URL, not a download that died halfway."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("Qwen3-0.6B-Q2_K.gguf"))

    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))

    assert stub_download == []
    # No directory, so no marker and no leftovers to discard on the next run.
    assert not (models_dir / "unsloth" / "Qwen3-0.6B-GGUF").exists()
    event = read_events(capsys)[-1]
    assert event["event"] == "error"
    assert event["code"] == "model_not_found"


def test_the_installed_fallback_is_not_downloaded_again(tmp_path, monkeypatch, stub_download, capsys):
    """The regression this ordering exists for: a Q4_0 published later must not re-fetch."""
    models_dir, _repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q8_0.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-Q8_0.gguf"))

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))

    assert stub_download == []
    descriptions = [event["description"] for event in read_events(capsys)]
    assert any(d.startswith("Model exists:") and "Qwen3-0.6B-Q8_0.gguf" in d for d in descriptions)


def test_check_finds_a_bare_repository_installed_as_a_fallback(tmp_path, monkeypatch, capsys):
    """--check reads the disk alone, so the fallback has to be recognised without the Hub."""
    models_dir, _repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q8_0.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)

    _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))

    assert read_events(capsys)[-1] == {"event": "info", "description": "Model exists: *Q8_0*.gguf", "downloading": False, "size_mb": 0.0}


def test_delete_removes_the_fallback_a_bare_repository_installed(tmp_path, monkeypatch):
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q8_0.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)

    _run_main(monkeypatch, "--delete", "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))

    assert not repo.exists()


def test_no_match_error_names_each_pattern_that_was_tried(monkeypatch):
    monkeypatch.setattr("hugging_face.hf_downloader.list_repo_matches", lambda *a, **k: [_RepoFile("m-Q2_K.gguf")])
    message = str(no_match_error("org/repo", ["*Q4_0*.gguf", "*Q8_0*.gguf"]))
    assert message.startswith("No file matching any of '*Q4_0*.gguf', '*Q8_0*.gguf' found in repository 'org/repo'.")


# --------------------------------------------------------------------------- #
# Quantizations the publisher spells in lowercase: matched on every platform
# --------------------------------------------------------------------------- #
MINERVA = "sapienzanlp/Minerva-7B-instruct-v1.0-GGUF"
MINERVA_FILES = (
    "minerva-7b-instruct-v1.0-f16.gguf",
    "minerva-7b-instruct-v1.0-f32.gguf",
    "minerva-7b-instruct-v1.0-q4_0.gguf",
    "minerva-7b-instruct-v1.0-q4_k_m.gguf",
    "minerva-7b-instruct-v1.0-q6_k.gguf",
    "minerva-7b-instruct-v1.0-q8_0.gguf",
)


def test_download_of_a_bare_repository_finds_a_lowercase_quantization(tmp_path, monkeypatch, stub_download, capsys):
    """The reported bug: on Linux "*Q4_0*.gguf" did not match "...-q4_0.gguf", and every fallback failed."""
    models_dir = tmp_path / "models" / "llamacpp"
    models_dir.mkdir(parents=True)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding(*MINERVA_FILES))

    _run_main(monkeypatch, "--model-url", MINERVA, "--output-dir", str(models_dir))

    assert stub_download == ["*Q4_0*.gguf"]
    assert not any(event["event"] == "error" for event in read_events(capsys))


@pytest.mark.parametrize(
    "key, expected",
    [
        (f"{MINERVA}:q4_k_m", "minerva-7b-instruct-v1.0-q4_k_m.gguf"),
        (f"{MINERVA}:Q4_K_M", "minerva-7b-instruct-v1.0-q4_k_m.gguf"),
        (f"{MINERVA}:Q8_0", "minerva-7b-instruct-v1.0-q8_0.gguf"),
    ],
)
def test_a_named_quantization_selects_the_file_whatever_its_case(key, expected):
    pattern = resolve_model_source(key)["allow_pattern"]
    assert [path for path in MINERVA_FILES if matches_pattern(path, pattern)] == [expected]


def test_a_lowercase_fallback_on_disk_is_checked_kept_and_deleted(tmp_path, monkeypatch, stub_download, capsys):
    """--check, a repeated download and --delete all read the disk with the same patterns."""
    models_dir, repo = _qwen_repo(tmp_path, "qwen3-0.6b-q8_0.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)

    _run_main(monkeypatch, "--check", "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))
    assert read_events(capsys)[-1]["description"] == "Model exists: *Q8_0*.gguf"

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))
    assert stub_download == []

    _run_main(monkeypatch, "--delete", "--model-url", "unsloth/Qwen3-0.6B-GGUF", "--output-dir", str(models_dir))
    assert not repo.exists()


# --------------------------------------------------------------------------- #
# The projector: named by key or URL next to either model syntax, F16 then BF16
# --------------------------------------------------------------------------- #
GEMMA = "unsloth/gemma-3-4b-it-GGUF"

# What that repository really publishes, projectors included.
GEMMA_FILES = (
    "gemma-3-4b-it-Q4_0.gguf",
    "gemma-3-4b-it-Q8_0.gguf",
    "mmproj-BF16.gguf",
    "mmproj-F16.gguf",
    "mmproj-F32.gguf",
)


def test_the_mmproj_fallback_order():
    """Pinned deliberately: the order decides which projector a multimodal model gets."""
    assert DEFAULT_MMPROJ_QUANTIZATIONS == ("F16", "BF16", "Q8_0")


def test_the_unoq_mmproj_order_puts_q8_0_first():
    """Pinned deliberately: its CPU has no half-precision arithmetic, where Q8_0 is several times faster."""
    assert BOARD_MMPROJ_QUANTIZATIONS["unoq"] == ("Q8_0", "F16", "BF16")


@pytest.mark.parametrize(
    ("board", "expected"),
    [
        ("unoq", ("Q8_0", "F16", "BF16")),
        ("UnoQ", ("Q8_0", "F16", "BF16")),
        ("ventunoq", DEFAULT_MMPROJ_QUANTIZATIONS),
        ("", DEFAULT_MMPROJ_QUANTIZATIONS),
    ],
)
def test_the_mmproj_order_follows_the_board(monkeypatch, board, expected):
    monkeypatch.setenv("BOARD_NAME", board)
    assert default_mmproj_quantizations() == expected


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("unsloth/gemma-3-4b-it-GGUF", ("unsloth/gemma-3-4b-it-GGUF", None)),
        ("unsloth/gemma-3-4b-it-GGUF:BF16", ("unsloth/gemma-3-4b-it-GGUF", "BF16")),
        ("llamacpp:unsloth/gemma-3-4b-it-GGUF:BF16", ("unsloth/gemma-3-4b-it-GGUF", "BF16")),
    ],
)
def test_parse_mmproj_key_reads_the_same_shapes_as_a_model_key(key, expected):
    assert parse_mmproj_key(key) == expected


@pytest.mark.parametrize("key", ["a:b:c:d", ":BF16", "unsloth/gemma-GGUF:", "../etc:BF16"])
def test_parse_mmproj_key_rejects_what_it_cannot_read(key):
    with pytest.raises(ValueError):
        parse_mmproj_key(key)


def test_a_bare_mmproj_key_defaults_to_f16_with_its_fallbacks_behind_it():
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", GEMMA)
    assert source["mmproj_quantization"] == "F16"
    assert source["mmproj_quantization_fallbacks"] == ["BF16", "Q8_0"]
    assert source["mmproj_allow_pattern"] == "*mmproj*F16*.gguf"


def test_a_bare_mmproj_key_defaults_to_the_order_of_the_board(monkeypatch):
    monkeypatch.setenv("BOARD_NAME", "unoq")
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", GEMMA)
    assert source["mmproj_quantization"] == "Q8_0"
    assert source["mmproj_quantization_fallbacks"] == ["F16", "BF16"]


def test_an_mmproj_key_naming_its_quantization_does_not_fall_back():
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", f"{GEMMA}:BF16")
    assert source["mmproj_quantization"] == "BF16"
    assert source["mmproj_quantization_fallbacks"] == []


def test_the_mmproj_url_is_honoured_next_to_a_model_key():
    """The reported gap: with a key, --model-mmproj-url used to be dropped in silence."""
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", f"https://huggingface.co/{GEMMA}/blob/main/mmproj-BF16.gguf")
    assert source["mmproj_url_filename"] == "mmproj-BF16.gguf"
    assert source["mmproj_url_revision"] == "main"
    assert source["mmproj_allow_pattern"] == "mmproj-BF16.gguf"


def test_an_mmproj_key_is_honoured_next_to_a_model_url():
    """The projector is its own variable: pinning the model does not have to pin it too."""
    source = resolve_model_source(f"https://huggingface.co/{GEMMA}/blob/main/gemma-3-4b-it-Q4_0.gguf", GEMMA)
    assert source["mmproj_quantization"] == "F16"
    assert source["mmproj_quantization_fallbacks"] == ["BF16", "Q8_0"]


def test_an_mmproj_from_another_repository_is_refused():
    with pytest.raises(ValueError, match="Both files must live in the same"):
        resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", "someone/else-GGUF:BF16")


def test_a_projector_named_twice_is_refused():
    """The key's fourth field and the mmproj variable would silently disagree."""
    with pytest.raises(ValueError, match="named twice"):
        resolve_model_source(f"llamacpp:{GEMMA}:Q4_0:F32", f"{GEMMA}:BF16")


@pytest.mark.parametrize(
    ("path", "quantization", "expected"),
    [
        ("mmproj-F16.gguf", "F16", True),
        ("mmproj-BF16.gguf", "F16", False),  # the substring collision the glob falls for
        ("mmproj-BF16.gguf", "BF16", True),
        ("mmproj-model-f16.gguf", "F16", True),  # ggml-org's spelling
        ("SmolLM2-135M-Instruct-Q4_K_M.gguf", "Q4_K_M", True),
        ("SmolLM2-135M-Instruct-Q4_K_M.gguf", "Q4_K_S", False),
    ],
)
def test_names_quantization_matches_whole_tokens_only(path, quantization, expected):
    assert names_quantization(path, quantization) is expected


def test_a_defaulted_projector_is_pinned_to_the_f16_file(monkeypatch):
    """The glob would fetch mmproj-BF16.gguf too, so the resolved file is pinned by name."""
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding(*GEMMA_FILES))
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", GEMMA)

    narrow_to_published(source)

    assert source["mmproj_allow_pattern"] == "mmproj-F16.gguf"
    assert source["mmproj_quantization_fallbacks"] == []


def test_a_requested_projector_is_pinned_too(monkeypatch):
    """Same collision, same fix: asking for F16 must not bring BF16 along."""
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding(*GEMMA_FILES))
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0:F16")

    narrow_to_published(source)

    assert source["mmproj_allow_pattern"] == "mmproj-F16.gguf"


def test_the_projector_falls_back_to_bf16(monkeypatch, capsys):
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-Q4_0.gguf", "mmproj-BF16.gguf"))
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", GEMMA)

    narrow_to_published(source)

    assert source["mmproj_allow_pattern"] == "mmproj-BF16.gguf"
    assert "publishes no F16 mmproj, using BF16 instead" in read_events(capsys)[0]["description"]


def test_the_projector_matches_the_lowercase_spelling(monkeypatch):
    """ggml-org publishes mmproj-model-f16.gguf; a case-sensitive glob would miss it."""
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-Q4_0.gguf", "mmproj-model-f16.gguf"))
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", GEMMA)

    narrow_to_published(source)

    assert source["mmproj_quantization"] == "F16"
    assert source["mmproj_allow_pattern"] == "mmproj-model-f16.gguf"


def test_a_repository_with_no_projector_at_all_says_so(monkeypatch):
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-Q4_0.gguf"))
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", GEMMA)

    with pytest.raises(FileNotFoundError) as excinfo:
        narrow_to_published(source)
    assert str(excinfo.value).startswith("The selected model does not provide multimedia capabilities")
    # Not the list of model files: none of them is a projector.
    assert "m-Q4_0.gguf" not in str(excinfo.value)
    # A code of its own: the repository does have a GGUF model, so it is not no_compatible_file.
    assert excinfo.value.code == "no_multimodal_projector"


def test_an_installed_projector_settles_a_defaulted_one(tmp_path, monkeypatch, capsys):
    _models_dir, repo = _qwen_repo(tmp_path, "mmproj-BF16.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)
    source = resolve_model_source("llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0", "unsloth/Qwen3-0.6B-GGUF")

    assert narrow_to_installed(source, str(repo), mmproj=True) == "BF16"
    assert source["mmproj_allow_pattern"] == "mmproj-BF16.gguf"
    assert "using the BF16 already installed" in read_events(capsys)[0]["description"]


def test_download_fetches_the_model_and_its_defaulted_projector(tmp_path, monkeypatch, stub_download, capsys):
    models_dir, repo = _qwen_repo(tmp_path)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("Qwen3-0.6B-Q4_0.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf"))

    _run_main(
        monkeypatch,
        "--model-url",
        "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0",
        "--model-mmproj-url",
        "unsloth/Qwen3-0.6B-GGUF",
        "--output-dir",
        str(models_dir),
    )

    # The projector is fetched by its exact name, so the BF16 next to it stays put.
    assert stub_download == ["*Q4_0*.gguf", "mmproj-F16.gguf"]
    assert (repo / "mmproj-F16.gguf").is_file()
    assert not (repo / "mmproj-BF16.gguf").exists()
    descriptions = [event["description"] for event in read_events(capsys)]
    assert any("No mmproj quantization given" in d and "defaulting to F16" in d for d in descriptions)


def test_the_marker_of_a_multimodal_download_names_both_files(tmp_path, monkeypatch):
    models_dir, repo = _qwen_repo(tmp_path)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("Qwen3-0.6B-Q4_0.gguf", "mmproj-F16.gguf"))
    seen: list[dict] = []
    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *a, **k: None)
    monkeypatch.setattr(
        hf_downloader,
        "download_matched_files",
        lambda *args, **kwargs: seen.append(read_marker(str(repo / MARKER_NAME))),
    )

    _run_main(
        monkeypatch,
        "--model-url",
        "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0",
        "--model-mmproj-url",
        "unsloth/Qwen3-0.6B-GGUF",
        "--output-dir",
        str(models_dir),
    )

    assert seen[0]["file_patterns"] == ["*Q4_0*.gguf", "mmproj-F16.gguf"]


def test_a_multimodal_download_reports_one_progress_for_both_files(tmp_path, monkeypatch, capsys):
    """The reported bug: the progress ran to 100% on the GGUF, then again on the projector."""
    models_dir, _repo = _qwen_repo(tmp_path)
    sizes = {"Qwen3-0.6B-Q4_0.gguf": 300, "mmproj-F16.gguf": 100}

    def _listing(_repo_id, patterns, ignore_pattern=None, **_kwargs):
        matched = [_SizedRepoFile(path, size) for path, size in sizes.items() if any(matches_pattern(path, p) for p in patterns)]
        return [f for f in matched if not (ignore_pattern and matches_pattern(f.path, ignore_pattern))]

    def _download(repo_id, allow_pattern, output_dir, _tqdm_class, ignore_pattern=None, verbose=False):
        for f in _listing(repo_id, [allow_pattern], ignore_pattern):
            _fetch(f"{f.path}: reconstructing file", f.size)
            Path(output_dir, f.path).write_bytes(b"\0")

    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _listing)
    monkeypatch.setattr(hf_downloader, "download_matched_files", _download)
    monkeypatch.setattr(JsonProgress, "EMIT_INTERVAL", 0)

    _run_main(
        monkeypatch,
        "--model-url",
        "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0",
        "--model-mmproj-url",
        "unsloth/Qwen3-0.6B-GGUF",
        "--output-dir",
        str(models_dir),
    )

    progress = [e for e in read_events(capsys) if "percentage" in e]
    percentages = [float(e["percentage"].rstrip("%")) for e in progress]
    assert percentages == sorted(percentages), "the progress went backwards"
    assert [e["event"] for e in progress].count("complete") == 1
    assert progress[-1] == {**progress[-1], "event": "complete", "current": 400, "total": 400}


def test_delete_takes_only_the_projector_that_was_asked_for(tmp_path, monkeypatch):
    """'*mmproj*F16*.gguf' also matches mmproj-BF16.gguf, which delete must not remove."""
    models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", "mmproj-F16.gguf", "mmproj-BF16.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)

    _run_main(
        monkeypatch,
        "--delete",
        "--model-url",
        "llamacpp:unsloth/Qwen3-0.6B-GGUF:Q4_0:F16",
        "--output-dir",
        str(models_dir),
    )

    assert not (repo / "Qwen3-0.6B-Q4_0.gguf").exists()
    assert not (repo / "mmproj-F16.gguf").exists()
    assert (repo / "mmproj-BF16.gguf").is_file()


# --------------------------------------------------------------------------- #
# A model declared multimodal finds its own projector
#
# "auto" in the projector's variable names no projector: the downloader looks for one
# in the model's repository, in the board's preference order, then takes the only one
# there is. A projector the model key names wins, and a repository without one is an error.
# --------------------------------------------------------------------------- #
def test_a_model_declared_multimodal_asks_for_the_defaulted_projector():
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", "auto")
    assert source["mmproj_quantization"] == "F16"
    assert source["mmproj_quantization_fallbacks"] == ["BF16", "Q8_0"]
    assert source_patterns(source) == ["*Q4_0*.gguf", "*mmproj*F16*.gguf"]


def test_a_model_not_declared_multimodal_asks_for_no_projector():
    assert resolve_model_source(f"llamacpp:{GEMMA}:Q4_0")["mmproj_allow_pattern"] is None


@pytest.mark.parametrize("spelling", ["AUTO", " Auto "])
def test_auto_is_read_whatever_its_case(spelling):
    assert resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", spelling) == resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", "auto")


def test_a_model_declared_multimodal_on_unoq_asks_for_q8_0_first(monkeypatch):
    monkeypatch.setenv("BOARD_NAME", "unoq")
    source = resolve_model_source(f"https://huggingface.co/{GEMMA}/blob/main/gemma-3-4b-it-Q4_0.gguf", "auto")
    assert source["mmproj_quantization"] == "Q8_0"
    assert source["mmproj_quantization_fallbacks"] == ["F16", "BF16"]


@pytest.mark.parametrize("key", [f"llamacpp:{GEMMA}:Q4_0:F32", f"{GEMMA}:Q4_0:F32"])
def test_the_projector_named_in_the_key_wins_over_auto(key):
    """A host can send "auto" for every multimodal model: it is not a second name for the projector."""
    source = resolve_model_source(key, "auto")
    assert source["mmproj_quantization"] == "F32"
    assert source["mmproj_quantization_fallbacks"] == []
    assert source["mmproj_allow_pattern"] == "*mmproj*F32*.gguf"


def test_a_projector_naming_no_quantization_is_found_when_it_is_the_only_one(monkeypatch, capsys):
    """Google's repositories publish one projector, with no quantization in its name."""
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding(GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE))
    source = resolve_model_source(GEMMA_TEXT_URL, "auto")

    narrow_to_published(source)

    assert source["mmproj_allow_pattern"] == GEMMA_MMPROJ_FILE
    assert source["mmproj_quantization_fallbacks"] == []
    assert f"publishes one mmproj, using {GEMMA_MMPROJ_FILE}" in read_events(capsys)[0]["description"]


def test_the_board_order_chooses_among_the_projectors_a_repository_publishes(monkeypatch):
    monkeypatch.setenv("BOARD_NAME", "unoq")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-Q8_0.gguf", "mmproj-m-f16.gguf", "mmproj-m-Q8_0.gguf"))
    source = resolve_model_source("org/m-GGUF:Q8_0", "auto")

    narrow_to_published(source)

    assert source["mmproj_allow_pattern"] == "mmproj-m-Q8_0.gguf"


def test_several_projectors_with_no_candidate_among_them_are_not_guessed_between(monkeypatch):
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("m-Q4_0.gguf", "mmproj-F32.gguf", "mmproj-Q4_K_M.gguf"))
    source = resolve_model_source("org/m-GGUF:Q4_0", "auto")

    with pytest.raises(FileNotFoundError) as excinfo:
        narrow_to_published(source)
    assert "several multimodal projectors, none of them F16, BF16, Q8_0: mmproj-F32.gguf, mmproj-Q4_K_M.gguf" in str(excinfo.value)
    assert "org/m-GGUF:<quantization>:<mmproj_quantization>" in str(excinfo.value)
    assert excinfo.value.code == "model_not_found"


def test_an_installed_projector_naming_no_quantization_settles_the_declaration(tmp_path, monkeypatch, capsys):
    """Offline parity: --check and --delete must find on disk what the Hub settled on."""
    _models_dir, repo = _qwen_repo(tmp_path, "Qwen3-0.6B-Q4_0.gguf", "Qwen3-0.6B-mmproj.gguf")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)
    source = resolve_model_source("unsloth/Qwen3-0.6B-GGUF:Q4_0", "auto")

    assert narrow_to_installed(source, str(repo), mmproj=True) == "Qwen3-0.6B-mmproj.gguf"
    assert source["mmproj_allow_pattern"] == "Qwen3-0.6B-mmproj.gguf"
    assert source["mmproj_quantization_fallbacks"] == []
    assert "using the Qwen3-0.6B-mmproj.gguf already installed" in read_events(capsys)[0]["description"]


def test_two_installed_projectors_with_no_candidate_among_them_settle_nothing(tmp_path):
    _models_dir, repo = _qwen_repo(tmp_path, "mmproj-F32.gguf", "mmproj-Q4_K_M.gguf")
    source = resolve_model_source("unsloth/Qwen3-0.6B-GGUF:Q4_0", "auto")

    assert narrow_to_installed(source, str(repo), mmproj=True) is None
    assert source["mmproj_quantization"] == "F16"


@pytest.fixture
def stub_gemma_hub(monkeypatch):
    """Stub the Hub out for a pinned model and a looked-up projector; record what each call fetched."""
    fetched: list[tuple[str, str]] = []

    def _hub_download(*, repo_id, filename, local_dir, revision=None, tqdm_class=None):
        fetched.append(("url", filename))
        Path(local_dir, filename).write_bytes(b"\0")

    def _download(_repo_id, allow_pattern, output_dir, _tqdm_class, ignore_pattern=None, verbose=False):
        fetched.append(("pattern", allow_pattern))
        Path(output_dir, allow_pattern).write_bytes(b"\0")

    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "hf_hub_download", _hub_download)
    monkeypatch.setattr(hf_downloader, "download_matched_files", _download)
    monkeypatch.setattr(hf_downloader, "expected_size_bytes", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding(GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE))
    return fetched


def _declared_multimodal(monkeypatch, models_dir, *action):
    """Run an action the way the handler scripts do for a model declared multimodal."""
    monkeypatch.setenv("model_url", GEMMA_TEXT_URL)
    monkeypatch.setenv("model_mmproj_url", "auto")
    _run_main(monkeypatch, *action, "--model-url", GEMMA_TEXT_URL, "--model-mmproj-url", "auto", "--output-dir", str(models_dir))


def test_a_pinned_model_declared_multimodal_downloads_its_file_then_the_projector(tmp_path, monkeypatch, stub_gemma_hub, capsys):
    """The model keeps the commit its URL pins; the projector is the one the repository publishes."""
    models_dir = tmp_path / "models"

    _declared_multimodal(monkeypatch, models_dir)

    assert stub_gemma_hub == [("url", GEMMA_TEXT_FILE), ("pattern", GEMMA_MMPROJ_FILE)]
    repo = models_dir / GEMMA_REPO
    record = metadata_records(read_metadata(str(repo)))[0]
    assert record["files"] == sorted([GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE])
    # No catalog here, so the model is named after its files: the multimodal model of its GGUF.
    assert record["model_id"] == f"llamacpp:{GEMMA_REPO}/{GEMMA_TEXT_FILE.removesuffix('.gguf')}-multimodal"
    # What a later check, delete or re-download is run with: still "auto", not the file found.
    assert record["inputs"]["model_mmproj_url"] == "auto"
    assert read_events(capsys)[-1]["model_id"] == record["model_id"]


def test_a_model_declared_multimodal_is_checked_and_deleted_offline(tmp_path, monkeypatch, stub_gemma_hub, capsys):
    models_dir = tmp_path / "models"
    _declared_multimodal(monkeypatch, models_dir)
    repo = models_dir / GEMMA_REPO
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)
    capsys.readouterr()

    _declared_multimodal(monkeypatch, models_dir, "--check")
    assert read_events(capsys)[-1]["description"].startswith("Model exists:")

    _declared_multimodal(monkeypatch, models_dir, "--delete")
    assert not (repo / GEMMA_TEXT_FILE).exists()
    assert not (repo / GEMMA_MMPROJ_FILE).exists()


def test_a_model_declared_multimodal_is_not_installed_by_its_text_model(tmp_path, monkeypatch, capsys):
    models_dir = tmp_path / "models"
    repo = models_dir / GEMMA_REPO
    repo.mkdir(parents=True)
    (repo / GEMMA_TEXT_FILE).write_bytes(b"\0")
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _unreachable_hub)

    with pytest.raises(SystemExit):
        _declared_multimodal(monkeypatch, models_dir, "--check")
    assert read_events(capsys)[-1]["event"] == "error"


def test_a_model_declared_multimodal_fetches_only_the_projector_over_its_text_model(tmp_path, monkeypatch, stub_gemma_hub):
    models_dir = tmp_path / "models"
    monkeypatch.setenv("model_url", GEMMA_TEXT_URL)
    _run_main(monkeypatch, "--model-url", GEMMA_TEXT_URL, "--output-dir", str(models_dir))

    _declared_multimodal(monkeypatch, models_dir)

    assert stub_gemma_hub == [("url", GEMMA_TEXT_FILE), ("pattern", GEMMA_MMPROJ_FILE)]
    records = metadata_records(read_metadata(str(models_dir / GEMMA_REPO)))
    assert [sorted(r["files"]) for r in records] == [[GEMMA_TEXT_FILE], sorted([GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE])]


def test_a_model_declared_multimodal_fails_before_writing_when_there_is_no_projector(tmp_path, monkeypatch, stub_gemma_hub, capsys):
    """Never installed as its text model alone: the projector is what the caller asked for."""
    models_dir = tmp_path / "models"
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding(GEMMA_TEXT_FILE))

    with pytest.raises(SystemExit):
        _declared_multimodal(monkeypatch, models_dir)

    assert stub_gemma_hub == []
    assert not (models_dir / GEMMA_REPO).exists()
    error = read_events(capsys)[-1]
    assert error["event"] == "error"
    assert error["code"] == "no_multimodal_projector"
    assert error["description"].startswith("The selected model does not provide multimedia capabilities")


def test_the_info_of_a_model_declared_multimodal_reports_a_missing_projector(tmp_path, monkeypatch, capsys):
    """--info settles the projector too, so it fails with the code the download would."""
    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding(GEMMA_TEXT_FILE))

    with pytest.raises(SystemExit):
        _declared_multimodal(monkeypatch, tmp_path / "models", "--info")

    error = read_events(capsys)[-1]
    assert error["event"] == "error"
    assert error["code"] == "no_multimodal_projector"
    assert error["description"].startswith("The selected model does not provide multimedia capabilities")


def test_the_size_of_a_model_declared_multimodal_counts_its_projector(tmp_path, monkeypatch, capsys):
    """The host checks the free space against this size before it downloads anything."""
    sizes = {GEMMA_TEXT_FILE: 300, GEMMA_MMPROJ_FILE: 100}

    def _listing(_repo_id, patterns, ignore_pattern=None, **_kwargs):
        return [_SizedRepoFile(path, size) for path, size in sizes.items() if any(matches_pattern(path, p) for p in patterns)]

    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _listing)

    _declared_multimodal(monkeypatch, tmp_path / "models", "--info")

    stat = read_events(capsys)[-1]
    assert stat["event"] == "stat"
    assert stat["size_bytes"] == 400
    assert [f["file"] for f in stat["files"]] == [GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE]


@pytest.fixture
def count_gemma_listings(monkeypatch):
    """Stub the Hub with the Gemma repository; return the log of its listing requests."""
    listings: list[str] = []

    class _CountingHfApi:
        def list_repo_tree(self, *, repo_id, **_kwargs):
            listings.append(repo_id)
            return [RepoFile(path=path, size=1, oid="0") for path in (GEMMA_TEXT_FILE, GEMMA_MMPROJ_FILE)]

    def _hub_download(*, repo_id, filename, local_dir, revision=None, tqdm_class=None):
        Path(local_dir, filename).write_bytes(b"\0")

    monkeypatch.setattr(hf_downloader, "HfApi", _CountingHfApi)
    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "hf_hub_download", _hub_download)
    return listings


@pytest.mark.parametrize("action", [["--info"], []], ids=["info", "download"])
def test_a_run_lists_the_repository_once(tmp_path, monkeypatch, count_gemma_listings, action):
    """Settling the projector, sizing the request and fetching it read one listing."""
    _declared_multimodal(monkeypatch, tmp_path / "models", *action)

    assert count_gemma_listings == [GEMMA_REPO]


def test_the_size_leaves_out_a_projector_only_the_model_pattern_matches(tmp_path, monkeypatch, capsys):
    """Seen on ggml-org's repositories: a Q8_0 model next to both an f16 and a Q8_0 projector."""
    sizes = {"m-Q8_0.gguf": 300, "mmproj-m-Q8_0.gguf": 50, "mmproj-m-f16.gguf": 100}

    def _listing(_repo_id, patterns, ignore_pattern=None, **_kwargs):
        return [_SizedRepoFile(path, size) for path, size in sizes.items() if any(matches_pattern(path, p) for p in patterns)]

    monkeypatch.setattr(hf_downloader, "validate_hub_source", lambda *args, **kwargs: None)
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _listing)

    _run_main(monkeypatch, "--info", "--model-url", "org/m-GGUF:Q8_0", "--model-mmproj-url", "auto", "--output-dir", str(tmp_path / "models"))

    stat = read_events(capsys)[-1]
    assert [f["file"] for f in stat["files"]] == ["m-Q8_0.gguf", "mmproj-m-f16.gguf"]
    assert stat["size_bytes"] == 400
    assert hf_downloader.expected_size_bytes("org/m-GGUF", ["*Q8_0*.gguf", "mmproj-m-f16.gguf"]) == 400


HF_HANDLER_SCRIPTS = ["hf_model_downloader.sh", "hf_model_info.sh", "hf_model_checker.sh", "hf_model_remover.sh"]


@pytest.mark.skipif(sys.platform == "win32", reason="the handler scripts run in the Linux container")
@pytest.mark.parametrize("script", HF_HANDLER_SCRIPTS)
def test_a_model_declared_multimodal_reaches_every_action(tmp_path, script):
    """Check, info, download and delete run with the same variables, and must agree on the files."""
    args = _run_hf_script(tmp_path, script, model_mmproj_url="auto")

    assert args[args.index("--model-mmproj-url") + 1] == "auto"


# --------------------------------------------------------------------------- #
# The address of a repository is the key for that repository
# --------------------------------------------------------------------------- #
SMOLLM = "unsloth/SmolLM2-135M-Instruct-GGUF"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (f"https://huggingface.co/{SMOLLM}", SMOLLM),
        (f"https://huggingface.co/{SMOLLM}/", SMOLLM),  # trailing slash, as the browser shows it
        (f"https://huggingface.co/{SMOLLM}?library=llama-cpp", SMOLLM),  # the Hub's own query strings
        ("https://huggingface.co/bert-base-uncased", "bert-base-uncased"),  # canonical repository
        ("http://huggingface.co/unsloth/Qwen3-0.6B-GGUF", "unsloth/Qwen3-0.6B-GGUF"),
    ],
)
def test_repo_url_as_key_reads_a_repository_address(url, expected):
    assert repo_url_as_key(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        f"https://huggingface.co/{SMOLLM}/blob/main/SmolLM2-135M-Instruct-Q8_0.gguf",  # a file
        f"https://huggingface.co/{SMOLLM}/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf",
        f"https://huggingface.co/{SMOLLM}/tree/main",  # a revision to browse, which a key cannot carry
        f"https://huggingface.co/{SMOLLM}/tree/main/subdir",
        "https://huggingface.co/datasets/squad",  # not a model repository
        "https://example.com/unsloth/SmolLM2-GGUF",  # not the Hub
        "ftp://huggingface.co/unsloth/SmolLM2-GGUF",
    ],
)
def test_repo_url_as_key_leaves_everything_else_to_parse_hf_url(url):
    assert repo_url_as_key(url) is None


def test_a_repository_url_resolves_exactly_like_the_bare_key():
    from_url = resolve_model_source(f"https://huggingface.co/{SMOLLM}")
    from_key = resolve_model_source(SMOLLM)
    assert from_url == from_key


def test_a_repository_url_is_a_defaulted_quantization():
    """The scheme's own colon must not read as "the caller named a quantization"."""
    source = resolve_model_source(f"https://huggingface.co/{SMOLLM}")
    assert source["quantization_defaulted"] is True
    assert source["quantization"] == "Q4_0"
    assert source["quantization_fallbacks"] == ["Q8_0", "IQ4_NL", "Q4_K_M", "Q4_K_S"]
    # Downloaded from the tip of the default branch, not pinned like a file URL.
    assert source["url_filename"] is None
    assert source["url_revision"] is None


def test_a_repository_url_still_has_its_repo_id_validated():
    """What comes back is a key, so the path check every key gets applies to it too."""
    with pytest.raises(ValueError):
        resolve_model_source("https://huggingface.co/../etc")


def test_a_subtree_url_is_refused_and_says_what_is_accepted():
    with pytest.raises(ValueError) as excinfo:
        resolve_model_source(f"https://huggingface.co/{SMOLLM}/tree/main")
    message = str(excinfo.value)
    assert "does not name a repository, a revision and a file" in message
    assert "https://huggingface.co/<owner>/<repo> for the repository itself" in message


def test_a_repository_url_names_the_projector_too():
    source = resolve_model_source(f"llamacpp:{GEMMA}:Q4_0", f"https://huggingface.co/{GEMMA}")
    assert source["mmproj_quantization"] == "F16"
    assert source["mmproj_quantization_fallbacks"] == ["BF16", "Q8_0"]
    assert source["mmproj_url_filename"] is None


def test_downloading_a_repository_url_falls_back_like_the_key(tmp_path, monkeypatch, stub_download, capsys):
    """The SmolLM2 case as it arrives from a browser: no Q4_0 in the repo, so Q8_0."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr(hf_downloader, "list_repo_matches", _repo_holding("SmolLM2-135M-Instruct-Q8_0.gguf"))

    _run_main(monkeypatch, "--model-url", f"https://huggingface.co/{SMOLLM}", "--output-dir", str(models_dir))

    assert stub_download == ["*Q8_0*.gguf"]
    assert (models_dir / SMOLLM / "Q8_0.gguf").is_file()
    descriptions = [event["description"] for event in read_events(capsys)]
    assert any("publishes no Q4_0 model, using Q8_0 instead" in d for d in descriptions)


# --------------------------------------------------------------------------- #
# expected_size_bytes: the size an ad-hoc download is listed with before it lands
# --------------------------------------------------------------------------- #
class _SizedRepoFile(_RepoFile):
    def __init__(self, path, size):
        super().__init__(path)
        self.size = size


def test_expected_size_bytes_sums_the_matched_files(monkeypatch):
    files = [_SizedRepoFile("m-Q4_0.gguf", 3 * 1024 * 1024), _SizedRepoFile("mmproj-F16.gguf", 1024 * 1024)]
    monkeypatch.setattr(hf_downloader, "list_repo_matches", lambda *a, **k: files)
    assert hf_downloader.expected_size_bytes("org/m-GGUF", ["*Q4_0*.gguf", "*mmproj*F16*.gguf"]) == 4 * 1024 * 1024


@pytest.mark.parametrize("listing", [[], [_SizedRepoFile("m.gguf", None)]])
def test_expected_size_bytes_unknown_without_sizes(monkeypatch, listing):
    monkeypatch.setattr(hf_downloader, "list_repo_matches", lambda *a, **k: listing)
    assert hf_downloader.expected_size_bytes("org/m-GGUF", ["*.gguf"]) is None


def test_expected_size_bytes_never_fails_the_download(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(hf_downloader, "list_repo_matches", _boom)
    assert hf_downloader.expected_size_bytes("org/m-GGUF", ["*.gguf"]) is None


def test_download_marker_carries_the_expected_size(tmp_path, monkeypatch, stub_download):
    models_dir, repo = _qwen_repo(tmp_path)
    monkeypatch.setattr(hf_downloader, "expected_size_bytes", lambda *a, **k: int(380.5 * 1024 * 1024))
    seen: list[dict] = []
    monkeypatch.setattr(
        hf_downloader,
        "download_matched_files",
        lambda *args, **kwargs: seen.append(read_marker(str(repo / MARKER_NAME))),
    )

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(models_dir))

    assert seen[0]["size_mb"] == 380.5


# --------------------------------------------------------------------------- #
# main(): the materialized listing follows the download and the delete
# --------------------------------------------------------------------------- #
@pytest.fixture
def listing_root(tmp_path, monkeypatch):
    """A models root and catalog the listing refreshes run against; returns the file."""
    import list_models

    base = tmp_path / "models"
    (base / "llamacpp").mkdir(parents=True)
    catalog = tmp_path / "models-list.yaml"
    catalog.write_text("models: []\n")
    monkeypatch.setattr(list_models, "MODELS_ROOT_DIR", str(base))
    monkeypatch.setattr(list_models, "MODELS_LIST_PATH", str(catalog))
    return base / list_models.LISTING_NAME


def _listed(listing):
    return {m["id"]: m for m in yaml.safe_load(listing.read_text())["models"]}


def test_download_materializes_the_listing_when_it_starts_and_when_it_ends(monkeypatch, stub_download, listing_root, exit_refreshes):
    model_id = "llamacpp:unsloth/Qwen3-0.6B-GGUF/Q3_K_S"
    during: list[dict] = []
    download = hf_downloader.download_matched_files

    def _download(*args, **kwargs):
        during.append(_listed(listing_root))
        download(*args, **kwargs)

    monkeypatch.setattr(hf_downloader, "download_matched_files", _download)

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(listing_root.parent / "llamacpp"))

    # Named from the marker while in flight (an id of its own, as the live listing gives it)
    assert [m["downloading"] for m in during[0].values()] == [True]
    # The end state is written at exit, after the marker is cleared.
    for refresh in exit_refreshes:
        refresh()
    assert _listed(listing_root)[model_id]["installed"] is True
    assert _listed(listing_root)[model_id]["downloading"] is False


def test_failed_download_is_dropped_from_the_listing_at_exit(monkeypatch, stub_download, listing_root, exit_refreshes):
    def _boom(*_args, **_kwargs):
        raise OSError("connection reset")

    monkeypatch.setattr(hf_downloader, "download_matched_files", _boom)
    with pytest.raises(OSError):
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(listing_root.parent / "llamacpp"))

    for refresh in exit_refreshes:
        refresh()
    assert _listed(listing_root) == {}


def test_delete_materializes_the_listing_at_exit(monkeypatch, stub_download, listing_root, exit_refreshes):
    import list_models

    models_dir = str(listing_root.parent / "llamacpp")
    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", models_dir)
    exit_refreshes[0]()
    assert _listed(listing_root)
    exit_refreshes.clear()
    monkeypatch.setattr(list_models, "_REFRESH_AT_EXIT", False)

    _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", models_dir, "--delete")

    assert len(exit_refreshes) == 1
    exit_refreshes[0]()
    assert _listed(listing_root) == {}


def test_check_and_info_leave_the_listing_alone(monkeypatch, stub_download, listing_root, exit_refreshes):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--model-url", "unsloth/Qwen3-0.6B-GGUF:Q3_K_S", "--output-dir", str(listing_root.parent / "llamacpp"), "--check")
    assert exit_refreshes == []
    assert not listing_root.exists()


# --------------------------------------------------------------------------- #
# main(): every error a user can act on carries a code
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "model_url",
    [
        "https://huggingface.co/org/repo/blob/main/README.md",
        "../../etc:Q4_0",
        "a:b:c:d:e",
    ],
)
def test_a_model_url_that_does_not_parse_is_an_invalid_model_url(tmp_path, monkeypatch, capsys, model_url):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--model-url", model_url, "--output-dir", str(tmp_path))

    assert read_events(capsys)[-1]["code"] == "invalid_model_url"


def test_a_hub_rejection_reaches_the_host_with_its_code(tmp_path, monkeypatch, capsys):
    fake_hub(monkeypatch, error=_hub_error(GatedRepoError))

    with pytest.raises(SystemExit):
        _run_main(monkeypatch, "--info", "--model-url", GEMMA_URL, "--output-dir", str(tmp_path))

    event = read_events(capsys)[-1]
    assert event["event"] == "error"
    assert event["code"] == "model_private_or_gated"
    assert "is gated" in event["description"]
