# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Unit tests for ``common/safe_write.py``."""

import errno
import os

import pytest

from common.safe_write import safe_write


def write_text(path, text):
    with safe_write(path) as f:
        f.write(text)


def _names(directory):
    return sorted(p.name for p in directory.iterdir())


def test_nothing_is_written_when_the_block_raises(tmp_path):
    target = tmp_path / "models.ini"
    target.write_text("[a]\n")

    with pytest.raises(ValueError), safe_write(target) as f:
        f.write("[b]\n")
        raise ValueError

    assert target.read_text() == "[a]\n"
    assert _names(tmp_path) == ["models.ini"]


def test_write_text_replaces_the_content_and_leaves_no_temporary_file(tmp_path):
    target = tmp_path / "models.ini"

    write_text(str(target), "[a]\n")
    write_text(str(target), "[a]\n[b]\nmodel = /models/b.gguf\n")

    assert target.read_text() == "[a]\n[b]\nmodel = /models/b.gguf\n"
    assert _names(tmp_path) == ["models.ini"]


def _owned_bytes(path):
    """Return the disk space allocated to *path*."""
    return os.stat(path).st_blocks * 512


def test_a_text_that_fits_is_written_in_place_on_a_full_disk(tmp_path, full_disk):
    """A shorter text and a slightly longer one both fit in the allocated space."""
    target = tmp_path / "models.ini"
    target.write_text("[a]\n[b]\n")
    assert _owned_bytes(target) > len("[a]\n[b]\n[c]\n")

    write_text(str(target), "[b]\n")
    assert target.read_text() == "[b]\n"

    write_text(str(target), "[a]\n[b]\n[c]\n")
    assert target.read_text() == "[a]\n[b]\n[c]\n"
    assert _names(tmp_path) == ["models.ini"]


def test_a_text_past_the_blocks_of_the_file_is_refused_on_a_full_disk(tmp_path, full_disk):
    target = tmp_path / "models.ini"
    target.write_text("[a]\n")

    with pytest.raises(OSError) as error:
        write_text(str(target), "#" * (_owned_bytes(target) + 1))

    assert error.value.errno == errno.ENOSPC
    assert target.read_text() == "[a]\n"
    assert _names(tmp_path) == ["models.ini"]


def test_an_empty_file_owns_no_block_to_write_in(tmp_path, full_disk):
    target = tmp_path / "models.ini"
    target.write_text("")

    with pytest.raises(OSError):
        write_text(str(target), "[a]\n")

    assert target.read_text() == ""


def test_a_new_file_is_refused_on_a_full_disk(tmp_path, full_disk):
    with pytest.raises(OSError) as error:
        write_text(str(tmp_path / "models.ini"), "[a]\n")

    assert error.value.errno == errno.ENOSPC
    assert _names(tmp_path) == []


def test_only_a_full_disk_is_answered_by_writing_in_place(tmp_path, monkeypatch):
    """Errors other than ENOSPC are raised without trying the in-place write."""
    target = tmp_path / "models.ini"
    target.write_text("[a]\n[b]\n")

    def _denied(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "replace", _denied)

    with pytest.raises(PermissionError):
        write_text(str(target), "[b]\n")

    assert target.read_text() == "[a]\n[b]\n"
    assert _names(tmp_path) == ["models.ini"]
