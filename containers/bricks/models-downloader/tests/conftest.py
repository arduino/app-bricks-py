# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Pytest configuration for the models-downloader container tests.

Adds the container ``src`` directory to ``sys.path`` so ``list_models`` and its
``common`` package imports resolve the same way they do at runtime.
"""

import os
import sys

import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


@pytest.fixture(autouse=True)
def _clear_scandir_cache():
    """Reset the module-level scandir cache between tests."""
    import list_models

    list_models._SEARCH_DIR_CACHE.clear()
    yield
    list_models._SEARCH_DIR_CACHE.clear()


@pytest.fixture(autouse=True)
def _clear_repo_listing_cache():
    """Each test asks its own Hub: a listing is kept for one run of the downloader."""
    from hugging_face import hf_downloader

    hf_downloader.repo_files.cache_clear()
    yield
    hf_downloader.repo_files.cache_clear()


@pytest.fixture(autouse=True)
def _no_release_version(monkeypatch):
    """Run outside the image, as the tests do: no release unless a test sets one."""
    import list_models

    monkeypatch.delenv(list_models.RELEASE_VERSION_ENV, raising=False)


@pytest.fixture(autouse=True)
def exit_refreshes(monkeypatch, tmp_path):
    """Keep the materialized listing of the tests off the real /models.

    The refreshes a downloader registers for its exit are collected here instead of
    running when pytest exits, so a test runs them itself; the ones it runs right
    away find no models root, and write nothing, unless the test points them at one.
    """
    import types

    import list_models

    registered = []
    monkeypatch.setattr(list_models, "atexit", types.SimpleNamespace(register=registered.append))
    monkeypatch.setattr(list_models, "_REFRESH_AT_EXIT", False)
    monkeypatch.setattr(list_models, "MODELS_ROOT_DIR", str(tmp_path / "no-models-root"))
    return registered


@pytest.fixture
def full_disk(monkeypatch):
    """Simulate a full filesystem, which gets space back when a GGUF is deleted.

    While full, opening a file for writing leaves it empty and raises ENOSPC, as a
    real full filesystem does on the first write. Opening an existing file with "r+"
    works. Set ``full`` on the returned object to switch the simulation on and off.
    """
    import builtins
    import errno
    import types

    disk = types.SimpleNamespace(full=True)
    real_open = builtins.open
    real_unlink = os.unlink

    def _open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if disk.full and ("w" in mode or "x" in mode):
            handle.close()
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(file))
        return handle

    def _unlink(path, *args, **kwargs):
        real_unlink(path, *args, **kwargs)
        if str(path).endswith(".gguf"):
            disk.full = False

    monkeypatch.setattr(builtins, "open", _open)
    monkeypatch.setattr(os, "unlink", _unlink)
    return disk
