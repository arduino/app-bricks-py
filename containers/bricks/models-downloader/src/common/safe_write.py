# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""Text file writes that also work on a full filesystem."""

import contextlib
import errno
import io
import os


@contextlib.contextmanager
def safe_write(path):
    """Open *path* for writing text. The file is written when the block ends.

    The write is atomic: a temporary file is renamed over *path*. On a full filesystem
    there is no room for the temporary file, so an existing *path* is overwritten in
    place, provided the text fits in the space the file already takes.

    Raises OSError when the text cannot be written. Nothing is written when the block
    raises.
    """
    text = io.StringIO()
    yield text
    data = text.getvalue().encode("utf-8")
    tmp = f"{path}.tmp"
    try:
        _write(tmp, "wb", data)
        os.replace(tmp, path)
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        if exc.errno != errno.ENOSPC or len(data) > _allocated_bytes(path):
            raise
        _write(path, "r+b", data)


def _write(path, mode, data):
    """Make *data* the whole content of *path* and sync it to disk."""
    with open(path, mode) as f:
        f.write(data)
        f.truncate()
        f.flush()
        os.fsync(f.fileno())


def _allocated_bytes(path):
    """Return the disk space allocated to *path*, 0 if the file does not exist."""
    try:
        return os.stat(path).st_blocks * 512  # st_blocks is in 512-byte units
    except OSError:
        return 0
