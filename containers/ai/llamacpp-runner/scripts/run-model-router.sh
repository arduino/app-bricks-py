#!/bin/bash

# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

echo "Generating models.ini..."
# The server still starts when this fails, but with the models.ini already in /models (the
# models-downloader writes one too), which lacks the per-model settings: a decision model
# then gets the micro-batch of the chat models and rejects its prompts. Say so in the log.
python3 /configure-llamacpp.py /models
status=$?
if [ "${status}" -ne 0 ]; then
  echo "WARNING: configure-llamacpp.py failed (exit status ${status}): starting with the existing models.ini, without per-model settings" >&2
fi

echo "Starting LLama server..."
export LD_LIBRARY_PATH=/opt/pkg-cpu/lib
exec /opt/pkg-cpu/bin/llama-server \
  --device none \
  --models-preset /models/models.ini
