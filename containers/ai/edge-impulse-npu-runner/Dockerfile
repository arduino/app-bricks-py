# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

ARG REGISTRY
ARG BASE_IMAGE_VERSION=latest

FROM ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 AS uv

# The inference server and its locked packages, shared with edge-impulse-runner
FROM ${REGISTRY}app-bricks/edge-impulse-server:${BASE_IMAGE_VERSION} AS edge-impulse-server

FROM ${REGISTRY}app-bricks/qairt-common-base:${BASE_IMAGE_VERSION}

ARG DEBIAN_FRONTEND=noninteractive

# The server: the layer of edge-impulse-server itself, the very blob edge-impulse-runner carries
COPY --link --from=edge-impulse-server /app/ /app/
# The out-of-the-box models of the NPU boards: the QNN builds and the models that only have a CPU build
COPY --chown=arduino:arduino --chmod=755 ./models/ei-ootb-models/arm64/*.eim /models/ootb/ei/
COPY --chown=arduino:arduino ./models/ei-ootb-models/arm64/*.eim.license /models/ootb/ei/

# Runtime settings expected from the compose file:
# - the QNN .eim files mounted read-only at /models
# - a host directory at /ipc for the socket
# - the fastrpc and DMA heap devices
# - the device model and the host DSP payload mounted for /qairt-entrypoint.sh
# - a tmpfs /tmp for the .eim sockets
# - shm_size for the feature buffers
# - cap_drop ALL
# uv and the server's lock are only mounted while installing, they are not part of the image
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=from=edge-impulse-server,source=/deps,target=/deps \
    set -ex; \
    uv export --frozen --project /deps | uv pip install --system --no-cache-dir --require-hashes -r -; \
    # The numpy test suites are never run by the server
    find /usr/local/lib/python3.13/site-packages -type d -name tests -prune -exec rm -rf {} +; \
    # precompile python files to .pyc to speed up startup time
    python -m compileall -q /usr/local/lib /app

USER arduino

WORKDIR /app

ENV USER=arduino
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# The server checks the NPU devices at startup and fails without them
ENV EI_ACCEL=qnn

# The entrypoint wrapper merges the host DSP payload into /usr/share/qcom, then runs the server.
# Base arguments, the compose file appends the limits of the board in "command"
ENTRYPOINT ["/qairt-entrypoint.sh", "python3", "/app/inference_server.py", "--socket=/ipc/ei.sock", "--models-dir=/models"]

# Texts of the licenses the models above declare in their SPDX tags
COPY --from=licenses BSD-3-Clause.txt Apache-2.0.txt LICENSES/
