# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

ARG REGISTRY
ARG BASE_IMAGE_VERSION=latest

FROM ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 AS uv

FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG OPENCV_WHL_URL=https://github.com/arduino/app-bricks-py/releases/download/media-stack%2F1.2.0/opencv_python_headless-4.14.0+031876b-cp313-cp313-linux_aarch64.whl
ARG OPENCV_WHL_DIGEST=sha256:c53b33fd83b7be655d63ddb7149bf93b3c2effdeea138422e00d8c0bc9f499af
ARG PYGOBJECT_VERSION=3.58.0

COPY ./pyproject.toml ./uv.lock /tmp/deps/
# uv stays in the image, run.sh installs the user's packages with it at runtime
COPY --from=uv /uv /usr/local/bin/uv

# Installed below: only site-packages leaves this stage, the wheel does not reach the image
ADD --chmod=644 --checksum=${OPENCV_WHL_DIGEST} ${OPENCV_WHL_URL} /opt/wheels/

RUN set -ex; \
    apt-get update -y; \
    # Install build dependencies
    apt-get install -y --no-install-recommends --no-install-suggests build-essential ca-certificates binutils; \
    # Install dependencies for building ALSA
    apt-get install -y --no-install-recommends --no-install-suggests libasound2-dev libalsaplayer-dev portaudio19-dev libzbar0; \
    # Install build dependencies for building PyGObject
    apt-get install -y --no-install-recommends --no-install-suggests pkg-config libgirepository-2.0-dev libglib2.0-dev; \
    # Install the locked Python dependencies, then the prefetched OpenCV wheel
    uv export --frozen --project /tmp/deps | uv pip install --system --no-cache-dir --require-hashes -r -; \
    uv pip install --system --no-cache-dir /opt/wheels/*.whl; \
    rm -rf /tmp/deps; \
    # Build PyGObject without cairo support
    uv pip install --system --no-cache-dir meson-python ninja; \
    uv pip install --system --no-cache-dir --no-build-isolation --no-deps -C setup-args="-Dpycairo=disabled" "PyGObject==${PYGOBJECT_VERSION}"; \
    uv pip uninstall --system meson-python meson ninja pyproject-metadata packaging; \
    # python-slim has no pip: the one of this stage would reach the image with the two directories copied from here
    python -m pip uninstall -y --root-user-action ignore pip; \
    # Strip debug symbols, tests and remove unneeded packages to reduce size
    find /usr/local/lib/python3.13/site-packages -type f -name "*.so" -exec strip -s {} +; \
    find /usr/local/lib/python3.13/site-packages -type f -name "*.so.*" -exec strip -s {} +; \
    find /usr/local/lib/python3.13/site-packages -type d -name "tests" -exec rm -r {} +; \
    apt remove -y build-essential ca-certificates binutils libasound2-dev libalsaplayer-dev portaudio19-dev pkg-config libgirepository-2.0-dev libglib2.0-dev; \
    apt-get clean; \
    apt-get autoclean -y; \
    apt-get autoremove -y


FROM ${REGISTRY}app-bricks/python-slim:${BASE_IMAGE_VERSION} AS production

ARG DEBIAN_FRONTEND=noninteractive
ARG FFMPEG_LIBS_URL=https://github.com/arduino/app-bricks-py/releases/download/media-stack%2F1.2.0/ffmpeg-libs-7.1.5-0+deb13u1.tar.gz
ARG FFMPEG_LIBS_DIGEST=sha256:cdc63fc4d7eae1b8587808779f2752e020e79915e2d61abb27b5c857e775060f
ARG LIBCAMERA_DEB_URL=https://github.com/arduino/app-bricks-py/releases/download/libcamera%2F0.8.0-qcom1/libcamera0.8_0.8.0-2.bpo13+1qcom1_arm64.deb
ARG LIBCAMERA_DEB_DIGEST=sha256:9ffc97d3548eab455ff0cbd498b9abc1e545beec5422f99ae076434bd8b39261
ARG LIBCAMERA_IPA_DEB_URL=https://github.com/arduino/app-bricks-py/releases/download/libcamera%2F0.8.0-qcom1/libcamera-ipa_0.8.0-2.bpo13+1qcom1_arm64.deb
ARG LIBCAMERA_IPA_DEB_DIGEST=sha256:d1769ccbffccbfdaa1999f7ddeed2a969336162a77621c9ca7e689fa326844fd
ARG GSTREAMER_LIBCAMERA_DEB_URL=https://github.com/arduino/app-bricks-py/releases/download/libcamera%2F0.8.0-qcom1/gstreamer1.0-libcamera_0.8.0-2.bpo13+1qcom1_arm64.deb
ARG GSTREAMER_LIBCAMERA_DEB_DIGEST=sha256:1469ba95d23487878a410f95b21144cb071a9604dd08ee4e4f8dff613e5cd3a9
ARG QTIQMMFSRC_URL=https://github.com/arduino/app-bricks-py/releases/download/media-stack%2F1.2.0/qtiqmmfsrc-0.1.3.tar.gz
ARG QTIQMMFSRC_DIGEST=sha256:02b52cfd4696b074ccbdf280de8622f355c477d0cc5b5fe4dad70d709e3c2d21
ARG GSTREAMER_PLUGINS_GOOD_DEB_URL=https://github.com/arduino/app-bricks-py/releases/download/media-stack%2F1.2.0/gstreamer1.0-plugins-good_1.26.2-1+deb13u2_arm64.deb
ARG GSTREAMER_PLUGINS_GOOD_DEB_DIGEST=sha256:639ef6ba154641fb36d8b84aafee4e57b38e54fc12da8403648671152a4b8219

ADD --checksum=${FFMPEG_LIBS_DIGEST} ${FFMPEG_LIBS_URL} /tmp/ffmpeg-libs.tar.gz
ADD --checksum=${LIBCAMERA_DEB_DIGEST} ${LIBCAMERA_DEB_URL} /tmp/libcamera0.8.deb
ADD --checksum=${LIBCAMERA_IPA_DEB_DIGEST} ${LIBCAMERA_IPA_DEB_URL} /tmp/libcamera-ipa.deb
ADD --checksum=${GSTREAMER_LIBCAMERA_DEB_DIGEST} ${GSTREAMER_LIBCAMERA_DEB_URL} /tmp/gstreamer1.0-libcamera.deb
ADD --checksum=${QTIQMMFSRC_DIGEST} ${QTIQMMFSRC_URL} /tmp/qtiqmmfsrc.tar.gz
ADD --checksum=${GSTREAMER_PLUGINS_GOOD_DEB_DIGEST} ${GSTREAMER_PLUGINS_GOOD_DEB_URL} /tmp/gstreamer-good.deb

# Copy the installed dependencies from the 'builder' stage
COPY --from=builder /usr/local/lib/python3.13/site-packages /usr/local/lib/python3.13/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# The installs of uv from here on, the ones of the apps included, skip the OpenCV distributions and leave cv2 to the
# build above. Not for the builder stage: a wheel given by path is skipped too, without an error
COPY conf/uv-excludes.txt /etc/uv-excludes.txt
ENV UV_EXCLUDE=/etc/uv-excludes.txt

COPY conf/dpkg-no-mesa /etc/dpkg/dpkg.cfg.d/no-mesa

RUN set -ex; \
    # The Qualcomm FastRPC libraries live in contrib, and for trixie only in
    # backports: enable just that component, for this build only.
    printf '%s\n' 'Types: deb' 'URIs: http://deb.debian.org/debian' \
        'Suites: trixie-backports' 'Components: contrib' \
        'Signed-By: /usr/share/keyrings/debian-archive-keyring.pgp' \
        > /etc/apt/sources.list.d/fastrpc-backports.sources; \
    apt-get update -y; \
    apt-get upgrade -y; \
    # Install dependencies for running ALSA
    apt-get install -y --no-install-recommends --no-install-suggests alsa-utils libportaudiocpp0; \
    # Install dependencies for pipewire
    apt-get install -y --no-install-recommends --no-install-suggests pipewire-alsa; \
    # Install dependencies for running OpenCV with Gstreamer backend
    apt-get install -y --no-install-recommends --no-install-suggests libjpeg62-turbo libtiff6 libpng16-16t64 libwebp7 libwebpdecoder3 libwebpdemux2 libwebpmux3 libopenblas0 liblapacke; \
    apt-get install -y --no-install-recommends --no-install-suggests libgstreamer1.0-0 libgstreamer-plugins-base1.0-0 gstreamer1.0-plugins-base-apps; \
    # Install custom minimal FFmpeg and GStreamer Good plugins
    mkdir -p /tmp/ffmpeg-libs; \
    tar -xzf /tmp/ffmpeg-libs.tar.gz -C /tmp/ffmpeg-libs; \
    apt-get install -y --no-install-recommends --no-install-suggests /tmp/ffmpeg-libs/*.deb /tmp/gstreamer-good.deb; \
    apt-mark hold libavcodec61 libavformat61 libavutil59 libswscale8 libswresample5 gstreamer1.0-plugins-good; \
    # Install dependencies for running CSI cameras (libcamera, gstreamer introspection, qtiqmmfsrc)
    apt-get install -y --no-install-recommends --no-install-suggests libgirepository-2.0-0 gir1.2-glib-2.0 gir1.2-gstreamer-1.0 libpisp-common libboost-filesystem1.83.0 libboost-log1.83.0 libboost-thread1.83.0 libpisp1 libegl1 libgles2 libyaml-0-2 liblttng-ust1 libdw1t64 libyuv0; \
    dpkg -i /tmp/libcamera0.8.deb /tmp/libcamera-ipa.deb /tmp/gstreamer1.0-libcamera.deb; \
    mkdir -p /tmp/qtiqmmfsrc; \
    tar -xzf /tmp/qtiqmmfsrc.tar.gz -C /tmp/qtiqmmfsrc; \
    apt-get install -y --no-install-recommends --no-install-suggests --allow-downgrades /tmp/qtiqmmfsrc/*.deb; \
    apt-mark hold libgstreamer-plugins-base1.0-0; \
    rm -rf /tmp/*.deb /tmp/ffmpeg-libs /tmp/ffmpeg-libs.tar.gz /tmp/qtiqmmfsrc /tmp/qtiqmmfsrc.tar.gz; \
    # Install other runtime dependencies
    apt-get install -y --no-install-recommends --no-install-suggests libglib2.0-0 inotify-tools libzbar0; \
    # Install the FastRPC client libraries used to reach the Hexagon DSP:
    # libcdsprpc.so.1, libadsprpc.so.1, libsdsprpc.so.1 and their listeners.
    # This Debian build keeps the upstream paths: it reads the machine name from
    # /sys/firmware/devicetree/base/model (no /run/device-model bind mount) and
    # the DSP config from /usr/share/hexagon-dsp/conf.d, not /usr/share/qcom.
    apt-get install -y --no-install-recommends --no-install-suggests -t trixie-backports libfastrpc1; \
    rm /etc/apt/sources.list.d/fastrpc-backports.sources; \
    # libfastrpc1 ships only the SONAME symlinks: add the unversioned ones,
    # which live in libfastrpc-dev, so dlopen("libcdsprpc.so") resolves too.
    for so in /usr/lib/aarch64-linux-gnu/lib*dsp*.so.1; do ln -sf "${so##*/}" "${so%.so.1}.so"; done; \
    apt-get autoclean -y; \
    apt-get autoremove -y; \
    apt-get dist-clean; \
    # cleanup unnecessary files to reduce image size
    rm -rf /tmp/* /var/tmp/*; \
    rm -rf /var/lib/apt/lists/*; \
    rm -fr /var/cache/apt/archives/*.deb \
        /var/cache/apt/archives/partial/*.deb \
        /usr/share/man/* \
        /usr/share/locale/* \
        /var/cache/debconf/* \
        /var/cache/apt/*.bin; \
    # keep the rest of /var/lib/dpkg/info, or derived images cannot apt-get upgrade
    rm -fr /var/lib/dpkg/info/*.symbols \
        /var/lib/dpkg/info/*.shlibs \
        /var/lib/dpkg/info/*.templates; \
    find /usr/share/doc -type f ! -name 'copyright' -delete; \
    find /usr/share/doc -type d -empty -delete; \
    # precompile python files to .pyc to speed up startup time
    python -m compileall /usr/local/bin; \
    python -m compileall /usr/local/lib

COPY conf/libcamera.yaml /etc/libcamera/configuration.yaml
# Keep libcamera on the CPU soft ISP. On the OPE hardware ISP (kernel 7.2) libcamera 0.8.0-qcom1 aborts the process on
# about 1 camera stop in 8 (assertion queuedRequests_.empty() in PipelineHandler::stop()). Remove once the package
# fixes it.
ENV NO_OPE=1

# Baked fastrpc DSP path config for all supported devices. The startup script
# below copies it into /usr/share/hexagon-dsp/conf.d as
# 00-arduino-dsp-binaries.yaml: the fastrpc parser keeps the last alphabetical
# match, so this file sorts first and acts as a fallback that any yaml provided
# by the host overrides.
COPY conf/hexagon-dsp-binaries.yaml /etc/fastrpc/hexagon-dsp-binaries.yaml

# Startup provisioning of the merged DSP view: it ships here, next to the
# fastrpc libraries and the baked yaml it depends on. Derived images invoke it
# from their entrypoint (python-apps-base does it in run.sh).
COPY ./scripts/provision-fastrpc-dsp.sh /

# Pre-create the merged DSP view root, owned by arduino so images running as
# the non-root user can populate it at startup.
RUN chmod 755 /provision-fastrpc-dsp.sh; \
    mkdir -p /usr/share/hexagon-dsp/conf.d; \
    chown -R arduino:arduino /usr/share/hexagon-dsp
