# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""The CSI cameras of the image run on the CPU soft ISP of libcamera, even where the OPE hardware ISP is available."""

import re
from pathlib import Path

from arduino.app_peripherals.camera import csi_camss_discovery

DOCKERFILE = Path(__file__).parents[2] / "containers" / "base" / "python-base" / "Dockerfile"
PRODUCTION = DOCKERFILE.read_text(encoding="utf-8").split(" AS production\n")[1]


def _image_env() -> dict[str, str]:
    """The variables the production stage of python-base sets with ENV."""
    return dict(re.findall(r"^ENV (\w+)=(\S+)$", PRODUCTION, re.MULTILINE))


def test_the_image_keeps_libcamera_off_the_ope_hardware_isp(monkeypatch):
    for name, value in _image_env().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(csi_camss_discovery, "find_camss_media_device", lambda expected_driver="qcom-camss": "/dev/media0")

    assert not csi_camss_discovery.ope_present()
    assert csi_camss_discovery.gstreamer_caps(640, 480, 30).endswith("! videoconvert ! video/x-raw,format=BGR")
