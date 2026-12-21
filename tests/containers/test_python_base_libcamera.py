# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""python-base ships the libcamera tuning of the IMX219, the sensor of the UNO Q media carrier.

libcamera loads ipa/<ipa>/<sensor>.yaml and falls back to the uncalibrated tuning when the file is missing, silently.
The soft ISP IPA is named `simple` up to libcamera 0.7 and `softisp` from 0.8. Both the CPU soft ISP and the OPE
hardware ISP read the file. These tests read the Dockerfile and the tuning file as text, so they run without Docker.
"""

import re
from pathlib import Path

import yaml

PYTHON_BASE = Path(__file__).parents[2] / "containers" / "base" / "python-base"
TUNING = PYTHON_BASE / "conf" / "libcamera-imx219.yaml"
DOCKERFILE = (PYTHON_BASE / "Dockerfile").read_text(encoding="utf-8")


def test_the_tuning_lands_where_the_installed_libcamera_looks_for_it():
    major, minor = map(int, re.findall(r"/libcamera0\.(\d+)_0\.(\d+)\.", DOCKERFILE)[0])
    assert (major, minor) >= (8, 0), "libcamera before 0.8 reads ipa/simple"
    assert "COPY conf/libcamera-imx219.yaml /usr/share/libcamera/ipa/softisp/imx219.yaml\n" in DOCKERFILE


def test_the_tuning_carries_the_license_of_its_raspberry_pi_data():
    header = TUNING.read_text(encoding="utf-8").split("%YAML", 1)[0]
    # REUSE-IgnoreStart
    assert "SPDX-License-Identifier: BSD-2-Clause" in header
    # REUSE-IgnoreEnd
    assert "Raspberry Pi Ltd" in header


def test_the_tuning_defines_awb_and_colour_correction_over_colour_temperature():
    tuning = yaml.safe_load(TUNING.read_text(encoding="utf-8"))
    assert tuning["version"] == 1
    algorithms = {name: params for entry in tuning["algorithms"] for name, params in entry.items()}
    assert list(algorithms) == ["BlackLevel", "Awb", "Ccm", "Adjust", "Agc"]

    gains = algorithms["Awb"]["colourGains"]
    assert all(len(point["gains"]) == 2 and min(point["gains"]) > 0 for point in gains)
    ccms = algorithms["Ccm"]["ccms"]
    assert all(len(point["ccm"]) == 9 for point in ccms)
    # Each row of a colour correction matrix sums to 1, so it keeps grey grey
    assert all(abs(sum(point["ccm"][row * 3 : row * 3 + 3]) - 1) < 0.01 for point in ccms for row in range(3))
    for curve in (gains, ccms):
        temperatures = [point["ct"] for point in curve]
        assert temperatures == sorted(temperatures)
