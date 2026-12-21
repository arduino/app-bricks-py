# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import numpy as np

from arduino.app_peripherals.camera import csi_camx_discovery
from arduino.app_peripherals.camera.csi_camera import CSICamera, _nv12_full_range_to_bgr

# Full-range BT.601 (sYCC) colours as (Y, Cb, Cr) and their BGR value
_SYCC_COLOURS = [
    ((0, 128, 128), (0, 0, 0)),
    ((255, 128, 128), (255, 255, 255)),
    ((200, 128, 128), (200, 200, 200)),
    ((76, 85, 255), (0, 0, 254)),  # red
    ((150, 44, 21), (1, 255, 0)),  # green
    ((29, 255, 107), (254, 0, 0)),  # blue
]


def _nv12_patches(colours, size=4):
    """A full-range NV12 frame of uniform size x size patches side by side, one per (Y, Cb, Cr) colour."""
    width, height = size * len(colours), size
    y = np.zeros((height, width), np.uint8)
    uv = np.zeros((height // 2, width), np.uint8)
    for i, (luma, cb, cr) in enumerate(colours):
        y[:, i * size : (i + 1) * size] = luma
        uv[:, i * size : (i + 1) * size : 2] = cb
        uv[:, i * size + 1 : (i + 1) * size : 2] = cr
    return np.vstack((y, uv))


def test_nv12_full_range_to_bgr_keeps_the_full_range():
    """The OPE ISP outputs full-range NV12: black, white and saturated colours must not be stretched or clipped."""
    frame = _nv12_patches([ycbcr for ycbcr, _ in _SYCC_COLOURS])

    bgr = _nv12_full_range_to_bgr(frame)

    assert bgr.shape == (4, 4 * len(_SYCC_COLOURS), 3)
    for i, (_, expected) in enumerate(_SYCC_COLOURS):
        centre = bgr[1:3, i * 4 + 1 : i * 4 + 3].reshape(-1, 3).astype(int)
        assert np.abs(centre - np.array(expected)).max() <= 3, (i, centre[0], expected)


def test_to_bgr_converts_nv12_and_passes_bgr_through():
    bgr = np.full((480, 640, 3), 7, np.uint8)
    assert CSICamera._to_bgr(bgr) is bgr

    nv12 = np.full((720, 640), 128, np.uint8)
    assert CSICamera._to_bgr(nv12).shape == (480, 640, 3)


def test_camx_gstreamer_caps_convert_to_bgr():
    assert csi_camx_discovery.gstreamer_caps(1280, 720, 30) == (
        "video/x-raw,width=1280,height=720,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR"
    )
