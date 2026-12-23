# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import os
from unittest.mock import MagicMock, patch

import pytest

from arduino.app_peripherals.camera import Camera, CameraConfigError, CameraOpenError, csi_camss_discovery


@pytest.fixture
def plugin_dir(tmp_path, monkeypatch):
    """Simulate a system GStreamer plugin directory and a clean setup state."""
    directory = tmp_path / "gstreamer-1.0"
    directory.mkdir()
    monkeypatch.setattr(csi_camss_discovery, "_GST_PLUGIN_DIR_GLOBS", (str(directory),))
    monkeypatch.setattr(csi_camss_discovery, "_setup_done", False)
    monkeypatch.delenv("GST_PLUGIN_SYSTEM_PATH_1_0", raising=False)
    monkeypatch.delenv("GST_PLUGIN_SYSTEM_PATH", raising=False)
    return directory


def test_setup_gstreamer_excludes_camx_only_plugins(plugin_dir):
    (plugin_dir / "libgstqtiqmmfsrc.so").touch()
    (plugin_dir / "libgstlibcamera.so").touch()
    (plugin_dir / "libgstvideoconvertscale.so").touch()

    csi_camss_discovery.setup_gstreamer()

    filtered_dir = os.environ["GST_PLUGIN_SYSTEM_PATH_1_0"]
    exposed = sorted(os.listdir(filtered_dir))
    assert exposed == ["libgstlibcamera.so", "libgstvideoconvertscale.so"]
    assert os.path.realpath(os.path.join(filtered_dir, "libgstlibcamera.so")) == str(plugin_dir / "libgstlibcamera.so")


def test_setup_gstreamer_leaves_environment_untouched_without_camx_plugins(plugin_dir):
    (plugin_dir / "libgstlibcamera.so").touch()

    csi_camss_discovery.setup_gstreamer()

    assert "GST_PLUGIN_SYSTEM_PATH_1_0" not in os.environ


def test_setup_gstreamer_is_idempotent(plugin_dir):
    (plugin_dir / "libgstqtiqmmfsrc.so").touch()
    (plugin_dir / "libgstlibcamera.so").touch()

    csi_camss_discovery.setup_gstreamer()
    filtered_dir = os.environ["GST_PLUGIN_SYSTEM_PATH_1_0"]
    csi_camss_discovery.setup_gstreamer()

    assert os.environ["GST_PLUGIN_SYSTEM_PATH_1_0"] == filtered_dir


def test_setup_gstreamer_honors_existing_plugin_path_override(plugin_dir, monkeypatch):
    (plugin_dir / "libgstqtiqmmfsrc.so").touch()
    (plugin_dir / "libgstlibcamera.so").touch()
    monkeypatch.setattr(csi_camss_discovery, "_GST_PLUGIN_DIR_GLOBS", ("/nonexistent",))
    monkeypatch.setenv("GST_PLUGIN_SYSTEM_PATH_1_0", str(plugin_dir))

    csi_camss_discovery.setup_gstreamer()

    filtered_dir = os.environ["GST_PLUGIN_SYSTEM_PATH_1_0"]
    assert filtered_dir != str(plugin_dir)
    assert sorted(os.listdir(filtered_dir)) == ["libgstlibcamera.so"]


_DEVICE_MONITOR_OUTPUT = """Device found:

        name  : imx219 2-0010
        class : Video/Source
"""


def test_resolve_camera_name_matches_the_i2c_address():
    """The camera name is the device monitor entry carrying the sensor I2C address."""
    with patch.object(csi_camss_discovery.subprocess, "run", return_value=MagicMock(stdout=_DEVICE_MONITOR_OUTPUT)):
        assert csi_camss_discovery.resolve_camera_name("2-0010") == "imx219 2-0010"


def test_gstreamer_caps_request_nv12_from_the_ope_isp(monkeypatch):
    """OPE lists GRAY8 first: NV12 is fixed and delivered to the appsink without a GStreamer conversion."""
    monkeypatch.setattr(csi_camss_discovery, "ope_present", lambda: True)

    assert csi_camss_discovery.gstreamer_caps(640, 480, 30) == "video/x-raw,format=NV12,width=640,height=480"


def test_gstreamer_caps_convert_the_soft_isp_output_to_bgr(monkeypatch):
    monkeypatch.setattr(csi_camss_discovery, "ope_present", lambda: False)

    assert csi_camss_discovery.gstreamer_caps(1280, 720, 30) == ("video/x-raw,width=1280,height=720 ! videoconvert ! video/x-raw,format=BGR")


@pytest.mark.parametrize("ope", [True, False])
@pytest.mark.parametrize("fps", [10, 30, 60])
def test_gstreamer_caps_do_not_constrain_the_frame_rate(monkeypatch, ope, fps):
    """libcamerasrc fails the negotiation when the requested rate is above the one of the current sensor mode."""
    monkeypatch.setattr(csi_camss_discovery, "ope_present", lambda: ope)

    assert "framerate" not in csi_camss_discovery.gstreamer_caps(1280, 720, fps)


def _media_devices(*drivers):
    """Stand-in for find_camss_media_device over media devices with the given drivers."""

    def find(expected_driver="qcom-camss"):
        if expected_driver in drivers:
            return f"/dev/media{drivers.index(expected_driver)}"
        raise RuntimeError(f"No media device found with driver '{expected_driver}'")

    return find


def test_ope_present_follows_the_ope_media_device(monkeypatch):
    monkeypatch.delenv("NO_OPE", raising=False)

    monkeypatch.setattr(csi_camss_discovery, "find_camss_media_device", _media_devices("qcom-camss-ope", "qcom-camss"))
    assert csi_camss_discovery.ope_present()

    monkeypatch.setattr(csi_camss_discovery, "find_camss_media_device", _media_devices("qcom-camss"))
    assert not csi_camss_discovery.ope_present()


def test_ope_present_honors_the_libcamera_no_ope_switch(monkeypatch):
    """With NO_OPE set libcamera falls back to the soft ISP, which has no NV12 output."""
    monkeypatch.setattr(csi_camss_discovery, "find_camss_media_device", _media_devices("qcom-camss-ope", "qcom-camss"))
    monkeypatch.setenv("NO_OPE", "1")

    assert not csi_camss_discovery.ope_present()


def test_resolve_camera_name_raises_without_a_match():
    """An I2C address no device monitor entry carries is not a camera."""
    with patch.object(csi_camss_discovery.subprocess, "run", return_value=MagicMock(stdout=_DEVICE_MONITOR_OUTPUT)):
        with pytest.raises(CameraOpenError, match="No camera matches I2C address"):
            csi_camss_discovery.resolve_camera_name("3-0010")


@pytest.fixture
def i2c_devices(tmp_path, monkeypatch):
    """Add devices to a simulated /sys/bus/i2c/devices, as (name, suppliers, driver bound)."""
    monkeypatch.setattr(csi_camss_discovery, "_I2C_DEVICES", str(tmp_path))

    def add(name, *suppliers, bound):
        device = tmp_path / name
        device.mkdir()
        for supplier in suppliers:
            (device / f"supplier:{supplier}").touch()
        if bound:
            (device / "driver").symlink_to("../../../bus/i2c/drivers/imx219")  # Dangling: only the link matters

    return add


@pytest.fixture
def port_0_without_camera(i2c_devices, monkeypatch):
    """Both CSI ports configured, only port 1 with its camera: camss links none. The bus number is not the port."""
    i2c_devices("1-0026", "regulator:regulator.0", bound=True)
    i2c_devices("2-0010", "i2c:1-0026", "platform:cam-pwr-csi0", bound=False)
    i2c_devices("3-0010", "i2c:1-0026", "platform:cam-pwr-csi1", bound=True)
    monkeypatch.setattr(csi_camss_discovery, "find_camss_media_device", _media_devices("qcom-camss"))
    monkeypatch.setattr(csi_camss_discovery, "scan_sensor_i2c_addresses", lambda media_dev: [])
    monkeypatch.setattr(csi_camss_discovery, "setup_gstreamer", lambda: None)
    monkeypatch.setattr("arduino.app_peripherals.camera.csi_camera.detect_camera_stack", lambda: "camss")
    monkeypatch.setattr("arduino.app_peripherals.camera.v4l_camera.V4LCamera.list_cameras", staticmethod(lambda: []))


@pytest.mark.parametrize("args", [(), (0,), ("csi:0",), ("csi:CAMERA1",)])
def test_a_configured_port_without_camera_is_reported_by_every_selection(port_0_without_camera, args):
    with pytest.raises(CameraConfigError, match="No camera detected on CSI port camera0") as error:
        Camera(*args)

    assert "set camera0 to 'none' with arduino-linux-config" in error.value.hint


def test_no_camera_is_listed_when_no_port_is_configured(port_0_without_camera, tmp_path, monkeypatch):
    monkeypatch.setattr(csi_camss_discovery, "_I2C_DEVICES", str(tmp_path / "empty"))

    assert csi_camss_discovery.list_camera_ids() == []


def test_the_linked_cameras_are_listed_even_if_another_port_is_empty(port_0_without_camera, monkeypatch):
    """The empty port is an error only as long as it takes the other cameras down."""
    monkeypatch.setattr(csi_camss_discovery, "scan_sensor_i2c_addresses", lambda media_dev: [("msm_csiphy1", "3-0010")])

    assert csi_camss_discovery.list_camera_ids() == [1]
