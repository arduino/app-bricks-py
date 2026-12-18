# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import pytest
from unittest.mock import patch

import alsaaudio
import numpy as np

from arduino.app_peripherals.microphone.microphone import Microphone
from arduino.app_peripherals.microphone.alsa_microphone import (
    ALSAMicrophone,
    _nth_plugged_microphone,
    _alsa_format_name_to_dtype,
    _dtype_to_alsa_format_name,
    _usb_pcm_devices,  # The real one: the autouse mock_usb_cards fixture patches the module attribute
)
from arduino.app_peripherals.microphone.errors import MicrophoneConfigError, MicrophoneOpenError


class TestAlSAMicrophoneInitialization:
    """Test ALSA microphone initialization."""

    def test_alsa_start_opens_device(self, pcm_registry):
        """Test that start() opens ALSA device."""
        mic = Microphone(device=0)

        assert not mic.is_started()

        mic.start()

        assert mic.is_started()
        pcm_instance = pcm_registry.get_last_instance()
        assert pcm_instance is not None

    def test_alsa_stop_closes_device(self, pcm_registry):
        """Test that stop() closes ALSA device."""
        mic = Microphone(device=0)
        mic.start()
        mic.stop()

        assert not mic.is_started()
        pcm_instance = pcm_registry.get_last_instance()
        assert pcm_instance.close.called


class TestALSAMicrophoneDeviceResolution:
    """Test ALSA device resolution to a full, stable ALSA path."""

    @pytest.mark.parametrize(
        "device, expected",
        [
            (0, "plughw:CARD=SomeCard,DEV=0"),  # Ordinal -> n-th plugged microphone
            (1, "plughw:CARD=AnotherCard,DEV=0"),
            ("CARD=SomeCard,DEV=0", "plughw:CARD=SomeCard,DEV=0"),
            ("plughw:CARD=SomeCard,DEV=0", "plughw:CARD=SomeCard,DEV=0"),
            ("hw:1,0", "plughw:CARD=AnotherCard,DEV=0"),
            ("hw:SomeCard,0", "plughw:CARD=SomeCard,DEV=0"),  # Card name instead of index
            ("plughw:AnotherCard,0", "plughw:CARD=AnotherCard,DEV=0"),
            ("hw:1,0,0", "plughw:CARD=AnotherCard,DEV=0"),  # Subdevice is ignored
            ("plughw:SomeCard,0,3", "plughw:CARD=SomeCard,DEV=0"),
        ],
    )
    def test_resolves_to_stable_ref(self, device, expected):
        """Test that supported identifiers resolve to a full ALSA path."""
        assert ALSAMicrophone(device=device).device_stable_ref == expected

    def test_subdevice_is_ignored_with_warning(self):
        """Test that a subdevice component is dropped and reported."""
        with patch("arduino.app_peripherals.microphone.alsa_microphone.logger") as mock_logger:
            assert ALSAMicrophone(device="hw:0,0,1").device_stable_ref == "plughw:CARD=SomeCard,DEV=0"

        assert "Subdevice in 'hw:0,0,1' is ignored" in mock_logger.warning.call_args.args[0]

    @pytest.mark.parametrize(
        "device, message",
        [
            (1, "Using microphone plughw:CARD=AnotherCard,DEV=0 (requested as 1)"),
            ("plughw:CARD=SomeCard,DEV=0", "Using microphone plughw:CARD=SomeCard,DEV=0"),  # Already stable
        ],
    )
    def test_reports_the_microphone_in_use(self, device, message):
        """Test that the resolved microphone is logged along with the identifier it was requested as."""
        with patch("arduino.app_peripherals.microphone.alsa_microphone.logger") as mock_logger:
            ALSAMicrophone(device=device)

        mock_logger.info.assert_any_call(message)

    def test_default_device_resolves_to_first_plugged(self):
        """Test that the default device selects the first plugged microphone."""
        assert ALSAMicrophone().device_stable_ref == "plughw:CARD=SomeCard,DEV=0"

    def test_resolve_by_id_symlink(self):
        """Test resolving a /dev/snd/by-id symlink to a full ALSA path."""
        with (
            patch("arduino.app_peripherals.microphone.alsa_microphone.os.path.exists", return_value=True),
            patch("arduino.app_peripherals.microphone.alsa_microphone.os.path.realpath", return_value="/dev/snd/controlC1"),
        ):
            mic = ALSAMicrophone(device="/dev/snd/by-id/usb-Some-Mic-00")

        assert mic.device_stable_ref == "plughw:CARD=AnotherCard,DEV=0"

    def test_card_index_resolves_by_alsa_index(self, cards_with_gap):
        assert ALSAMicrophone(device="hw:2,0").device_stable_ref == "plughw:CARD=AnotherCard,DEV=0"

    def test_unplugged_card_index_raises(self, cards_with_gap):
        with pytest.raises(MicrophoneOpenError, match=r"Card index 1 not found. Available: \[0, 2, 3\]"):
            ALSAMicrophone(device="hw:1,0")

    @pytest.mark.parametrize(
        "device, message",
        [
            (None, "Invalid device type"),  # Wrong type
            ("not-a-real-device", "Unsupported device identifier"),  # Unrecognized format
        ],
    )
    def test_bad_parameter_raises_config_error(self, device, message):
        """Test that a wrong or unsupported device parameter raises a config error."""
        with pytest.raises(MicrophoneConfigError) as exc_info:
            ALSAMicrophone(device=device)

        assert message in str(exc_info.value)

    @pytest.mark.parametrize(
        "device, message",
        [
            (5, "No microphone found at index 5"),  # Ordinal beyond the plugged microphones
            ("CARD=Ghost,DEV=0", "not found among available"),  # Well-formed but disconnected
            ("hw:Ghost,0", "not found among available"),
        ],
    )
    def test_unavailable_device_raises_open_error(self, device, message):
        """Test that a missing or unavailable device raises an open error."""
        with pytest.raises(MicrophoneOpenError) as exc_info:
            ALSAMicrophone(device=device)

        assert message in str(exc_info.value)

    @patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.pcms", return_value=[])
    def test_no_alsa_devices_raises_open_error(self, mock_pcms):
        """Test that an explicit device with no ALSA capture devices present raises an open error."""
        with pytest.raises(MicrophoneOpenError) as exc_info:
            ALSAMicrophone(device="CARD=SomeCard,DEV=0")

        assert "No ALSA microphones found" in str(exc_info.value)

    def test_ordinal_with_no_plugged_mic_raises_open_error(self, mock_pw_dump):
        """Test that an ordinal index with no plugged microphone raises an open error."""
        mock_pw_dump(usb_ids=(), builtin_ids=())

        with pytest.raises(MicrophoneOpenError):
            ALSAMicrophone(device=0)


class TestALSAErrorManagement:
    """Test handling ALSA errors."""

    @pytest.mark.parametrize(
        "alsa_message, expected",
        [
            ("Device or resource busy", "busy"),  # Surfaced with a dedicated hint
            ("Some generic ALSA error", None),  # Any other ALSA error still raises
        ],
    )
    def test_open_alsa_error_raises(self, alsa_message, expected):
        """Test that ALSA errors while opening surface as MicrophoneOpenError."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0")
        mic.auto_reconnect_delay = 0

        with patch(
            "arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM",
            side_effect=alsaaudio.ALSAAudioError(alsa_message),
        ):
            with pytest.raises(MicrophoneOpenError) as exc_info:
                mic.start()

        if expected:
            assert expected in str(exc_info.value).lower()

    def test_read_with_no_data_returns_none(self, pcm_registry):
        """Test that read with no data returns None."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0")
        mic.start()

        pcm_instance = pcm_registry.get_last_instance()
        pcm_instance.read.side_effect = None
        pcm_instance.read.return_value = (0, b"")  # Return 0 length

        audio = mic.capture()

        assert audio is None

    def test_read_error_doesnt_raise(self, pcm_registry):
        """Test that ALSA errors when reading don't raise exceptions."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0")
        mic.start()

        # Return ALSA error that's not disconnection
        pcm_instance = pcm_registry.get_last_instance()
        pcm_instance.read.side_effect = alsaaudio.ALSAAudioError("Buffer overrun")

        mic.capture()

    def test_stop_with_close_error(self, pcm_registry):
        """Test that stop handles close errors gracefully."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0")
        mic.start()

        pcm_instance = pcm_registry.get_last_instance()
        pcm_instance.close.side_effect = alsaaudio.ALSAAudioError("Close failed")

        # Should not raise
        mic.stop()

        assert not mic.is_started()


class TestALSASharedMode:
    """Test ALSA microphone shared mode."""

    def test_shared_mode_default(self):
        """Test that default shared mode is True."""
        assert ALSAMicrophone().shared is True

    @pytest.mark.parametrize(
        "device, expected",
        [
            ("CARD=SomeCard,DEV=0", "plug_card_0_dev_0_mic"),
            ("hw:1,0", "plug_card_1_dev_0_mic"),
            ("plughw:SomeCard,0", "plug_card_0_dev_0_mic"),
        ],
    )
    def test_shared_opens_plug_device(self, pcm_registry, device, expected):
        """Test that shared mode opens the dsnoop-backed plug device for every card-based ref."""
        mic = ALSAMicrophone(device=device, shared=True)
        mic.start()

        assert pcm_registry.get_last_instance().device == expected

    @pytest.mark.parametrize(
        "device, expected",
        [
            ("CARD=SomeCard,DEV=0", "plughw:CARD=0,DEV=0"),
            ("hw:1,0", "plughw:CARD=1,DEV=0"),
            ("plughw:SomeCard,0", "plughw:CARD=0,DEV=0"),
        ],
    )
    def test_exclusive_opens_direct_device(self, pcm_registry, device, expected):
        """Test that exclusive mode opens the device directly."""
        mic = ALSAMicrophone(device=device, shared=False)
        mic.start()

        assert mic.is_started()
        assert pcm_registry.get_last_instance().device == expected


class TestALSABacklog:
    """Test how much audio the device keeps while the app is not reading."""

    @staticmethod
    def _imposing_period(period_size):
        """Return a PCM factory for a device that uses its own chunk size, as the shared device does."""
        real_pcm = alsaaudio.PCM

        def factory(**kwargs):
            kwargs["periodsize"] = period_size
            return real_pcm(**kwargs)

        return factory

    @pytest.mark.parametrize("device", ["CARD=SomeCard,DEV=0", "pipewire:NODE=SomeNode"])
    def test_default_keeps_the_alsa_default(self, pcm_registry, device):
        """Test that nothing changes in how the device is opened when backlog_s is not given."""
        mic = ALSAMicrophone(device=device, shared=False)
        assert mic.backlog_s is None

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", wraps=alsaaudio.PCM) as pcm:
            mic.start()

        assert pcm.call_count == 1
        assert "periods" not in pcm.call_args.kwargs

    def test_shared_default_keeps_what_the_shared_device_can(self, pcm_registry):
        """Test that a shared device, which delivers short pieces, is asked to keep half a second of them."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", sample_rate=16000, buffer_size=1024, shared=True)

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=self._imposing_period(160)):
            mic.start()

        assert pcm_registry.get_last_instance().info()["buffer_size"] == 8000

    def test_shared_default_is_quiet_when_the_device_keeps_less(self, pcm_registry):
        """Test that no warning is logged when a shared device keeps less and backlog_s was not given."""
        real_pcm = alsaaudio.PCM

        def capped(**kwargs):
            kwargs["periods"] = min(kwargs.get("periods", 4), 3)
            return real_pcm(**kwargs)

        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", shared=True)

        with (
            patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=capped),
            patch("arduino.app_peripherals.microphone.alsa_microphone.logger.warning") as warning,
        ):
            mic.start()

        assert mic.is_started()
        assert not warning.called

    @pytest.mark.parametrize(
        "device, shared, expected",
        [
            ("CARD=SomeCard,DEV=0", False, "plughw:CARD=0,DEV=0"),
            ("CARD=SomeCard,DEV=0", True, "plug_card_0_dev_0_mic"),
            ("pipewire:NODE=SomeNode", True, "pipewire:NODE=SomeNode"),
        ],
    )
    def test_backlog_applies_to_every_device(self, pcm_registry, device, shared, expected):
        """Test that exclusive, shared and PipeWire devices all keep the requested audio."""
        mic = ALSAMicrophone(device=device, sample_rate=16000, buffer_size=256, shared=shared, backlog_s=0.4)
        mic.start()

        pcm = pcm_registry.get_last_instance()
        assert pcm.device == expected
        assert pcm.periods == 25  # 0.4 s at 16 kHz in chunks of 256 frames
        assert mic.buffer_size == 256

    def test_backlog_never_keeps_less_than_the_default(self, pcm_registry):
        """Test that a backlog shorter than four chunks keeps four chunks."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", sample_rate=16000, buffer_size=1024, backlog_s=0.01)
        mic.start()

        assert pcm_registry.get_last_instance().periods == 4

    def test_backlog_follows_the_chunk_size_of_the_device(self, pcm_registry):
        """Test that the device is reopened when it uses a chunk size other than the requested one."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", sample_rate=16000, buffer_size=1024, backlog_s=2.0)

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=self._imposing_period(160)) as pcm:
            mic.start()

        assert pcm.call_count == 2
        assert pcm.call_args_list[0].kwargs["periods"] == 32  # Worked out from the requested chunk size
        assert pcm.call_args_list[1].kwargs["periods"] == 200  # 2 s at 16 kHz in chunks of 160 frames
        assert mic.buffer_size == 1024
        assert pcm_registry.get_last_instance().info()["buffer_size"] >= 2.0 * 16000

    def test_backlog_is_kept_on_reopen(self, pcm_registry):
        """Test that the device keeps the requested audio when it is opened again."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", sample_rate=16000, buffer_size=256, backlog_s=0.4)
        mic.start()
        mic.stop()
        mic.start()

        assert pcm_registry.get_last_instance().periods == 25

    def test_short_device_warns_and_works(self, pcm_registry):
        """Test that a device that can't keep the requested audio is used anyway, with a warning."""
        real_pcm = alsaaudio.PCM

        def capped(**kwargs):
            kwargs["periods"] = min(kwargs.get("periods", 4), 8)
            return real_pcm(**kwargs)

        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", sample_rate=16000, buffer_size=256, backlog_s=0.4)

        with (
            patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=capped),
            patch("arduino.app_peripherals.microphone.alsa_microphone.logger.warning") as warning,
        ):
            mic.start()

        assert mic.is_started()
        assert any("backlog_s" in str(call) and "0.128s" in str(call) for call in warning.call_args_list)

    def test_refused_backlog_falls_back_to_the_default(self, pcm_registry):
        """Test that the device is opened as usual when it refuses the requested audio."""
        real_pcm = alsaaudio.PCM

        def refusing(**kwargs):
            if "periods" in kwargs:
                raise alsaaudio.ALSAAudioError("Invalid argument")
            return real_pcm(**kwargs)

        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", backlog_s=0.4)

        with (
            patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=refusing),
            patch("arduino.app_peripherals.microphone.alsa_microphone.logger.warning") as warning,
        ):
            mic.start()

        assert mic.is_started()
        assert pcm_registry.get_last_instance().periods == 4
        assert any("Using the default" in str(call) for call in warning.call_args_list)

    def test_busy_device_still_raises(self):
        """Test that a busy device is reported as such when a backlog is requested."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", backlog_s=0.4)

        with patch(
            "arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM",
            side_effect=alsaaudio.ALSAAudioError("Device or resource busy"),
        ):
            with pytest.raises(MicrophoneOpenError, match="busy"):
                mic.start()

    @pytest.mark.parametrize("backlog_s", [0, -1, float("nan"), float("inf")])
    def test_bad_backlog_raises_config_error(self, backlog_s):
        """Test that a backlog that is not a positive number of seconds is refused."""
        with pytest.raises(MicrophoneConfigError, match="backlog_s"):
            ALSAMicrophone(device="CARD=SomeCard,DEV=0", backlog_s=backlog_s)

    def test_backlog_through_the_factory(self, pcm_registry):
        """Test that Microphone() passes the backlog to the local microphone."""
        mic = Microphone(device=0, sample_rate=16000, buffer_size=256, backlog_s=0.4)
        mic.start()

        assert pcm_registry.get_last_instance().periods == 25


class TestALSARegrouping:
    """Test that every chunk has buffer_size frames whatever the size of the pieces the device delivers."""

    @staticmethod
    def _delivering(period_size):
        """Return a PCM factory for a device that delivers pieces of its own size, numbered from 0 on."""
        real_pcm = alsaaudio.PCM

        def factory(**kwargs):
            kwargs["periodsize"] = period_size
            pcm = real_pcm(**kwargs)
            sent = 0

            def read():
                nonlocal sent
                piece = np.arange(sent, sent + period_size, dtype=np.int16)
                sent += period_size
                return (period_size, piece.tobytes())

            pcm.read.side_effect = read
            return pcm

        return factory

    @pytest.mark.parametrize("period_size", [160, 480, 1000, 2000, 4096])
    def test_chunks_have_the_requested_size(self, pcm_registry, period_size):
        """Test that short pieces are joined and long ones are split, losing and repeating nothing."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", buffer_size=1024)

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=self._delivering(period_size)):
            mic.start()
            chunks = [mic._read_audio() for _ in range(10)]

        assert mic.buffer_size == 1024
        assert all(chunk is not None and len(chunk) == 1024 for chunk in chunks)
        assert np.array_equal(np.concatenate(chunks), np.arange(10240, dtype=np.int16))

    def test_long_pieces_are_read_only_when_needed(self, pcm_registry):
        """Test that the device is not read again while enough audio is left from the last piece."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", buffer_size=1024)

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=self._delivering(4096)):
            mic.start()
            for _ in range(8):
                mic._read_audio()

        assert pcm_registry.get_last_instance().read.call_count == 2

    def test_matching_size_reads_once_per_chunk(self, pcm_registry):
        """Test that a device delivering pieces of buffer_size frames is read once per chunk."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", buffer_size=1024)
        mic.start()
        for _ in range(5):
            assert len(mic._read_audio()) == 1024

        assert pcm_registry.get_last_instance().read.call_count == 5

    def test_no_warning_when_the_device_delivers_another_size(self, pcm_registry):
        """Test that the size of the pieces of the device is not reported as a problem."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", buffer_size=1024)

        with (
            patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=self._delivering(160)),
            patch("arduino.app_peripherals.microphone.alsa_microphone.logger.warning") as warning,
        ):
            mic.start()

        assert not warning.called

    def test_no_data_keeps_what_was_read(self, pcm_registry):
        """Test that a read with no data returns None and the audio read so far is not lost."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", buffer_size=1024)

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=self._delivering(160)):
            mic.start()
            pcm = pcm_registry.get_last_instance()
            delivering = pcm.read.side_effect
            pieces = iter([delivering(), delivering(), (0, b"")])
            pcm.read.side_effect = lambda: next(pieces)
            assert mic._read_audio() is None

            pcm.read.side_effect = delivering
            chunk = mic._read_audio()

        assert np.array_equal(chunk, np.arange(1024, dtype=np.int16))

    def test_leftover_is_dropped_when_the_device_is_reopened(self, pcm_registry):
        """Test that audio left from before a stop is not joined to the audio read after it."""
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0", buffer_size=1024)

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.PCM", side_effect=self._delivering(2000)):
            mic.start()
            mic._read_audio()
            mic.stop()
            mic.start()
            chunk = mic._read_audio()

        assert np.array_equal(chunk, np.arange(1024, dtype=np.int16))


class TestALSADeviceDisconnection:
    """Test ALSA device disconnection handling."""

    def test_detect_device_disconnection(self, pcm_registry):
        """Test device disconnection detection during capture."""
        mic = ALSAMicrophone()
        mic.start()

        # Simulate device disconnection
        pcm_instance = pcm_registry.get_last_instance()
        pcm_instance.read.side_effect = alsaaudio.ALSAAudioError("No such device")

        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.pcms", side_effect=None, return_value=[]):
            # Attempt to read should detect disconnection
            audio = mic.capture()

            assert audio is None
            assert mic._pcm is None  # PCM should be cleared

    def test_list_devices_enumerates_via_pw_dump(self, mock_pw_dump, monkeypatch):
        """Test that the public list_devices() reports microphones discovered via pw-dump."""
        monkeypatch.delenv("CONFIGURED_CARRIERS", raising=False)

        # Default fixture: two USB sources.
        devices = ALSAMicrophone.list_devices()
        assert devices == ["plughw:CARD=SomeCard,DEV=0", "plughw:CARD=AnotherCard,DEV=0"]

        # No discoverable sources -> empty list.
        mock_pw_dump(usb_ids=(), builtin_ids=())
        assert ALSAMicrophone.list_devices() == []


class TestALSADeviceReconnection:
    """Test ALSA device reconnection logic."""

    def test_reconnection_after_device_available(self):
        """Test reconnection when device becomes available."""
        # Initially no devices - creation should fail
        with patch("arduino.app_peripherals.microphone.alsa_microphone.alsaaudio.pcms", side_effect=None, return_value=[]):
            with pytest.raises(MicrophoneOpenError):
                mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0")

        # Now creation and start should work
        mic = ALSAMicrophone(device="CARD=SomeCard,DEV=0")
        mic.start()

        assert mic.is_started()

        mic.stop()

    def test_read_reconnects(self, pcm_registry):
        """Test read attempts reconnection after disconnection."""
        mic = ALSAMicrophone()
        mic.start()

        # Simulate a disconnection
        pcm_instance = pcm_registry.get_last_instance()
        pcm_instance.read.side_effect = alsaaudio.ALSAAudioError("No such device")

        chunk = mic.capture()
        assert chunk is None

        # Mock successful reconnection
        test_data = np.arange(1024, dtype=np.int16)
        pcm_instance.read.side_effect = None
        pcm_instance.read.return_value = (1024, test_data.tobytes())

        # Capturing a second time should trigger reconnection attempt
        # Note: in real situations, this would block until reconnected
        # For this test, we just verify the behavior
        chunk = mic.capture()
        assert chunk is not None


class TestALSACaptureStream:
    """Test ALSA microphone capture and stream methods."""

    def test_alsa_microphone_capture(self):
        """Test capture with ALSA microphone."""
        mic = ALSAMicrophone()
        mic.start()

        chunk = mic.capture()

        assert chunk is not None
        assert isinstance(chunk, np.ndarray)
        assert len(chunk) == 1024

    def test_alsa_microphone_stream(self):
        """Test streaming with ALSA microphone."""
        mic = ALSAMicrophone()
        mic.start()

        stream = mic.stream()
        chunks = []

        for i, chunk in enumerate(stream):
            chunks.append(chunk)
            if i >= 2:
                break

        assert len(chunks) == 3
        for chunk in chunks:
            assert isinstance(chunk, np.ndarray)

    @pytest.mark.parametrize(
        "format",
        [np.uint8, np.uint16, np.uint32, np.int8, np.int16, np.int32, np.float32, np.float64],
    )
    def test_alsa_has_correct_format(self, pcm_registry, format):
        """Test that ALSA is configured with correct format and that format's dtype is returned."""
        format_dtype = np.dtype(format)

        mic = ALSAMicrophone(format=format, buffer_size=128)
        mic.start()

        chunk = mic.capture()

        assert chunk is not None
        assert chunk.dtype == format_dtype

        pcm_instance = pcm_registry.get_last_instance()
        assert format_dtype == _alsa_format_name_to_dtype(mic._alsa_format_name)
        assert mic._alsa_format_name == _dtype_to_alsa_format_name(format_dtype)
        assert mic._alsa_format_idx == pcm_instance.info()["format"]
        assert mic._alsa_format_name == pcm_instance.info()["format_name"]

    def test_unsupported_format_with_none_dtype(self):
        """Test that unsupported formats trigger an error."""
        with pytest.raises(MicrophoneConfigError):
            ALSAMicrophone(format=None)  # type: ignore

        with pytest.raises(MicrophoneConfigError):
            ALSAMicrophone(format="unsupported_format")


class TestALSAMicrophoneUsbDiscovery:
    """USB resolution backed by pw-dump (ordered by PipeWire node id)."""

    def test_list_usb_devices_returns_full_alsa_paths(self):
        # Default fixture: two USB sources (node ids 50, 60 -> cards 0, 1).
        assert ALSAMicrophone.list_usb_devices() == ["plughw:CARD=SomeCard,DEV=0", "plughw:CARD=AnotherCard,DEV=0"]

    @pytest.mark.parametrize(
        "device, expected",
        [
            (Microphone.USB_MIC_1, "plughw:CARD=SomeCard,DEV=0"),  # "usb:1"
            (Microphone.USB_MIC_2, "plughw:CARD=AnotherCard,DEV=0"),  # "usb:2"
        ],
    )
    def test_usb_shorthand_resolves_to_full_path(self, device, expected):
        assert ALSAMicrophone(device=device).device_stable_ref == expected

    def test_usb_out_of_range_raises(self, mock_pw_dump):
        mock_pw_dump(usb_ids=(50,))

        with pytest.raises(MicrophoneOpenError):
            ALSAMicrophone(device="usb:2")

    def test_listed_device_is_accepted_as_input(self):
        # A path returned by list_devices() round-trips back in unchanged.
        for listed in ALSAMicrophone.list_devices():
            assert ALSAMicrophone(device=listed).device_stable_ref == listed

    def test_lists_usb_microphones_pipewire_does_not_expose(self, mock_pw_dump, mock_usb_cards):
        # A USB headset in an output-only PipeWire profile has no Audio/Source.
        mock_pw_dump(usb_ids=())
        mock_usb_cards(0)

        assert ALSAMicrophone.list_usb_devices() == ["plughw:CARD=SomeCard,DEV=0"]

    def test_default_device_resolves_when_pipewire_does_not_expose_it(self, mock_pw_dump, mock_usb_cards):
        mock_pw_dump(usb_ids=())
        mock_usb_cards(0)

        assert ALSAMicrophone(device=0).device_stable_ref == "plughw:CARD=SomeCard,DEV=0"

    def test_default_device_warns_once_when_pipewire_does_not_expose_it(self, mock_pw_dump, mock_usb_cards):
        mock_pw_dump(usb_ids=())
        mock_usb_cards(0)

        with patch("arduino.app_peripherals.microphone.alsa_microphone.logger.warning") as warning:
            ALSAMicrophone(device=0)

        warnings = [call for call in warning.call_args_list if "not exposed by PipeWire" in call.args[0]]
        assert len(warnings) == 1

    def test_alsa_microphones_follow_pipewire_ones_without_duplicates(self, mock_pw_dump, mock_usb_cards):
        mock_pw_dump(usb_ids=(50,))  # SomeCard only
        mock_usb_cards(0, 1)

        assert ALSAMicrophone.list_usb_devices() == ["plughw:CARD=SomeCard,DEV=0", "plughw:CARD=AnotherCard,DEV=0"]

    def test_lists_usb_microphones_without_pipewire(self, mock_usb_cards):
        mock_usb_cards(1)

        with patch("arduino.app_peripherals.microphone.utils.subprocess.run", side_effect=FileNotFoundError):
            assert ALSAMicrophone.list_usb_devices() == ["plughw:CARD=AnotherCard,DEV=0"]

    def test_non_usb_cards_are_not_listed(self, mock_pw_dump):
        # The fixture reports no USB card in sysfs, as for a built-in codec.
        mock_pw_dump(usb_ids=())

        assert ALSAMicrophone.list_usb_devices() == []

    def test_lists_usb_microphones_on_cards_with_gap(self, mock_pw_dump, mock_usb_cards, cards_with_gap):
        mock_pw_dump(usb_ids=(50, 60), usb_cards=(0, 2))
        mock_usb_cards(0, 2)

        assert ALSAMicrophone.list_usb_devices() == ["plughw:CARD=SomeCard,DEV=0", "plughw:CARD=AnotherCard,DEV=0"]


class TestUsbPcmDevicesFromSysfs:
    """USB PCM devices come from the sysfs sound class, in card and device order."""

    def test_lists_pcm_devices_of_usb_cards_only(self, tmp_path, monkeypatch):
        sound_class = tmp_path / "class" / "sound"
        sound_class.mkdir(parents=True)
        cards = {
            "devices/platform/sound/sound/card0": ["pcmC0D0c", "pcmC0D0p", "controlC0"],
            "devices/xhci-hcd.2.auto/usb1/1-1/1-1:1.0/sound/card1": ["pcmC1D1c", "pcmC1D0p", "pcmC1D0c", "controlC1"],
        }
        for card_path, entries in cards.items():
            for entry in entries:
                (tmp_path / card_path / entry).mkdir(parents=True)
                try:
                    (sound_class / entry).symlink_to(tmp_path / card_path / entry, target_is_directory=True)
                except OSError:
                    pytest.skip("symlinks are not available on this system")
        monkeypatch.setattr("arduino.app_peripherals.microphone.alsa_microphone._SYSFS_SOUND", str(sound_class))

        assert _usb_pcm_devices("c") == [(1, 0), (1, 1)]
        assert _usb_pcm_devices("p") == [(1, 0)]

    def test_missing_sysfs_lists_nothing(self, tmp_path, monkeypatch):
        monkeypatch.setattr("arduino.app_peripherals.microphone.alsa_microphone._SYSFS_SOUND", str(tmp_path / "missing"))

        assert _usb_pcm_devices("c") == []


class TestALSAMicrophoneJackResolution:
    """Built-in (jack) resolution to a pipewire:NODE stable ref, gated on media-carrier."""

    @pytest.fixture
    def media_carrier(self, monkeypatch):
        monkeypatch.setenv("CONFIGURED_CARRIERS", "media-carrier")

    @pytest.fixture(autouse=True)
    def _clear_carrier(self, monkeypatch):
        monkeypatch.delenv("CONFIGURED_CARRIERS", raising=False)

    def test_list_jack_devices_requires_media_carrier(self, mock_pw_dump):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        # Without media carrier the built-in mic is not exposed.
        assert ALSAMicrophone.list_jack_devices() == []

    def test_list_jack_devices_under_media_carrier(self, mock_pw_dump, media_carrier):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        assert ALSAMicrophone.list_jack_devices() == ["pipewire:NODE=alsa_input.platform-sound.Source-52"]

    def test_list_devices_combines_usb_and_jack(self, mock_pw_dump, media_carrier):
        mock_pw_dump(usb_ids=(50,), builtin_ids=(52,))

        assert ALSAMicrophone.list_devices() == ["plughw:CARD=SomeCard,DEV=0", "pipewire:NODE=alsa_input.platform-sound.Source-52"]

    def test_list_jack_devices_returns_all_builtin_nodes(self, mock_pw_dump, media_carrier):
        mock_pw_dump(usb_ids=(), builtin_ids=(52, 54))

        assert ALSAMicrophone.list_jack_devices() == [
            "pipewire:NODE=alsa_input.platform-sound.Source-52",
            "pipewire:NODE=alsa_input.platform-sound.Source-54",
        ]

    def test_list_jack_devices_excludes_bluetooth_and_hdmi(self, mock_pw_dump, media_carrier):
        mock_pw_dump(builtin_ids=(54,), bluetooth_ids=(50,), hdmi_ids=(52,))

        assert ALSAMicrophone.list_jack_devices() == ["pipewire:NODE=alsa_input.platform-sound.Source-54"]

    def test_second_jack_resolves_to_second_builtin_node(self, mock_pw_dump, media_carrier):
        mock_pw_dump(usb_ids=(), builtin_ids=(52, 54))

        mic = ALSAMicrophone(device="jack:2")
        assert mic.device_stable_ref == "pipewire:NODE=alsa_input.platform-sound.Source-54"

    def test_jack_resolves_to_pipewire_node(self, mock_pw_dump, media_carrier):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        mic = ALSAMicrophone(device="jack:1")
        assert mic.device_stable_ref == "pipewire:NODE=alsa_input.platform-sound.Source-52"

    def test_jack_name_uses_pipewire_description(self, mock_pw_dump, media_carrier):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        mic = ALSAMicrophone(device="jack:1")
        assert mic.name == "Built-in Audio 52"

    def test_jack_name_falls_back_to_node_ref_without_description(self):
        # An explicit pipewire node absent from pw-dump keeps the technical ref as name.
        mic = ALSAMicrophone(device="pipewire:NODE=unknown.node")
        assert mic.name == "pipewire:NODE=unknown.node"

    def test_jack_opens_pipewire_device(self, mock_pw_dump, media_carrier, pcm_registry):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        mic = ALSAMicrophone(device="jack:1")
        mic.start()

        assert pcm_registry.get_last_instance().device == "pipewire:NODE=alsa_input.platform-sound.Source-52"
        assert mic._is_device_disconnected() is False

    def test_second_jack_unsupported(self, mock_pw_dump, media_carrier):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        with pytest.raises(MicrophoneOpenError):
            ALSAMicrophone(device="jack:2")

    def test_jack_off_media_carrier_raises(self, mock_pw_dump):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        with pytest.raises(MicrophoneOpenError):
            ALSAMicrophone(device="jack:1")

    def test_ordinal_falls_back_to_jack_under_media_carrier(self, mock_pw_dump, media_carrier):
        # No USB, one built-in: the first plugged mic is the jack device.
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        assert ALSAMicrophone(device=0).device_stable_ref == "pipewire:NODE=alsa_input.platform-sound.Source-52"

    def test_ordinal_no_jack_fallback_off_media_carrier(self, mock_pw_dump):
        # Without media carrier there is no jack fallback, so an ordinal with no USB raises.
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        with pytest.raises(MicrophoneOpenError):
            ALSAMicrophone(device=0)

    def test_explicit_pipewire_node_passthrough(self, pcm_registry):
        mic = ALSAMicrophone(device="pipewire:NODE=unknown.node")
        assert mic.device_stable_ref == "pipewire:NODE=unknown.node"

        mic.start()
        assert pcm_registry.get_last_instance().device == "pipewire:NODE=unknown.node"

    @pytest.mark.parametrize(
        "device",
        [
            "pipewire",  # Bare default PipeWire device
            "pipewire:NODE=unknown.node",  # Explicit PipeWire node
        ],
    )
    def test_pipewire_opens_as_direct_device(self, pcm_registry, device):
        """Both the bare 'pipewire' string and 'pipewire:NODE=...' open as-is without runtime resolution."""
        mic = ALSAMicrophone(device=device)
        assert mic.device_stable_ref == device

        mic.start()

        # The stable ref is handed to ALSA verbatim, no plug_card_* remapping.
        assert pcm_registry.get_last_instance().device == device
        # PipeWire devices are always considered present.
        assert mic._is_device_disconnected() is False


class TestNthPluggedMicrophone:
    """External behavior of _nth_plugged_microphone device resolution."""

    def test_usb_first_without_carrier(self, mock_pw_dump):
        mock_pw_dump(usb_ids=(50,), builtin_ids=(52,))

        assert _nth_plugged_microphone(0) == "plughw:CARD=SomeCard,DEV=0"

    def test_out_of_range_without_carrier_raises(self, mock_pw_dump):
        mock_pw_dump(usb_ids=(50,), builtin_ids=(52,))

        # Second position has no USB device and there is no built-in fallback without media carrier.
        with pytest.raises(MicrophoneOpenError):
            _nth_plugged_microphone(1)

    def test_counts_usb_microphones_pipewire_does_not_expose(self, mock_pw_dump, mock_usb_cards):
        mock_pw_dump(usb_ids=(50,))
        mock_usb_cards(0, 1)

        assert _nth_plugged_microphone(1) == "plughw:CARD=AnotherCard,DEV=0"

    def test_usb_precedence_under_media_carrier(self, mock_pw_dump, monkeypatch):
        monkeypatch.setenv("CONFIGURED_CARRIERS", "media-carrier")
        mock_pw_dump(usb_ids=(50,), builtin_ids=(52,))

        assert _nth_plugged_microphone(0) == "plughw:CARD=SomeCard,DEV=0"

    def test_jack_fallback_under_media_carrier(self, mock_pw_dump, monkeypatch):
        monkeypatch.setenv("CONFIGURED_CARRIERS", "media-carrier")
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        assert _nth_plugged_microphone(0) == "pipewire:NODE=alsa_input.platform-sound.Source-52"

    def test_index_spans_usb_then_jack_under_media_carrier(self, mock_pw_dump, monkeypatch):
        monkeypatch.setenv("CONFIGURED_CARRIERS", "media-carrier")
        mock_pw_dump(usb_ids=(50,), builtin_ids=(52,))

        assert _nth_plugged_microphone(1) == "pipewire:NODE=alsa_input.platform-sound.Source-52"

    def test_second_jack_is_addressable_under_media_carrier(self, mock_pw_dump, monkeypatch):
        monkeypatch.setenv("CONFIGURED_CARRIERS", "media-carrier")
        mock_pw_dump(usb_ids=(), builtin_ids=(52, 54))

        assert _nth_plugged_microphone(1) == "pipewire:NODE=alsa_input.platform-sound.Source-54"

    def test_out_of_range_jack_index_raises_under_media_carrier(self, mock_pw_dump, monkeypatch):
        monkeypatch.setenv("CONFIGURED_CARRIERS", "media-carrier")
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        with pytest.raises(MicrophoneOpenError):
            _nth_plugged_microphone(1)

    def test_no_jack_fallback_without_carrier(self, mock_pw_dump):
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        with pytest.raises(MicrophoneOpenError):
            _nth_plugged_microphone(0)

    def test_no_jack_fallback_for_other_carrier(self, mock_pw_dump, monkeypatch):
        monkeypatch.setenv("CONFIGURED_CARRIERS", "some-other-carrier")
        mock_pw_dump(usb_ids=(), builtin_ids=(52,))

        with pytest.raises(MicrophoneOpenError):
            _nth_plugged_microphone(0)

    def test_no_devices_raises(self, mock_pw_dump):
        mock_pw_dump(usb_ids=(), builtin_ids=())

        with pytest.raises(MicrophoneOpenError):
            _nth_plugged_microphone(0)
