# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import math
import os
import re
import time
from typing import Any

import alsaaudio
import numpy as np

from .base_microphone import BaseMicrophone, FormatPlain, FormatPacked
from .errors import MicrophoneError, MicrophoneOpenError, MicrophoneReadError, MicrophoneConfigError
from .utils import has_media_carrier, list_audio_sources, node_description
from arduino.app_utils.logger import Logger

logger = Logger("ALSAMicrophone")

_SYSFS_SOUND = "/sys/class/sound"

# Chunks the device keeps when none is asked for (ALSA default)
_DEFAULT_PERIODS = 4

# Audio a shared device is asked to keep when backlog_s is not given. The shared device
# delivers short pieces, so four of them would be too little for an app that is late.
_SHARED_BACKLOG_S = 0.5


class ALSAMicrophone(BaseMicrophone):
    """
    ALSA (Advanced Linux Sound Architecture) microphone implementation.

    This class handles local audio capture devices on Linux systems using ALSA.
    """

    from .microphone import Microphone

    def __init__(
        self,
        device: str | int = 0,
        sample_rate: int = Microphone.RATE_16K,
        channels: int = Microphone.CHANNELS_MONO,
        format: FormatPlain | FormatPacked = np.int16,
        buffer_size: int = Microphone.BUFFER_SIZE_BALANCED,
        shared: bool = True,
        auto_reconnect: bool = True,
        backlog_s: float | None = None,
    ) -> None:
        """
        Initialize ALSA microphone.

        Args:
            device (Union[str, int]): ALSA device identifier. Can be:
                - int | str: ordinal index of the n-th plugged microphone, USB first then
                    built-in (jack) under media carrier (e.g., 0, 1, "0", "1", ...)
                - str: device name (e.g., "plughw:CARD=MyCard,DEV=0", "hw:0,0", "CARD=MyCard,DEV=0")
                - str: device file path (e.g., "/dev/snd/by-id/usb-My-Device-00")
                - str: Microphone.USB_MIC_x / Microphone.JACK_MIC_x macros
                Default: 0.
            sample_rate (int): Sample rate in Hz (default: 16000).
            channels (int): Number of audio channels (default: 1).
            format (FormatPlain | FormatPacked): Audio format as one of:
                - Type classes: np.int16, np.float32, np.uint8
                - dtype objects: np.dtype('<i2'), np.dtype('>f4')
                - Strings: 'int16', '<i2', '>f4', 'float32'
                - Tuple of (format, is_packed): to specify if the format is packed (e.g. 24-bit audio)
                Default: np.int16 - 16-bit signed platform-endian.
            buffer_size (int): Size of the audio buffer, in frames: every chunk returned
                by the microphone has this size. When the device delivers audio in pieces
                of another size, they are regrouped (default: 1024).
            shared (bool): ALSA device sharing mode.
                - False: Opens the device in exclusive mode
                    but another application will fail when this instance is using the device.
                - True: Opens the device in shared mode to allow other applications to use
                    it at the same time. Will fail when another
                    instance is already using the device in exclusive mode.
                Default: True.
            auto_reconnect (bool, optional): Enable automatic reconnection on failure.
                Default: True.
            backlog_s (float, optional): How much audio, in seconds, the device keeps
                while the app is not reading. When the app is late for longer than this,
                the audio captured in the meantime is lost. It is a reserve used only
                when the app falls behind: it adds no delay while the app keeps up.
                It applies to every device (exclusive, shared and PipeWire). If the
                device can't keep that much, a warning tells how much it keeps: a
                device opened with shared=True keeps a fixed amount, which is the
                same for all the applications that share it.
                - None: the device keeps four chunks of buffer_size, or as much as
                    it can when opened with shared=True.
                Default: None.

        Raises:
            MicrophoneConfigError: If the format is not supported or backlog_s is not a positive number.
        """
        super().__init__(sample_rate, channels, format, buffer_size, auto_reconnect)

        if backlog_s is not None and not (math.isfinite(backlog_s) and backlog_s > 0):
            raise MicrophoneConfigError(f"backlog_s must be a positive number of seconds or None, got {backlog_s!r}")

        try:
            self.device_stable_ref = self._resolve_stable_ref(device)  # e.g., "plughw:CARD=MyMic,DEV=0"
            self.name = self._resolve_name(self.device_stable_ref)  # Override parent name with a human-readable name
        except MicrophoneError:
            raise  # Already a typed config/open error
        except Exception as e:
            raise MicrophoneOpenError(f"Failed to look for microphone device '{device}': {e}")
        self.shared = shared
        self.backlog_s = backlog_s
        self.logger = logger
        requested = "" if device == self.device_stable_ref else f" (requested as {device!r})"
        logger.info(f"Using microphone {self.device_stable_ref}{requested}")

        self._pcm: alsaaudio.PCM | None = None

        # The device can deliver audio in pieces of a size other than buffer_size: they are regrouped
        self._device_chunk = self.buffer_size
        self._pending = np.empty(0, dtype=self.format)

        self._last_reconnection_attempt = 0.0  # Used for auto-reconnection when _read_audio is called

    @property
    def _alsa_format_idx(self) -> int:
        """Get the ALSA format index corresponding to the current numpy dtype format."""
        return getattr(alsaaudio, "PCM_FORMAT_" + self._alsa_format_name)

    @property
    def _alsa_format_name(self) -> str:
        """Get the ALSA format string corresponding to the current numpy dtype format."""
        return _dtype_to_alsa_format_name(self.format, self.format_is_packed)

    @staticmethod
    def list_devices() -> list[str]:
        """
        Return all the available microphones as full ALSA device paths.

        Returns:
            list: Available microphones as full ALSA device paths.
        """
        return ALSAMicrophone.list_usb_devices() + ALSAMicrophone.list_jack_devices()

    @staticmethod
    def list_usb_devices() -> list[str]:
        """
        Return only the available USB microphones as full ALSA device paths.

        The microphones exposed by PipeWire come first, in its discovery order.
        USB capture devices PipeWire doesn't expose (no PipeWire session, or a card
        profile without input) follow in ALSA card order, since they are opened
        through ALSA anyway.

        Returns:
            list: Available USB microphones as full ALSA device paths.
        """
        usb_devices: list[str] = []
        try:
            usb_sources, _ = list_audio_sources()
            card_names = _alsa_card_names()
            for source in usb_sources:
                props = source.get("info", {}).get("props", {})
                card_name = card_names.get(props.get("api.alsa.pcm.card"))
                if card_name is None:
                    continue
                device_idx = _alsa_path_device_index(props.get("api.alsa.path", ""))
                usb_devices.append(f"plughw:CARD={card_name},DEV={device_idx}")
        except Exception as e:
            logger.error(f"Error listing USB microphones: {e}")

        for device in _alsa_usb_capture_devices():
            if device not in usb_devices:
                logger.warning(f"USB microphone {device} is not exposed by PipeWire (card profile without input?), listing it from ALSA")
                usb_devices.append(device)

        return usb_devices

    @staticmethod
    def list_jack_devices() -> list[str]:
        """
        Return only the supported built-in (jack) microphones as full ALSA device
        paths.

        Note: built-in microphones can't be enumerated like USB ones, so always
        ensure that they are plugged in and available before using them.

        Returns:
            list: Supported built-in (jack) microphones as full ALSA device paths.
        """
        if not has_media_carrier():
            return []

        try:
            _, builtin_sources = list_audio_sources()
        except Exception as e:
            logger.error(f"Error listing jack microphones: {e}")
            return []

        node_names = (source.get("info", {}).get("props", {}).get("node.name") for source in builtin_sources)
        return [f"pipewire:NODE={name}" for name in node_names if name]

    def _resolve_stable_ref(self, identifier: str | int) -> str:
        """
        Resolve a microphone identifier to a full ALSA device path that is stable
        across reconnections and that doesn't depend on current running system state.

        The returned path is always one of:
            - "plughw:CARD=<name>,DEV=<n>" for card-based devices (USB and explicit),
            - "pipewire:NODE=<node.name>" for built-in (jack) devices.

        Args:
            identifier: Microphone identifier

        Returns:
            str: stable reference to the microphone as a full ALSA device path

        Raises:
            MicrophoneConfigError: If the identifier is of an unsupported type or format
            MicrophoneOpenError: If the requested microphone is not available
        """
        match identifier:
            case str() if not identifier.isdigit():
                pass  # A device name or path, resolved below
            case int() | str():
                # An ordinal index selects the n-th plugged microphone
                return _nth_plugged_microphone(int(identifier))
            case _:
                raise MicrophoneConfigError(f"Invalid device type: {type(identifier)}")

        # Complete device strings are opened as given
        if identifier.startswith("pipewire"):
            return identifier
        if identifier.startswith("jack:"):
            return self._resolve_jack_ref(identifier)
        if identifier.startswith("usb:"):
            return self._resolve_usb_ref(identifier)

        # Everything else resolves to a card-based device
        capture_devices = self._alsa_capture_devices()
        if not capture_devices:
            raise MicrophoneOpenError("No ALSA microphones found")

        resolved = self._resolve_card_ref(identifier)
        if resolved not in capture_devices:
            raise MicrophoneOpenError(f"Resolved device '{resolved}' not found among available ALSA devices")
        return resolved

    def _resolve_card_ref(self, identifier: str) -> str:
        """
        Resolve an explicit card-based identifier to a full ALSA device path.

        Args:
            identifier: Card-based identifier to resolve. Supported inputs:
                - str: "/dev/snd/by-id/..." symlink.
                - str: "hw:<card>,<dev>[,<subdev>]" (or with "plughw:" prefix), where <card> is an index
                  or a name. The subdevice, if any, is ignored.
                - str: "CARD=<name>,DEV=<n>" (with or without a prefix).

        Returns:
            str: stable reference in "plughw:CARD=<name>,DEV=<n>" format

        Raises:
            MicrophoneConfigError: If the identifier format is unsupported
            MicrophoneOpenError: If the referenced device is not available
        """
        if identifier.startswith("/dev/snd/by-id"):
            # Already a stable link, resolve audio device following the symlink
            if not os.path.exists(identifier):
                raise MicrophoneOpenError(f"{identifier} does not exist")
            device_path = os.path.realpath(identifier)  # Resolves to /dev/snd/controlCX
            base_name = os.path.basename(device_path)
            if base_name.startswith("controlC") and base_name[8:].isdigit():
                return f"plughw:CARD={self._resolve_name(int(base_name[8:]))},DEV=0"

        card_name_match = re.match(r"^(.+:)?CARD=([^,]+),DEV=(\d+)$", identifier)
        if card_name_match:
            return f"plughw:CARD={card_name_match.group(2)},DEV={int(card_name_match.group(3))}"

        card_match = re.match(r"^(.+:)?([^,=]+),(\d+)(,\d+)?$", identifier)
        if card_match:
            card = card_match.group(2)
            card_name = self._resolve_name(int(card)) if card.isdigit() else card
            if card_match.group(4):
                logger.warning(f"Subdevice in '{identifier}' is ignored, the whole device will be used")
            return f"plughw:CARD={card_name},DEV={int(card_match.group(3))}"

        raise MicrophoneConfigError(f"Unsupported device identifier: {identifier}")

    def _resolve_usb_ref(self, identifier: str) -> str:
        """
        Resolve a "usb:X" shorthand to a full ALSA device path.

        Args:
            identifier: USB microphone shorthand (e.g. "usb:1")

        Returns:
            str: stable reference in "plughw:CARD=<name>,DEV=<n>" format

        Raises:
            MicrophoneOpenError: If no matching USB microphone is available
        """
        usb_index = int(identifier.removeprefix("usb:")) - 1
        usb_devices = self.list_usb_devices()
        if not usb_devices:
            raise MicrophoneOpenError("No USB microphones found")
        if usb_index < 0 or usb_index >= len(usb_devices):
            raise MicrophoneOpenError(f"USB microphone index {usb_index + 1} out of range. Available: 1-{len(usb_devices)}")
        return usb_devices[usb_index]

    def _resolve_jack_ref(self, identifier: str) -> str:
        """
        Resolve a "jack:X" shorthand to a PipeWire node stable reference.

        Args:
            identifier: jack microphone shorthand (e.g. "jack:1")

        Returns:
            str: stable reference in full ALSA format ("pipewire:NODE=<node.name>")

        Raises:
            MicrophoneOpenError: If no matching jack microphone is available
        """
        jack_index = int(identifier.removeprefix("jack:")) - 1
        jack_devices = self.list_jack_devices()
        if not jack_devices:
            raise MicrophoneOpenError("No jack microphones found")
        if jack_index < 0 or jack_index >= len(jack_devices):
            raise MicrophoneOpenError(f"Jack microphone index {jack_index + 1} out of range. Available: 1-{len(jack_devices)}")
        return jack_devices[jack_index]

    def _resolve_runtime_ref(self, device_stable_ref: str) -> tuple[int, int]:
        """
        Resolve an ALSA device name to runtime card and device indexes that
        depend on current running system state.

        Args:
            device_stable_ref: ALSA device name in "[prefix:]CARD=<name>,DEV=<n>" format

        Returns:
            tuple: (card_index, device_index)
                - card_index (int): ALSA card index
                - device_index (int): ALSA device index

        Raises:
            RuntimeError: If microphone can't be resolved
        """
        card_indexes = alsaaudio.card_indexes()
        if len(card_indexes) == 0:
            raise RuntimeError("No ALSA sound cards found")

        match = re.match(r"^(.+:)?CARD=([^,]+),DEV=(\d+)$", device_stable_ref)
        if match:
            try:
                card_name = match.group(2)
                device_index = int(match.group(3))
                for card_idx, curr_card_name in zip(card_indexes, alsaaudio.cards()):
                    if curr_card_name == card_name:
                        return card_idx, device_index

            except Exception as e:
                raise RuntimeError(f"Failed to resolve microphone runtime ref from stable ref {device_stable_ref}: {e}")

        raise RuntimeError(f"Invalid device reference for name resolution: {device_stable_ref}")

    def _resolve_name(self, device_ref: str | int) -> str:
        """
        Resolve a human-readable name for the microphone whose stable path or index
        is provided by looking at ALSA card names.

        Args:
            device_ref (str | int): ALSA device name (str) or card index (int)

        Returns:
            str: compact, human readable name

        Raises:
            MicrophoneOpenError: If the device name can't be resolved
        """
        if isinstance(device_ref, str):
            if device_ref == "pipewire":
                return "pipewire"
            if device_ref.startswith("pipewire:"):
                node_match = re.match(r"^pipewire:NODE=(.+)$", device_ref)
                if node_match:
                    return node_description(node_match.group(1)) or device_ref
                return device_ref

            # This is a card stable refs like "plughw:CARD=MyDevice,DEV=0" or "CARD=MyDevice,DEV=0"
            match = re.match(r"^(.+:)?CARD=([^,]+),DEV=(\d+)$", device_ref)
            if match:
                try:
                    card_name = match.group(2)
                    return card_name
                except Exception as e:
                    raise MicrophoneOpenError(f"Failed to resolve microphone name from stable ref {device_ref}: {e}")

        else:
            # This is an ALSA card index, which can have gaps after unplugs
            card_names = _alsa_card_names()
            if device_ref not in card_names:
                raise MicrophoneOpenError(f"Card index {device_ref} not found. Available: {sorted(card_names)}")
            return card_names[device_ref]

        raise MicrophoneOpenError(f"Invalid device reference for name resolution: {device_ref} (type:{type(device_ref)})")

    def _alsa_capture_devices(self) -> list[str]:
        """
        Return a list of available ALSA microphones (plughw only) as full
        "plughw:CARD=<name>,DEV=<n>" device paths. This is a cheap lookup used
        to detect USB hot-unplug.

        Returns:
            list: ALSA capture devices as full ALSA device paths.
        """
        devices = []
        try:
            for dev in alsaaudio.pcms(alsaaudio.PCM_CAPTURE):
                if dev.startswith("plughw:CARD="):
                    devices.append(dev)
        except Exception as e:
            logger.error(f"Error retrieving ALSA devices: {e}")
            return []

        return devices

    def _open_microphone(self) -> None:
        """Open the ALSA PCM device."""
        logger.debug(f"Opening PCM device: {self.device_stable_ref}")

        try:
            if re.match(r"^pipewire($|:)", self.device_stable_ref):
                device = self.device_stable_ref  # PipeWire already shares the device
            elif self.shared:
                card_idx, device_idx = self._resolve_runtime_ref(self.device_stable_ref)
                device = f"plug_card_{card_idx}_dev_{device_idx}_mic"
            else:
                card_idx, device_idx = self._resolve_runtime_ref(self.device_stable_ref)
                device = f"plughw:CARD={card_idx},DEV={device_idx}"

            if self.backlog_s is not None:
                info = self._open_pcm_with_backlog(device, self.backlog_s)
            elif device.startswith("plug_card_"):
                info = self._open_pcm_with_backlog(device, _SHARED_BACKLOG_S, warn=False)
            else:
                info = self._open_pcm(device)

            actual_rate = info["rate"]
            if self.sample_rate != actual_rate:
                logger.warning(f"Requested sample rate {self.sample_rate}Hz not supported by {device}. Using {actual_rate}Hz instead.")
                self.sample_rate = actual_rate

            actual_channels = info["channels"]
            if self.channels != actual_channels:
                logger.warning(f"Requested channels {self.channels} not supported by {device}. Using {actual_channels} instead.")
                self.channels = actual_channels

            actual_format_name = info["format_name"]
            if self._alsa_format_idx != info["format"]:
                logger.warning(f"Requested format {self._alsa_format_name} not supported by {device}. Using {actual_format_name} instead.")
                self.format = _alsa_format_name_to_dtype(actual_format_name)

            self._device_chunk = info["period_size"]
            self._pending = np.empty(0, dtype=self.format)
            if self.buffer_size != self._device_chunk:
                logger.debug(f"{device} delivers pieces of {self._device_chunk} frames: regrouping them into chunks of {self.buffer_size}.")

        except MicrophoneOpenError:
            raise

        except alsaaudio.ALSAAudioError as e:
            if "busy" in str(e):
                raise MicrophoneOpenError(f"Microphone is busy. Close other audio applications and try again. ({self.device_stable_ref})")
            else:
                raise RuntimeError(f"ALSA error opening microphone: {e}")

        except Exception as e:
            raise RuntimeError(f"Unexpected error opening microphone: {e}")

        logger.debug(f"PCM opened with params: {device}, {self.sample_rate}Hz, {self.channels}ch, {self.format}, {self.buffer_size} frames/IO")

    def _open_pcm(self, device: str, periods: int | None = None) -> dict[str, Any]:
        """
        Open the capture device, keeping the given number of chunks (the ALSA default when None).

        Returns:
            dict: The actual parameters of the open device.
        """
        extra = {} if periods is None else {"periods": periods}
        pcm = alsaaudio.PCM(
            type=alsaaudio.PCM_CAPTURE,
            mode=alsaaudio.PCM_NORMAL,
            device=device,
            rate=self.sample_rate,
            channels=self.channels,
            format=self._alsa_format_idx,
            periodsize=self.buffer_size,
            **extra,
        )
        self._pcm = pcm
        return pcm.info()

    def _open_pcm_with_backlog(self, device: str, backlog_s: float, warn: bool = True) -> dict[str, Any]:
        """
        Open the capture device so that it keeps at least backlog_s seconds of audio.

        The device keeps a number of chunks, so the number is worked out from the
        chunk size. A device can use a chunk size or a sample rate other than the
        requested ones (the shared device always uses its own chunk size): in that
        case the number is worked out again from the actual values and the device
        is reopened. A device that can't keep that much is used anyway, with a
        warning unless warn is False.

        Returns:
            dict: The actual parameters of the open device.
        """
        periods = max(_DEFAULT_PERIODS, math.ceil(backlog_s * self.sample_rate / self.buffer_size))
        try:
            info = self._open_pcm(device, periods)
        except alsaaudio.ALSAAudioError as e:
            if "busy" in str(e):
                raise
            if warn:
                logger.warning(f"{device} can't keep {backlog_s:g}s of audio ({e}). Using the default instead.")
            return self._open_pcm(device)

        wanted_frames = math.ceil(backlog_s * info["rate"])
        kept_frames: int = info.get("buffer_size", 0)

        if kept_frames < wanted_frames:
            actual_periods = max(_DEFAULT_PERIODS, math.ceil(wanted_frames / info["period_size"]))
            if actual_periods != periods:
                self._close_microphone()
                try:
                    info = self._open_pcm(device, actual_periods)
                except alsaaudio.ALSAAudioError as e:
                    if "busy" in str(e):
                        raise
                    info = self._open_pcm(device, periods)
                kept_frames = info.get("buffer_size", 0)

        if warn and kept_frames < wanted_frames:
            kept_s = kept_frames / info["rate"]
            logger.warning(f"Requested backlog_s {backlog_s:g}s not supported by {device}. Using {kept_s:.3g}s instead.")

        return info

    def _close_microphone(self) -> None:
        """Close the ALSA PCM device."""
        if self._pcm is not None:
            try:
                self._pcm.close()
            except Exception as e:
                logger.warning(f"Error closing PCM device: {e}")
            finally:
                self._pcm = None
                self._pending = np.empty(0, dtype=self.format)

    def _read_audio(self) -> np.ndarray | None:
        """
        Read a single audio chunk of buffer_size frames from the ALSA microphone.

        The pieces delivered by the device are regrouped when they have another
        size: short ones are joined, long ones are split and the rest is kept
        for the next chunk.
        """
        if self._device_chunk == self.buffer_size and len(self._pending) == 0:
            return self._read_piece()

        wanted = self.buffer_size * self.channels
        while len(self._pending) < wanted:
            piece = self._read_piece()
            if piece is None:
                return None
            self._pending = np.concatenate((self._pending, piece))

        chunk = self._pending[:wanted]
        self._pending = self._pending[wanted:].copy()
        return chunk

    def _read_piece(self) -> np.ndarray | None:
        """
        Read a single piece of audio from the ALSA microphone, of the size the device delivers.

        Automatically attempts to reconnect if the device is disconnected
        until the device is available again.
        """
        try:
            if self._pcm is None:
                if not self.auto_reconnect:
                    return None

                # Prevent spamming connection attempts
                current_time = time.monotonic()
                elapsed = current_time - self._last_reconnection_attempt
                if elapsed < self.auto_reconnect_delay:
                    time.sleep(self.auto_reconnect_delay - elapsed)
                self._last_reconnection_attempt = current_time

                self._open_microphone()
                self.logger.info(f"Successfully reopened microphone {self.name}")

            pcm = self._pcm
            if pcm is None:
                raise MicrophoneReadError("Microphone is not open")
            length, audio_chunk = pcm.read()
            if length == 0:
                self.logger.debug("No audio data read from PCM device.")
                return None

            try:
                return np.frombuffer(audio_chunk, dtype=self.format)
            except Exception as e:
                raise MicrophoneReadError(f"Error converting PCM data to numpy array: {e}")

        except (alsaaudio.ALSAAudioError, MicrophoneOpenError, MicrophoneReadError, Exception) as e:
            if self._is_device_disconnected():
                self.logger.error(
                    f"Failed to read from microphone {self.name}: {e}."
                    f"{' Retrying...' if self.auto_reconnect else ' Auto-reconnect is disabled, please restart the app.'}"
                )
                self._close_microphone()
                return None

            self.logger.error(f"Unexpected error reading audio chunk: {e}")
            return None

    def _is_device_disconnected(self) -> bool:
        """Check if the device is still in the available devices list."""
        if self.device_stable_ref.startswith("pipewire"):
            # Built-in devices are always present
            return False

        try:
            devices = self._alsa_capture_devices()
            return self.device_stable_ref not in devices
        except Exception as e:
            logger.debug(f"Error checking device status: {e}")
            return True  # Assume disconnected if we can't check


def _nth_plugged_microphone(idx: int) -> str:
    """
    Find the n-th plugged microphone, regardless of whether it is already in use.

    The index spans USB microphones first, then jack microphones, if supported
    by the current platform.

    Args:
        idx (int): Index of the microphone to select (0-based).

    Returns:
        str: Stable reference of the n-th plugged microphone, as listed by
            list_usb_devices() or list_jack_devices().

    Raises:
        MicrophoneOpenError: If no microphone is plugged at the given index.
    """
    usb_devices = ALSAMicrophone.list_usb_devices()
    usb_count = len(usb_devices)
    if idx < usb_count:
        return usb_devices[idx]

    jack_devices = ALSAMicrophone.list_jack_devices()  # Empty without media carrier
    jack_count = len(jack_devices)
    if idx - usb_count < jack_count:
        return jack_devices[idx - usb_count]

    raise MicrophoneOpenError(
        f"No microphone found at index {idx}: only {usb_count + jack_count} microphone(s) plugged",
        hint="Connect a microphone (or check the audio configuration) and restart the app.",
    )


def _alsa_path_device_index(alsa_path: str) -> int:
    """
    Parse the device index from a PipeWire "api.alsa.path" property.

    Examples: "hw:0" -> 0, "hw:SomeCard,2" -> 2.
    """
    match = re.match(r"^hw:[^,]+,(\d+)$", alsa_path)
    return int(match.group(1)) if match else 0


def _alsa_usb_capture_devices() -> list[str]:
    """
    List the capture devices of USB sound cards, in card and device order.

    Returns:
        list[str]: Capture devices as "plughw:CARD=<name>,DEV=<n>".
    """
    try:
        card_names = _alsa_card_names()
    except Exception as e:
        logger.error(f"Error listing USB microphones via ALSA: {e}")
        return []

    return [f"plughw:CARD={card_names[card]},DEV={dev}" for card, dev in _usb_pcm_devices("c") if card in card_names]


def _alsa_card_names() -> dict[int, str]:
    """
    Map each ALSA card index to its name.

    Card indexes are not positions in alsaaudio.cards(): they keep gaps left by unplugged cards.

    Returns:
        dict[int, str]: Card name by ALSA card index.
    """
    return dict(zip(alsaaudio.card_indexes(), alsaaudio.cards()))


def _usb_pcm_devices(stream: str) -> list[tuple[int, int]]:
    """
    List the (card, device) indexes of the PCM devices of USB sound cards, in order.

    Args:
        stream (str): "c" for capture devices, "p" for playback devices.

    Returns:
        list[tuple[int, int]]: ALSA card and device index of each PCM device.
    """
    # Read from sysfs: ALSA device hints (alsaaudio.pcms) cost ~120 ms on the UNO Q
    try:
        entries = os.listdir(_SYSFS_SOUND)
    except OSError:
        return []

    devices: list[tuple[int, int]] = []
    for entry in entries:
        match = re.fullmatch(rf"pcmC(\d+)D(\d+){stream}", entry)
        # USB devices sit below a "usb<bus>" root hub in the device tree
        if match and re.search(r"[\\/]usb\d+[\\/]", os.path.realpath(os.path.join(_SYSFS_SOUND, entry))):
            devices.append((int(match.group(1)), int(match.group(2))))
    return sorted(devices)


def _dtype_to_alsa_format_name(dtype: np.dtype, is_packed: bool = False) -> str:
    """
    Map numpy dtype to ALSA PCM format name.

    Args:
        dtype: Numpy dtype
        is_packed: Whether the format is packed (e.g., 24-bit audio)

    Returns:
        ALSA format name (e.g., 'S16_LE')

    Raises:
        MicrophoneConfigError: If dtype is unsupported
    """
    kind = dtype.kind
    size = dtype.itemsize
    byteorder = dtype.byteorder

    # Determine endianness: '<' = little, '>' = big, '=' = native, '|' = not applicable
    if byteorder == "=" or byteorder == "|":
        # Native byte order or not applicable (single byte)
        import sys

        byteorder = "<" if sys.byteorder == "little" else ">"

    # Signed integers
    if kind == "i":
        if size == 1:
            return "S8"
        elif size == 2:
            return "S16_LE" if byteorder == "<" else "S16_BE"
        elif size == 4:
            if is_packed:
                return "S24_LE" if byteorder == "<" else "S24_BE"
            return "S32_LE" if byteorder == "<" else "S32_BE"

    # Unsigned integers
    elif kind == "u":
        if size == 1:
            return "U8"
        elif size == 2:
            return "U16_LE" if byteorder == "<" else "U16_BE"
        elif size == 4:
            return "U32_LE" if byteorder == "<" else "U32_BE"

    # Floating point
    elif kind == "f":
        if size == 4:
            return "FLOAT_LE" if byteorder == "<" else "FLOAT_BE"
        elif size == 8:
            return "FLOAT64_LE" if byteorder == "<" else "FLOAT64_BE"

    raise MicrophoneConfigError(f"Unsupported numpy dtype for ALSA: {dtype}")


def _alsa_format_name_to_dtype(alsa_format: str) -> np.dtype:
    """
    Map ALSA PCM format name to numpy dtype.

    Args:
        alsa_format: ALSA format name (e.g., 'S16_LE')

    Returns:
        Numpy dtype object, or None if unsupported

    Raises:
        MicrophoneOpenError: If conversion is unsupported
    """
    # Direct mapping from ALSA format to numpy dtype string
    format_map = {
        "S8": "int8",
        "U8": "uint8",
        "S16_LE": "<i2",
        "S16_BE": ">i2",
        "U16_LE": "<u2",
        "U16_BE": ">u2",
        "S24_LE": "<i4",  # 24-bit packed in 32-bit container
        "S24_BE": ">i4",  # 24-bit packed in 32-bit container
        "S32_LE": "<i4",
        "S32_BE": ">i4",
        "U32_LE": "<u4",
        "U32_BE": ">u4",
        "FLOAT_LE": "<f4",
        "FLOAT_BE": ">f4",
        "FLOAT64_LE": "<f8",
        "FLOAT64_BE": ">f8",
    }

    dtype_str = format_map.get(alsa_format)
    if dtype_str is None:
        raise MicrophoneOpenError(f"Unsupported conversion for ALSA format to numpy dtype: {alsa_format}")

    return np.dtype(dtype_str)
