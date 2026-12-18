# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

"""
Pytest configuration shared by the whole suite.

This file mocks alsaaudio so tests can run on systems without the library installed
(e.g., macOS or Windows which doesn't have ALSA) or without any specific hardware.
"""

import pytest
import sys
from unittest.mock import MagicMock, patch

import numpy as np


# Define a proper exception class for ALSAAudioError that we can use in our mocks
class ALSAAudioError(Exception):
    """Mock ALSA audio error exception."""

    pass


MOCK_CARDS = ["SomeCard", "AnotherCard"]
MOCK_CARD_INDEXES = [i for i in range(len(MOCK_CARDS))]
MOCK_PCMS = ["plughw:CARD=SomeCard,DEV=0", "hw:CARD=SomeCard,DEV=0", "plughw:CARD=AnotherCard,DEV=0", "hw:CARD=AnotherCard,DEV=0"]


class MockPCMRegistry:
    """Registry for tracking MockPCM instances created during tests."""

    def __init__(self):
        self._instances = []

    def register(self, instance):
        """Register a MockPCM instance."""
        self._instances.append(instance)

    def get_last_instance(self):
        """Get the most recently created MockPCM instance."""
        return self._instances[-1] if self._instances else None

    def get_all_instances(self):
        """Get all MockPCM instances created."""
        return self._instances.copy()

    def reset(self):
        """Clear the instance registry."""
        self._instances.clear()


# Global registry for MockPCM instances
_pcm_registry = MockPCMRegistry()


class MockPCM:
    """Mock PCM class that maintains state based on construction parameters and uses MagicMock for call tracking."""

    def __init__(self, type=None, mode=None, device=None, rate=16000, channels=1, format=2, periodsize=1024, periods=4):
        """
        Initialize mock PCM with state tracking.

        Args:
            type: PCM type (e.g., PCM_CAPTURE, PCM_PLAYBACK)
            mode: PCM mode (e.g., PCM_NORMAL)
            device: Device name
            rate: Sample rate in Hz
            channels: Number of channels
            format: Format index (e.g., 2 for S16_LE)
            periodsize: Buffer size / period size
            periods: Number of periods the device keeps
        """
        self.type = type
        self.mode = mode
        self.device = device
        self.rate = rate
        self.channels = channels
        self.format = format
        self.periodsize = periodsize
        self.periods = periods
        self._is_open = True
        self._read_count = 0

        # Wrap methods with MagicMock for automatic call tracking
        self._real_info = self._info_impl
        self._real_read = self._read_impl
        self._real_write = self._write_impl
        self._real_close = self._close_impl

        self.info = MagicMock(side_effect=self._real_info)
        self.read = MagicMock(side_effect=self._real_read)
        self.write = MagicMock(side_effect=self._real_write)
        self.close = MagicMock(side_effect=self._real_close)

        # Register this instance
        _pcm_registry.register(self)

        # Map format indices to format names
        self._format_idx_to_format_name = {
            0: "S8",
            1: "U8",
            2: "S16_LE",
            3: "S16_BE",
            4: "U16_LE",
            5: "U16_BE",
            6: "S24_LE",
            7: "S24_BE",
            8: "U24_LE",
            9: "U24_BE",
            10: "S32_LE",
            11: "S32_BE",
            12: "U32_LE",
            13: "U32_BE",
            14: "FLOAT_LE",
            15: "FLOAT_BE",
            16: "FLOAT64_LE",
            17: "FLOAT64_BE",
        }

        # Map format indices to numpy dtypes
        self._format_idx_to_dtype = {
            0: np.int8,
            1: np.uint8,
            2: np.int16,
            3: np.dtype(">i2"),
            4: np.dtype("<u2"),
            5: np.dtype(">u2"),
            6: np.dtype("<i4"),  # 24-bit stored as 32-bit signed integer
            7: np.dtype(">i4"),  # 24-bit stored as 32-bit signed integer
            8: np.dtype("<u4"),  # 24-bit stored as 32-bit unsigned integer
            9: np.dtype(">u4"),  # 24-bit stored as 32-bit unsigned integer
            10: np.int32,
            11: np.dtype(">i4"),
            12: np.dtype("<u4"),
            13: np.dtype(">u4"),
            14: np.float32,
            15: np.dtype(">f4"),
            16: np.float64,
            17: np.dtype(">f8"),
        }

    def _info_impl(self):
        """Returns PCM device info based on initialization parameters."""
        return {
            "format": self.format,
            "format_name": self._format_idx_to_format_name.get(self.format, "UNKNOWN"),
            "rate": self.rate,
            "channels": self.channels,
            "period_size": self.periodsize,
            "periods": self.periods,
            "buffer_size": self.periodsize * self.periods,
        }

    def _read_impl(self):
        """
        Returns audio data from the mock PCM device.

        Returns:
            tuple: (length, data_bytes) where length is the number of frames read
        """
        if not self._is_open:
            raise ALSAAudioError("PCM device is not open")

        self._read_count += 1

        dtype = self._format_idx_to_dtype.get(self.format, np.int16)
        audio_data = np.arange(self.periodsize, dtype=dtype)

        return (self.periodsize, audio_data.tobytes())

    def _write_impl(self, data: bytes):
        """
        Writes audio data to the mock PCM device.

        Args:
            data: Audio data bytes to write

        Returns:
            int: Number of frames written
        """
        if not self._is_open:
            raise ALSAAudioError("PCM device is not open")

        dtype = self._format_idx_to_dtype.get(self.format, np.int16)
        frames = len(data) // (dtype.itemsize * self.channels)
        return frames

    def _close_impl(self):
        """Closes the mock PCM device."""
        self._is_open = False


# Mock alsaaudio for systems where it's not available (e.g. dev machines, CI)
mock_alsaaudio = MagicMock()

mock_alsaaudio.ALSAAudioError = ALSAAudioError

# Define PCM type constants
mock_alsaaudio.PCM_CAPTURE = 0
mock_alsaaudio.PCM_PLAYBACK = 1

# Define PCM mode constants
mock_alsaaudio.PCM_NORMAL = 0
mock_alsaaudio.PCM_NONBLOCK = 1

# Define PCM format constants
mock_alsaaudio.PCM_FORMAT_S8 = 0
mock_alsaaudio.PCM_FORMAT_U8 = 1
mock_alsaaudio.PCM_FORMAT_S16_LE = 2
mock_alsaaudio.PCM_FORMAT_S16_BE = 3
mock_alsaaudio.PCM_FORMAT_U16_LE = 4
mock_alsaaudio.PCM_FORMAT_U16_BE = 5
mock_alsaaudio.PCM_FORMAT_S24_LE = 6
mock_alsaaudio.PCM_FORMAT_S24_BE = 7
mock_alsaaudio.PCM_FORMAT_U24_LE = 8  # Not supported
mock_alsaaudio.PCM_FORMAT_U24_BE = 9  # Not supported
mock_alsaaudio.PCM_FORMAT_S32_LE = 10
mock_alsaaudio.PCM_FORMAT_S32_BE = 11
mock_alsaaudio.PCM_FORMAT_U32_LE = 12
mock_alsaaudio.PCM_FORMAT_U32_BE = 13
mock_alsaaudio.PCM_FORMAT_FLOAT_LE = 14
mock_alsaaudio.PCM_FORMAT_FLOAT_BE = 15
mock_alsaaudio.PCM_FORMAT_FLOAT64_LE = 16
mock_alsaaudio.PCM_FORMAT_FLOAT64_BE = 17
# Other formats are not supported

# Mock free functions - these return realistic values for the mock environment
mock_alsaaudio.cards = MagicMock(return_value=MOCK_CARDS)
mock_alsaaudio.card_indexes = MagicMock(return_value=MOCK_CARD_INDEXES)


def mock_card_name(idx):
    """Mock card_name function that returns card name and description."""
    if idx < len(MOCK_CARDS):
        return [MOCK_CARDS[idx], f"USB Audio Device {idx}"]
    raise ALSAAudioError(f"Card index {idx} out of range")


mock_alsaaudio.card_name = MagicMock(side_effect=mock_card_name)


def mock_pcms(pcm_type=None):
    """Mock pcms function that returns available PCM devices."""
    # Filter based on type if specified
    if pcm_type == mock_alsaaudio.PCM_CAPTURE:
        return MOCK_PCMS
    elif pcm_type == mock_alsaaudio.PCM_PLAYBACK:
        return MOCK_PCMS  # For simplicity, return same devices
    return MOCK_PCMS


mock_alsaaudio.pcms = MagicMock(side_effect=mock_pcms)

# Mock mixers function - return empty list by default
mock_alsaaudio.mixers = MagicMock(return_value=[])

# Mock PCM constructor - return MockPCM instances
mock_alsaaudio.PCM = MockPCM

sys.modules["alsaaudio"] = mock_alsaaudio


@pytest.fixture
def pcm_registry():
    """
    Fixture that provides a registry for tracking MockPCM instances during tests.

    The registry provides:
    - .get_last_instance() - Get the most recently created PCM instance
    - .get_all_instances() - Get all PCM instances created in the test

    Use standard MagicMock attributes for verification on the returned instances.

    Example:
        def test_pcm_operations(pcm_registry):
            mic = ALSAMicrophone()
            mic.start()

            pcm = pcm_registry.get_last_instance()
            assert pcm.info.call_count >= 1
    """
    _pcm_registry.reset()
    yield _pcm_registry


# Importing arduino.app_utils fails without a router: fake a successful connect for the whole suite.
# Kept out of tests/, where a conftest would put the test packages ahead of arduino.* on sys.path.
from arduino.router_bridge import Bridge

patch.object(Bridge, "connect", return_value=True).start()

from arduino.app_utils.peripheral_registry import Peripherals


@pytest.fixture(autouse=True)
def clean_peripheral_registry():
    """Keep the peripherals built by one test out of the registry seen by the others.

    Peripherals register themselves for automatic release, and the registry is process-wide. Left
    alone, every peripheral built anywhere in this suite would pile up in it and get stopped by the
    interpreter-exit hook, which logs after pytest has torn its logging down.
    """
    Peripherals.clear()
    yield
    Peripherals.clear()


@pytest.fixture(autouse=True)
def clean_edge_impulse_model_info_cache():
    """Keep the Edge Impulse model information fetched by one test out of the others.

    The facade keeps the runner address and model information of each class for the life of the process, so a
    fake model served to one test would otherwise answer the next. Only cleared when a test already imported the
    facade: importing it here would load it for the whole suite.
    """
    yield
    ei = sys.modules.get("arduino.app_internal.core.ei")
    if ei is not None:
        ei._model_info_cache.clear()  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------------------
# Fake Edge Impulse inference service, speaking the socket protocol of the edge-impulse-runner containers
# ---------------------------------------------------------------------------

import os
import queue
import socket
import tempfile
import threading

from arduino.app_internal.edge_impulse import protocol as EI


class FakeInferenceService:
    """A server on a Unix socket that answers OPEN, FRAM and CONF like the real one, with scripted boxes.

    ``models`` maps a model name to its details: ``width``, ``height``, ``resize_mode``, ``labels``, ``model_type``,
    ``slots`` (the frames the client may keep in flight, 1 by default), ``object_tracking`` and ``thresholds`` (the
    blocks a CONF message changes, each with an ``id`` and a ``type``), ``boxes``, a list of boxes in frame
    coordinates (as the real service maps them back) or a callable (seq, image) returning the list or a
    ``{"code", "error"}`` dict for a frame error, ``tracks``, the same for the tracked objects, with their ``id``, and
    ``classes``, a ``{label: score}`` dict or a callable returning one. A connection asking for a confidence, in OPEN
    or CONF, receives only the boxes, tracks and classes reaching it.
    ``frames`` records every (model, seq, image) received, ``configured`` every (model, values) set through CONF,
    ``grant(n)`` sends a SLOT message to every connection.
    """

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="ei-fake-")
        self.socket_path = os.path.join(self.dir, "ei.sock")
        self.models = {}
        self.frames = []
        self.configured = []
        self.reply_delay = 0.0
        self.open_delay = 0.0
        self.opened = threading.Event()
        self.closed = threading.Event()
        self._server = None
        self._threads = []
        self._connections = []
        self._lock = threading.Lock()

    def start(self):
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(self.socket_path)
        self._server.listen(8)
        thread = threading.Thread(target=self._accept, daemon=True)
        thread.start()
        self._threads.append(thread)
        return self

    def stop(self):
        """Stop listening and drop every connection, the service can be started again."""
        if self._server is not None:
            self._server.close()
            self._server = None
        with self._lock:
            connections, self._connections = self._connections, []
        for conn in connections:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)

    def cleanup(self):
        self.stop()
        os.rmdir(self.dir)

    def grant(self, slots):
        """Tell every connection it may keep `slots` frames in flight, as the real service does when it adds an instance."""
        with self._lock:
            for conn in self._connections:
                EI.send_json(conn, EI.SLOTS, {"slots": slots})

    def _accept(self):
        server = self._server  # stop() drops the attribute, the closed socket ends the loop
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with self._lock:
                self._connections.append(conn)
            thread = threading.Thread(target=self._serve, args=(conn,), daemon=True)
            thread.start()
            self._threads.append(thread)

    def _serve(self, conn):
        reader = EI.Reader(conn)
        try:
            kind, payload = reader.read()
            request = EI.parse_json(payload)
            name = request.get("model") if request else None
            if kind != EI.OPEN or name not in self.models:
                EI.send_json(conn, EI.ERROR, {"op": "open", "code": EI.E_UNKNOWN_MODEL, "error": f"model '{name}' not found"})
                return
            model = self.models[name]
            connection = {"confidence": request.get("confidence")}  # shared with the answering thread
            if self.open_delay:
                threading.Event().wait(self.open_delay)
            details = {
                "model": name,
                "project": "fake",
                "width": model["width"],
                "height": model["height"],
                "channels": 3,
                "labels": model.get("labels", []),
                "model_type": model.get("model_type", "object_detection"),
                "resize_mode": model.get("resize_mode", "squash"),
                "object_tracking": model.get("object_tracking", False),
                "thresholds": [dict(block) for block in model.get("thresholds", [])],
                "confidence": connection["confidence"],
                "slots": model.get("slots", 1),
            }
            send_lock = threading.Lock()  # the reader answers CONF while the worker sends results
            with send_lock:
                EI.send_json(conn, EI.OPENED, details)
            self.opened.set()
            # Like the real service, frames are read as they arrive and answered by a worker, so a client with
            # several frames in flight never blocks on the socket while one is being "inferred"
            pending = queue.Queue()
            threading.Thread(target=self._answer, args=(conn, model, connection, pending, send_lock), daemon=True).start()
            while True:
                kind, payload = reader.read()
                if kind == EI.CONFIGURE:
                    with send_lock:
                        self._configure(conn, name, model, connection, EI.parse_json(payload))
                    continue
                seq, ts_ns, image, color = EI.parse_frame(payload)
                image = image.copy()
                self.frames.append((name, seq, image))
                pending.put((seq, ts_ns, image))
        except (ConnectionError, OSError, EI.ProtocolError, ValueError):
            pass
        finally:
            conn.close()
            self.closed.set()

    def _configure(self, conn, name, model, connection, values):
        """Apply a CONF message like the real service: the confidence of the connection, or values of a block that must exist and expose the keys."""
        values = values or {}
        if "id" not in values:
            if set(values) == {"confidence"}:
                connection["confidence"] = values["confidence"]
                self.configured.append((name, values))
                EI.send_json(conn, EI.CONFIGURE, {"thresholds": [dict(b) for b in model.get("thresholds", [])], "confidence": values["confidence"]})
            else:
                EI.send_json(
                    conn, EI.ERROR, {"op": "configure", "code": EI.E_BAD_REQUEST, "error": 'without a block id CONF takes {"confidence": value}'}
                )
            return
        block = next((b for b in model.get("thresholds", []) if b.get("id") == values.get("id")), None)
        changes = {key: value for key, value in values.items() if key != "id"}
        if block is None or any(key not in block or key in ("id", "type", "min_score") for key in changes) or not changes:
            knobs = ", ".join(key for key in (block or {}) if key not in ("id", "type", "min_score"))
            error = (
                f"no threshold block {values.get('id')!r}" if block is None else f"the block exposes {knobs}, not {', '.join(changes) or 'nothing'}"
            )
            EI.send_json(conn, EI.ERROR, {"op": "configure", "code": EI.E_BAD_REQUEST, "error": error})
            return
        block.update(changes)
        self.configured.append((name, values))
        EI.send_json(conn, EI.CONFIGURE, {"thresholds": [dict(b) for b in model["thresholds"]], "confidence": connection["confidence"]})

    def _answer(self, conn, model, connection, pending, send_lock):
        try:
            while True:
                seq, ts_ns, image = pending.get()
                if self.reply_delay:
                    threading.Event().wait(self.reply_delay)
                boxes, tracks, classes = model.get("boxes", []), model.get("tracks", []), model.get("classes", {})
                if callable(boxes):
                    boxes = boxes(seq, image)
                if callable(tracks):
                    tracks = tracks(seq, image)
                if callable(classes):
                    classes = classes(seq, image)
                confidence = connection["confidence"]
                if confidence is not None:
                    boxes = [box for box in boxes if box["score"] >= confidence] if isinstance(boxes, list) else boxes
                    tracks = [track for track in tracks if track["score"] >= confidence]
                    classes = {label: score for label, score in classes.items() if score >= confidence}
                with send_lock:
                    if isinstance(boxes, dict):
                        EI.send_json(conn, EI.ERROR, {"op": "frame", "seq": seq, **boxes})
                        continue
                    result = {"seq": seq, "ts_ns": ts_ns, "boxes": boxes, "tracks": tracks, "classes": classes, "anomaly": 0.0, "timing_ms": {}}
                    EI.send_json(conn, EI.RESULT, result)
        except (ConnectionError, OSError, ValueError):
            pass


@pytest.fixture
def ei_service():
    """A running FakeInferenceService with a 100x100 "det" model whose boxes the test sets."""
    service = FakeInferenceService()
    service.models["det"] = {
        "width": 100,
        "height": 100,
        "resize_mode": "squash",
        "labels": ["cat", "dog"],
        "thresholds": [{"id": 12, "type": "object_detection", "min_score": 0.3}],
        "boxes": [],
    }
    service.start()
    yield service
    service.cleanup()


# ---------------------------------------------------------------------------
# Fake camera for the video bricks
# ---------------------------------------------------------------------------


class FakeCamera:
    """A camera whose frames the test pushes, capture() blocks briefly when there is none."""

    fps = 30

    def __init__(self, shape=(120, 160, 3)):
        self.shape = shape  # 160x120 frames by default
        self.frames = queue.Queue()
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def capture(self):
        try:
            return self.frames.get(timeout=0.05)
        except queue.Empty:
            return None

    def push(self, count=1):
        for _ in range(count):
            self.frames.put(np.zeros(self.shape, np.uint8))


@pytest.fixture
def camera():
    """A FakeCamera the test feeds with push()."""
    return FakeCamera()
