# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import time
import math
import inspect
import threading

from collections.abc import Callable
from typing import Any, BinaryIO

import numpy as np

from arduino.app_internal.core import EdgeImpulseRunnerFacade
from arduino.app_internal.core.ei import EdgeImpulseModelInfo
from arduino.app_peripherals.microphone import Microphone, BaseMicrophone
from arduino.app_utils import Logger, SlidingWindowBuffer, brick
from arduino.app_utils.audio import read_wav, resample

logger = Logger("AudioDetector")

# Bounded wait on the sensor window: pull() returns an empty window on timeout, the loop returns and
# the worker checks whether the brick is still running before pulling again. Without it stop() leaves
# the loop waiting for a window that never comes, and the worker thread never terminates.
_WINDOW_PULL_TIMEOUT_S = 0.1

_WINDOW_SLIDE_RATIO = 0.4


class AudioDetector(EdgeImpulseRunnerFacade):
    """AudioDetector module for detecting sounds and classifying audio using a specified model."""

    def __init__(self, mic: BaseMicrophone | None = None, confidence: float = 0.8, debounce_sec: float = 2.0) -> None:
        """Initialize the AudioDetector class.

        Args:
            mic (BaseMicrophone): Microphone instance for audio input.
                If None, a default Microphone will be initialized.
            confidence (float): Confidence level for detection between 0.0 and 1.0.
                Default is 0.8 (80%). Higher values reduce false positives.
            debounce_sec (float): Minimum seconds between repeated detections
                of the same keyword. Default is 2.0 seconds.

        Raises:
            ValueError: If the model information cannot be retrieved or if the model parameters are incomplete.
        """
        super().__init__()

        self.confidence = confidence

        self._debounce_sec = debounce_sec
        self._last_detected: dict[str, float] = {}

        model_info = self.get_model_info()
        if not model_info:
            raise ValueError("Failed to retrieve model information. Ensure the Edge Impulse service is running.")
        if model_info.frequency <= 0 or model_info.input_features_count <= 0:
            raise ValueError("Model parameters are missing or incomplete in the retrieved model information.")
        self.model_info = model_info

        self._mic = mic if mic else Microphone(0, sample_rate=model_info.frequency, channels=model_info.axis_count)

        self._window_size = int(model_info.input_features_count / model_info.axis_count)
        self._duration = model_info.input_features_count / model_info.axis_count * model_info.interval_ms
        self._buffer = SlidingWindowBuffer(self._window_size, slide_amount=math.floor(self._window_size * _WINDOW_SLIDE_RATIO))

        self.handlers: dict[str, Callable[[], None]] = {}  # Dictionary to hold handlers for different keywords
        self.handlers_lock = threading.Lock()

    def _register_handler(self, label: str, callback: Callable[[], None]) -> None:
        """Register a callback function to be invoked when a label (a class or a keyword) is detected.

        Each brick exposes it through its own public on_detect, named after what it detects.

        Args:
            label (str): The label to check for in the classification results.
            callback (callable): a callback function to handle the label detected.

        Raises:
            TypeError: If callback is not callable.
            ValueError: If callback accepts any argument.
        """
        if not inspect.isfunction(callback):
            raise TypeError("Callback must be a callable function.")
        sig_args = inspect.signature(callback).parameters
        if len(sig_args) > 0:
            raise ValueError("Callback must not accept any arguments.")

        label = label.lower()
        with self.handlers_lock:
            if label in self.handlers:
                logger.warning(f"Handler for '{label}' already exists. Overwriting.")
            self.handlers[label] = callback

    def start(self) -> None:
        self._buffer.flush()
        self._mic.start()

    def stop(self) -> None:
        self._mic.stop()
        self._buffer.flush()

    @staticmethod
    def get_best_match(item: dict[str, Any] | None, confidence: float) -> tuple[str, float] | None:
        """Extract the best matched keyword from the classification results.

        Args:
        item (dict | None): The classification result from the inference, None when the inference failed.
        confidence (float): The confidence threshold for classification.

        Returns:
        tuple[str, float] | None: The best matched keyword and its confidence, or None if no match is found.

        Raises:
        ValueError: If confidence level is not provided.
        """
        match confidence:
            case float() | int():
                pass
            case _:
                raise ValueError("Confidence level must be provided.")

        classification = _extract_classification(item, confidence)
        if not classification:
            return None

        best_matched_keyword = None
        best_matched_keyword_confidence = 0.0

        for possible_keyword in classification:
            keyword_name = possible_keyword["class_name"]
            keyword_confidence = float(possible_keyword["confidence"])

            if keyword_confidence > best_matched_keyword_confidence:
                best_matched_keyword = keyword_name
                best_matched_keyword_confidence = keyword_confidence

        if best_matched_keyword is None:
            return None
        return best_matched_keyword, best_matched_keyword_confidence

    @brick.loop
    def _read_mic_loop(self) -> None:
        try:
            for chunk in self._mic.stream():
                self._buffer.push(chunk)
        except Exception:
            logger.error("Error reading microphone")
            raise
        # The stream ends when the microphone is stopped, by stop() or by the App shutting
        # the brick down: there is nothing left to read.
        raise StopIteration

    @brick.loop
    def _inference_loop(self) -> None:
        now = time.time()
        # If in debounce period, skip the inference
        if hasattr(self, "_debounce_until") and now < self._debounce_until:
            time.sleep(0.05)
            return

        features = self._buffer.pull(timeout=_WINDOW_PULL_TIMEOUT_S)
        if len(features) == 0:
            return

        logger.debug(f"Processing sensor data with {len(features)} features.")
        try:
            ret = self.infer_from_features(features.tolist())
            spotted_keyword = self.get_best_match(ret, self.confidence)
            if spotted_keyword:
                keyword, confidence = spotted_keyword
                keyword = keyword.lower()
                logger.debug(f"Keyword '{keyword}' detected with confidence {confidence:2f}%.")
                callback = None
                with self.handlers_lock:
                    if keyword in self.handlers:
                        callback = self.handlers[keyword]

                if callback:
                    last_time = self._last_detected.get(keyword, 0)
                    if now - last_time >= self._debounce_sec:
                        self._last_detected[keyword] = now
                        logger.debug(f"Invoking callback for keyword '{keyword}'.")
                        callback()
                        # What the microphone heard while the callback ran is not classified: a callback
                        # that takes long (a voice assistant answering) pauses the detection, and the
                        # windows still holding the keyword must not trigger it again once it returns.
                        self._buffer.flush()
                    else:
                        self._debounce_until = now + self._debounce_sec
        except Exception as e:
            logger.exception(f"Error running inference: {e}")
            time.sleep(1)  # Sleep briefly to avoid tight loop in case of errors


def read_wav_for_model(audio: str | BinaryIO, model_info: EdgeImpulseModelInfo) -> np.ndarray:
    """Read a WAV file as the int16 samples the model expects, one row per frame and one column per axis.

    Raises:
        ValueError: If the sample width is not supported, the channels do not fit the axes of the model, or
            the file is empty.
    """
    samples, rate = read_wav(audio)
    channels = samples.shape[1]

    conversions: list[str] = []
    if rate != model_info.frequency:
        conversions.append(f"from {rate} Hz to {model_info.frequency} Hz")
    if channels != model_info.axis_count:
        if model_info.axis_count != 1:
            raise ValueError(f"The WAV has {channels} channels but the model needs {model_info.axis_count}.")
        samples = samples.mean(axis=1, keepdims=True)
        conversions.append(f"from {channels} channels to 1")

    if rate != model_info.frequency:
        samples = resample(samples, rate, model_info.frequency)
    if len(samples) == 0:
        raise ValueError("The WAV contains no audio samples.")
    samples = np.clip(np.rint(samples), -32768, 32767).astype(np.int16)

    if conversions:
        logger.info(f"Converted the WAV to the model format, {' and '.join(conversions)}.")

    window_size = int(model_info.input_features_count / model_info.axis_count)
    if len(samples) < window_size:
        logger.warning(
            f"The WAV lasts {len(samples) / model_info.frequency:.2f} s, less than the {window_size / model_info.frequency:.2f} s "
            "the model needs, so the missing part was filled with silence."
        )
        samples = np.concatenate([samples, np.zeros((window_size - len(samples), samples.shape[1]), dtype=np.int16)])
    return samples


def split_into_windows(samples: np.ndarray, window_size: int) -> list[tuple[int, np.ndarray]]:
    """Cut samples into the windows a model classifies, each paired with the frame it starts at."""
    last_start = len(samples) - window_size
    starts = list(range(0, last_start + 1, math.floor(window_size * _WINDOW_SLIDE_RATIO)))
    if starts[-1] != last_start:
        starts.append(last_start)
    return [(start, samples[start : start + window_size]) for start in starts]


def _extract_classification(item: dict[str, Any] | None, confidence: float) -> list[dict[str, str]] | None:
    if not item:
        return None

    if "result" in item:
        class_results = item["result"]
        if class_results and "classification" in class_results:
            class_results = class_results["classification"]

            classification: list[dict[str, str]] = []
            for class_name in class_results:
                class_confidence = float(class_results[class_name])

                if class_confidence < confidence:
                    continue

                class_confidence *= 100.0  # Convert to percentage
                obj = {
                    "class_name": class_name,
                    "confidence": f"{class_confidence:.2f}",
                }
                classification.append(obj)

            return classification

    return None
