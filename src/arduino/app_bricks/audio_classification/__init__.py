# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import wave
from collections.abc import Callable, Iterator
from typing import BinaryIO, TypedDict

from arduino.app_internal.core.audio import AudioDetector, read_wav_for_model, split_into_windows
from arduino.app_peripherals.microphone import BaseMicrophone
from arduino.app_utils import brick, Logger

logger = Logger("AudioClassification")


class AudioClassificationResult(TypedDict):
    """A classification of an audio file: the detected class and its confidence in percent."""

    class_name: str
    confidence: float


class AudioClassificationWindow(TypedDict):
    """One window of an audio file, with its bounds in seconds and the score of every class from 0 to 1."""

    start: float
    end: float
    scores: dict[str, float]


class AudioClassificationException(Exception):
    """Custom exception for AudioClassification errors."""

    pass


@brick
class AudioClassification(AudioDetector):
    """AudioClassification module for detecting sounds and classifying audio using a specified model."""

    def __init__(self, mic: BaseMicrophone | None = None, confidence: float = 0.8) -> None:
        """Initialize the AudioClassification class.

        Args:
            mic (BaseMicrophone, optional): Microphone used as the audio source, e.g. the one Microphone() returns.
                If None, a default Microphone will be initialized.
            confidence (float, optional): Minimum confidence threshold (0.0–1.0) required
                for a detection to be considered valid. Defaults to 0.8 (80%).

        Raises:
            ValueError: If the model information cannot be retrieved, or if model parameters are missing or incomplete.
        """
        super().__init__(mic=mic, confidence=confidence)

    def on_detect(self, class_name: str, callback: Callable[[], None]) -> None:
        """Register a callback function to be invoked when a specific class is detected.

        The callback runs in the detection thread, so detection pauses until it returns, and
        the audio heard meanwhile is discarded.

        Args:
            class_name (str): The class to check for in the classification results.
                Must match one of the classes defined in the loaded model.
            callback (callable): Function to execute when the class is detected.
                The callback must take no arguments and return None.

        Raises:
            TypeError: If `callback` is not callable.
            ValueError: If `callback` accepts any argument.
        """
        self._register_handler(class_name, callback)

    def start(self) -> None:
        """Start real-time audio classification.

        Begins capturing audio from the configured microphone and
        continuously classifies the incoming audio stream until stopped.
        """
        super().start()

    def stop(self) -> None:
        """Stop real-time audio classification.

        Terminates audio capture and releases any associated resources.
        """
        super().stop()

    @staticmethod
    def classify_from_file(audio_path: str | BinaryIO, confidence: float = 0.8) -> AudioClassificationResult | None:
        """Classify a whole WAV file.

        Args:
            audio_path (str | BinaryIO): Path to the `.wav` file, or a binary file-like object holding its content.
            confidence (float, optional): Minimum average score, between 0.0 and 1.0. Defaults to 0.8.

        Returns:
            AudioClassificationResult | None: The class with the highest average score over the windows and its
            confidence in percent, or None when no class reaches the threshold.

        Raises:
            AudioClassificationException: If the file cannot be read or converted, or if the model runner fails.
        """
        windows = list(AudioClassification.classify_from_file_stream(audio_path))
        mean_scores = {label: sum(window["scores"].get(label, 0.0) for window in windows) / len(windows) for label in windows[0]["scores"]}
        try:
            best_match = AudioDetector.get_best_match({"result": {"classification": mean_scores}}, confidence)
        except ValueError as e:
            raise AudioClassificationException(str(e))
        if not best_match:
            return None
        class_name, mean_confidence = best_match
        return {"class_name": class_name, "confidence": mean_confidence}

    @staticmethod
    def classify_from_file_stream(audio_path: str | BinaryIO) -> Iterator[AudioClassificationWindow]:
        """Classify a WAV file window by window.

        Args:
            audio_path (str | BinaryIO): Path to the `.wav` file, or a binary file-like object holding its content.

        Returns:
            Iterator[AudioClassificationWindow]: One item per window.

        Raises:
            AudioClassificationException: If the file cannot be read or converted, or if the model runner fails.
        """
        try:
            model_info = AudioClassification.get_model_info()
            if model_info is None:
                raise AudioClassificationException("The model runner did not return the model information.")
            samples = read_wav_for_model(audio_path, model_info)
        except AudioClassificationException:
            raise
        except FileNotFoundError:
            raise AudioClassificationException(f"File not found: {audio_path}")
        except wave.Error as e:
            raise AudioClassificationException(f"Error reading WAV file '{audio_path}': {e}")
        except ValueError as e:
            raise AudioClassificationException(str(e))
        except Exception as e:
            raise AudioClassificationException(f"An unexpected error occurred while processing '{audio_path}': {e}")

        frequency = model_info.frequency
        window_size = int(model_info.input_features_count / model_info.axis_count)

        def classify_windows() -> Iterator[AudioClassificationWindow]:
            for start, window in split_into_windows(samples, window_size):
                response = AudioClassification.infer_from_features(window.flatten().tolist())
                result = response.get("result") if response else None
                scores: dict[str, float] | None = result.get("classification") if result else None
                if not scores:
                    raise AudioClassificationException(f"The model runner failed to classify the window starting at {start / frequency:.2f} s.")
                yield {
                    "start": start / frequency,
                    "end": (start + window_size) / frequency,
                    "scores": {label: float(score) for label, score in scores.items()},
                }

        return classify_windows()
