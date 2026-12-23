# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import io
import threading
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from arduino.app_internal.core import audio
from arduino.app_internal.core.audio import AudioDetector, read_wav_for_model, split_into_windows
from arduino.app_internal.core.ei import EdgeImpulseModelInfo
from arduino.app_utils.slidingwindowbuffer import SlidingWindowBuffer

RESULT = {"result": {"classification": {"yes": 0.9, "no": 0.3}}}


def test_get_best_match_returns_the_most_confident_class():
    assert AudioDetector.get_best_match(RESULT, 0.5) == ("yes", 90.0)


def test_get_best_match_without_inference_result_finds_nothing():
    assert AudioDetector.get_best_match(None, 0.5) is None


def test_get_best_match_rejects_a_missing_confidence():
    with pytest.raises(ValueError, match="Confidence level must be provided."):
        AudioDetector.get_best_match(RESULT, None)


def test_mic_loop_stops_iterating_once_the_microphone_is_stopped():
    """The App stops a brick before its loops: the read loop then ends quietly, without logging
    an error and without being called again on a stopped microphone."""
    detector = AudioDetector.__new__(AudioDetector)
    detector._buffer = SlidingWindowBuffer(window_size=16000, slide_amount=16000)
    detector._mic = SimpleNamespace(stream=lambda: iter([]))  # the stream of a stopped microphone

    with pytest.raises(StopIteration):
        detector._read_mic_loop()


def test_audio_heard_while_a_callback_runs_is_not_classified():
    """A callback that takes long, like a voice assistant answering the request, pauses the
    detection: what the microphone heard meanwhile, including the tail of the keyword still in
    the overlapping windows, must not trigger the callback again once it returns."""
    detector = AudioDetector.__new__(AudioDetector)
    detector._buffer = SlidingWindowBuffer(window_size=4, slide_amount=2)
    detector._buffer.push(np.ones(4, dtype=np.int16))
    detector.confidence = 0.5
    detector._debounce_sec = 2.0
    detector._last_detected = {}
    detector.handlers_lock = threading.Lock()
    detector.infer_from_features = lambda features: RESULT
    calls = []

    def answer_request():
        calls.append("yes")
        detector._buffer.push(np.ones(4, dtype=np.int16))  # the microphone keeps reading meanwhile

    detector.handlers = {"yes": answer_request}

    detector._inference_loop()

    assert calls == ["yes"]
    assert len(detector._buffer.pull(timeout=0)) == 0


def test_inference_loop_returns_while_no_window_is_available():
    """One loop iteration must not wait forever on an empty buffer, or the worker could never notice a stop."""
    # Bypass __init__: no microphone and no model runner are needed to pull from the window buffer
    detector = AudioDetector.__new__(AudioDetector)
    detector._buffer = SlidingWindowBuffer(window_size=16000, slide_amount=16000)

    iteration = threading.Thread(target=detector._inference_loop, daemon=True)
    iteration.start()
    iteration.join(timeout=2)

    assert not iteration.is_alive()


def _model(frequency: int = 16000, window_size: int = 4, axes: int = 1) -> EdgeImpulseModelInfo:
    parameters = {"frequency": frequency, "input_features_count": window_size * axes, "axis_count": axes, "thresholds": []}
    return EdgeImpulseModelInfo({"modelParameters": parameters})


def _wav(frames: list[list[int]], rate: int = 16000, sample_width: int = 2) -> io.BytesIO:
    """A WAV file with one inner list per frame, holding one value per channel in the range of the sample width."""
    channels = len(frames[0]) if frames else 1
    samples = np.array(frames, dtype="<i4").reshape(len(frames), channels)
    match sample_width:
        case 1:
            data = samples.astype(np.uint8).tobytes()
        case 2:
            data = samples.astype("<i2").tobytes()
        case 3:
            data = samples.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        case _:
            data = samples.tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(rate)
        wav_file.writeframes(data)
    buffer.seek(0)
    return buffer


def test_read_wav_for_model_keeps_a_file_already_in_the_model_format():
    samples = read_wav_for_model(_wav([[0], [256], [-256], [512]]), _model())

    assert samples.dtype == np.int16
    assert samples.tolist() == [[0], [256], [-256], [512]]


def test_read_wav_for_model_averages_the_channels_for_a_one_axis_model():
    samples = read_wav_for_model(_wav([[100, 300], [0, -200], [7, 7], [-32768, -32768]]), _model())

    assert samples.tolist() == [[200], [-100], [7], [-32768]]


def test_read_wav_for_model_keeps_as_many_channels_as_the_model_has_axes():
    frames = [[1, -1], [2, -2], [3, -3], [4, -4]]

    assert read_wav_for_model(_wav(frames), _model(axes=2)).tolist() == frames


def test_read_wav_for_model_rejects_channels_it_cannot_bring_to_the_model_axes():
    with pytest.raises(ValueError, match="The WAV has 1 channels but the model needs 2."):
        read_wav_for_model(_wav([[0], [1], [2], [3]]), _model(axes=2))


def test_read_wav_for_model_resamples_to_the_model_frequency():
    samples = read_wav_for_model(_wav([[0]] * 4410, rate=44100), _model(window_size=1600))

    assert samples.shape == (1600, 1)


def test_read_wav_for_model_fills_a_short_file_with_zeros_and_warns(monkeypatch: pytest.MonkeyPatch):
    warnings: list[str] = []
    monkeypatch.setattr(audio.logger, "warning", lambda message, *args, **kwargs: warnings.append(message))

    samples = read_wav_for_model(_wav([[5], [7]], rate=4), _model(frequency=4))

    assert samples.tolist() == [[5], [7], [0], [0]]
    assert warnings == ["The WAV lasts 0.50 s, less than the 1.00 s the model needs, so the missing part was filled with silence."]


def test_read_wav_for_model_rejects_a_file_without_samples():
    with pytest.raises(ValueError, match="The WAV contains no audio samples."):
        read_wav_for_model(_wav([]), _model())


def test_read_wav_for_model_logs_what_it_converted(monkeypatch: pytest.MonkeyPatch):
    infos: list[str] = []
    monkeypatch.setattr(audio.logger, "info", lambda message, *args, **kwargs: infos.append(message))

    read_wav_for_model(_wav([[0, 0]] * 4410, rate=44100, sample_width=3), _model(window_size=1600))
    read_wav_for_model(_wav([[0]] * 4410, rate=44100), _model(window_size=1600))
    read_wav_for_model(_wav([[0]] * 4), _model())

    assert infos == [
        "Converted the WAV to the model format, from 44100 Hz to 16000 Hz and from 2 channels to 1.",
        "Converted the WAV to the model format, from 44100 Hz to 16000 Hz.",
    ]


def test_split_into_windows_advances_by_the_slide_ratio_of_the_window():
    samples = np.arange(18).reshape(-1, 1)

    windows = split_into_windows(samples, 10)

    assert [start for start, _ in windows] == [0, 4, 8]
    assert all(window.tolist() == samples[start : start + 10].tolist() for start, window in windows)


def test_split_into_windows_adds_a_last_window_aligned_to_the_end():
    samples = np.arange(25).reshape(-1, 1)

    windows = split_into_windows(samples, 10)

    assert [start for start, _ in windows] == [0, 4, 8, 12, 15]
    assert windows[-1][1].tolist() == samples[15:].tolist()


def test_split_into_windows_of_one_window_of_samples_is_that_window():
    assert [start for start, _ in split_into_windows(np.zeros((10, 1)), 10)] == [0]
