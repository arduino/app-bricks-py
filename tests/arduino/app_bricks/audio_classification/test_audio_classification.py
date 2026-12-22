# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import io
import threading
import wave

import numpy as np
import pytest

from arduino.app_bricks.audio_classification import AudioClassification, AudioClassificationException
from arduino.app_internal.core.ei import EdgeImpulseModelInfo


def _wav(frames: list[list[int]], rate: int = 10) -> io.BytesIO:
    """A 16 bit WAV file with one inner list per frame, holding one value per channel."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(len(frames[0]) if frames else 1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(np.array(frames, dtype="<i2").tobytes())
    buf.seek(0)
    return buf


def _ramp(frames: int) -> list[list[int]]:
    return [[value] for value in range(frames)]


def _serve(
    monkeypatch: pytest.MonkeyPatch, scores: list[dict[str, float] | None], frequency: int = 10, window_size: int = 10, axes: int = 1
) -> list[list[int]]:
    """Stand in for the model runner and return the windows it is sent.

    The model has a window of `window_size` frames, so one second at the default frequency. The runner answers
    the windows with `scores` in order, repeating the last one, and fails on a window whose scores are None.
    """
    parameters = {"frequency": frequency, "input_features_count": window_size * axes, "axis_count": axes, "thresholds": []}
    model_info = EdgeImpulseModelInfo({"modelParameters": parameters})
    sent: list[list[int]] = []

    def infer(cls: type, features: list[int]) -> dict[str, object] | None:
        sent.append(features)
        answer = scores[min(len(sent), len(scores)) - 1]
        return None if answer is None else {"result": {"classification": answer}}

    monkeypatch.setattr(AudioClassification, "get_model_info", classmethod(lambda cls: model_info))
    monkeypatch.setattr(AudioClassification, "infer_from_features", classmethod(infer))
    return sent


def test_classify_from_file_returns_the_best_class(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 0.9, "noise": 0.1}])

    assert AudioClassification.classify_from_file(_wav(_ramp(10)), confidence=0.5) == {"class_name": "glass", "confidence": 90.0}


def test_classify_from_file_below_confidence_is_none(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 0.3}])

    assert AudioClassification.classify_from_file(_wav(_ramp(10)), confidence=0.5) is None


def test_classify_from_file_returns_the_average_confidence_over_the_windows(monkeypatch: pytest.MonkeyPatch):
    sent = _serve(monkeypatch, [{"glass": 1.0, "noise": 0.0}, {"glass": 1.0, "noise": 0.0}, {"glass": 0.7, "noise": 0.3}])

    assert AudioClassification.classify_from_file(_wav(_ramp(18))) == {"class_name": "glass", "confidence": 90.0}
    assert len(sent) == 3


def test_classify_from_file_of_windows_that_disagree_is_none(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 1.0, "noise": 0.0}, {"glass": 0.0, "noise": 1.0}, {"glass": 1.0, "noise": 0.0}])

    assert AudioClassification.classify_from_file(_wav(_ramp(18))) is None


def test_file_at_another_sample_rate_is_sent_in_windows_at_the_model_frequency(monkeypatch: pytest.MonkeyPatch):
    sent = _serve(monkeypatch, [{"glass": 0.9}], frequency=16000, window_size=1600)

    AudioClassification.classify_from_file(_wav([[0]] * 11025, rate=44100))

    assert [len(window) for window in sent] == [1600] * 5


def test_end_of_the_file_is_classified_by_a_last_window_aligned_to_it(monkeypatch: pytest.MonkeyPatch):
    sent = _serve(monkeypatch, [{"glass": 0.9}])

    AudioClassification.classify_from_file(_wav(_ramp(25)))

    assert sent == [list(range(start, start + 10)) for start in (0, 4, 8, 12, 15)]


def test_file_shorter_than_a_window_is_completed_with_zeros(monkeypatch: pytest.MonkeyPatch):
    sent = _serve(monkeypatch, [{"glass": 0.9}])

    AudioClassification.classify_from_file(_wav([[5], [7]]))

    assert sent == [[5, 7, 0, 0, 0, 0, 0, 0, 0, 0]]


def test_file_with_as_many_channels_as_model_axes_is_sent_frame_by_frame(monkeypatch: pytest.MonkeyPatch):
    sent = _serve(monkeypatch, [{"glass": 0.9}], window_size=3, axes=2)

    AudioClassification.classify_from_file(_wav([[1, -1], [2, -2], [3, -3]]))

    assert sent == [[1, -1, 2, -2, 3, -3]]


def test_classify_from_file_stream_yields_one_item_per_window(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 1.0, "noise": 0.0}, {"glass": 0.5, "noise": 0.5}, {"glass": 0.0, "noise": 1.0}])

    assert list(AudioClassification.classify_from_file_stream(_wav(_ramp(18)))) == [
        {"start": 0.0, "end": 1.0, "scores": {"glass": 1.0, "noise": 0.0}},
        {"start": 0.4, "end": 1.4, "scores": {"glass": 0.5, "noise": 0.5}},
        {"start": 0.8, "end": 1.8, "scores": {"glass": 0.0, "noise": 1.0}},
    ]


def test_classify_from_file_stream_classifies_a_window_only_when_it_is_asked_for(monkeypatch: pytest.MonkeyPatch):
    sent = _serve(monkeypatch, [{"glass": 0.9}])

    stream = AudioClassification.classify_from_file_stream(_wav(_ramp(18)))
    assert len(sent) == 0
    next(stream)
    assert len(sent) == 1
    next(stream)
    assert len(sent) == 2


def test_classify_from_file_stream_reports_a_missing_file_when_it_is_called(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 0.9}])

    with pytest.raises(AudioClassificationException, match="File not found: missing.wav"):
        AudioClassification.classify_from_file_stream("missing.wav")


def test_classify_from_file_raises_when_the_runner_fails_on_a_window(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 0.9}, None])

    with pytest.raises(AudioClassificationException, match="The model runner failed to classify the window starting at 0.40 s."):
        AudioClassification.classify_from_file(_wav(_ramp(18)))


def test_classify_from_file_stream_raises_when_the_runner_fails_on_a_window(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 0.9}, None])

    stream = AudioClassification.classify_from_file_stream(_wav(_ramp(18)))
    assert next(stream)["start"] == 0.0
    with pytest.raises(AudioClassificationException, match="The model runner failed to classify the window starting at 0.40 s."):
        next(stream)


def test_missing_model_information_raises(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(AudioClassification, "get_model_info", classmethod(lambda cls: None))

    with pytest.raises(AudioClassificationException, match="The model runner did not return the model information."):
        AudioClassification.classify_from_file(_wav(_ramp(10)))


def test_file_with_channels_the_model_cannot_take_raises(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 0.9}], axes=2)

    with pytest.raises(AudioClassificationException, match="The WAV has 1 channels but the model needs 2."):
        AudioClassification.classify_from_file(_wav(_ramp(10)))


def test_file_without_samples_raises(monkeypatch: pytest.MonkeyPatch):
    _serve(monkeypatch, [{"glass": 0.9}])

    with pytest.raises(AudioClassificationException, match="The WAV contains no audio samples."):
        AudioClassification.classify_from_file(_wav([]))


def test_on_detect_registers_the_class_by_name_or_position():
    # Bypass __init__: no microphone and no model runner are needed to register handlers
    detector = AudioClassification.__new__(AudioClassification)
    detector.handlers = {}
    detector.handlers_lock = threading.Lock()

    def callback() -> None:
        pass

    detector.on_detect("Glass", callback)
    detector.on_detect(class_name="noise", callback=callback)

    assert detector.handlers == {"glass": callback, "noise": callback}
    with pytest.raises(ValueError):
        detector.on_detect("glass", lambda x: None)
