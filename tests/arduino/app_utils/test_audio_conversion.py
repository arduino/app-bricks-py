# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import io
import wave

import numpy as np
import pytest

from arduino.app_utils.audio import read_wav, resample

TONE_AMPLITUDE = 10000
TONE_RMS = TONE_AMPLITUDE / np.sqrt(2)


def _tone(frequency: int, rate: int) -> np.ndarray:
    return (TONE_AMPLITUDE * np.sin(2 * np.pi * frequency * np.arange(rate) / rate)).reshape(-1, 1)


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2)))


def _wav(frames: list[list[int]], rate: int = 16000, sample_width: int = 2) -> io.BytesIO:
    """A WAV file with one inner list per frame, holding one value per channel in the range of the sample width."""
    samples = np.array(frames, dtype="<i4")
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
        wav_file.setnchannels(samples.shape[1])
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(rate)
        wav_file.writeframes(data)
    buffer.seek(0)
    return buffer


def test_resample_removes_a_tone_the_output_rate_cannot_represent():
    resampled = resample(_tone(10000, 44100), 44100, 16000)

    assert _rms(resampled[1600:-1600]) < 0.01 * TONE_RMS


@pytest.mark.parametrize(("input_rate", "frequency"), [(44100, 1000), (44100, 6000), (8000, 3000)])
def test_resample_keeps_a_tone_the_output_rate_can_represent(input_rate: int, frequency: int):
    resampled = resample(_tone(frequency, input_rate), input_rate, 16000)[1600:-1600, 0]

    seconds = (np.arange(resampled.size) + 1600) / 16000
    same_tone = np.stack([np.sin(2 * np.pi * frequency * seconds), np.cos(2 * np.pi * frequency * seconds)], axis=1)
    fit, *_ = np.linalg.lstsq(same_tone, resampled, rcond=None)
    assert np.hypot(*fit) == pytest.approx(TONE_AMPLITUDE, rel=0.01)
    assert _rms(resampled - same_tone @ fit) < 0.01 * TONE_RMS


@pytest.mark.parametrize("input_rate", [44100, 48000, 22050, 8000])
def test_resample_output_length_follows_the_rate_ratio(input_rate: int):
    frames = input_rate // 10 + 3

    resampled = resample(np.zeros((frames, 2)), input_rate, 16000)

    assert resampled.shape == (frames * 16000 // input_rate, 2)


@pytest.mark.parametrize(
    ("sample_width", "frames"),
    [
        (1, [[128], [129], [127], [130]]),
        (2, [[0], [256], [-256], [512]]),
        (3, [[0], [256 * 256], [-256 * 256], [512 * 256]]),
        (4, [[0], [256 * 65536], [-256 * 65536], [512 * 65536]]),
    ],
)
def test_read_wav_rescales_every_sample_width_to_16_bit(sample_width: int, frames: list[list[int]]):
    samples, _ = read_wav(_wav(frames, sample_width=sample_width))

    assert samples.dtype == np.float64
    assert samples.tolist() == [[0], [256], [-256], [512]]


def test_read_wav_returns_a_column_per_channel_and_the_sample_rate():
    samples, rate = read_wav(_wav([[1, -1], [2, -2], [3, -3]], rate=44100))

    assert samples.tolist() == [[1, -1], [2, -2], [3, -3]]
    assert rate == 44100
