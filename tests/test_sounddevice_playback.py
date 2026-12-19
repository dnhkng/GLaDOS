"""Playback through SoundDeviceAudioIO with PortAudio replaced by a fake stream."""

from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray
import pytest

from glados.audio_io import sounddevice_io
from glados.audio_io.sounddevice_io import SoundDeviceAudioIO

SAMPLE_RATE = 22050
BLOCK = 512


class FakeOutputStream:
    """Runs the callback block by block, as PortAudio would, and records what it wrote.

    Like a real stream, an exception other than CallbackStop aborts playback.
    """

    played: list[NDArray[np.float32]]
    error: BaseException | None

    def __init__(self, callback: Callable[..., None], channels: int, **_: Any) -> None:  # noqa: ANN401
        self._callback = callback
        self._channels = channels

    def __enter__(self) -> Self:
        FakeOutputStream.played = []
        FakeOutputStream.error = None
        while True:
            outdata = np.zeros((BLOCK, self._channels), dtype=np.float32)
            try:
                self._callback(outdata, BLOCK, None, None)
            except sounddevice_io.sd.CallbackStop:
                FakeOutputStream.played.append(outdata[:, 0].copy())
                return self
            except Exception as error:  # noqa: BLE001 - PortAudio aborts the stream on any error
                FakeOutputStream.error = error
                return self
            FakeOutputStream.played.append(outdata[:, 0].copy())

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


@pytest.fixture
def audio_io(monkeypatch: pytest.MonkeyPatch) -> SoundDeviceAudioIO:
    """A SoundDeviceAudioIO whose output device already runs at the TTS rate, so nothing is resampled."""
    monkeypatch.setattr(sounddevice_io.sd, "OutputStream", FakeOutputStream)
    monkeypatch.setattr(
        sounddevice_io.sd, "query_devices", lambda **_: {"default_samplerate": float(SAMPLE_RATE)}
    )
    monkeypatch.setattr(sounddevice_io, "VAD", lambda: None)
    io = SoundDeviceAudioIO(output_device=0)
    monkeypatch.setattr(io, "_resolve_device", lambda device, direction: device)
    return io


@pytest.mark.parametrize("shape", [(2205,), (2205, 1)], ids=["mono", "column"])
def test_plays_audio_at_device_rate(audio_io: SoundDeviceAudioIO, shape: tuple[int, ...]) -> None:
    audio = np.linspace(-0.5, 0.5, 2205, dtype=np.float32).reshape(shape)

    audio_io.start_speaking(audio, SAMPLE_RATE)
    interrupted, percentage = audio_io.measure_percentage_spoken(len(audio))

    assert FakeOutputStream.error is None
    assert not interrupted
    assert percentage == 100
    played = np.concatenate(FakeOutputStream.played)[: audio.size]
    np.testing.assert_array_equal(played, audio.reshape(-1))
