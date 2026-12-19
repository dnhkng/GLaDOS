"""Both TTS backends hand the player mono samples along axis 0."""

from pathlib import Path

import numpy as np
import pytest

from glados.utils.resources import resource_path

GLADOS_MODEL = Path(resource_path("models/TTS/glados.onnx"))
PHONEMIZER_MODEL = Path(resource_path("models/TTS/phomenizer_en.onnx"))

pytestmark = pytest.mark.skipif(
    not (GLADOS_MODEL.exists() and PHONEMIZER_MODEL.exists()),
    reason="TTS models not downloaded (run `glados download`)",
)


def test_glados_returns_mono_for_several_sentences() -> None:
    from glados.TTS.tts_glados import SpeechSynthesizer

    tts = SpeechSynthesizer()
    one = tts.generate_speech_audio("Hello.")
    two = tts.generate_speech_audio("Hello. Hello.")

    assert one.ndim == 1
    assert two.ndim == 1
    assert one.dtype == np.float32
    assert len(two) > len(one) > 0
