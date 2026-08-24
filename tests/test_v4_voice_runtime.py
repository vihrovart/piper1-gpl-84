from types import SimpleNamespace
import importlib.machinery
import sys
import types

onnxruntime_stub = types.ModuleType("onnxruntime")
onnxruntime_stub.InferenceSession = object
onnxruntime_stub.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", loader=None)
sys.modules.setdefault("onnxruntime", onnxruntime_stub)

import numpy as np
import pytest

from piper.config import PhonemeType, PiperConfig, SynthesisConfig
from piper.voice import PiperVoice


class _FakeSession:
    def __init__(self, input_names):
        self._inputs = [SimpleNamespace(name=name) for name in input_names]
        self.last_args = None

    def get_inputs(self):
        return self._inputs

    def run(self, _outputs, args):
        self.last_args = args
        return [np.zeros((1, 1, 8), dtype=np.float32)]


def _config(*, sdp_ratio=0.0):
    return PiperConfig(
        num_symbols=64,
        num_speakers=1,
        sample_rate=22050,
        espeak_voice="ru",
        phoneme_id_map={"_": [0]},
        phoneme_type=PhonemeType.TEXT,
        sdp_ratio=sdp_ratio,
    )


def test_piper_config_round_trips_sdp_ratio():
    config = _config(sdp_ratio=0.25)
    restored = PiperConfig.from_dict(config.to_dict())
    assert restored.sdp_ratio == pytest.approx(0.25)
    assert restored.to_dict()["inference"]["sdp_ratio"] == pytest.approx(0.25)


def test_v4_feature_runtime_feeds_all_onnx_inputs():
    session = _FakeSession(
        [
            "input",
            "input_lengths",
            "stress_ids",
            "word_position_ids",
            "scales",
            "sdp_ratio",
        ]
    )
    voice = PiperVoice(session=session, config=_config(sdp_ratio=0.25))

    audio = voice.phoneme_features_to_audio(
        [1, 2, 3],
        [0, 1, 0],
        [1, 2, 3],
        syn_config=SynthesisConfig(
            noise_scale=0.5,
            length_scale=1.1,
            noise_w_scale=0.2,
            sdp_ratio=0.75,
        ),
    )

    assert audio.shape == (8,)
    assert session.last_args is not None
    assert session.last_args["input"].tolist() == [[1, 2, 3]]
    assert session.last_args["stress_ids"].tolist() == [[0, 1, 0]]
    assert session.last_args["word_position_ids"].tolist() == [[1, 2, 3]]
    assert session.last_args["input_lengths"].tolist() == [3]
    np.testing.assert_allclose(session.last_args["scales"], [0.5, 1.1, 0.2])
    np.testing.assert_allclose(session.last_args["sdp_ratio"], [0.75])
    assert "sid" not in session.last_args


def test_v4_feature_runtime_uses_config_sdp_ratio_by_default():
    session = _FakeSession(
        [
            "input",
            "input_lengths",
            "stress_ids",
            "word_position_ids",
            "scales",
            "sdp_ratio",
        ]
    )
    voice = PiperVoice(session=session, config=_config(sdp_ratio=0.4))
    voice.phoneme_features_to_audio([1], [0], [1])
    np.testing.assert_allclose(session.last_args["sdp_ratio"], [0.4])


def test_v4_feature_runtime_rejects_misaligned_streams():
    session = _FakeSession(
        ["input", "input_lengths", "stress_ids", "word_position_ids", "scales", "sdp_ratio"]
    )
    voice = PiperVoice(session=session, config=_config())
    with pytest.raises(ValueError, match="equal lengths"):
        voice.phoneme_features_to_audio([1, 2], [0], [1, 2])


def test_legacy_phoneme_ids_api_fails_fast_for_v4_model():
    session = _FakeSession(
        ["input", "input_lengths", "stress_ids", "word_position_ids", "scales", "sdp_ratio"]
    )
    voice = PiperVoice(session=session, config=_config())
    with pytest.raises(ValueError, match="phoneme_features_to_audio"):
        voice.phoneme_ids_to_audio([1, 2, 3])
