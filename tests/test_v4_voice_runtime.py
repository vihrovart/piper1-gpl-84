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

from piper.config import DurationOverride, PhonemeType, PiperConfig, SynthesisConfig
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


def _config(*, sdp_ratio=0.0, duration_overrides=None):
    return PiperConfig(
        num_symbols=64,
        num_speakers=1,
        sample_rate=22050,
        espeak_voice="ru",
        phoneme_id_map={"_": [0]},
        phoneme_type=PhonemeType.TEXT,
        sdp_ratio=sdp_ratio,
        duration_overrides=duration_overrides or {},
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
            "duration_overrides",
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
    np.testing.assert_allclose(
        session.last_args["duration_overrides"], [[[0.0, 0.0, 0.0]]]
    )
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


def test_duration_override_config_round_trip_and_ms_to_frames():
    config = _config(
        duration_overrides={
            "_": DurationOverride(milliseconds=500.0),
        }
    )
    restored = PiperConfig.from_dict(config.to_dict())
    assert restored.duration_overrides["_"].to_frames(
        sample_rate=22050, hop_length=256
    ) == 43
    assert restored.to_dict()["inference"]["duration_overrides"]["_"] == {
        "milliseconds": 500.0
    }


def test_v4_feature_runtime_builds_duration_override_tensor():
    session = _FakeSession(
        [
            "input",
            "input_lengths",
            "stress_ids",
            "word_position_ids",
            "scales",
            "sdp_ratio",
            "duration_overrides",
        ]
    )
    config = PiperConfig(
        num_symbols=64,
        num_speakers=1,
        sample_rate=22050,
        espeak_voice="ru",
        phoneme_id_map={"_": [0], " ": [3], "<p500>": [4]},
        phoneme_type=PhonemeType.TEXT,
        duration_overrides={
            " ": DurationOverride(frames=1),
            "<p500>": DurationOverride(milliseconds=500.0),
        },
    )
    voice = PiperVoice(session=session, config=config)
    voice.phoneme_features_to_audio([9, 3, 4, 9], [0, 0, 0, 0], [1, 1, 1, 1])

    assert session.last_args is not None
    np.testing.assert_allclose(
        session.last_args["duration_overrides"], [[[0.0, 1.0, 43.0, 0.0]]]
    )


def test_runtime_rejects_overrides_with_old_onnx_contract():
    session = _FakeSession(
        ["input", "input_lengths", "stress_ids", "word_position_ids", "scales", "sdp_ratio"]
    )
    voice = PiperVoice(
        session=session,
        config=_config(duration_overrides={"_": DurationOverride(frames=1)}),
    )
    with pytest.raises(ValueError, match="re-export"):
        voice.phoneme_features_to_audio([0], [0], [1])
