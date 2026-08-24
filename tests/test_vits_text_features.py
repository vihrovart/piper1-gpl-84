from pathlib import Path

import pytest
import torch

from piper.train.pipervoice.dataset import _manifest_text_and_cache_payload
from piper.train.pipervoice.preparation import (
    _feature_manifest_fields,
    _parse_id_stream,
    stable_cache_id,
)
from piper.train.vits.dataset import (
    DatasetType,
    UtteranceCollate,
    UtteranceTensors,
)
from piper.train.vits.models import TextEncoder


def _utterance(
    phoneme_ids: list[int],
    *,
    stress_ids: list[int] | None = None,
    word_position_ids: list[int] | None = None,
    spec_frames: int = 6,
) -> UtteranceTensors:
    return UtteranceTensors(
        phoneme_ids=torch.LongTensor(phoneme_ids),
        stress_ids=(torch.LongTensor(stress_ids) if stress_ids is not None else None),
        word_position_ids=(
            torch.LongTensor(word_position_ids)
            if word_position_ids is not None
            else None
        ),
        spectrogram=torch.zeros(513, spec_frames),
        audio_norm=torch.zeros(8192),
        text="test",
    )


def test_feature_manifest_contract_and_cache_payload_include_all_streams():
    row = [
        "sample.wav",
        "text",
        "1 0 2",
        "0 1 0",
        "0 2 0",
    ]
    assert _feature_manifest_fields(row) == (
        "text",
        "1 0 2",
        "0 1 0",
        "0 2 0",
    )
    text, payload = _manifest_text_and_cache_payload(
        row, DatasetType.PHONEME_FEATURES
    )
    assert text == "text"
    assert payload == "text|1 0 2|0 1 0|0 2 0"
    assert stable_cache_id("sample.wav", payload, None) != stable_cache_id(
        "sample.wav", "text|1 0 2|0 0 0|0 2 0", None
    )


def test_parse_id_stream_rejects_non_integer_values():
    assert _parse_id_stream("1 2 3", name="phoneme_ids") == [1, 2, 3]
    with pytest.raises(ValueError, match="invalid stress_ids integer stream"):
        _parse_id_stream("0 X 1", name="stress_ids")


def test_collate_keeps_text_feature_streams_synchronized_and_zero_padded():
    collate = UtteranceCollate(is_multispeaker=False, segment_size=8192)
    batch = collate(
        [
            _utterance(
                [1, 0, 25, 0, 2],
                stress_ids=[0, 0, 1, 0, 0],
                word_position_ids=[0, 0, 1, 0, 0],
                spec_frames=7,
            ),
            _utterance(
                [1, 0, 26],
                stress_ids=[0, 0, 0],
                word_position_ids=[0, 0, 2],
                spec_frames=5,
            ),
        ]
    )

    assert batch.stress_ids is not None
    assert batch.word_position_ids is not None
    assert batch.stress_ids.shape == batch.phoneme_ids.shape == (2, 5)
    assert batch.word_position_ids.shape == batch.phoneme_ids.shape
    assert batch.stress_ids[1].tolist() == [0, 0, 0, 0, 0]
    assert batch.word_position_ids[1].tolist() == [0, 0, 2, 0, 0]


def test_collate_rejects_mismatched_feature_length():
    collate = UtteranceCollate(is_multispeaker=False, segment_size=8192)
    with pytest.raises(ValueError, match="must match phoneme_ids length"):
        collate(
            [
                _utterance(
                    [1, 0, 25],
                    stress_ids=[0, 1],
                    word_position_ids=[0, 0, 1],
                )
            ]
        )


def test_text_encoder_features_do_not_change_alignment_length():
    torch.manual_seed(84)
    encoder = TextEncoder(
        n_vocab=32,
        out_channels=8,
        hidden_channels=16,
        filter_channels=32,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        p_dropout=0.0,
        use_text_features=True,
    ).eval()
    phone_ids = torch.LongTensor([[1, 0, 10, 0, 11, 0, 2]])
    lengths = torch.LongTensor([phone_ids.size(1)])
    stress_ids = torch.LongTensor([[0, 0, 1, 0, 0, 0, 0]])
    word_position_ids = torch.LongTensor([[0, 0, 2, 0, 4, 0, 0]])

    x, mean, logs, mask = encoder(
        phone_ids,
        lengths,
        stress_ids=stress_ids,
        word_position_ids=word_position_ids,
    )

    assert x.shape[-1] == phone_ids.size(1)
    assert mean.shape[-1] == phone_ids.size(1)
    assert logs.shape[-1] == phone_ids.size(1)
    assert mask.shape[-1] == phone_ids.size(1)


def test_text_encoder_requires_feature_streams_when_enabled():
    encoder = TextEncoder(
        n_vocab=32,
        out_channels=8,
        hidden_channels=16,
        filter_channels=32,
        n_heads=2,
        n_layers=1,
        kernel_size=3,
        p_dropout=0.0,
        use_text_features=True,
    )
    phone_ids = torch.LongTensor([[1, 0, 2]])
    lengths = torch.LongTensor([3])
    with pytest.raises(ValueError, match="are required"):
        encoder(phone_ids, lengths)


def test_legacy_text_encoder_path_remains_available():
    encoder = TextEncoder(
        n_vocab=32,
        out_channels=8,
        hidden_channels=16,
        filter_channels=32,
        n_heads=2,
        n_layers=1,
        kernel_size=3,
        p_dropout=0.0,
        use_text_features=False,
    ).eval()
    phone_ids = torch.LongTensor([[1, 0, 2]])
    lengths = torch.LongTensor([3])
    _x, _mean, _logs, mask = encoder(phone_ids, lengths)
    assert mask.shape[-1] == 3
