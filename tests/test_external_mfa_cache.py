import json
from pathlib import Path

import torch

from piper.train.pipervoice.external_mfa import (
    LogicalToken,
    PhoneInterval,
    _collapse_logical_phone_intervals,
    _desired_interfaces,
    _quantize_interfaces,
    _word_token_groups,
)
from piper.train.pipervoice.mfa_teacher_modes import project_controlled_blanks


def test_word_groups_keep_composite_logical_phones_atomic():
    tokens = (
        LogicalToken(0, "^", 0),
        LogicalToken(1, "z", 2, ("z̪",)),
        LogicalToken(2, "n", 3, ("n̪",)),
        LogicalToken(3, "o", 3, ("o",)),
        LogicalToken(4, "jə", 4, ("j", "ə")),
        LogicalToken(5, "$", 0),
    )
    assert _word_token_groups(tokens) == ((1, 2, 3, 4),)
    collapsed = _collapse_logical_phone_intervals(
        type("Job", (), {"tokens": tokens})(),
        [
            PhoneInterval(0.10, 0.18, "z̪"),
            PhoneInterval(0.18, 0.30, "n̪"),
            PhoneInterval(0.30, 0.46, "o"),
            PhoneInterval(0.46, 0.56, "j"),
            PhoneInterval(0.56, 0.64, "ə"),
        ],
    )
    assert collapsed[4] == (0.46, 0.64)


def test_word_groups_ignore_canonical_blanks_in_controlled_mode():
    tokens = (
        LogicalToken(0, "^", 0),
        LogicalToken(1, "_", 0),
        LogicalToken(2, "z", 2, ("z̪",)),
        LogicalToken(3, "_", 0),
        LogicalToken(4, "n", 3, ("n̪",)),
        LogicalToken(5, "_", 0),
        LogicalToken(6, "o", 4, ("o",)),
        LogicalToken(7, "_", 0),
        LogicalToken(8, "$", 0),
    )
    assert _word_token_groups(tokens) == ((2, 4, 6),)
    durations, attn, _donations = project_controlled_blanks(
        torch.LongTensor([5, 15, 3, 8, 4]), tokens, width_blanks=2
    )
    assert durations[1::2].tolist() == [2, 2, 2, 2]
    assert int(durations.sum()) == 35
    assert tuple(attn.shape) == (35, len(tokens))


def test_external_boundaries_quantize_once_and_conserve_all_vits_frames():
    tokens = (
        LogicalToken(0, "^", 0),
        LogicalToken(1, "z", 1, ("z̪",)),
        LogicalToken(2, " ", 0),
        LogicalToken(3, "o", 1, ("o",)),
        LogicalToken(4, "$", 0),
    )
    phones = {1: (0.05, 0.13), 3: (0.18, 0.34)}
    interfaces = _desired_interfaces(tokens, phones, audio_seconds=0.40)
    assert interfaces == [0.0, 0.05, 0.13, 0.18, 0.34, 0.40]
    durations, attn, boundaries = _quantize_interfaces(
        interfaces, spec_length=34, sample_rate=22050, hop_length=256
    )
    assert durations.numel() == len(tokens)
    assert int(durations.sum()) == 34
    assert torch.all(durations > 0)
    assert tuple(attn.shape) == (34, len(tokens))
    assert torch.all(attn.sum(1) == 1)
    assert attn.sum(0).long().tolist() == durations.tolist()
    assert boundaries[-1] == 34


def test_russian_mfa_mapping_keeps_v4_composites_atomic():
    from piper.train.pipervoice.external_mfa import V4_TO_RUSSIAN_MFA

    assert V4_TO_RUSSIAN_MFA["jə"] == ("j", "ə")
    assert V4_TO_RUSSIAN_MFA["nʲ"] == ("ɲ",)
    assert V4_TO_RUSSIAN_MFA["ʃtʃ"] == ("ɕː",)
    assert V4_TO_RUSSIAN_MFA["dʑ"] == ("dʐː",)


def test_mfa_json_phone_tier_is_read_without_silence(tmp_path):
    from piper.train.pipervoice.external_mfa import _read_mfa_phone_intervals

    path = tmp_path / "alignment.json"
    path.write_text(
        json.dumps(
            {
                "tiers": {
                    "phones": {
                        "type": "interval",
                        "entries": [
                            [0.0, 0.05, "sil"],
                            [0.05, 0.12, "n̪"],
                            [0.12, 0.28, "o"],
                        ],
                    }
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    intervals = _read_mfa_phone_intervals(path)
    assert [(item.phone, item.start, item.end) for item in intervals] == [
        ("n̪", 0.05, 0.12),
        ("o", 0.12, 0.28),
    ]


def test_controlled_teacher_adaptive_projection_preserves_sample_with_short_pair():
    from piper.train.pipervoice.mfa_teacher_modes import CONTROLLED_BLANK_ADAPTIVE

    tokens = (
        LogicalToken(0, "a", 1, ("a",)),
        LogicalToken(1, "_", 0),
        LogicalToken(2, "b", 1, ("b",)),
    )
    durations, attn, donations = project_controlled_blanks(
        torch.LongTensor([1, 2]),
        tokens,
        width_blanks=2,
        policy=CONTROLLED_BLANK_ADAPTIVE,
    )
    assert durations.tolist() == [1, 1, 1]
    assert donations[0].actual_frames == 1
    assert attn.sum(0).long().tolist() == durations.tolist()


def test_controlled_teacher_exact_projection_splits_two_by_two_pair():
    tokens = (
        LogicalToken(0, "a", 1, ("a",)),
        LogicalToken(1, "_", 0),
        LogicalToken(2, "b", 1, ("b",)),
    )
    durations, _attn, donations = project_controlled_blanks(
        torch.LongTensor([2, 2]), tokens, width_blanks=2, policy="strict"
    )
    assert durations.tolist() == [1, 2, 1]
    assert (donations[0].left_frames, donations[0].right_frames) == (1, 1)
