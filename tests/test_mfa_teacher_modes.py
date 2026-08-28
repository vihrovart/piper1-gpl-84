from dataclasses import dataclass

import pytest
import torch

from piper.train.pipervoice.mfa_teacher_modes import (
    ControlledBlankProjectionError,
    enforce_inference_blank_width,
    project_controlled_blanks,
)


@dataclass(frozen=True)
class Token:
    symbol: str


def test_controlled_blank_takes_all_frames_from_longer_neighbor():
    tokens = (Token("^"), Token("_"), Token("a"), Token("_"), Token("b"), Token("_"), Token("$"))
    durations, attn, donations = project_controlled_blanks(
        torch.LongTensor([5, 15, 3, 8]), tokens, width_blanks=2
    )
    # ^/_/a/_/b/_/$; for the a/b interface, 15 beats 3 and donates both frames.
    assert durations.tolist() == [5, 2, 11, 2, 3, 2, 6]
    assert int(durations.sum()) == 31
    assert tuple(attn.shape) == (31, 7)
    assert torch.all(attn.sum(1) == 1)
    assert attn.sum(0).long().tolist() == durations.tolist()
    assert [item.frames for item in donations] == [2, 2, 2]


def test_controlled_blank_reconsiders_current_lengths_after_previous_donation():
    tokens = (Token("a"), Token("_"), Token("b"), Token("_"), Token("c"))
    durations, _attn, donations = project_controlled_blanks(
        torch.LongTensor([3, 5, 3]), tokens, width_blanks=2
    )
    assert durations.tolist() == [3, 2, 1, 2, 3]
    assert [item.donor_semantic_index for item in donations] == [2, 2]


def test_controlled_blank_fails_instead_of_erasing_short_neighbors():
    tokens = (Token("a"), Token("_"), Token("b"))
    with pytest.raises(ControlledBlankProjectionError, match="without erasing"):
        project_controlled_blanks(torch.LongTensor([2, 2]), tokens, width_blanks=2)


def test_inference_blank_width_overrides_only_blank_positions():
    predicted = torch.tensor([[[4.0, 9.0, 5.0, 7.0, 3.0]]])
    phonemes = torch.tensor([[1, 0, 14, 0, 2]])
    actual = enforce_inference_blank_width(predicted, phonemes, width_blanks=2)
    assert actual.tolist() == [[[4.0, 2.0, 5.0, 2.0, 3.0]]]
