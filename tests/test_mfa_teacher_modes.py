from dataclasses import dataclass

import pytest
import torch

from piper.train.pipervoice.mfa_teacher_modes import (
    CONTROLLED_BLANK_ADAPTIVE,
    CONTROLLED_BLANK_STRICT,
    ControlledBlankProjectionError,
    enforce_inference_blank_width,
    project_controlled_blanks,
    validate_controlled_blank_policy,
)


@dataclass(frozen=True)
class Token:
    symbol: str
    word_position: int | None = None


def test_controlled_blank_prefers_longer_neighbor_for_single_boundary():
    tokens = (Token("a"), Token("_"), Token("b"))
    durations, attn, donations = project_controlled_blanks(
        torch.LongTensor([15, 3]), tokens, width_blanks=2
    )
    assert durations.tolist() == [13, 2, 3]
    assert donations[0].left_frames == 2
    assert donations[0].right_frames == 0
    assert donations[0].actual_frames == 2
    assert int(durations.sum()) == 18
    assert tuple(attn.shape) == (18, 3)
    assert torch.all(attn.sum(1) == 1)


def test_controlled_blank_can_split_donation_one_plus_one():
    tokens = (Token("a"), Token("_"), Token("b"))
    durations, _attn, donations = project_controlled_blanks(
        torch.LongTensor([2, 2]), tokens, width_blanks=2, policy="strict"
    )
    assert durations.tolist() == [1, 2, 1]
    assert donations[0].left_frames == 1
    assert donations[0].right_frames == 1


def test_controlled_blank_solves_entire_chain_instead_of_greedy_boundaries():
    tokens = (Token("a"), Token("_"), Token("b"), Token("_"), Token("c"))
    durations, _attn, donations = project_controlled_blanks(
        torch.LongTensor([2, 3, 2]), tokens, width_blanks=2, policy="strict"
    )
    assert durations.tolist() == [1, 2, 1, 2, 1]
    assert [item.actual_frames for item in donations] == [2, 2]
    assert sum(item.left_frames + item.right_frames for item in donations) == 4


def test_strict_mode_rejects_truly_infeasible_boundary():
    tokens = (Token("a"), Token("_"), Token("b"))
    with pytest.raises(ControlledBlankProjectionError, match="cannot allocate"):
        project_controlled_blanks(
            torch.LongTensor([1, 2]), tokens, width_blanks=2, policy="strict"
        )


def test_adaptive_mode_shrinks_only_when_exact_width_is_impossible():
    tokens = (Token("a"), Token("_"), Token("b"))
    durations, _attn, donations = project_controlled_blanks(
        torch.LongTensor([1, 2]), tokens, width_blanks=2, policy="adaptive"
    )
    assert durations.tolist() == [1, 1, 1]
    assert donations[0].requested_frames == 2
    assert donations[0].actual_frames == 1
    assert donations[0].left_frames == 0
    assert donations[0].right_frames == 1


def test_adaptive_mode_requires_at_least_one_frame_per_blank():
    tokens = (Token("a"), Token("_"), Token("b"), Token("_"), Token("c"))
    with pytest.raises(ControlledBlankProjectionError, match="cannot allocate"):
        project_controlled_blanks(
            torch.LongTensor([1, 2, 1]), tokens, width_blanks=2, policy="adaptive"
        )


def test_adaptive_mode_can_use_one_frame_at_multiple_boundaries():
    tokens = (Token("a"), Token("_"), Token("b"), Token("_"), Token("c"))
    durations, _attn, donations = project_controlled_blanks(
        torch.LongTensor([2, 2, 2]), tokens, width_blanks=2, policy="adaptive"
    )
    assert all(item.actual_frames >= 1 for item in donations)
    assert all(durations[index] >= 1 for index in (0, 2, 4))
    assert int(durations.sum()) == 6


def test_adaptive_mode_can_repurpose_structural_boundary_frame():
    tokens = (
        Token(" ", 0),
        Token("_", 0),
        Token("a", 1),
    )
    durations, _attn, donations = project_controlled_blanks(
        torch.LongTensor([1, 1]), tokens, width_blanks=2, policy="adaptive"
    )
    assert durations.tolist() == [0, 1, 1]
    assert donations[0].actual_frames == 1
    assert donations[0].left_frames == 1
    assert donations[0].right_frames == 0


def test_explicit_pause_never_donates_its_last_frame():
    tokens = (
        Token("<p300>", 0),
        Token("_", 0),
        Token("a", 1),
    )
    with pytest.raises(ControlledBlankProjectionError, match="cannot allocate"):
        project_controlled_blanks(
            torch.LongTensor([1, 1]), tokens, width_blanks=2, policy="adaptive"
        )


def test_controlled_blank_policy_validation():
    assert validate_controlled_blank_policy("ADAPTIVE") == CONTROLLED_BLANK_ADAPTIVE
    assert validate_controlled_blank_policy("strict") == CONTROLLED_BLANK_STRICT
    with pytest.raises(ValueError, match="controlled_blank_policy"):
        validate_controlled_blank_policy("greedy")


def test_inference_blank_width_overrides_only_blank_positions():
    predicted = torch.tensor([[[4.0, 9.0, 5.0, 7.0, 3.0]]])
    phonemes = torch.tensor([[1, 0, 14, 0, 2]])
    actual = enforce_inference_blank_width(predicted, phonemes, width_blanks=2)
    assert actual.tolist() == [[[4.0, 2.0, 5.0, 2.0, 3.0]]]
