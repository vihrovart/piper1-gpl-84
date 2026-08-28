"""Optional external-MFA teacher projections for VITS1.1 experiments.

This module deliberately owns all controlled-blank policy.  The normal VITS
model only consumes the cached hard attention matrix and duration vector and
never needs to know how the external teacher was constructed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import torch

from piper.train.vits.vits11_modes import (
    CONTROLLED_BLANK_MODE,
    FPN_MODE,
    LEGACY_MODE,
    SUPPORTED_VITS11_MODES,
    enforce_inference_blank_width,
    validate_vits11_mode,
)

PAD = "_"
CONTROLLED_BLANK_STRICT = "strict"
CONTROLLED_BLANK_ADAPTIVE = "adaptive"
SUPPORTED_CONTROLLED_BLANK_POLICIES = frozenset(
    {CONTROLLED_BLANK_STRICT, CONTROLLED_BLANK_ADAPTIVE}
)


class ControlledBlankProjectionError(ValueError):
    """A semantic MFA alignment cannot satisfy the controlled-blank contract."""


@dataclass(frozen=True)
class BlankDonation:
    """How one synthetic blank was carved out of its adjacent semantic owners."""

    blank_index: int
    left_semantic_index: int
    right_semantic_index: int
    requested_frames: int
    actual_frames: int
    left_frames: int
    right_frames: int


@dataclass(frozen=True)
class _Allocation:
    blank_widths: tuple[int, ...]
    left_donations: tuple[int, ...]
    right_donations: tuple[int, ...]


def validate_controlled_blank_policy(policy: str) -> str:
    normalized = str(policy).strip().lower()
    if normalized not in SUPPORTED_CONTROLLED_BLANK_POLICIES:
        raise ValueError(
            "controlled_blank_policy must be one of "
            f"{sorted(SUPPORTED_CONTROLLED_BLANK_POLICIES)!r}, got {policy!r}"
        )
    return normalized


def semantic_token_indices(tokens: Sequence[object]) -> tuple[int, ...]:
    """Return full-timeline indices that are not canonical synthetic blanks."""
    return tuple(
        index for index, token in enumerate(tokens) if getattr(token, "symbol", None) != PAD
    )


def _build_attention(durations: torch.LongTensor) -> torch.Tensor:
    spec_length = int(durations.sum().item())
    attn = torch.zeros(spec_length, int(durations.numel()), dtype=torch.uint8)
    cursor = 0
    for index, duration in enumerate(durations.tolist()):
        end = cursor + int(duration)
        attn[cursor:end, index] = 1
        cursor = end
    return attn


def _distortion_cost(original_duration: int, donated_frames: int) -> int:
    """Penalize taking a large fraction of a short semantic owner.

    Integer arithmetic keeps allocation deterministic across Python/platform
    versions.  The squared relative loss makes 15 -> 13 much cheaper than
    3 -> 1, which preserves the original CP intent of preferring the longer
    adjacent owner without requiring a greedy choice at each boundary.
    """
    if donated_frames <= 0:
        return 0
    scale = 1_000_000
    return (donated_frames * donated_frames * scale) // (
        original_duration * original_duration
    )


def _minimum_semantic_frames(token: object) -> int:
    """Return the acoustic floor for one semantic V4 state.

    Spoken phones and explicit numeric pauses must keep at least one frame.
    Structural BOS/EOS, ordinary space and punctuation are allowed to donate
    their last frame when CP otherwise cannot create a transition state.  This
    is intentionally rare and preferable to dropping an entire utterance; the
    non-spoken token remains in the text/context sequence even with zero direct
    acoustic ownership.  Unit-test stand-ins without word-position metadata
    conservatively use a one-frame floor.
    """
    word_position = getattr(token, "word_position", None)
    if word_position is None:
        return 1
    if int(word_position) != 0:
        return 1
    symbol = str(getattr(token, "symbol", ""))
    if symbol.startswith("<p") and symbol.endswith(">"):
        return 1
    return 0


def _solve_blank_allocation(
    semantic_durations: tuple[int, ...],
    semantic_minimums: tuple[int, ...],
    *,
    width_blanks: int,
    adaptive: bool,
) -> _Allocation | None:
    """Solve all blank donations jointly across one utterance.

    A semantic token participates in the blank on both its left and right, so
    independent greedy decisions can consume capacity needed by the next
    boundary.  This dynamic program carries the frames already donated by the
    current semantic token to its left boundary and chooses all boundaries as a
    single chain.

    In strict mode every blank must have exactly ``width_blanks`` frames.  In
    adaptive mode exact width is still preferred globally, but an infeasible
    boundary may shrink to 1 instead of dropping
    the whole utterance. A boundary that cannot support even one acoustic blank
    remains invalid rather than creating an unsupervised zero-duration blank state.  Every semantic token always keeps at least one frame;
    zero-duration semantic states are deliberately forbidden because the VITS
    stochastic duration predictor assumes positive duration targets.
    """
    token_count = len(semantic_durations)
    if len(semantic_minimums) != token_count:
        raise ValueError("semantic minimum count does not match durations")
    if token_count <= 1:
        return _Allocation((), (), ())
    width = int(width_blanks)

    # DP score is lexicographic:
    #   1. avoid zero-width transition states,
    #   2. keep as many requested blank frames as possible,
    #   3. minimize relative damage to semantic durations,
    #   4. deterministic tie-break using the allocation tuple.
    @lru_cache(maxsize=None)
    def solve(boundary_index: int, incoming: int):
        if boundary_index == token_count - 1:
            final_duration = semantic_durations[-1]
            if incoming > final_duration - semantic_minimums[-1]:
                return None
            return (
                (0, 0, _distortion_cost(final_duration, incoming)),
                (),
            )

        current_duration = semantic_durations[boundary_index]
        max_left = current_duration - semantic_minimums[boundary_index] - incoming
        if max_left < 0:
            return None

        candidate_widths = (
            (width,)
            if not adaptive
            else tuple(range(width, 0, -1))
        )
        best = None
        for actual_width in candidate_widths:
            for left_frames in range(actual_width, -1, -1):
                right_frames = actual_width - left_frames
                if left_frames > max_left:
                    continue
                if right_frames > (
                    semantic_durations[boundary_index + 1]
                    - semantic_minimums[boundary_index + 1]
                ):
                    continue
                suffix = solve(boundary_index + 1, right_frames)
                if suffix is None:
                    continue
                suffix_score, suffix_choices = suffix
                donated_current = incoming + left_frames
                score = (
                    suffix_score[0] + (1 if actual_width == 0 else 0),
                    suffix_score[1] + (width - actual_width),
                    suffix_score[2]
                    + _distortion_cost(current_duration, donated_current),
                )
                choices = ((actual_width, left_frames, right_frames),) + suffix_choices
                candidate = (score, choices)
                if best is None or candidate < best:
                    best = candidate
        return best

    solved = solve(0, 0)
    if solved is None:
        return None
    _score, choices = solved
    return _Allocation(
        blank_widths=tuple(choice[0] for choice in choices),
        left_donations=tuple(choice[1] for choice in choices),
        right_donations=tuple(choice[2] for choice in choices),
    )


def _validate_canonical_blank_topology(tokens: Sequence[object]) -> tuple[int, ...]:
    semantic_full_indices = semantic_token_indices(tokens)
    if not semantic_full_indices:
        raise ControlledBlankProjectionError("controlled-blank timeline has no semantic tokens")

    for full_index, token in enumerate(tokens):
        symbol = getattr(token, "symbol", None)
        if symbol == PAD:
            if full_index == 0 or full_index + 1 >= len(tokens):
                raise ControlledBlankProjectionError("canonical blank cannot be terminal")
            if getattr(tokens[full_index - 1], "symbol", None) == PAD or getattr(
                tokens[full_index + 1], "symbol", None
            ) == PAD:
                raise ControlledBlankProjectionError(
                    "controlled-blank mode requires exactly one blank between semantic tokens"
                )
        elif full_index + 1 < len(tokens):
            if getattr(tokens[full_index + 1], "symbol", None) != PAD:
                raise ControlledBlankProjectionError(
                    "controlled-blank mode requires a canonical blank between every semantic token"
                )
    return semantic_full_indices


def project_controlled_blanks(
    semantic_durations: torch.LongTensor,
    tokens: Sequence[object],
    *,
    width_blanks: int,
    policy: str = CONTROLLED_BLANK_ADAPTIVE,
) -> tuple[torch.LongTensor, torch.Tensor, tuple[BlankDonation, ...]]:
    """Project blankless MFA durations onto ``semantic _ semantic`` topology.

    Frames for synthetic blanks are carved out of the two adjacent semantic
    owners; no acoustic frames are created and total spectrogram length is
    conserved.  Allocation is solved globally for the utterance so a short
    semantic owner is not greedily exhausted by one boundary and then made
    unavailable to the next.

    ``strict`` requires every blank to receive exactly ``width_blanks`` frames.
    ``adaptive`` first tries the same exact contract, then shrinks only truly
    infeasible boundaries down to 1 frame while retaining >=1 frame for every
    semantic owner. If even a one-frame transition is impossible, the sample is
    rejected; zero-duration blanks are deliberately not trained.  This keeps nearly all MFA samples instead of biasing the
    training corpus toward utterances with unusually long phone durations.
    """
    width = int(width_blanks)
    if width < 1:
        raise ControlledBlankProjectionError("width_blanks must be >= 1")
    try:
        normalized_policy = validate_controlled_blank_policy(policy)
    except ValueError as exc:
        raise ControlledBlankProjectionError(str(exc)) from exc
    if semantic_durations.ndim != 1:
        raise ControlledBlankProjectionError("semantic_durations must be one-dimensional")
    if torch.any(semantic_durations <= 0):
        raise ControlledBlankProjectionError("semantic MFA durations must all be positive")

    semantic_full_indices = _validate_canonical_blank_topology(tokens)
    if len(semantic_full_indices) != int(semantic_durations.numel()):
        raise ControlledBlankProjectionError(
            "semantic duration count does not match non-blank VITS positions"
        )

    original = tuple(int(value) for value in semantic_durations.tolist())
    semantic_minimums = tuple(
        _minimum_semantic_frames(tokens[full_index])
        for full_index in semantic_full_indices
    )
    allocation = _solve_blank_allocation(
        original,
        semantic_minimums,
        width_blanks=width,
        adaptive=normalized_policy == CONTROLLED_BLANK_ADAPTIVE,
    )
    if allocation is None:
        raise ControlledBlankProjectionError(
            "cannot allocate controlled blanks without erasing a semantic owner: "
            f"width={width}, semantic_durations={list(original)!r}"
        )

    remaining = list(original)
    donations: list[BlankDonation] = []
    for boundary_rank, blank_index in enumerate(
        index for index, token in enumerate(tokens) if getattr(token, "symbol", None) == PAD
    ):
        left_rank = boundary_rank
        right_rank = boundary_rank + 1
        left_frames = allocation.left_donations[boundary_rank]
        right_frames = allocation.right_donations[boundary_rank]
        actual_width = allocation.blank_widths[boundary_rank]
        remaining[left_rank] -= left_frames
        remaining[right_rank] -= right_frames
        donations.append(
            BlankDonation(
                blank_index=blank_index,
                left_semantic_index=semantic_full_indices[left_rank],
                right_semantic_index=semantic_full_indices[right_rank],
                requested_frames=width,
                actual_frames=actual_width,
                left_frames=left_frames,
                right_frames=right_frames,
            )
        )

    full_durations = torch.empty(len(tokens), dtype=torch.long)
    for rank, full_index in enumerate(semantic_full_indices):
        full_durations[full_index] = remaining[rank]
    blank_rank = 0
    for full_index, token in enumerate(tokens):
        if getattr(token, "symbol", None) == PAD:
            full_durations[full_index] = allocation.blank_widths[blank_rank]
            blank_rank += 1

    semantic_values = full_durations[list(semantic_full_indices)]
    for rank, value in enumerate(semantic_values.tolist()):
        if int(value) < semantic_minimums[rank]:
            raise ControlledBlankProjectionError(
                "controlled-blank projection violated semantic duration floor"
            )
    if torch.any(full_durations < 0):
        raise ControlledBlankProjectionError("controlled-blank projection produced negative duration")
    if int(full_durations.sum().item()) != int(semantic_durations.sum().item()):
        raise ControlledBlankProjectionError("controlled-blank projection changed total frame count")
    if normalized_policy == CONTROLLED_BLANK_STRICT and any(
        donation.actual_frames != width for donation in donations
    ):
        raise ControlledBlankProjectionError("strict controlled blank width contract was violated")

    return full_durations, _build_attention(full_durations), tuple(donations)
