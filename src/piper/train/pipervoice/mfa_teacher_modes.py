"""Optional external-MFA teacher projections for VITS1.1 experiments.

This module deliberately owns all controlled-blank policy.  The normal VITS
model only consumes the cached hard attention matrix and duration vector and
never needs to know how the external teacher was constructed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

LEGACY_MODE = "legacy"
FPN_MODE = "fpn"
CONTROLLED_BLANK_MODE = "cp"
SUPPORTED_VITS11_MODES = frozenset({LEGACY_MODE, FPN_MODE, CONTROLLED_BLANK_MODE})
PAD = "_"


class ControlledBlankProjectionError(ValueError):
    """A semantic MFA alignment cannot satisfy the fixed-width blank contract."""


@dataclass(frozen=True)
class BlankDonation:
    """One fixed blank and the semantic token that donated its frames."""

    blank_index: int
    left_semantic_index: int
    right_semantic_index: int
    donor_semantic_index: int
    frames: int


def validate_vits11_mode(mode: str, width_blanks: int) -> tuple[str, int]:
    """Normalize and validate the public VITS1.1 experiment mode."""
    normalized = str(mode).strip().lower()
    if normalized not in SUPPORTED_VITS11_MODES:
        raise ValueError(
            f"vits11_mode must be one of {sorted(SUPPORTED_VITS11_MODES)!r}, got {mode!r}"
        )
    width = int(width_blanks)
    if width < 1:
        raise ValueError("width_blanks must be >= 1")
    return normalized, width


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


def project_controlled_blanks(
    semantic_durations: torch.LongTensor,
    tokens: Sequence[object],
    *,
    width_blanks: int,
) -> tuple[torch.LongTensor, torch.Tensor, tuple[BlankDonation, ...]]:
    """Project blankless MFA durations onto the canonical ``token _ token`` timeline.

    Every canonical ``_`` receives exactly ``width_blanks`` frames.  Those frames
    are *not* created: they are donated by one of the two adjacent semantic
    owners so total acoustic length is conserved.  The currently longer adjacent
    owner is preferred (e.g. 15/3 -> 13/2/3), and every semantic owner retains at
    least one frame.  If neither adjacent owner can donate the full configured
    width, the sample is rejected instead of silently changing the contract.
    """
    width = int(width_blanks)
    if width < 1:
        raise ControlledBlankProjectionError("width_blanks must be >= 1")
    if semantic_durations.ndim != 1:
        raise ControlledBlankProjectionError("semantic_durations must be one-dimensional")
    if torch.any(semantic_durations <= 0):
        raise ControlledBlankProjectionError("semantic MFA durations must all be positive")

    semantic_full_indices = semantic_token_indices(tokens)
    if len(semantic_full_indices) != int(semantic_durations.numel()):
        raise ControlledBlankProjectionError(
            "semantic duration count does not match non-blank VITS positions"
        )
    if not semantic_full_indices:
        raise ControlledBlankProjectionError("controlled-blank timeline has no semantic tokens")

    # Canonical V4 blank topology must be strictly semantic, blank, semantic, ...
    semantic_rank_by_full = {
        full_index: rank for rank, full_index in enumerate(semantic_full_indices)
    }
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
            next_symbol = getattr(tokens[full_index + 1], "symbol", None)
            if next_symbol != PAD:
                raise ControlledBlankProjectionError(
                    "controlled-blank mode requires a canonical blank between every semantic token"
                )

    remaining = [int(value) for value in semantic_durations.tolist()]
    donations: list[BlankDonation] = []
    for blank_index, token in enumerate(tokens):
        if getattr(token, "symbol", None) != PAD:
            continue
        left_full = blank_index - 1
        right_full = blank_index + 1
        left_rank = semantic_rank_by_full.get(left_full)
        right_rank = semantic_rank_by_full.get(right_full)
        if left_rank is None or right_rank is None:
            raise ControlledBlankProjectionError(
                f"blank at position {blank_index} is not between semantic owners"
            )

        # Prefer the currently longer owner.  On ties prefer the left side for a
        # stable deterministic result.  If it cannot donate the entire fixed
        # width while retaining one frame, try the other side.
        candidates = sorted(
            (left_rank, right_rank),
            key=lambda rank: (-remaining[rank], 0 if rank == left_rank else 1),
        )
        donor_rank = next(
            (rank for rank in candidates if remaining[rank] - width >= 1), None
        )
        if donor_rank is None:
            left_frames = remaining[left_rank]
            right_frames = remaining[right_rank]
            raise ControlledBlankProjectionError(
                "cannot allocate fixed controlled blank without erasing a semantic owner: "
                f"blank={blank_index}, width={width}, left={left_frames}, right={right_frames}"
            )
        remaining[donor_rank] -= width
        donations.append(
            BlankDonation(
                blank_index=blank_index,
                left_semantic_index=left_full,
                right_semantic_index=right_full,
                donor_semantic_index=semantic_full_indices[donor_rank],
                frames=width,
            )
        )

    full_durations = torch.empty(len(tokens), dtype=torch.long)
    for rank, full_index in enumerate(semantic_full_indices):
        full_durations[full_index] = remaining[rank]
    for full_index, token in enumerate(tokens):
        if getattr(token, "symbol", None) == PAD:
            full_durations[full_index] = width

    if torch.any(full_durations <= 0):
        raise ControlledBlankProjectionError("controlled-blank projection produced zero duration")
    if int(full_durations.sum().item()) != int(semantic_durations.sum().item()):
        raise ControlledBlankProjectionError("controlled-blank projection changed total frame count")
    if any(
        int(full_durations[index].item()) != width
        for index, token in enumerate(tokens)
        if getattr(token, "symbol", None) == PAD
    ):
        raise ControlledBlankProjectionError("controlled blank width contract was violated")

    return full_durations, _build_attention(full_durations), tuple(donations)


def enforce_inference_blank_width(
    durations: torch.Tensor,
    phoneme_ids: torch.Tensor,
    *,
    width_blanks: int,
    blank_id: int = 0,
) -> torch.Tensor:
    """Force canonical blank positions to the configured width at inference.

    Phone/boundary durations are left untouched.  They were trained against the
    donor-adjusted external teacher, so adding no extra compensation here is
    intentional: the fixed blank frames are already represented in their targets.
    """
    width = int(width_blanks)
    if width < 1:
        raise ValueError("width_blanks must be >= 1")
    blank_mask = phoneme_ids.eq(int(blank_id)).unsqueeze(1)
    fixed = torch.full_like(durations, width)
    return torch.where(blank_mask, fixed, durations)
