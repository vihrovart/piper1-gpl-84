"""Small runtime contract for opt-in VITS1.1 experimental prior modes."""

from __future__ import annotations

import torch

LEGACY_MODE = "legacy"
FPN_MODE = "fpn"
CONTROLLED_BLANK_MODE = "cp"
SUPPORTED_VITS11_MODES = frozenset({LEGACY_MODE, FPN_MODE, CONTROLLED_BLANK_MODE})


def validate_vits11_mode(mode: str, width_blanks: int) -> tuple[str, int]:
    normalized = str(mode).strip().lower()
    if normalized not in SUPPORTED_VITS11_MODES:
        raise ValueError(
            f"vits11_mode must be one of {sorted(SUPPORTED_VITS11_MODES)!r}, got {mode!r}"
        )
    width = int(width_blanks)
    if width < 1:
        raise ValueError("width_blanks must be >= 1")
    return normalized, width


def enforce_inference_blank_width(
    durations: torch.Tensor,
    phoneme_ids: torch.Tensor,
    *,
    width_blanks: int,
    blank_id: int = 0,
) -> torch.Tensor:
    """Force canonical blank states to a fixed width during real inference."""
    width = int(width_blanks)
    if width < 1:
        raise ValueError("width_blanks must be >= 1")
    blank_mask = phoneme_ids.eq(int(blank_id)).unsqueeze(1)
    return torch.where(blank_mask, torch.full_like(durations, width), durations)
