"""Frame-level prior network for externally aligned VITS1.1 training.

The vanilla VITS text encoder produces one Gaussian prior per text position and
repeats those statistics across all owned acoustic frames.  This opt-in module
instead expands the contextual text hidden states first, runs a frame-level
encoder over the expanded sequence, and only then projects frame-specific prior
mean/log-scale statistics.  It mirrors the post-alignment prior idea used by
external-duration VITS variants while remaining completely detachable from the
legacy encoder.
"""

from __future__ import annotations

import torch
from torch import nn

from . import attentions


class FramePriorNetwork(nn.Module):
    """Refine duration-expanded text hidden states before prior projection."""

    def __init__(
        self,
        hidden_channels: int,
        out_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
    ) -> None:
        super().__init__()
        # Light-Speed splits its text encoder around the alignment point.  This
        # piperVoice experiment deliberately leaves the existing token encoder
        # untouched and adds only the post-alignment half as a detachable module.
        post_layers = max(1, int(n_layers) // 2)
        self.encoder = attentions.Encoder(
            hidden_channels,
            filter_channels,
            n_heads,
            post_layers,
            kernel_size,
            p_dropout,
        )
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)
        self.out_channels = int(out_channels)
        self.post_layers = post_layers

    def forward(
        self,
        token_hidden: torch.Tensor,
        attn: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attn.dim() != 4 or attn.size(1) != 1:
            raise ValueError("frame prior expects attn [batch, 1, frames, text]")
        if token_hidden.dim() != 3:
            raise ValueError("frame prior expects token hidden [batch, channels, text]")
        frame_hidden = torch.matmul(
            attn.squeeze(1), token_hidden.transpose(1, 2)
        ).transpose(1, 2)
        frame_hidden = self.encoder(frame_hidden * frame_mask, frame_mask)
        stats = self.proj(frame_hidden) * frame_mask
        return torch.split(stats, self.out_channels, dim=1)
