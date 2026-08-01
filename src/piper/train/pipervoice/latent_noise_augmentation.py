"""Experimental decoder coverage between posterior mean and sampled latents."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class LatentNoiseAugmentation(nn.Module):
    """Sample decoder latents between posterior mean and the original sample.

    The module is intentionally parameter-free. Flow and KL continue using the
    unmodified posterior sample; only the decoder input is augmented.
    """

    def __init__(
        self,
        full_sample_probability: float = 0.7,
        interpolation_probability: float = 0.2,
        mean_probability: float = 0.1,
        interpolation_min: float = 0.2,
        interpolation_max: float = 0.8,
    ) -> None:
        """Initialize and validate alpha sampling probabilities and bounds."""
        super().__init__()
        probabilities = (
            full_sample_probability,
            interpolation_probability,
            mean_probability,
        )
        if any(probability < 0 for probability in probabilities):
            raise ValueError("Latent augmentation probabilities must be non-negative")
        if abs(sum(probabilities) - 1.0) > 1e-6:
            raise ValueError("Latent augmentation probabilities must sum to 1.0")
        if not 0 <= interpolation_min <= interpolation_max <= 1:
            raise ValueError("Latent augmentation interpolation bounds must be within [0, 1]")

        self.full_sample_probability = full_sample_probability
        self.interpolation_probability = interpolation_probability
        self.mean_probability = mean_probability
        self.interpolation_min = interpolation_min
        self.interpolation_max = interpolation_max

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "LatentNoiseAugmentation | None":
        """Create an enabled augmentation from its structured model setting."""
        if config is None or not bool(config.get("enabled", False)):
            return None
        allowed = {
            "enabled",
            "full_sample_probability",
            "interpolation_probability",
            "mean_probability",
            "interpolation_min",
            "interpolation_max",
        }
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"Unknown latent augmentation settings: {sorted(unknown)}")
        return cls(
            full_sample_probability=float(config.get("full_sample_probability", 0.7)),
            interpolation_probability=float(config.get("interpolation_probability", 0.2)),
            mean_probability=float(config.get("mean_probability", 0.1)),
            interpolation_min=float(config.get("interpolation_min", 0.2)),
            interpolation_max=float(config.get("interpolation_max", 0.8)),
        )

    def forward(
        self,
        posterior_sample: torch.Tensor,
        posterior_mean: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return a per-item mean-to-sample decoder latent interpolation."""
        batch_size = posterior_sample.size(0)
        choices = torch.rand((batch_size, 1, 1), device=posterior_sample.device)
        alpha = torch.ones_like(choices, dtype=posterior_sample.dtype)
        interpolation = choices < self.interpolation_probability
        mean = choices >= (self.interpolation_probability + self.full_sample_probability)
        alpha = torch.where(
            interpolation,
            torch.empty_like(alpha).uniform_(self.interpolation_min, self.interpolation_max),
            alpha,
        )
        alpha = torch.where(mean, torch.zeros_like(alpha), alpha)
        return (posterior_mean + alpha * (posterior_sample - posterior_mean)) * mask
