"""Disabled-by-default latent-noise WAV sweeps for VITS diagnostics."""

import json
import wave
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEFAULT_ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.667, 0.8, 1.0)


@dataclass(frozen=True)
class LatentNoiseSweepConfig:
    """Validated selection and sampling parameters for latent-noise diagnostics."""

    test_indices: tuple[int, ...]
    seed_start: int
    seed_count: int
    alphas: tuple[float, ...]

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None) -> "LatentNoiseSweepConfig | None":
        """Create an enabled sweep configuration from structured model settings."""
        if config is None or not bool(config.get("enabled", False)):
            return None
        allowed = {"enabled", "test_indices", "seed_start", "seed_count", "alphas"}
        unknown = set(config) - allowed
        if unknown:
            raise ValueError(f"Unknown latent noise sweep settings: {sorted(unknown)}")
        indices = tuple(int(index) for index in config.get("test_indices", (2,)))
        alphas = tuple(float(alpha) for alpha in config.get("alphas", DEFAULT_ALPHAS))
        result = cls(
            test_indices=indices,
            seed_start=int(config.get("seed_start", 84)),
            seed_count=int(config.get("seed_count", 32)),
            alphas=alphas,
        )
        result.validate()
        return result

    def validate(self) -> None:
        """Validate bounded sweep dimensions before any diagnostic audio is generated."""
        if not self.test_indices or any(index < 0 for index in self.test_indices):
            raise ValueError("latent_noise_sweep test_indices must contain non-negative indices")
        if len(set(self.test_indices)) != len(self.test_indices):
            raise ValueError("latent_noise_sweep test_indices must be unique")
        if not 16 <= self.seed_count <= 32:
            raise ValueError("latent_noise_sweep seed_count must be between 16 and 32")
        if not self.alphas or any(not 0 <= alpha <= 1 for alpha in self.alphas):
            raise ValueError("latent_noise_sweep alphas must be within [0, 1]")
        if len(set(self.alphas)) != len(self.alphas):
            raise ValueError("latent_noise_sweep alphas must be unique")

    @property
    def seeds(self) -> tuple[int, ...]:
        """Return the identical fixed seed sequence used by both sweep modes."""
        return tuple(range(self.seed_start, self.seed_start + self.seed_count))


@contextmanager
def _fixed_rng(model, seed: int):
    """Sample diagnostic noise without advancing the training RNG state."""
    devices = []
    if model.device.type == "cuda":
        devices = [model.device.index or 0]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        yield


def _save_wav(audio: torch.Tensor, path: Path, sample_rate: int) -> None:
    """Write one peak-normalized mono diagnostic waveform."""
    peak = float(audio.abs().max())
    normalized = audio if peak <= 0 else audio * (1.0 / max(0.01, peak))
    samples = normalized.squeeze().detach().cpu().float().numpy()
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def _write_sweep(
    model,
    output_dir: Path,
    mode: str,
    config: LatentNoiseSweepConfig,
    make_latent,
    mask: torch.Tensor,
    speaker_embedding: torch.Tensor | None,
) -> str:
    """Decode and manifest a complete alpha-by-seed latent grid."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for alpha in config.alphas:
        files = []
        for seed in config.seeds:
            latent = make_latent(alpha, seed)
            audio = model.model_g.dec(latent * mask, g=speaker_embedding)
            filename = f"alpha_{alpha:.3f}_seed_{seed:03d}.wav"
            _save_wav(audio, output_dir / filename, model.hparams.sample_rate)
            files.append({"seed": seed, "file": filename})
        rows.append({"alpha": alpha, "samples": files})
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "mode": mode,
                "alphas": list(config.alphas),
                "seeds": list(config.seeds),
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return str(manifest_path)


def write_latent_noise_sweeps(
    model,
    output_dir: Path,
    sample_name: str,
    index: int,
    posterior_mean: torch.Tensor,
    posterior_logs: torch.Tensor,
    posterior_mask: torch.Tensor,
    oracle_prior_mean: torch.Tensor,
    oracle_prior_logs: torch.Tensor,
    oracle_mask: torch.Tensor,
    speaker_embedding: torch.Tensor | None,
) -> dict[str, str]:
    """Write posterior and fixed-duration oracle-prior sweeps for one selected sample."""
    config = getattr(model, "_latent_noise_sweep", None)
    if config is None or index not in config.test_indices:
        return {}

    def posterior_latent(alpha: float, seed: int) -> torch.Tensor:
        with _fixed_rng(model, seed):
            epsilon = torch.randn_like(posterior_mean)
        return posterior_mean + alpha * epsilon * torch.exp(posterior_logs)

    def oracle_prior_latent(alpha: float, seed: int) -> torch.Tensor:
        with _fixed_rng(model, seed):
            epsilon = torch.randn_like(oracle_prior_mean)
        z_p = oracle_prior_mean + alpha * epsilon * torch.exp(oracle_prior_logs)
        return model.model_g.flow(z_p, oracle_mask, g=speaker_embedding, reverse=True)

    posterior_manifest = _write_sweep(
        model,
        output_dir / "posterior_noise_sweep" / sample_name,
        "posterior_noise_sweep",
        config,
        posterior_latent,
        posterior_mask,
        speaker_embedding,
    )
    oracle_manifest = _write_sweep(
        model,
        output_dir / "oracle_prior_noise_sweep" / sample_name,
        "oracle_prior_noise_sweep",
        config,
        oracle_prior_latent,
        oracle_mask,
        speaker_embedding,
    )
    return {
        "posterior_noise_sweep": posterior_manifest,
        "oracle_prior_noise_sweep": oracle_manifest,
    }
