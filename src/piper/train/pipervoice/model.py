"""piperVoice VITS model extensions without modifying upstream Piper modules."""

import logging
from functools import partial
from pathlib import Path
from typing import Any, Optional

import torch

from piper.train.vits.lightning import VitsModel

from .lr import learning_rate_multiplier
from .diagnostics import write_epoch_diagnostics
from .latent_noise_augmentation import LatentNoiseAugmentation
from .latent_noise_sweeps import LatentNoiseSweepConfig

_LOGGER = logging.getLogger(__name__)


class PiperVoiceVitsModel(VitsModel):
    """Upstream VITS model with piperVoice freeze, LR, and resume controls."""

    def __init__(
        self,
        *args,
        initial_checkpoint: Optional[str] = None,
        override_params: bool = False,
        freeze_linguistic: bool = False,
        freeze_enc_p: Optional[bool] = None,
        freeze_dp: Optional[bool] = None,
        freeze_enc_q: Optional[bool] = None,
        freeze_flow: Optional[bool] = None,
        freeze_dec: Optional[bool] = None,
        freeze_d: Optional[bool] = None,
        lr_enc_p: Optional[float] = None,
        lr_dp: Optional[float] = None,
        lr_enc_q: Optional[float] = None,
        lr_flow: Optional[float] = None,
        lr_dec: Optional[float] = None,
        lr_d: Optional[float] = None,
        audio_samples_dir: Optional[str] = None,
        probe_phrases_path: Optional[str] = None,
        probe_every_n_epochs: int = 1,
        posterior_reconstruction_test: bool = False,
        posterior_reconstruction_every_n_epochs: int = 5,
        latent_noise_augmentation: Optional[dict[str, Any]] = None,
        latent_noise_sweep: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        """Initialize the upstream model and apply piperVoice training policy."""
        super().__init__(*args, **kwargs)
        self.save_hyperparameters(
            "initial_checkpoint",
            "override_params",
            "freeze_linguistic",
            "freeze_enc_p",
            "freeze_dp",
            "freeze_enc_q",
            "freeze_flow",
            "freeze_dec",
            "freeze_d",
            "lr_enc_p",
            "lr_dp",
            "lr_enc_q",
            "lr_flow",
            "lr_dec",
            "lr_d",
            "audio_samples_dir",
            "probe_phrases_path",
            "probe_every_n_epochs",
            "posterior_reconstruction_test",
            "posterior_reconstruction_every_n_epochs",
            "latent_noise_augmentation",
            "latent_noise_sweep",
        )
        self._initial_checkpoint = initial_checkpoint
        self._audio_samples_dir = Path(audio_samples_dir) if audio_samples_dir else None
        self._probe_phrases_path = Path(probe_phrases_path) if probe_phrases_path else None
        if posterior_reconstruction_test and posterior_reconstruction_every_n_epochs < 1:
            raise ValueError("posterior_reconstruction_every_n_epochs must be >= 1")
        self._override_params = override_params
        self._freeze_settings = {
            "enc_p": freeze_linguistic if freeze_enc_p is None else freeze_enc_p,
            "dp": freeze_linguistic if freeze_dp is None else freeze_dp,
            "enc_q": False if freeze_enc_q is None else freeze_enc_q,
            "flow": False if freeze_flow is None else freeze_flow,
            "dec": False if freeze_dec is None else freeze_dec,
            "D": False if freeze_d is None else freeze_d,
        }
        self._module_learning_rates = {
            "enc_p": lr_enc_p,
            "dp": lr_dp,
            "enc_q": lr_enc_q,
            "flow": lr_flow,
            "dec": lr_dec,
            "D": lr_d,
        }
        self._last_reported_lrs: Optional[tuple[tuple[str, float], ...]] = None
        self.model_g.decoder_latent_augmentation = LatentNoiseAugmentation.from_config(
            latent_noise_augmentation
        )
        self._latent_noise_sweep = LatentNoiseSweepConfig.from_config(latent_noise_sweep)
        self._apply_module_freezes()

    def training_step(self, batch, batch_idx: int):
        """Train G and, unless frozen, every upstream discriminator."""
        opt_g, opt_d = self.optimizers()
        loss_g, loss_d, metrics = self._compute_loss(batch)
        sync_dist = int(getattr(self.trainer, "world_size", 1)) > 1
        self.log("loss_g", loss_g, batch_size=self.batch_size, sync_dist=sync_dist)
        self.log_dict(
            {f"train_{name}": value for name, value in metrics.items()},
            batch_size=self.batch_size,
            sync_dist=sync_dist,
        )
        opt_g.zero_grad()
        self.manual_backward(loss_g)
        self.log(
            "grad_norm_g",
            self._gradient_norm(self.model_g),
            batch_size=self.batch_size,
            sync_dist=sync_dist,
        )
        opt_g.step()

        if not self._freeze_settings["D"]:
            self.log("loss_d", loss_d, batch_size=self.batch_size, sync_dist=sync_dist)
            opt_d.zero_grad()
            self.manual_backward(loss_d)
            self.log(
                "grad_norm_d",
                self._discriminator_gradient_norm(),
                batch_size=self.batch_size,
                sync_dist=sync_dist,
            )
            opt_d.step()

    def configure_optimizers(self):
        """Create named module LR groups and epoch-relative manual schedules."""
        generator_params = (
            self._generator_param_groups()
            if self._has_generator_lr_overrides()
            else self.model_g.parameters()
        )
        discriminator_params = list(self.model_d.parameters())
        if self.model_mrd is not None:
            discriminator_params.extend(self.model_mrd.parameters())
        discriminator_lr = self._module_lr("D", self.hparams.learning_rate_d)
        if self._module_learning_rates["D"] is not None:
            discriminator_params = [
                {"name": "D", "params": discriminator_params, "lr": discriminator_lr}
            ]

        optimizers = [
            torch.optim.AdamW(
                generator_params,
                lr=self.hparams.learning_rate,
                betas=self.hparams.betas,
                eps=self.hparams.eps,
            ),
            torch.optim.AdamW(
                discriminator_params,
                lr=self.hparams.learning_rate_d,
                betas=self.hparams.betas_d,
                eps=self.hparams.eps,
            ),
        ]
        return optimizers, [
            torch.optim.lr_scheduler.LambdaLR(
                optimizers[0],
                lr_lambda=partial(
                    learning_rate_multiplier,
                    warmup_epochs=self.hparams.warmup_epochs,
                    init_lr_ratio=self.hparams.init_lr_ratio,
                    decay=self.hparams.lr_decay,
                ),
            ),
            torch.optim.lr_scheduler.LambdaLR(
                optimizers[1],
                lr_lambda=partial(
                    learning_rate_multiplier,
                    warmup_epochs=self.hparams.warmup_epochs,
                    init_lr_ratio=self.hparams.init_lr_ratio,
                    decay=self.hparams.lr_decay_d,
                ),
            ),
        ]

    def on_train_epoch_start(self) -> None:
        """Report effective learning rates once per training epoch."""
        self._report_learning_rates(epoch=int(self.current_epoch), log_scalars=True)

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        """Advance both manual schedulers after the last batch of an epoch."""
        if batch_idx + 1 != int(self.trainer.num_training_batches):
            return
        schedulers = self.lr_schedulers()
        if not isinstance(schedulers, (list, tuple)):
            schedulers = [schedulers]
        for scheduler in schedulers:
            scheduler.step()
        self._report_learning_rates(epoch=int(self.current_epoch) + 1, log_scalars=False)

    def on_fit_start(self) -> None:
        """Load compatible initial weights before optional upstream warmstarts."""
        if self._initial_checkpoint is not None:
            self._warmstart_from_ckpt(self._initial_checkpoint)
            self._initial_checkpoint = None
        super().on_fit_start()
        if self._override_params:
            self._override_optimizer_params()

    def on_validation_epoch_end(self) -> None:
        """Retain upstream MOS/audio logging and add piperVoice disk diagnostics."""
        super().on_validation_epoch_end()
        write_epoch_diagnostics(self)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Record discriminator topology required for safe optimizer restoration."""
        checkpoint["piperVoice_model_layout"] = {
            "use_mrd": self.model_mrd is not None,
            "dual_duration_predictor": self.model_g.dp_det is not None,
            "vits11_mode": self.model_g.vits11_mode,
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Adapt optional-module state and reset incompatible optimizer state."""
        source_layout = checkpoint.get("piperVoice_model_layout", {})
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict):
            return

        source_use_mrd = (
            source_layout.get("use_mrd") if isinstance(source_layout, dict) else None
        )
        if source_use_mrd is None:
            source_use_mrd = any(key.startswith("model_mrd.") for key in state_dict)
        target_use_mrd = self.model_mrd is not None

        source_dual_dp = (
            source_layout.get("dual_duration_predictor")
            if isinstance(source_layout, dict)
            else None
        )
        if source_dual_dp is None:
            source_dual_dp = any(key.startswith("model_g.dp_det.") for key in state_dict)
        target_dual_dp = self.model_g.dp_det is not None
        source_vits11_mode = (
            source_layout.get("vits11_mode")
            if isinstance(source_layout, dict)
            else None
        )
        if source_vits11_mode is None:
            source_vits11_mode = (
                "fpn"
                if any(key.startswith("model_g.frame_prior.") for key in state_dict)
                else "legacy"
            )
        target_vits11_mode = self.model_g.vits11_mode

        topology_changed = False
        current_state = self.state_dict()

        if source_vits11_mode != target_vits11_mode:
            topology_changed = True

        if source_use_mrd != target_use_mrd:
            topology_changed = True
            if target_use_mrd:
                for key, value in current_state.items():
                    if key.startswith("model_mrd."):
                        state_dict.setdefault(key, value)
            else:
                for key in tuple(state_dict):
                    if key.startswith("model_mrd."):
                        state_dict.pop(key)

        if source_dual_dp != target_dual_dp:
            topology_changed = True
            if target_dual_dp:
                for key, value in current_state.items():
                    if key.startswith("model_g.dp_det."):
                        state_dict.setdefault(key, value)
            else:
                for key in tuple(state_dict):
                    if key.startswith("model_g.dp_det."):
                        state_dict.pop(key)

        source_has_fpn = source_vits11_mode == "fpn"
        target_has_fpn = self.model_g.frame_prior is not None
        if source_has_fpn != target_has_fpn:
            topology_changed = True
            if target_has_fpn:
                for key, value in current_state.items():
                    if key.startswith("model_g.frame_prior."):
                        state_dict.setdefault(key, value)
            else:
                for key in tuple(state_dict):
                    if key.startswith("model_g.frame_prior."):
                        state_dict.pop(key)

        if topology_changed:
            checkpoint["optimizer_states"] = []
            checkpoint["lr_schedulers"] = []
            _LOGGER.warning(
                "[resume] Model topology changed (MRD %s->%s, dual-DP %s->%s, "
                "VITS1.1 %s->%s); "
                "reset optimizer and scheduler state.",
                source_use_mrd,
                target_use_mrd,
                source_dual_dp,
                target_dual_dp,
                source_vits11_mode,
                target_vits11_mode,
            )

    def _apply_module_freezes(self) -> None:
        """Freeze requested generator modules and all configured discriminators."""
        targets = {
            "enc_p": tuple(
                module
                for module in (self.model_g.enc_p, self.model_g.frame_prior)
                if module is not None
            ),
            "dp": tuple(
                module
                for module in (self.model_g.dp, self.model_g.dp_det)
                if module is not None
            ),
            "enc_q": (self.model_g.enc_q,),
            "flow": (self.model_g.flow,),
            "dec": (self.model_g.dec,),
            "D": (self.model_d,) if self.model_mrd is None else (self.model_d, self.model_mrd),
        }
        for name, modules in targets.items():
            if not self._freeze_settings[name]:
                continue
            for module in modules:
                for parameter in module.parameters():
                    parameter.requires_grad = False
            _LOGGER.info("[freeze] Frozen %s", name)

    def _gradient_norm(self, module: torch.nn.Module) -> torch.Tensor:
        """Return the L2 norm of materialized gradients without modifying them."""
        total = torch.zeros((), device=self.device)
        for parameter in module.parameters():
            if parameter.grad is not None:
                total = total + parameter.grad.detach().norm(2).pow(2)
        return total.sqrt()

    def _discriminator_gradient_norm(self) -> torch.Tensor:
        """Return the joint MPD/MRD gradient norm governed by `freeze_d`."""
        total = self._gradient_norm(self.model_d).pow(2)
        if self.model_mrd is not None:
            total = total + self._gradient_norm(self.model_mrd).pow(2)
        return total.sqrt()

    def _has_generator_lr_overrides(self) -> bool:
        """Return whether generator modules require named optimizer groups."""
        return any(
            self._module_learning_rates[name] is not None
            for name in ("enc_p", "dp", "enc_q", "flow", "dec")
        )

    def _module_lr(self, name: str, default: float) -> float:
        """Return the configured module LR or its optimizer default."""
        value = self._module_learning_rates[name]
        return default if value is None else value

    def _generator_param_groups(self) -> list[dict]:
        """Build stable, named generator optimizer groups."""
        targets = {
            "enc_p": tuple(
                module
                for module in (self.model_g.enc_p, self.model_g.frame_prior)
                if module is not None
            ),
            "dp": (self.model_g.dp, self.model_g.dp_det),
            "enc_q": self.model_g.enc_q,
            "flow": self.model_g.flow,
            "dec": self.model_g.dec,
        }
        seen = set()
        groups = []
        for name, module_or_modules in targets.items():
            modules = (
                module_or_modules
                if isinstance(module_or_modules, tuple)
                else (module_or_modules,)
            )
            params = [
                parameter
                for module in modules
                if module is not None
                for parameter in module.parameters()
            ]
            seen.update(id(parameter) for parameter in params)
            groups.append(
                {"name": name, "params": params, "lr": self._module_lr(name, self.hparams.learning_rate)}
            )
        other = [parameter for parameter in self.model_g.parameters() if id(parameter) not in seen]
        if other:
            groups.append({"name": "other", "params": other, "lr": self.hparams.learning_rate})
        return groups

    def _report_learning_rates(self, *, epoch: int, log_scalars: bool) -> None:
        """Emit rank-zero console and TensorBoard LR telemetry."""
        if not getattr(self.trainer, "is_global_zero", True):
            return
        optimizers = self.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]
        groups = optimizers[0].param_groups
        metrics = {
            "lr_g": float(next((group for group in groups if group.get("name") == "other"), groups[0])["lr"]),
            "lr_d": float(optimizers[1].param_groups[0]["lr"]),
        }
        for group in groups:
            if group.get("name") in {"enc_p", "dp", "enc_q", "flow", "dec"}:
                metrics[f"lr_{group['name']}"] = float(group["lr"])
        reported = tuple(metrics.items())
        if reported != self._last_reported_lrs:
            _LOGGER.info("[lr] epoch=%s %s", epoch, " ".join(f"{name}={value:.8g}" for name, value in metrics.items()))
            self._last_reported_lrs = reported
        if log_scalars and getattr(self.logger, "experiment", None) is not None:
            for name, value in metrics.items():
                self.logger.experiment.add_scalar(name, value, global_step=epoch)

    def _override_optimizer_params(self) -> None:
        """Apply current CLI optimizer settings after Lightning restores a checkpoint."""
        optimizers = self.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]
        settings = (
            (self.hparams.learning_rate, self.hparams.betas, self.hparams.eps),
            (self.hparams.learning_rate_d, self.hparams.betas_d, self.hparams.eps),
        )
        for optimizer, (default_lr, betas, eps) in zip(optimizers, settings):
            for group in optimizer.param_groups:
                name = group.get("name")
                base_lr = self._module_lr(name, default_lr) if name in self._module_learning_rates else default_lr
                group.update({"lr": base_lr, "initial_lr": base_lr, "betas": betas, "eps": eps})
        schedulers = self.lr_schedulers()
        if not isinstance(schedulers, (list, tuple)):
            schedulers = [schedulers] if schedulers is not None else []
        for scheduler, optimizer in zip(schedulers, optimizers):
            base_lrs = [group["initial_lr"] for group in optimizer.param_groups]
            scheduler.base_lrs = list(base_lrs)
            epoch = max(int(getattr(scheduler, "last_epoch", 0)), 0)
            lambdas = getattr(scheduler, "lr_lambdas", [])
            current_lrs = [base * fn(epoch) for base, fn in zip(base_lrs, lambdas)]
            if len(current_lrs) != len(base_lrs):
                current_lrs = base_lrs
            for group, current_lr in zip(optimizer.param_groups, current_lrs):
                group["lr"] = current_lr
            scheduler._last_lr = list(current_lrs)
        _LOGGER.info("[override_params] Applied current optimizer and scheduler settings")
