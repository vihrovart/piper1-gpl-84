"""Learning-rate helpers used by the piperVoice VITS extension."""


def learning_rate_multiplier(
    epoch: int,
    *,
    warmup_epochs: int,
    init_lr_ratio: float,
    decay: float,
) -> float:
    """Return the learning-rate multiplier for a zero-based training epoch."""
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be non-negative")
    if not 0 <= init_lr_ratio <= 1:
        raise ValueError("init_lr_ratio must be between zero and one")
    if decay <= 0:
        raise ValueError("decay must be positive")
    if warmup_epochs > 0 and epoch < warmup_epochs:
        if warmup_epochs == 1:
            return 1.0
        return init_lr_ratio + ((1.0 - init_lr_ratio) * epoch / (warmup_epochs - 1))

    decay_epoch = epoch if warmup_epochs == 0 else epoch - warmup_epochs + 1
    return decay**decay_epoch
