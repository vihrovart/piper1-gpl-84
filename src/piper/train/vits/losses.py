import torch
from torch.nn import functional as F


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl = rl.float().detach()
            gl = gl.float()
            loss += torch.mean(torch.abs(rl - gl))

    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        dr = dr.float()
        dg = dg.float()
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg**2)
        loss += r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())

    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    gen_losses = []
    for dg in disc_outputs:
        dg = dg.float()
        l_dg = torch.mean((1 - dg) ** 2)
        gen_losses.append(l_dg)
        loss += l_dg

    return loss, gen_losses


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    """
    z_p, logs_q: [b, h, t_t]
    m_p, logs_p: [b, h, t_t]
    """
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    l_kl = kl / torch.sum(z_mask)
    return l_kl


# ---------------------------------------------------------------------------
# VITS2 duration losses
# masked_mean fixes the p0p4k bug where padded phonemes contributed to loss.
# ---------------------------------------------------------------------------


def masked_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute mean of ``loss`` over non-masked (non-padded) positions.

    Args:
        loss: Per-element loss, any shape compatible with ``mask``.
        mask: Binary mask (1 = valid, 0 = padded), same shape as ``loss`` or
            broadcastable.

    Returns:
        Scalar mean over valid positions.
    """
    return torch.sum(loss * mask) / torch.clamp_min(torch.sum(mask), 1)


def duration_discriminator_loss(
    disc_real_outputs: list[list[torch.Tensor]],
    disc_generated_outputs: list[list[torch.Tensor]],
    x_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[float], list[float]]:
    """Least-squares GAN loss for the duration discriminator with masking.

    Each element in the output lists is ``[B, T, 1]`` — per-token scores.
    ``x_mask`` is ``[B, 1, T]`` and is broadcast over the channel dim.

    Returns:
        (total_loss, real_losses, fake_losses) where the per-sub-discriminator
        losses are plain floats.
    """
    loss = torch.tensor(0.0, device=x_mask.device, dtype=torch.float32)
    r_losses: list[float] = []
    g_losses: list[float] = []
    mask = x_mask.transpose(1, 2)  # [B, T, 1] to match [B, T, 1] output
    for dr_list, dg_list in zip(disc_real_outputs, disc_generated_outputs):
        for dr, dg in zip(dr_list, dg_list):
            dr = dr.float()
            dg = dg.float()
            r_loss = masked_mean((1 - dr) ** 2, mask)
            g_loss = masked_mean(dg**2, mask)
            loss = loss + r_loss + g_loss
            r_losses.append(r_loss.item())
            g_losses.append(g_loss.item())
    return loss, r_losses, g_losses


def duration_generator_loss(
    disc_outputs: list[list[torch.Tensor]],
    x_mask: torch.Tensor,
) -> tuple[torch.Tensor, list[float]]:
    """Adversarial generator loss for the duration discriminator with masking.

    Returns:
        (total_loss, per-sub-discriminator losses as floats).
    """
    loss = torch.tensor(0.0, device=x_mask.device, dtype=torch.float32)
    gen_losses: list[float] = []
    mask = x_mask.transpose(1, 2)  # [B, T, 1]
    for dg_list in disc_outputs:
        for dg in dg_list:
            dg = dg.float()
            l_dg = masked_mean((1 - dg) ** 2, mask)
            gen_losses.append(l_dg.item())
            loss = loss + l_dg
    return loss, gen_losses


def duration_mse_loss(
    pred_log_duration: torch.Tensor,
    real_log_duration: torch.Tensor,
    x_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked MSE between predicted and real log-durations.

    Both inputs are ``[B, 1, T]``; ``x_mask`` is ``[B, 1, T]``.
    """
    return masked_mean((pred_log_duration - real_log_duration) ** 2, x_mask)
