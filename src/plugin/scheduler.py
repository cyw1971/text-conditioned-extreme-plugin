"""Spectral SBD / SEE dynamic scheduler for selective diffusion-step intervention."""

from __future__ import annotations

import torch
from plugin.stft_utils import stft_1d


class SpectralScheduler:
    """Computes SBD (Spectral Backbone Drift) and SEE (Spectral Extreme Emergence)
    on S(t) = STFT(x0_hat^(t)) to determine per-sample g_time(t) in [0, 1].
    """

    def __init__(
        self,
        tau_sbd: float = 0.08,
        tau_see: float = 1.50,
        t_max_gate: int = 16,
        t_min_always: int = 4,
    ):
        self.tau_sbd = float(tau_sbd)
        self.tau_see = float(tau_see)
        self.t_max_gate = int(t_max_gate)
        self.t_min_always = int(t_min_always)
        self.prev_lo_mag: torch.Tensor | None = None
        self.activated: torch.Tensor | None = None

    def reset(self) -> None:
        self.prev_lo_mag = None
        self.activated = None

    @torch.no_grad()
    def step(
        self,
        x0_hat: torch.Tensor,
        step_idx: int,
        frame_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            x0_hat: (B, 128) current host estimate
            step_idx: integer diffusion step t in [0, 49]
            frame_mask: (B, 33) target segment mask
        Returns:
            g_time: (B,) float in [0, 1]
            stats: mean SBD, SEE, active fraction for logging
        """
        B = x0_hat.shape[0]
        device = x0_hat.device
        S = stft_1d(x0_hat)  # (B, 17, 33)
        lo_mag = S[:, :2, :].abs()  # (B, 2, 33)
        ev_mag = S[:, 2:, :].abs()  # (B, 15, 33)

        if self.prev_lo_mag is None:
            sbd = torch.ones(B, device=device)
        else:
            diff_norm = (lo_mag - self.prev_lo_mag).flatten(1).norm(dim=1)
            prev_norm = self.prev_lo_mag.flatten(1).norm(dim=1).clamp_min(1e-6)
            sbd = diff_norm / prev_norm
        self.prev_lo_mag = lo_mag

        # SEE: relative excess of event-band energy in target frames vs per-sample median
        bg_med = ev_mag.flatten(1).median(dim=1).values.clamp_min(1e-4)  # (B,)
        m = frame_mask.unsqueeze(1)  # (B, 1, 33)
        m_sum = m.sum(dim=(1, 2)).clamp_min(1.0) * ev_mag.shape[1]
        ev_mean = (ev_mag * m).sum(dim=(1, 2)) / m_sum
        see = (ev_mean - bg_med) / bg_med

        if self.activated is None:
            self.activated = torch.zeros(B, dtype=torch.bool, device=device)

        # Once SBD drops below tau_sbd (skeleton stable) and SEE <= tau_see (not locked)
        # inside [0, t_max_gate], latch into active window [t_CA, 0].
        cond_now = (sbd <= self.tau_sbd) & (see <= self.tau_see) & (step_idx <= self.t_max_gate)
        if step_idx <= self.t_min_always:
            cond_now = torch.ones(B, dtype=torch.bool, device=device)
        self.activated = self.activated | cond_now

        g_time = self.activated.float()
        stats = {
            "sbd": float(sbd.mean()),
            "see": float(see.mean()),
            "active_frac": float(g_time.mean()),
        }
        return g_time, stats
