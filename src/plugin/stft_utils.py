"""Differentiable COLA-STFT / ISTFT utilities matching Synth-EX kernel extraction."""

from __future__ import annotations

import torch


N_FFT = 32
HOP = 4
LENGTH = 128
N_FREQ = N_FFT // 2 + 1  # 17
N_FRAME = 1 + LENGTH // HOP  # 33


def make_hann(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.hann_window(N_FFT, periodic=True, device=device, dtype=dtype)


def stft_1d(x: torch.Tensor, window: torch.Tensor | None = None) -> torch.Tensor:
    """x: (B, L) -> complex (B, 17, 33)."""
    if window is None:
        window = make_hann(x.device, x.dtype)
    return torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=window,
        center=True,
        normalized=True,
        onesided=True,
        return_complex=True,
    )


def istft_1d(spec: torch.Tensor, window: torch.Tensor | None = None) -> torch.Tensor:
    """spec: complex (B, 17, 33) -> real (B, 128)."""
    if window is None:
        window = make_hann(spec.device, spec.real.dtype)
    return torch.istft(
        spec,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=window,
        center=True,
        normalized=True,
        onesided=True,
        length=LENGTH,
    )


def zero_edge_imag(imag: torch.Tensor) -> torch.Tensor:
    """DC (f=0) and Nyquist (f=16) bins of a real signal must have zero imaginary part."""
    out = imag.clone()
    out[:, 0, :] = 0.0
    out[:, -1, :] = 0.0
    return out
