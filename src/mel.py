# -*- coding: utf-8 -*-
"""
Vocos-matched 24 kHz STFT and 100-band HTK log-Mel front end

Computes phase-discarded log-Mel spectrograms at 93.75 frames per second and evaluates multi-scale Mel reconstruction losses
- Matches pretrained 24 kHz Vocos unnormalized HTK filterbank, FFT size 1024, hop 256, and 100 Mel bands bit-for-bit
- Provides non-negative Mel-to-linear magnitude pseudo-inversion for classical Griffin-Lim phase synthesis
"""

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torchaudio

# --- Signal Constants ---

SAMPLE_RATE = 24000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 100
FRAME_RATE = SAMPLE_RATE / HOP_LENGTH  # Exact 93.75 frames per second for bitrate accounting
MEL_FLOOR = 1e-7
STFT_SCALES: Tuple[int, ...] = (32, 64, 128, 256, 512, 1024)
SCALE_BANDS: Tuple[int, ...] = (5, 10, 20, 40, 80, 100)
SEED = 42


# --- Vocos-Matched Log-Mel Feature Extractor ---

class LogMelExtractor(nn.Module):
    """
    Differentiable 24 kHz STFT to 100-band natural log-Mel projector

    Matches the center-padded HTK spectral front end expected by the 24 kHz Vocos iSTFT generator with zero discrepancy
    IMPORTANT: Input waveforms must be resampled to 24000 Hz mono prior to forward invocation
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH, n_mels: int = N_MELS):
        """
        Configure unnormalized HTK Mel filterbank buffers and pseudo-inverse projection matrix

        Args:
            sample_rate (int): Target waveform sampling frequency in Hz
            n_fft (int): FFT and Hann window size in samples
            hop_length (int): Frame stride in samples yielding 93.75 Hz at 24 kHz
            n_mels (int): Number of triangular Mel filterbank channels
        Returns:
            None
        """
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            center=True,
            power=1.0,  # Vocos expects linear magnitude projection rather than power spectrum
            norm=None,  # Pretrained Vocos uses unnormalized HTK triangular filters
            mel_scale="htk",
        )
        fb = self.mel_spec.mel_scale.fb.detach().double()  # Shape (n_freqs=513, n_mels=100)
        pinv = torch.linalg.pinv(fb.transpose(0, 1)).to(torch.float32).contiguous()  # Shape (513, 100)
        self.register_buffer("mel_pinv", pinv)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Project a 1D or batched 2D 24 kHz waveform tensor into natural log-Mel spectrograms
        """
        unbatched = wav.dim() == 1
        x = wav.unsqueeze(0).float() if unbatched else wav.float()
        mag_mel = self.mel_spec(x)  # Discard STFT phase and pool harmonic bins into 100 Mel bands
        log_m = torch.log(torch.clamp(mag_mel, min=MEL_FLOOR))  # Bound silence energy to keep gradients finite
        return log_m.squeeze(0) if unbatched else log_m

    def mel_to_linear(self, log_mel: torch.Tensor) -> torch.Tensor:
        """
        Approximate non-negative 513-bin linear STFT magnitudes from unpacked 100-band log-Mel frames
        """
        unbatched = log_mel.dim() == 2
        m = log_mel.unsqueeze(0).float() if unbatched else log_mel.float()
        mel_mag = torch.exp(m)
        lin_mag = torch.clamp(torch.matmul(self.mel_pinv, mel_mag), min=0.0)  # Enforce physical non-negativity for Griffin-Lim
        return lin_mag.squeeze(0) if unbatched else lin_mag


# --- Multi-Scale Log-Mel Spectral Loss ---

class MultiScaleMelLoss(nn.Module):
    """
    Six-resolution natural log-Mel L1 reconstruction objective for vocoder spectral supervision

    Evaluates time-frequency envelope fidelity simultaneously across short transient windows and narrow harmonic windows
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, fft_sizes: Tuple[int, ...] = STFT_SCALES, mel_bins: Tuple[int, ...] = SCALE_BANDS):
        """
        Instantiate multi-resolution HTK MelSpectrogram analyzers

        Args:
            sample_rate (int): Waveform sampling rate in Hz
            fft_sizes (Tuple[int, ...]): Window and FFT lengths in samples
            mel_bins (Tuple[int, ...]): Mel channel counts paired with each FFT length
        Returns:
            None
        """
        super().__init__()
        transforms = []
        for n_fft, n_mels in zip(fft_sizes, mel_bins):
            transforms.append(
                torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=n_fft,
                    win_length=n_fft,
                    hop_length=max(n_fft // 4, 1),
                    n_mels=n_mels,
                    center=True,
                    power=1.0,
                    norm=None,
                    mel_scale="htk",
                )
            )
        self.analyzers = nn.ModuleList(transforms)

    def forward(self, ref_wav: torch.Tensor, deg_wav: torch.Tensor) -> torch.Tensor:
        """
        Compute summed L1 log-Mel distance across all six STFT resolutions in float32 precision
        """
        x = ref_wav.unsqueeze(0).float() if ref_wav.dim() == 1 else ref_wav.float()
        y = deg_wav.unsqueeze(0).float() if deg_wav.dim() == 1 else deg_wav.float()
        n = min(x.shape[-1], y.shape[-1])
        x = x[..., :n]
        y = y[..., :n]

        total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        for spec_fn in self.analyzers:
            ref_log = torch.log(torch.clamp(spec_fn(x), min=MEL_FLOOR))
            deg_log = torch.log(torch.clamp(spec_fn(y), min=MEL_FLOOR))
            total_loss = total_loss + torch.mean(torch.abs(ref_log - deg_log))

        return total_loss


# --- Vocos Equivalence Probe ---

@torch.no_grad()
def check_vocos_parity(vocos_extractor: nn.Module, local_extractor: LogMelExtractor, device: str = "cuda") -> Dict[str, Any]:
    """
    Verify numerical equivalence between the pretrained Vocos feature extractor and LogMelExtractor

    Args:
        vocos_extractor (nn.Module): Feature extractor attached to pretrained Vocos
        local_extractor (LogMelExtractor): Project LogMelExtractor instance
        device (str): Torch device used for evaluation
    Returns:
        Dict[str, Any]: Maximum absolute tensor discrepancy and output spectrogram shape
    """
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    probe = torch.randn(2, 24064, generator=gen, dtype=torch.float32).to(device)
    ref = vocos_extractor.to(device).eval()(probe)
    out = local_extractor.to(device).eval()(probe)
    diff = float(torch.max(torch.abs(ref - out)).item())

    return {
        "max_abs_diff": diff,
        "shape": tuple(out.shape),
    }
