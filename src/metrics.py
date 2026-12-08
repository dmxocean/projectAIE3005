# -*- coding: utf-8 -*-
"""
Zero-lag spectral distortion and intrusive intelligibility evaluation metrics

Computes 24 kHz Log-Mel error, Multi-Scale STFT distance, and 16 kHz wideband PESQ and STOI
- Enforces strict zero-lag alignment so phase-free neural vocoders are never misaligned by raw waveform cross-correlation
- Downsamples both reference and reconstructed waveforms symmetrically to 16 kHz for ITU-T P.862.2 PESQ-WB and STOI
"""

from typing import Tuple

import numpy as np
import pesq
import pystoi
import torch

from src import audio, mel

# --- Evaluation Constants ---

EVAL_SR = audio.EVAL_SAMPLE_RATE
MS_STFT_FFTS: Tuple[int, ...] = (256, 512, 1024, 2048)
STFT_FLOOR = mel.MEL_FLOOR
EPS = 1e-8


# --- 24 kHz Spectral Fidelity Metrics ---

@torch.no_grad()
def mel_mse(mel_ref: torch.Tensor, mel_deg: torch.Tensor) -> float:
    """
    Compute mean squared error between two natural log-Mel spectrograms
    """
    n = min(mel_ref.shape[-1], mel_deg.shape[-1])
    diff = mel_ref[..., :n].float() - mel_deg[..., :n].float()
    return float(torch.mean(diff ** 2).item())


@torch.no_grad()
def mel_l1(mel_ref: torch.Tensor, mel_deg: torch.Tensor) -> float:
    """
    Compute mean absolute error between two natural log-Mel spectrograms
    """
    n = min(mel_ref.shape[-1], mel_deg.shape[-1])
    diff = torch.abs(mel_ref[..., :n].float() - mel_deg[..., :n].float())
    return float(torch.mean(diff).item())


@torch.no_grad()
def stft_distance(ref_wav_24k: torch.Tensor, deg_wav_24k: torch.Tensor) -> float:
    """
    Evaluate four-resolution 24 kHz STFT spectral convergence plus log-magnitude L1 distance at zero lag
    """
    x = ref_wav_24k.detach().float().view(-1)
    y = deg_wav_24k.detach().float().view(-1).to(x.device)
    n = min(x.numel(), y.numel())
    x = x[:n]
    y = y[:n]

    scale_dists = []
    for n_fft in MS_STFT_FFTS:
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
        mag_x = torch.abs(torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True))
        mag_y = torch.abs(torch.stft(y, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True))

        sc = torch.linalg.norm(mag_x - mag_y) / torch.clamp(torch.linalg.norm(mag_x), min=EPS)  # Frobenius spectral convergence
        log_l1 = torch.mean(torch.abs(torch.log(torch.clamp(mag_x, min=STFT_FLOOR)) - torch.log(torch.clamp(mag_y, min=STFT_FLOOR))))
        scale_dists.append(float((sc + log_l1).item()))

    return float(sum(scale_dists) / len(scale_dists))


# --- 16 kHz Wideband Intrusive Perceptual & Intelligibility Metrics ---

def _prepare_16k_pair(ref_wav_24k: torch.Tensor, deg_wav_24k: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """
    Trim a 24 kHz waveform pair at zero lag and downsample both identically to 16 kHz float32 arrays
    """
    n = min(ref_wav_24k.numel(), deg_wav_24k.numel())
    ref_16k = audio.resample_16k(ref_wav_24k.detach().cpu().float().view(-1)[:n]).numpy()
    deg_16k = audio.resample_16k(deg_wav_24k.detach().cpu().float().view(-1)[:n]).numpy()
    n16 = min(len(ref_16k), len(deg_16k))
    return np.ascontiguousarray(ref_16k[:n16], dtype=np.float32), np.ascontiguousarray(deg_16k[:n16], dtype=np.float32)


def pesq_wb(ref_wav_24k: torch.Tensor, deg_wav_24k: torch.Tensor) -> float:
    """
    Compute 16 kHz ITU-T P.862.2 wideband PESQ score on a zero-lag aligned 24 kHz waveform pair
    """
    ref_16k, deg_16k = _prepare_16k_pair(ref_wav_24k, deg_wav_24k)
    try:
        return float(pesq.pesq(EVAL_SR, ref_16k, deg_16k, "wb"))
    except Exception:
        return 1.0


def stoi_score(ref_wav_24k: torch.Tensor, deg_wav_24k: torch.Tensor) -> float:
    """
    Compute 16 kHz Short-Time Objective Intelligibility (STOI) on a zero-lag aligned 24 kHz waveform pair
    """
    ref_16k, deg_16k = _prepare_16k_pair(ref_wav_24k, deg_wav_24k)
    return float(pystoi.stoi(ref_16k, deg_16k, EVAL_SR, extended=False))


def pesq_stoi(ref_wav_24k: torch.Tensor, deg_wav_24k: torch.Tensor) -> Tuple[float, float]:
    """
    Evaluate both 16 kHz wideband PESQ and STOI from a single shared zero-lag downsampling pass
    """
    ref_16k, deg_16k = _prepare_16k_pair(ref_wav_24k, deg_wav_24k)
    try:
        p_val = float(pesq.pesq(EVAL_SR, ref_16k, deg_16k, "wb"))
    except Exception:
        p_val = 1.0

    s_val = float(pystoi.stoi(ref_16k, deg_16k, EVAL_SR, extended=False))
    return p_val, s_val
