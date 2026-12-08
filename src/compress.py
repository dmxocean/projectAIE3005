# -*- coding: utf-8 -*-
"""
Bitrate accounting and classical Type-II DCT uniform scalar quantization bottleneck

Implements exact frame-rate bit accounting at 93.75 frames/s and the classical designed compression baseline
- Applies an orthonormal 100-point Type-II DCT across Mel bands independently per frame
- Calibrates per-coefficient +-3 sigma clipping bounds and persists checkpoints via src.paths
- Includes closed-form reverse water-filling bit allocation for rate-distortion diagnostic checks
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src import audio, mel, paths

# --- Bitrate & Bottleneck Constants ---

N_MELS = mel.N_MELS
FRAME_RATE = mel.FRAME_RATE  # Exact 93.75 frames per second (24000 / 256)
TARGET_RATES: Tuple[float, ...] = (1.5, 3.0, 6.0)
SIGMA_CLIP = 3.0
EPS = 1e-8
SEED = 42

RATE_CONFIGS: Dict[float, Dict[str, int]] = {
    1.5: {"bits_per_frame": 16, "dct_k": 4, "dct_bits": 4, "fsq_dim": 8, "fsq_levels": 4},
    3.0: {"bits_per_frame": 32, "dct_k": 8, "dct_bits": 4, "fsq_dim": 16, "fsq_levels": 4},
    6.0: {"bits_per_frame": 64, "dct_k": 16, "dct_bits": 4, "fsq_dim": 16, "fsq_levels": 16},
}


# --- Bitrate Accounting & Transform Matrix ---

def nominal_kbps(bits_per_frame: int) -> float:
    """
    Compute exact stream bitrate in kilobits per second at 93.75 frames per second
    """
    return float((FRAME_RATE * bits_per_frame) / 1000.0)


def empirical_kbps(num_frames: int, bits_per_frame: int, num_samples: int, sample_rate: int = audio.SAMPLE_RATE) -> float:
    """
    Measure delivered bitrate over a finite utterance from active hop intervals and waveform duration

    Args:
        num_frames (int): Number of centered STFT frames extracted from the waveform
        bits_per_frame (int): Fixed discrete payload bits transmitted per frame
        num_samples (int): Reference waveform sample count
        sample_rate (int): Waveform sampling rate in Hz
    Returns:
        float: Empirical bitrate in kilobits per second
    """
    hop_frames = max(num_frames - 1, 1)  # Centered STFT adds one boundary frame beyond hop intervals
    duration_sec = max(num_samples / float(sample_rate), EPS)
    return float((hop_frames * bits_per_frame) / (duration_sec * 1000.0))


def build_dct_matrix(n_bins: int = N_MELS) -> torch.Tensor:
    """
    Construct the exact orthonormal Type-II Discrete Cosine Transform matrix
    """
    m_idx = torch.arange(n_bins, dtype=torch.float64).unsqueeze(0)
    k_idx = torch.arange(n_bins, dtype=torch.float64).unsqueeze(1)
    angles = math.pi * (2.0 * m_idx + 1.0) * k_idx / (2.0 * n_bins)
    scales = torch.full((n_bins, 1), math.sqrt(2.0 / n_bins), dtype=torch.float64)
    scales[0, 0] = math.sqrt(1.0 / n_bins)  # Enforce orthonormal unit energy on the DC row
    return (scales * torch.cos(angles)).to(torch.float32).contiguous()


# --- Path A: Classical DCT + Uniform Scalar Quantizer ---

class DCTQuantizer(nn.Module):
    """
    Frame-independent orthonormal Type-II DCT truncation and uniform scalar quantizer

    Projects 100-band log-Mel frames onto cepstral modes, clips retained modes to +-3 training sigmas, and rounds uniformly
    IMPORTANT: Call fit or load_checkpoint prior to encoding so quantization bounds reflect corpus statistics
    """

    def __init__(self, n_mels: int = N_MELS, sigma_clip: float = SIGMA_CLIP):
        """
        Register orthonormal DCT basis and uninitialized per-mode calibration buffers
        """
        super().__init__()
        self.n_mels = n_mels
        self.sigma_clip = sigma_clip
        self.register_buffer("dct_mat", build_dct_matrix(n_mels))
        self.register_buffer("mean", torch.zeros(n_mels, dtype=torch.float32))
        self.register_buffer("std", torch.ones(n_mels, dtype=torch.float32))
        self.register_buffer("mel_mean", torch.zeros(n_mels, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(n_mels, dtype=torch.float32))
        self.register_buffer("is_fitted", torch.tensor(False, dtype=torch.bool))

    def to_cepstral(self, log_mel: torch.Tensor) -> torch.Tensor:
        """
        Apply orthonormal Type-II DCT along the 100 Mel frequency bands
        """
        unbatched = log_mel.dim() == 2
        x = log_mel.unsqueeze(0).float() if unbatched else log_mel.float()
        cep = torch.matmul(self.dct_mat, x)  # Decorrelate frequency bands frame by frame
        return cep.squeeze(0) if unbatched else cep

    def from_cepstral(self, cep: torch.Tensor) -> torch.Tensor:
        """
        Apply orthonormal Type-III Inverse DCT back to 100-band log-Mel space
        """
        unbatched = cep.dim() == 2
        c = cep.unsqueeze(0).float() if unbatched else cep.float()
        rec = torch.matmul(self.dct_mat.transpose(0, 1), c)  # Transpose equals exact inverse for orthonormal DCT
        return rec.squeeze(0) if unbatched else rec

    def encode_uniform(self, log_mel: torch.Tensor, k_keep: int, bits: int) -> torch.Tensor:
        """
        Truncate to k_keep cepstral modes and quantize uniformly to b-bit integer indices

        Args:
            log_mel (torch.Tensor): Input log-Mel tensor of shape (100, frames) or (batch, 100, frames)
            k_keep (int): Number of low-quefrency DCT coefficients retained per frame
            bits (int): Uniform bit depth per retained coefficient
        Returns:
            torch.Tensor: Integer quantizer codes in [0, 2^bits - 1]
        """
        if not bool(self.is_fitted.item()):
            raise RuntimeError("DCTQuantizer must be fitted or loaded before encoding")

        cep = self.to_cepstral(log_mel)[..., :k_keep, :]
        mu = self.mean[:k_keep].unsqueeze(-1)
        sig = torch.clamp(self.std[:k_keep].unsqueeze(-1), min=EPS)
        low = mu - self.sigma_clip * sig
        high = mu + self.sigma_clip * sig

        levels = (1 << bits) - 1
        normed = (torch.clamp(cep, low, high) - low) / torch.clamp(high - low, min=EPS)
        codes = torch.round(normed * levels).to(torch.long)  # Map linearly onto integer codepoints
        return codes

    def decode_uniform(self, codes: torch.Tensor, bits: int) -> torch.Tensor:
        """
        Dequantize integer codes, zero-pad discarded high quefrencies, and invert DCT
        """
        unbatched = codes.dim() == 2
        q = codes.unsqueeze(0) if unbatched else codes
        bsz, k_keep, frames = q.shape

        mu = self.mean[:k_keep].view(1, k_keep, 1)
        sig = torch.clamp(self.std[:k_keep].view(1, k_keep, 1), min=EPS)
        low = mu - self.sigma_clip * sig
        high = mu + self.sigma_clip * sig

        levels = float((1 << bits) - 1)
        c_kept = low + (q.float() / levels) * (high - low)
        c_full = torch.zeros((bsz, self.n_mels, frames), device=q.device, dtype=torch.float32)
        c_full[:, :k_keep, :] = c_kept  # Zero-fill truncated ripple coefficients k >= K

        rec = self.from_cepstral(c_full)
        return rec.squeeze(0) if unbatched else rec

    def compress_custom(self, log_mel: torch.Tensor, k_keep: int, bits: int) -> Dict[str, Any]:
        """
        Execute full DCT truncation, uniform quantization, and iDCT unpacking for a (K, b) pair

        Args:
            log_mel (torch.Tensor): Input log-Mel spectrogram
            k_keep (int): Number of retained DCT coefficients
            bits (int): Uniform bit depth per retained coefficient
        Returns:
            Dict[str, Any]: Reconstructed mel_hat, integer codes, bits_per_frame, and nominal_kbps
        """
        codes = self.encode_uniform(log_mel, k_keep=k_keep, bits=bits)
        mel_hat = self.decode_uniform(codes, bits=bits)
        bpf = int(k_keep * bits)
        return {
            "mel_hat": mel_hat,
            "codes": codes,
            "bits_per_frame": bpf,
            "nominal_kbps": nominal_kbps(bpf),
        }

    def compress_rate(self, log_mel: torch.Tensor, kbps: float) -> Dict[str, Any]:
        """
        Compress and unpack a log-Mel spectrogram at a canonical bitrate (1.5, 3.0, or 6.0 kbps)
        """
        cfg = RATE_CONFIGS[float(kbps)]
        return self.compress_custom(log_mel, k_keep=cfg["dct_k"], bits=cfg["dct_bits"])

    def waterfilling_bits(self, total_bits: int = 32, k_keep: int = 16) -> List[int]:
        """
        Compute closed-form Huang-Schultheiss reverse water-filling integer bit allocation
        """
        variances = torch.clamp(self.std[:k_keep].double() ** 2, min=EPS)
        log_geom = torch.mean(torch.log2(variances))
        raw_bits = (total_bits / float(k_keep)) + 0.5 * (torch.log2(variances) - log_geom)  # High-rate MSE optimal allocation
        floored = torch.clamp(torch.floor(raw_bits), min=1.0)

        alloc = [int(v) for v in floored.tolist()]
        diff = total_bits - sum(alloc)
        fracs = (raw_bits - floored).tolist()

        while diff > 0:
            idx = max(range(k_keep), key=lambda i: (fracs[i], -i))
            alloc[idx] += 1
            fracs[idx] -= 1.0  # Distribute surplus bits to largest fractional remainders
            diff -= 1

        while diff < 0:
            candidates = [i for i in range(k_keep) if alloc[i] > 1]
            idx = min(candidates, key=lambda i: (fracs[i], i))
            alloc[idx] -= 1
            fracs[idx] += 1.0
            diff += 1

        return alloc

    def compress_nonuniform(self, log_mel: torch.Tensor, bit_alloc: List[int]) -> Dict[str, Any]:
        """
        Quantize retained DCT modes using a per-coefficient integer bit-allocation vector

        Args:
            log_mel (torch.Tensor): Input log-Mel spectrogram
            bit_alloc (List[int]): Bit depth b_k >= 1 assigned to each mode k in 0..K-1
        Returns:
            Dict[str, Any]: Reconstructed mel_hat, bits_per_frame, and nominal_kbps
        """
        unbatched = log_mel.dim() == 2
        x = log_mel.unsqueeze(0).float() if unbatched else log_mel.float()
        cep = self.to_cepstral(x)
        bsz, _, frames = cep.shape

        c_full = torch.zeros((bsz, self.n_mels, frames), device=x.device, dtype=torch.float32)
        for k, b_k in enumerate(bit_alloc):
            mu_k = self.mean[k]
            sig_k = torch.clamp(self.std[k], min=EPS)
            low_k = mu_k - self.sigma_clip * sig_k
            high_k = mu_k + self.sigma_clip * sig_k
            levels_k = float((1 << int(b_k)) - 1)
            q_k = torch.round(((torch.clamp(cep[:, k, :], low_k, high_k) - low_k) / torch.clamp(high_k - low_k, min=EPS)) * levels_k)
            c_full[:, k, :] = low_k + (q_k / max(levels_k, 1.0)) * (high_k - low_k)

        rec = self.from_cepstral(c_full)
        bpf = int(sum(bit_alloc))
        return {
            "mel_hat": rec.squeeze(0) if unbatched else rec,
            "bits_per_frame": bpf,
            "nominal_kbps": nominal_kbps(bpf),
        }

    @torch.no_grad()
    def fit(self, records: List[Dict[str, Any]], extractor: mel.LogMelExtractor, split_tag: str = "train", max_clips: int = 4000, device: str = "cuda", name: str = "dct_stats") -> Dict[str, Any]:
        """
        Calibrate per-coefficient DCT and Mel mean/std statistics over corpus frames and persist artifacts

        Args:
            records (List[Dict[str, Any]]): Manifest records used exclusively for calibration
            extractor (mel.LogMelExtractor): Active Vocos-matched log-Mel front end
            split_tag (str): Source split identifier recorded in checkpoint metadata
            max_clips (int): Maximum deterministic subset of clips scanned for moment estimation
            device (str): Torch device used for STFT and DCT accumulation
            name (str): Checkpoint stem persisted under models/checkpoints
        Returns:
            Dict[str, Any]: Saved metadata summary including frame counts and calibration MSEs
        """
        t0 = time.time()
        self.to(device)
        extractor = extractor.to(device).eval()

        if len(records) > max_clips:
            stride = max(len(records) // max_clips, 1)
            subset = records[::stride][:max_clips]  # Deterministic even stride across sorted speaker utterances
        else:
            subset = list(records)

        cep_sum = torch.zeros(self.n_mels, dtype=torch.float64, device=device)
        cep_sq = torch.zeros(self.n_mels, dtype=torch.float64, device=device)
        mel_sum = torch.zeros(self.n_mels, dtype=torch.float64, device=device)
        mel_sq = torch.zeros(self.n_mels, dtype=torch.float64, device=device)
        total_frames = 0

        # Streaming float64 moment accumulation across utterances
        for rec in subset:
            wav = audio.load_waveform(rec, target_sr=audio.SAMPLE_RATE, normalize=True).to(device)
            m_mat = extractor(wav)
            c_mat = self.to_cepstral(m_mat)

            mel_f64 = m_mat.double()
            cep_f64 = c_mat.double()
            mel_sum += mel_f64.sum(dim=-1)
            mel_sq += (mel_f64 ** 2).sum(dim=-1)
            cep_sum += cep_f64.sum(dim=-1)
            cep_sq += (cep_f64 ** 2).sum(dim=-1)
            total_frames += int(m_mat.shape[-1])

        denom = max(float(total_frames), 1.0)
        c_mean = cep_sum / denom
        c_var = torch.clamp((cep_sq / denom) - (c_mean ** 2), min=1e-10)
        m_mean = mel_sum / denom
        m_var = torch.clamp((mel_sq / denom) - (m_mean ** 2), min=1e-10)

        self.mean.copy_(c_mean.float())
        self.std.copy_(torch.sqrt(c_var).float())
        self.mel_mean.copy_(m_mean.float())
        self.mel_std.copy_(torch.sqrt(m_var).float())
        self.is_fitted.fill_(True)

        # Evaluate calibration Mel MSE across canonical bitrates
        probe_clips = subset[: min(64, len(subset))]
        rate_mse: Dict[str, float] = {}
        for rate in TARGET_RATES:
            errs = []
            for rec in probe_clips:
                m_ref = extractor(audio.load_waveform(rec, target_sr=audio.SAMPLE_RATE, normalize=True).to(device))
                m_hat = self.compress_rate(m_ref, rate)["mel_hat"]
                errs.append(float(torch.mean((m_hat - m_ref) ** 2).item()))
            rate_mse[f"{rate:.1f}_kbps"] = round(sum(errs) / max(len(errs), 1), 6)

        elapsed = round(time.time() - t0, 2)
        config = {"n_mels": self.n_mels, "sigma_clip": self.sigma_clip, "rate_configs": {str(k): v for k, v in RATE_CONFIGS.items()}}
        payload = {
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": None,
            "scheduler_state_dict": None,
            "step": len(subset),
            "seed": SEED,
            "best_val_loss": rate_mse.get("3.0_kbps", 0.0),
            "config": config,
            "split_tag": split_tag,
        }

        variances = (self.std.detach().cpu().double() ** 2).tolist()
        total_var = max(sum(variances), EPS)
        cum_energy = [round(sum(variances[: k + 1]) / total_var, 6) for k in range(self.n_mels)]

        meta = {
            "run_name": name,
            "split_tag": split_tag,
            "seed": SEED,
            "parameter_count": 0,
            "calibrated_buffers": int(self.mean.numel() * 4),
            "clips_used": len(subset),
            "total_frames": total_frames,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "elapsed_sec": elapsed,
            "calibration_mel_mse": rate_mse,
            "waterfill_3kbps_k16": self.waterfilling_bits(total_bits=32, k_keep=16),
            "retained_variance_k8": cum_energy[7],
            "retained_variance_k16": cum_energy[15],
        }
        history = {
            "mode_index": list(range(self.n_mels)),
            "cepstral_std": [round(float(x), 6) for x in self.std.detach().cpu().tolist()],
            "cumulative_variance_ratio": cum_energy,
            "rate_mel_mse": rate_mse,
        }

        return paths.save_checkpoint(name, payload, meta, history)

    def load_checkpoint(self, name: str = "dct_stats", map_location: Optional[str] = None) -> Dict[str, Any]:
        """
        Restore calibrated DCT statistics from models/checkpoints via src.paths
        """
        payload = paths.load_checkpoint(name, map_location=map_location or "cpu")
        self.load_state_dict(payload["model_state_dict"])
        return payload
