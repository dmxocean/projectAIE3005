# -*- coding: utf-8 -*-
"""
Zero-training waveform reconstructors and external neural codec reference

Provides classical Griffin-Lim phase recovery (B0), frozen pretrained 24 kHz Vocos synthesis (B1 and M1 decoder), and pretrained 24 kHz EnCodec (Ref)
- Loads Vocos and EnCodec weights exclusively from local models/pretrained directories
- Enforces zero-lag sample length alignment via src.audio.match_length
"""

import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torchaudio
from encodec.model import EncodecModel
from vocos import Vocos

from src import audio, mel, paths

# --- Baseline Constants ---

SAMPLE_RATE = audio.SAMPLE_RATE
N_FFT = mel.N_FFT
HOP_LENGTH = mel.HOP_LENGTH
GL_ITERS = 64
GL_MOMENTUM = 0.99
ENCODEC_CODEBOOK_BITS = 10  # EnCodec uses 1024-entry codebooks (10 bits per index)


# --- Frozen Pretrained 24 kHz Vocos Synthesizer (B1 & M1 Decoder) ---

def load_frozen_vocos(device: str = "cuda") -> Vocos:
    """
    Load pretrained 24 kHz Vocos offline from models/pretrained/vocos and freeze all weights

    Args:
        device (str): Target torch device
    Returns:
        Vocos: Evaluation-mode frozen Vocos generator
    """
    vocos_dir = os.path.join(paths.PRETRAINED_DIR, "vocos")
    cfg_path = os.path.join(vocos_dir, "config.yaml")
    bin_path = os.path.join(vocos_dir, "pytorch_model.bin")

    model = Vocos.from_hparams(cfg_path)
    state = torch.load(bin_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    for param in model.parameters():
        param.requires_grad_(False)  # Lock backbone parameters for B1 and M1 evaluation

    return model.to(device).eval()


@torch.no_grad()
def decode_vocos(vocos_model: Vocos, log_mel: torch.Tensor, target_length: Optional[int] = None) -> torch.Tensor:
    """
    Synthesize 24 kHz audio from unpacked log-Mel spectrograms via frozen Vocos iSTFT

    Args:
        vocos_model (Vocos): Loaded Vocos generator instance
        log_mel (torch.Tensor): Log-Mel tensor of shape (100, frames) or (batch, 100, frames)
        target_length (Optional[int]): Optional exact output sample count
    Returns:
        torch.Tensor: Reconstructed waveform matching the input batch rank
    """
    unbatched = log_mel.dim() == 2
    mel_3d = log_mel.unsqueeze(0).float() if unbatched else log_mel.float()
    wav_hat = vocos_model.decode(mel_3d)
    wav_hat = audio.match_length(wav_hat, target_length)
    return wav_hat.squeeze(0) if unbatched else wav_hat


# --- Classical Griffin-Lim Phase Reconstructor (B0) ---

class GriffinLimReconstructor(nn.Module):
    """
    Classical iterative STFT phase estimator operating on pseudo-inverted Mel magnitudes

    Implements deterministic zero-phase initialized momentum Griffin-Lim for Baseline B0
    """

    def __init__(self, extractor: mel.LogMelExtractor, n_iter: int = GL_ITERS):
        """
        Configure Griffin-Lim transform matched to the 24 kHz Vocos STFT geometry
        """
        super().__init__()
        self.extractor = extractor
        self.gl = torchaudio.transforms.GriffinLim(
            n_fft=N_FFT,
            n_iter=n_iter,
            win_length=N_FFT,
            hop_length=HOP_LENGTH,
            power=1.0,
            momentum=GL_MOMENTUM,
            rand_init=False,  # Deterministic initial phase ensures reproducible B0 scores
        )

    @torch.no_grad()
    def forward(self, log_mel: torch.Tensor, target_length: Optional[int] = None) -> torch.Tensor:
        """
        Invert log-Mel magnitudes to linear STFT bins and estimate time-domain samples
        """
        unbatched = log_mel.dim() == 2
        linear_mag = self.extractor.mel_to_linear(log_mel.unsqueeze(0) if unbatched else log_mel)
        wav_hat = self.gl(linear_mag.float())
        wav_hat = audio.match_length(wav_hat, target_length)
        return wav_hat.squeeze(0) if unbatched else wav_hat


# --- External Neural Waveform Codec Reference (EnCodec 24 kHz) ---

class EnCodecReference(nn.Module):
    """
    Offline pretrained Meta EnCodec 24 kHz waveform codec wrapper for 1.5, 3.0, and 6.0 kbps
    """

    def __init__(self, device: str = "cuda"):
        """
        Instantiate causal 24 kHz EnCodec architecture and load local checkpoint weights
        """
        super().__init__()
        ckpt_path = os.path.join(paths.PRETRAINED_DIR, "encodec", "encodec_24khz-d7cc33bc.th")
        model = EncodecModel._get_model(
            target_bandwidths=[1.5, 3.0, 6.0, 12.0, 24.0],
            sample_rate=SAMPLE_RATE,
            channels=1,
            causal=True,
            model_norm="weight_norm",
            audio_normalize=False,
            name=None,
        )
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=True)
        for param in model.parameters():
            param.requires_grad_(False)

        self.model = model.to(device).eval()
        self.device_str = device

    @torch.no_grad()
    def reconstruct(self, wav: torch.Tensor, kbps: float = 3.0) -> Dict[str, Any]:
        """
        Encode and decode a 24 kHz waveform through EnCodec RVQ at the target bitrate

        Args:
            wav (torch.Tensor): Mono waveform tensor of shape (samples,) or (batch, samples)
            kbps (float): Target EnCodec bandwidth in {1.5, 3.0, 6.0}
        Returns:
            Dict[str, Any]: Reconstructed wav_hat, total_bits, and empirical_kbps
        """
        unbatched = wav.dim() == 1
        x = wav.unsqueeze(0).unsqueeze(0) if unbatched else wav.unsqueeze(1)
        x = x.to(self.device_str, dtype=torch.float32)
        orig_len = x.shape[-1]

        self.model.set_target_bandwidth(float(kbps))
        encoded_frames = self.model.encode(x)
        decoded = self.model.decode(encoded_frames).squeeze(1)
        decoded = audio.match_length(decoded, orig_len)

        # Count exact RVQ discrete indices across encoded chunks (10 bits per 1024-way codebook entry)
        codes_per_sample = sum(int(codes.shape[1] * codes.shape[2]) for codes, _ in encoded_frames)
        total_bits = codes_per_sample * ENCODEC_CODEBOOK_BITS
        duration_sec = orig_len / float(SAMPLE_RATE)
        emp_kbps = float(total_bits / max(duration_sec * 1000.0, 1e-8))

        return {
            "wav_hat": decoded.squeeze(0) if unbatched else decoded,
            "total_bits": total_bits,
            "empirical_kbps": emp_kbps,
        }
