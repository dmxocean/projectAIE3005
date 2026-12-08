# -*- coding: utf-8 -*-
"""
Speech manifest ingestion, loudness conditioning, resampling, alignment, and crop dataset

Loads split manifests via src.paths, conditions waveforms with direct-current removal and active RMS normalization, and serves hop-aligned training crops
- Uses 24064-sample crops (94 hops of 256 samples) so Vocos iSTFT outputs match input length exactly
- Enforces zero-lag length alignment across phase-free synthesis and reference codecs
- Reads and writes PCM files through soundfile to avoid external FFmpeg ABI coupling
"""

import json
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

from src import paths

# --- Audio Constants ---

SAMPLE_RATE = 24000
EVAL_SAMPLE_RATE = 16000
HOP_LENGTH = 256
CROP_HOPS = 94
CROP_SAMPLES = CROP_HOPS * HOP_LENGTH  # Exact 24064 samples (~1.003 s) preserving iSTFT length parity
TARGET_RMS = 0.1
PEAK_CEILING = 0.99
SILENCE_FLOOR = 1e-6
EPS = 1e-8
SEED = 42


# --- Manifest & Waveform I/O ---

def load_manifest(split_name: str) -> List[Dict[str, Any]]:
    """
    Load a speaker-disjoint utterance manifest JSON from disk

    IMPORTANT: Raises FileNotFoundError when a split has not been extracted yet

    Args:
        split_name (str): Split name such as train, val, diagnostic, test, or mandarin
    Returns:
        List[Dict[str, Any]]: Utterance metadata dictionaries for the requested split
    """
    json_path = paths.manifest_path(split_name)
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Manifest file not found at {json_path}")  # Guard against unextracted splits

    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    return records


def condition_waveform(wav: np.ndarray, target_rms: float = TARGET_RMS, peak_ceiling: float = PEAK_CEILING) -> np.ndarray:
    """
    Remove direct-current offset, normalize active RMS loudness, and enforce peak headroom

    Args:
        wav (np.ndarray): Raw mono waveform samples
        target_rms (float): Target root-mean-square amplitude matching natural LibriTTS loudness
        peak_ceiling (float): Hard symmetric peak bound preventing digital clipping
    Returns:
        np.ndarray: Conditioned contiguous float32 mono waveform
    """
    samples = np.asarray(wav, dtype=np.float32)
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)

    centered = samples - np.float32(samples.mean(dtype=np.float64))  # Eliminate zero-frequency DC bias
    rms = float(np.sqrt(np.mean(centered.astype(np.float64) ** 2) + EPS))
    if rms > SILENCE_FLOOR:
        centered = centered * np.float32(target_rms / rms)  # Equalize utterance energy before quantization

    clipped = np.clip(centered, -peak_ceiling, peak_ceiling)
    return np.ascontiguousarray(clipped, dtype=np.float32)


def resample_waveform(wav: Union[np.ndarray, torch.Tensor], orig_sr: int, target_sr: int) -> Union[np.ndarray, torch.Tensor]:
    """
    Resample a mono waveform or batch tensor between sampling rates using polyphase filtering

    Args:
        wav (Union[np.ndarray, torch.Tensor]): Input waveform array or tensor
        orig_sr (int): Source sampling frequency in Hz
        target_sr (int): Destination sampling frequency in Hz
    Returns:
        Union[np.ndarray, torch.Tensor]: Resampled waveform in the caller container type
    """
    if orig_sr == target_sr:
        return wav

    is_numpy = isinstance(wav, np.ndarray)
    tensor = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)) if is_numpy else wav.to(torch.float32)
    squeeze_batch = tensor.dim() == 1
    if squeeze_batch:
        tensor = tensor.unsqueeze(0)

    resampled = torchaudio.functional.resample(tensor, orig_freq=orig_sr, new_freq=target_sr)  # Bandlimited sinc interpolation
    if squeeze_batch:
        resampled = resampled.squeeze(0)

    return np.ascontiguousarray(resampled.cpu().numpy(), dtype=np.float32) if is_numpy else resampled


def resample_16k(wav_24k: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
    """
    Downsample a 24 kHz waveform to 16 kHz for perceptual and ASR evaluation judges
    """
    return resample_waveform(wav_24k, SAMPLE_RATE, EVAL_SAMPLE_RATE)


def match_length(wav: torch.Tensor, target_length: Optional[int]) -> torch.Tensor:
    """
    Trim or zero-pad trailing waveform samples strictly at zero lag to match target_length
    """
    if target_length is None or wav.shape[-1] == target_length:
        return wav

    if wav.shape[-1] > target_length:
        return wav[..., :target_length]

    pad_amount = target_length - wav.shape[-1]
    return torch.nn.functional.pad(wav, (0, pad_amount))


def load_waveform(record: Dict[str, Any], target_sr: int = SAMPLE_RATE, normalize: bool = True) -> torch.Tensor:
    """
    Read, resample, and condition an utterance waveform from a manifest record

    Args:
        record (Dict[str, Any]): Manifest dictionary containing rel_path and language
        target_sr (int): Target model sampling rate in Hz
        normalize (bool): Whether to apply DC removal and RMS loudness conditioning
    Returns:
        torch.Tensor: Conditioned 1D float32 waveform tensor of shape (samples,)
    """
    wav_path = paths.resolve_wav(record)
    raw, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    mono = raw.mean(axis=1)  # Collapse any multi-channel container to mono

    if sr != target_sr:
        mono = resample_waveform(mono, sr, target_sr)  # Upsample 16 kHz Mandarin clips cleanly to 24 kHz

    if normalize:
        mono = condition_waveform(mono)

    return torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))


def save_waveform(wav: Union[np.ndarray, torch.Tensor], out_path: str, sample_rate: int = SAMPLE_RATE) -> str:
    """
    Write a mono waveform tensor or numpy array to disk as a 16-bit PCM WAV file

    Args:
        wav (Union[np.ndarray, torch.Tensor]): Mono waveform samples
        out_path (str): Destination WAV file path
        sample_rate (int): Output sampling rate in Hz
    Returns:
        str: Written destination path
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    arr = wav.detach().cpu().float().numpy() if torch.is_tensor(wav) else np.asarray(wav, dtype=np.float32)
    sf.write(out_path, np.clip(arr.squeeze(), -1.0, 1.0), sample_rate, subtype="PCM_16")
    return out_path


# --- PyTorch Training & Validation Dataset ---

class SpeechCropDataset(Dataset):
    """
    Hop-aligned 24 kHz waveform crop dataset for bottleneck and vocoder training

    Produces fixed 24064-sample windows (94 hops) so center-padded STFT and Vocos iSTFT maintain sample-exact length
    """

    def __init__(self, records: List[Dict[str, Any]], crop_samples: int = CROP_SAMPLES, deterministic: bool = False, seed: int = SEED):
        """
        Store manifest records and configure random versus deterministic crop offsets

        Args:
            records (List[Dict[str, Any]]): Manifest entries for the active split
            crop_samples (int): Exact window length in samples (divisible by 256)
            deterministic (bool): Use index-seeded offsets for reproducible validation batches
            seed (int): Base random seed for crop offset sampling
        Returns:
            None
        """
        self.records = list(records)
        self.crop_samples = crop_samples
        self.deterministic = deterministic
        self.seed = seed

    def __len__(self) -> int:
        """
        Return total utterance cardinality in the split
        """
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        """
        Load one conditioned utterance and slice a hop-aligned waveform window
        """
        wav = load_waveform(self.records[index], target_sr=SAMPLE_RATE, normalize=True)
        total = wav.numel()

        if total < self.crop_samples:
            repeats = (self.crop_samples + total - 1) // max(total, 1)
            wav = wav.repeat(repeats)  # Tile short clips rather than zero-padding silent frames
            total = wav.numel()

        slack = total - self.crop_samples
        if slack == 0:
            return wav

        if self.deterministic:
            rng = np.random.default_rng(self.seed + index)  # Reproducible validation window per utterance index
            start = int(rng.integers(0, slack + 1))
        else:
            start = int(torch.randint(0, slack + 1, (1,)).item())

        return wav[start : start + self.crop_samples]
