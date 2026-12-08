# -*- coding: utf-8 -*-
"""
Centralized filesystem route manager, storage validator, and universal checkpoint I/O

Resolves dataset, offline pretrained model, checkpoint, and output directories anchored to /ai/server
- Supports environment variable overrides when storage directories move across mounts
- Enforces offline Hugging Face hub mode to avoid zone-restricted network hangs
- Filters hidden cluster NFS canary files and persists synchronized 3-file run checkpoints
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # Prevent runtime network calls to zone-blocked hubs

# --- Routes ---

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
NOTEBOOKS_DIR = os.path.join(PROJECT_ROOT, "notebooks")

DATA_DIR = os.environ.get("AIE_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RAW_DIR = os.path.join(DATA_DIR, "raw")
LIBRITTS_DIR = os.path.join(RAW_DIR, "libritts-24k")
THCHS30_DIR = os.path.join(RAW_DIR, "thchs30-16k")
MANIFEST_DIR = os.path.join(DATA_DIR, "manifests")

MODELS_DIR = os.environ.get("AIE_MODELS_DIR", os.path.join(PROJECT_ROOT, "models"))
PRETRAINED_DIR = os.path.join(MODELS_DIR, "pretrained")
CHECKPOINTS_DIR = os.path.join(MODELS_DIR, "checkpoints")

OUTPUTS_DIR = os.environ.get("AIE_OUTPUTS_DIR", os.path.join(PROJECT_ROOT, "outputs"))
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")
METRICS_DIR = os.path.join(OUTPUTS_DIR, "metrics")
AUDIO_DIR = os.path.join(OUTPUTS_DIR, "audio")

SEED = 42


# --- Directory & Manifest Resolution ---

def is_valid_entry(filename: str) -> bool:
    """
    Check whether a directory entry is a genuine project file rather than storage metadata
    """
    base = os.path.basename(filename)
    return bool(base) and not base.startswith(".!!!") and not base.startswith("._") and base != ".DS_Store"


def ensure_dirs() -> None:
    """
    Create all persistent model checkpoint and output subdirectories if absent

    Args:
        None
    Returns:
        None
    """
    required = [
        PRETRAINED_DIR,
        CHECKPOINTS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        AUDIO_DIR,
    ]
    for folder in required:
        os.makedirs(folder, exist_ok=True)


def manifest_path(split_name: str) -> str:
    """
    Build the full JSON path for a named dataset split manifest
    """
    clean_name = split_name if split_name.endswith(".json") else f"{split_name}.json"
    return os.path.join(MANIFEST_DIR, clean_name)


def resolve_wav(record: Dict[str, Any]) -> str:
    """
    Resolve a manifest entry relative waveform path against the active corpus directory

    Args:
        record (Dict[str, Any]): Utterance dictionary loaded from a split manifest JSON
    Returns:
        str: Absolute filesystem path to the target PCM WAV file
    """
    corpus_root = THCHS30_DIR if record.get("language") == "zh" else LIBRITTS_DIR  # Route Mandarin clips to isolated THCHS-30 root
    return os.path.join(corpus_root, record["rel_path"])


# --- Universal 3-File Checkpoint Persistence ---

def checkpoint_paths(name: str) -> Tuple[str, str, str]:
    """
    Return the synchronized (.pt, _meta.json, _history.json) paths for a named run artifact
    """
    ckpt_path = os.path.join(CHECKPOINTS_DIR, f"{name}.pt")
    meta_path = os.path.join(CHECKPOINTS_DIR, f"{name}_meta.json")
    hist_path = os.path.join(CHECKPOINTS_DIR, f"{name}_history.json")
    return ckpt_path, meta_path, hist_path


def save_checkpoint(name: str, payload: Dict[str, Any], meta: Dict[str, Any], history: Dict[str, Any]) -> Dict[str, Any]:
    """
    Persist model state payload alongside synchronized hyperparameter metadata and training history JSONs

    Args:
        name (str): Base checkpoint stem under models/checkpoints
        payload (Dict[str, Any]): Torch state dictionary containing model weights, step, seed, and config
        meta (Dict[str, Any]): Run summary dictionary serialized to <name>_meta.json
        history (Dict[str, Any]): Step-indexed metric or calibration history serialized to <name>_history.json
    Returns:
        Dict[str, Any]: Saved metadata dictionary
    """
    ensure_dirs()
    ckpt_path, meta_path, hist_path = checkpoint_paths(name)

    torch.save(payload, ckpt_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return meta


def load_checkpoint(name: str, map_location: Optional[str] = "cpu") -> Dict[str, Any]:
    """
    Load a persisted torch checkpoint dictionary from models/checkpoints

    Args:
        name (str): Base checkpoint stem under models/checkpoints
        map_location (Optional[str]): Target device mapping for deserialized tensors
    Returns:
        Dict[str, Any]: Deserialized torch checkpoint payload
    """
    ckpt_path, _, _ = checkpoint_paths(name)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    return torch.load(ckpt_path, map_location=map_location or "cpu")


def load_metadata(name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Read the synchronized (_meta.json, _history.json) dictionaries for a named checkpoint

    Args:
        name (str): Base checkpoint stem under models/checkpoints
    Returns:
        Tuple[Dict[str, Any], Dict[str, Any]]: Loaded (meta, history) JSON dictionaries
    """
    _, meta_path, hist_path = checkpoint_paths(name)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(hist_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    return meta, history
