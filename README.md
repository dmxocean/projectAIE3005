# Low-Bitrate Speech Compression: Signal Front End and Classical Baselines

This repository implements a reproducible 24 kHz time-frequency speech compression front end, frame-rate bit accounting at 1.5, 3.0, and 6.0 kbps (16, 32, and 64 bits per frame at 93.75 frames per second), classical frame-by-frame Type-II Discrete Cosine Transform (DCT) scalar quantization, and zero-training waveform baselines

## Evaluated Baseline Systems

- `B0` (`Classical DCT + Griffin-Lim`): Reconstructs uniform 4-bit DCT-quantized log-Mel spectrograms via non-negative Mel filterbank pseudo-inversion and 64-iteration momentum Griffin-Lim phase estimation
- `B1` (`Classical DCT + Frozen Vocos`): Synthesizes 24 kHz waveforms from DCT-quantized log-Mel spectrograms through a frozen pretrained 24 kHz Vocos complex inverse STFT generator
- `Ref` (`Pretrained EnCodec 24 kHz`): Evaluates Meta EnCodec residual vector quantization at 1.5, 3.0, and 6.0 kbps as an external raw-waveform codec reference

## Repository Layout

- `pyproject.toml` and `setup.sh`: Provision Conda environment `AIE` (`Python 3.11`, `torch==2.9.1+cu128`) and install `src` as an editable package (`from src import ...`)
- `data/`: Downloads and extracts speaker-disjoint 24 kHz English `LibriTTS` (`train.json`, `val.json`, `diagnostic.json`, `test.json`) and isolated 16 kHz Mandarin `THCHS-30` (`mandarin.json`) manifests
- `src/`: Headless Python and PyTorch computation modules (`paths.py`, `audio.py`, `mel.py`, `compress.py`, `baselines.py`, `metrics.py`)
- `notebooks/`: Executable narrative and visualization notebooks ordered by `notebooks/README.md` (`baselines.ipynb`)
- `models/`: Local offline pretrained weights (`models/pretrained/`) and 3-file calibrated checkpoints (`models/checkpoints/`)
- `outputs/`: Inline-exported Matplotlib `(10, 5)` and `(10, 7)` figures (`outputs/figures/`), validation metric tables (`outputs/metrics/`), and diagnostic WAV renders (`outputs/audio/`)
