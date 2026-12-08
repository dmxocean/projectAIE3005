# Project Notebook Execution Order

Every notebook imports headless computation modules directly from `src` (`from src import paths, audio, mel, compress, baselines, metrics`) and pairs plain-English physical intuition, complete LaTeX mathematical derivations, inline pure Matplotlib `(10, 5)` and `(10, 7)` default-color figures, and inline playable audio comparisons

## Stage 1: `baselines.ipynb`

Establishes active RMS waveform conditioning, the Vocos-matched 24 kHz 1024-point STFT and 100-band unnormalized HTK natural log-Mel front end (`93.75 frames/s`, verified `0.0` discrepancy against `Vocos` feature extraction), exact bitrate accounting at `1.5, 3.0, and 6.0 kbps` (`16, 32, and 64 bits/frame`), training-set Type-II DCT calibration (`models/checkpoints/dct_stats.pt`), `3.0 kbps` bit-allocation validation (`Uniform (8, 4)` versus `Uniform (16, 2)` versus closed-form reverse water-filling), and zero-training baseline evaluation (`B0` DCT + Griffin-Lim, `B1` DCT + Frozen Vocos, and external `Ref` EnCodec 24 kHz)
