# Speech Corpora Overview

This directory manages the speech datasets used for training, validation, and evaluation, keeping both corpora strictly isolated during training and statistical reporting

## LibriTTS English Speech Corpus

LibriTTS (OpenSLR SLR60, CC BY 4.0 license) is a 24 kHz multi speaker corpus of read English speech with speaker disjoint splits and normalized text transcripts

The training split (`train.json`, ~7.7 GB, 247 speakers) fits all trainable parameters, including DCT quantization bounds, the learned convolutional log Mel autoencoder with Finite Scalar Quantization, and the adapted Vocos neural vocoder

The validation split (`val.json`, ~1.2 GB, 40 speakers) supports hyperparameter selection, DCT bit allocation checks, early stopping, and diagnostic audio inspection without touching the test set

The primary test split (`test.json`, ~1.2 GB, 39 speakers) provides a fixed stratified subset of 300 utterances held out strictly for final English evaluation across signal fidelity, perceptual quality, word error rate, speaker similarity, pitch accuracy, and subjective listening

Primary download URLs (OpenSLR Mainland China mirror)

```text
https://openslr.magicdatatech.com/resources/60/dev-clean.tar.gz
https://openslr.magicdatatech.com/resources/60/test-clean.tar.gz
https://openslr.magicdatatech.com/resources/60/train-clean-100.tar.gz
```

Fallback download URLs (OpenSLR US mirror)

```text
https://us.openslr.org/resources/60/dev-clean.tar.gz
https://us.openslr.org/resources/60/test-clean.tar.gz
https://us.openslr.org/resources/60/train-clean-100.tar.gz
```

## THCHS 30 Mandarin Speech Corpus

THCHS 30 (OpenSLR SLR18, Apache 2.0 license) is a 16 kHz corpus of read Mandarin Chinese speech accompanied by Simplified Chinese character and tonal transcripts

This corpus is never used in training or validation, and a stratified subset of 200 utterances (`mandarin.json`) from its official test partition serves exclusively as an isolated zero shot cross lingual benchmark measuring whether speech bottlenecks and adversarial vocoders trained solely on English preserve Mandarin lexical tones, pitch contours, and character intelligibility

Primary download URL (OpenSLR Mainland China mirror)

```text
https://openslr.magicdatatech.com/resources/18/data_thchs30.tgz
```

Fallback download URL (OpenSLR US mirror)

```text
https://us.openslr.org/resources/18/data_thchs30.tgz
```
