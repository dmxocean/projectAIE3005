#!/usr/bin/env bash
set -euo pipefail

SERVER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ROOT="${AIE_CONDA_ROOT:-/root/miniconda3}"
ENV_NAME="${AIE_ENV:-AIE}"
INSTALLER="${SERVER_DIR}/Miniconda3-latest-Linux-x86_64.sh"
PYPI_MIRROR="https://mirrors.aliyun.com/pypi/simple/"
PYPI_FALLBACK="https://pypi.org/simple/"
TORCH_MIRROR="https://mirrors.nju.edu.cn/pytorch/whl/cu128"
PIP_NET_ARGS=(--retries 10 --timeout 60)

export PIP_ROOT_USER_ACTION=ignore
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -x "${CONDA_ROOT}/bin/conda" ]; then
    if [ ! -s "${INSTALLER}" ]; then
        INSTALLER="/tmp/Miniconda3-latest-Linux-x86_64.sh"
        echo "[setup] Downloading Miniconda3 installer to ${INSTALLER}"
        curl -fSL --retry 5 -o "${INSTALLER}" "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    fi
    echo "[setup] Installing Miniconda3 into ${CONDA_ROOT}"
    bash "${INSTALLER}" -b -u -p "${CONDA_ROOT}"
fi

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
"${CONDA_ROOT}/bin/conda" init bash >/dev/null 2>&1 || true

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[setup] Creating Conda environment ${ENV_NAME} with Python 3.11"
    conda create -y -n "${ENV_NAME}" python=3.11
fi

conda activate "${ENV_NAME}"

echo "[setup] Installing audio codecs and download tools from conda-forge"
conda install -y -c conda-forge ffmpeg libsndfile aria2

echo "[setup] Installing PyTorch 2.9.1 and Torchaudio 2.9.1 (+cu128 for RTX 5090)"
pip install "${PIP_NET_ARGS[@]}" --upgrade pip -i "${PYPI_MIRROR}" --extra-index-url "${PYPI_FALLBACK}"
pip install "${PIP_NET_ARGS[@]}" "torch==2.9.1+cu128" "torchaudio==2.9.1+cu128" \
    --index-url "${TORCH_MIRROR}" \
    --extra-index-url "${PYPI_MIRROR}" \
    --extra-index-url "${PYPI_FALLBACK}"

echo "[setup] Installing pinned speech, evaluation, and Jupyter dependencies"
pip install "${PIP_NET_ARGS[@]}" -i "${PYPI_MIRROR}" --extra-index-url "${PYPI_FALLBACK}" \
    "numpy==2.4.6" "scipy==1.17.1" "soundfile==0.14.0" "librosa==0.11.0" \
    "matplotlib==3.11.2" "tqdm==4.70.1" \
    "vocos==0.1.0" "encodec==0.1.1" "openai-whisper==20250625" \
    "speechbrain==1.1.2" "torchcrepe==0.0.24" "pesq==0.0.4" "pystoi==0.4.1" \
    "ipykernel==7.4.0" "jupyterlab==4.6.7"

conda env config vars set -n "${ENV_NAME}" \
    HF_HUB_OFFLINE=1 \
    LD_LIBRARY_PATH="${CONDA_ROOT}/envs/${ENV_NAME}/lib"

mkdir -p \
    "${SERVER_DIR}/models/pretrained/vocos" \
    "${SERVER_DIR}/models/pretrained/encodec" \
    "${SERVER_DIR}/models/pretrained/whisper" \
    "${SERVER_DIR}/models/pretrained/ecapa" \
    "${SERVER_DIR}/models/pretrained/utmos" \
    "${SERVER_DIR}/models/checkpoints" \
    "${SERVER_DIR}/outputs/figures" \
    "${SERVER_DIR}/outputs/metrics" \
    "${SERVER_DIR}/outputs/audio"

echo "[setup] Registering /ai/server editable package (src)"
pip install "${PIP_NET_ARGS[@]}" -e "${SERVER_DIR}" --no-build-isolation --no-deps

python -m ipykernel install --user --name "${ENV_NAME}" --display-name "Python 3.11 (${ENV_NAME})"

echo "[setup] Re-activating environment and running smoke test"
set +u
conda deactivate
conda activate "${ENV_NAME}"
set -u

ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libopus || { echo "[setup] FAIL: ffmpeg has no libopus"; exit 1; }
cd "${SERVER_DIR}"
python - << 'PY'
import os
import torch, torchaudio, soundfile, librosa, matplotlib, scipy
import vocos, encodec, whisper, speechbrain, pesq, pystoi

assert os.environ.get("HF_HUB_OFFLINE") == "1", "HF_HUB_OFFLINE not set"
assert torch.__version__.startswith("2.9.1") and "cu128" in torch.__version__, torch.__version__
assert torch.cuda.is_available(), "CUDA unavailable"
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite((x @ x.T).float()).all(), "bf16 matmul failed"
win = torch.hann_window(1024, device="cuda")
wav = torch.randn(1, 24000, device="cuda", requires_grad=True)
spec = torch.stft(wav, 1024, 256, 1024, win, return_complex=True)
rec = torch.istft(spec, 1024, 256, 1024, win, length=24000)
rec.pow(2).mean().backward()
assert wav.grad is not None
if os.path.isfile(os.path.join("/ai/server", "src", "paths.py")):
    from src import paths
    assert paths.PROJECT_ROOT == "/ai/server"
print("[setup] smoke test OK:", torch.__version__, torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
PY
echo "[setup] Environment ${ENV_NAME} is ready"
