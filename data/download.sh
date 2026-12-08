#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STORAGE_DIR="${SCRIPT_DIR}/raw"
ARCHIVE_DIR="${STORAGE_DIR}/_archives"
mkdir -p "${ARCHIVE_DIR}"

PIDS=()
cleanup() {
    for pid in "${PIDS[@]:-}"; do
        kill "${pid}" 2>/dev/null || true
    done
    exit 130
}
trap cleanup INT TERM

get_bytes() {
    local fpath="$1"
    if [ -f "${fpath}" ]; then
        stat -c %s "${fpath}" 2>/dev/null || stat -f %z "${fpath}" 2>/dev/null || echo 0
    else
        echo 0
    fi
}

fetch_archive() {
    local filename="$1"
    local extracted_check="$2"
    shift 2
    local mirrors=("$@")
    local dest="${ARCHIVE_DIR}/${filename}"
    local log_file="${ARCHIVE_DIR}/${filename}.log"

    if [ -d "${extracted_check}" ]; then
        echo "[skip] ${filename} already extracted"
        return 0
    fi

    if [ -s "${dest}" ] && gzip -t "${dest}" 2>/dev/null; then
        echo "[skip] ${filename} already downloaded and verified"
        return 0
    fi

    local round url
    for round in $(seq 1 15); do
        for url in "${mirrors[@]}"; do
            echo "[try] ${filename} <- ${url} (round ${round}/15)"
            if [ -x "/root/miniconda3/envs/AIE/bin/aria2c" ]; then
                /root/miniconda3/envs/AIE/bin/aria2c -c -x 16 -s 16 -k 1M \
                    --connect-timeout=15 --timeout=45 --max-tries=0 --retry-wait=3 \
                    --auto-file-renaming=false --allow-overwrite=true \
                    -d "${ARCHIVE_DIR}" -o "${filename}" \
                    "${url}/${filename}" >> "${log_file}" 2>&1
            else
                curl -sS -L -C - --fail \
                    --connect-timeout 15 \
                    --speed-limit 10240 \
                    --speed-time 45 \
                    -o "${dest}" \
                    "${url}/${filename}" >> "${log_file}" 2>&1
            fi
            local rc=$?
            if [ "${rc}" -eq 0 ] || gzip -t "${dest}" 2>/dev/null; then
                rm -f "${log_file}"
                echo "[done] ${filename}"
                return 0
            fi
            echo "[retry] ${filename} interrupted (curl ${rc}), switching mirror"
        done
    done

    echo "[fail] ${filename} failed after all mirror rounds (see ${log_file})"
    return 1
}

LIBRITTS_MIRRORS=(
    "https://openslr.magicdatatech.com/resources/60"
    "https://www.openslr.org/resources/60"
    "https://openslr.elda.org/resources/60"
)

THCHS30_MIRRORS=(
    "https://openslr.magicdatatech.com/resources/18"
    "https://www.openslr.org/resources/18"
    "https://openslr.elda.org/resources/18"
)

fetch_archive "dev-clean.tar.gz" "${STORAGE_DIR}/libritts-24k/dev-clean" "${LIBRITTS_MIRRORS[@]}" &
PIDS+=($!)
fetch_archive "test-clean.tar.gz" "${STORAGE_DIR}/libritts-24k/test-clean" "${LIBRITTS_MIRRORS[@]}" &
PIDS+=($!)
fetch_archive "train-clean-100.tar.gz" "${STORAGE_DIR}/libritts-24k/train-clean-100" "${LIBRITTS_MIRRORS[@]}" &
PIDS+=($!)
fetch_archive "data_thchs30.tgz" "${STORAGE_DIR}/thchs30-16k/data_thchs30/test" "${THCHS30_MIRRORS[@]}" &
PIDS+=($!)

FILES=("dev-clean.tar.gz" "test-clean.tar.gz" "train-clean-100.tar.gz" "data_thchs30.tgz")
PREV_BYTES=()
for f in "${FILES[@]}"; do
    PREV_BYTES+=("$(get_bytes "${ARCHIVE_DIR}/${f}")")
done

# Print live archive sizes and transfer rates while downloads are active
while true; do
    running=0
    for pid in "${PIDS[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            running=$((running + 1))
        fi
    done
    [ "${running}" -eq 0 ] && break

    sleep 10
    status_line="[progress $(date +%H:%M:%S)]"
    for idx in "${!FILES[@]}"; do
        f="${FILES[$idx]}"
        fpath="${ARCHIVE_DIR}/${f}"
        if [ -f "${fpath}" ]; then
            cur_b=$(get_bytes "${fpath}")
            prev_b="${PREV_BYTES[$idx]}"
            delta=$((cur_b - prev_b))
            [ "${delta}" -lt 0 ] && delta=0
            kbps=$((delta / 10240))
            PREV_BYTES[$idx]="${cur_b}"
            sz=$(du -h "${fpath}" | cut -f1)
            status_line="${status_line} ${f}=${sz}(${kbps} KB/s)"
        fi
    done
    echo "${status_line}"
done

FAILED=0
for pid in "${PIDS[@]}"; do
    wait "${pid}" || FAILED=1
done

if [ "${FAILED}" -ne 0 ]; then
    echo "One or more downloads failed"
    exit 1
fi

echo "All archives downloaded into ${ARCHIVE_DIR}"
