# -*- coding: utf-8 -*-
"""
Speech corpus extraction, symlinking, and manifest indexing pipeline

Unpacks already-downloaded LibriTTS and THCHS-30 archives from storage, validates audio headers and transcripts, and writes deterministic split manifests
- Never initiates network downloads; expects archives in _archives
- Writes files via Python tarfile to avoid GNU tar permission errors on shared mounts
- Generates stratified JSON manifests using SEED 42 without speaker overlap
"""

import glob
import json
import os
import random
import shutil
import subprocess
import tarfile
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

# --- Routes ---

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
RAW_DIR = os.path.join(BASE_DIR, "raw")
STORAGE_DIR = RAW_DIR
ARCHIVE_DIR = os.path.join(STORAGE_DIR, "_archives")
MANIFEST_DIR = os.path.join(BASE_DIR, "manifests")

SEED = 42
LIBRITTS_SPLITS = ["dev-clean", "test-clean", "train-clean-100"]


def is_valid_gzip(archive_path: str) -> bool:
    """
    Verify whether an existing local archive is a complete, uncorrupted gzip file

    Args:
        archive_path (str): Path to the local .tar.gz or .tgz archive
    Returns:
        bool: True when gzip integrity passes, False otherwise
    """
    if os.path.exists(archive_path + ".aria2") or not os.path.isfile(archive_path) or os.path.getsize(archive_path) == 0:
        return False  # Skip active aria2c transfers and missing archives immediately

    res = subprocess.run(["gzip", "-t", archive_path], stderr=subprocess.DEVNULL)  # Confirm full archive EOF before extracting
    return res.returncode == 0


def extract_archive(archive_path: str, target_dir: str, strip_root: bool = False) -> None:
    """
    Unpack a compressed tar archive using standard file writes

    IMPORTANT: Writes files directly via Python tarfile to avoid GNU tar permission and unlink errors on shared cluster mounts

    Args:
        archive_path (str): Path to the local .tar.gz or .tgz archive
        target_dir (str): Destination root directory for extracted files
        strip_root (bool): Whether to strip the leading top-level path component
    Returns:
        None
    """
    os.makedirs(target_dir, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf:
            clean_parts = [p for p in member.name.split("/") if p and p != "."]
            rel_parts = clean_parts[1:] if strip_root else clean_parts  # Strip top-level wrapper after removing leading ./
            if not rel_parts or ".." in rel_parts:
                continue  # Skip root wrappers and guard against path traversal

            out_path = os.path.join(target_dir, *rel_parts)
            if member.isdir():
                os.makedirs(out_path, exist_ok=True)
            elif member.issym():
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                if os.path.lexists(out_path):
                    os.unlink(out_path)
                os.symlink(member.linkname, out_path)  # Preserve relative THCHS-30 symlinks
            elif member.isfile():
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    try:
                        with src, open(out_path, "wb") as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 1024)  # Write with default umask instead of archive permissions
                    except PermissionError:
                        if out_path.endswith(".tsv"):
                            continue  # Shared cluster NFS mount may block .tsv file creation; manifests only need .wav and .normalized.txt
                        raise


def wav_info(wav_path: str) -> Tuple[int, int, float]:
    """
    Read sample rate, channel count, and duration in seconds from a WAV header

    Args:
        wav_path (str): Path or symlink to a PCM WAV file on disk
    Returns:
        Tuple[int, int, float]: Sample rate in Hz, channel count, and duration in seconds
    """
    real_path = os.path.realpath(wav_path)  # Dereference THCHS-30 symlinks before opening
    with wave.open(real_path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        dur = wf.getnframes() / float(sr)

    return sr, ch, dur


def read_thchs_text(wav_path: str) -> str:
    """
    Extract the Simplified Chinese character transcript for a THCHS-30 utterance

    IMPORTANT: THCHS-30 test .trn files may contain a relative pointer to ../data/<id>.wav.trn rather than inline text

    Args:
        wav_path (str): Path to the THCHS-30 WAV file
    Returns:
        str: Concatenated Simplified Chinese transcript without spaces
    """
    trn_path = os.path.realpath(wav_path) + ".trn"
    with open(trn_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    first = lines[0]
    if first.endswith(".trn"):
        ref_trn = os.path.join(os.path.dirname(trn_path), first)  # Follow indirect transcript pointer into data folder
        with open(ref_trn, "r", encoding="utf-8") as f:
            first = f.readline().strip()

    return "".join(first.split())  # Strip word-segmentation spaces for character error rate scoring


def stratified_pick(by_speaker: Dict[str, List[Dict[str, Any]]], total: int, seed: int = SEED) -> List[Dict[str, Any]]:
    """
    Sample utterances evenly across speakers in round-robin order

    Args:
        by_speaker (Dict[str, List[Dict[str, Any]]]): Utterance records grouped by speaker identifier
        total (int): Exact target number of utterances to select
        seed (int): Fixed random seed for reproducible per-speaker shuffling
    Returns:
        List[Dict[str, Any]]: Selected utterance dictionaries sorted deterministically by utt_id
    """
    rng = random.Random(seed)
    speakers = sorted(by_speaker.keys())
    pools = {s: list(by_speaker[s]) for s in speakers}
    for s in speakers:
        rng.shuffle(pools[s])

    # Round-robin selection across speakers to enforce balanced speaker coverage
    picked = []
    idx = 0
    while len(picked) < total:
        added = False
        for s in speakers:
            if idx < len(pools[s]) and len(picked) < total:
                picked.append(pools[s][idx])
                added = True
        if not added:
            break
        idx += 1

    return sorted(picked, key=lambda x: x["utt_id"])


def save_json(data: List[Dict[str, Any]], out_path: str) -> None:
    """
    Serialize a list of manifest dictionaries to a UTF-8 JSON file

    Args:
        data (List[Dict[str, Any]]): Manifest entries to persist
        out_path (str): Destination JSON file path
    Returns:
        None
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# --- Manifest Builders ---

def build_libritts_manifests(libritts_dir: str) -> Dict[str, int]:
    """
    Validate extracted LibriTTS splits and write speaker-disjoint JSON manifests

    IMPORTANT: Asserts zero speaker overlap across any available train, validation, and test splits before returning

    Args:
        libritts_dir (str): Root directory containing extracted LibriTTS split folders
    Returns:
        Dict[str, int]: Utterance counts written for each available split
    """
    counts = {}
    speaker_sets = {}
    bounds = {
        "train-clean-100": (1.0, 30.0),
        "dev-clean": (1.5, 20.0),
        "test-clean": (2.0, 10.0),
    }
    name_map = {
        "train-clean-100": "train.json",
        "dev-clean": "val.json",
        "test-clean": "test.json",
    }

    for split in LIBRITTS_SPLITS:
        split_dir = os.path.join(libritts_dir, split)
        if not os.path.isdir(split_dir):
            continue  # Allow partial extraction when only some archives are present

        min_d, max_d = bounds[split]
        by_spk: Dict[str, List[Dict[str, Any]]] = {}

        # Audio header and normalized transcript collection
        pattern = os.path.join(split_dir, "*", "*", "*.wav")
        for wav_path in sorted(glob.glob(pattern)):
            if os.path.basename(wav_path).startswith(".!!!"):
                continue  # Ignore cluster NFS canary files
            sr, ch, dur = wav_info(wav_path)
            if sr != 24000 or ch != 1 or not (min_d <= dur <= max_d):
                continue  # Exclude clips outside valid duration bounds or non-24kHz mono format

            txt_path = wav_path[:-4] + ".normalized.txt"
            if not os.path.isfile(txt_path):
                continue  # Guard against missing transcript files
            with open(txt_path, "r", encoding="utf-8") as f:
                transcript = f.read().strip()  # Use normalized text so numerals match ASR output conventions

            rel_path = os.path.relpath(wav_path, libritts_dir)
            spk = rel_path.split(os.sep)[1]
            utt_id = os.path.splitext(os.path.basename(wav_path))[0]
            by_spk.setdefault(spk, []).append({
                "utt_id": utt_id,
                "speaker_id": spk,
                "rel_path": rel_path,
                "sample_rate": sr,
                "duration_sec": round(dur, 4),
                "transcript": transcript,
                "language": "en",
            })

        speaker_sets[split] = set(by_spk.keys())
        if split == "test-clean":
            items = stratified_pick(by_spk, total=300)  # Lock primary benchmark to 300 stratified utterances
        else:
            items = [u for s in sorted(by_spk) for u in by_spk[s]]

        save_json(items, os.path.join(MANIFEST_DIR, name_map[split]))
        counts[split] = len(items)

        if split == "dev-clean":
            diag = stratified_pick(by_spk, total=5)
            save_json(diag, os.path.join(MANIFEST_DIR, "diagnostic.json"))  # Persist 5 fixed clips for vocoder listening checks

    present = list(speaker_sets.keys())
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            assert not (speaker_sets[present[i]] & speaker_sets[present[j]])  # Prevent speaker leakage across available splits

    return counts


def build_thchs30_manifest(thchs_dir: str) -> int:
    """
    Validate the THCHS-30 test partition and write the 200-utterance Mandarin manifest

    Args:
        thchs_dir (str): Root directory containing extracted data_thchs30
    Returns:
        int: Number of Mandarin test utterances written to disk
    """
    test_dir = os.path.join(thchs_dir, "data_thchs30", "test")
    if not os.path.isdir(test_dir):
        return 0  # Skip Mandarin manifest when THCHS-30 has not been extracted yet

    by_spk: Dict[str, List[Dict[str, Any]]] = {}
    for wav_path in sorted(glob.glob(os.path.join(test_dir, "*.wav"))):
        if os.path.basename(wav_path).startswith(".!!!"):
            continue  # Ignore cluster NFS canary files
        sr, ch, dur = wav_info(wav_path)
        if sr != 16000 or ch != 1 or dur < 1.5:
            continue  # Enforce native 16 kHz wideband mono audio for cross-lingual testing

        utt_id = os.path.splitext(os.path.basename(wav_path))[0]
        spk = utt_id.split("_")[0]
        real_wav = os.path.realpath(wav_path)
        by_spk.setdefault(spk, []).append({
            "utt_id": utt_id,
            "speaker_id": spk,
            "rel_path": os.path.relpath(real_wav, os.path.realpath(thchs_dir)),
            "sample_rate": sr,
            "duration_sec": round(dur, 4),
            "transcript": read_thchs_text(wav_path),
            "language": "zh",
        })

    items = stratified_pick(by_spk, total=200)  # Lock cross-lingual benchmark to 200 stratified utterances
    save_json(items, os.path.join(MANIFEST_DIR, "mandarin.json"))
    return len(items)


def link_storage(src_dir: str, dst_link: str) -> None:
    """
    Create a symlink from the workspace data folder to the external storage directory

    Args:
        src_dir (str): Physical dataset path under storage directory
        dst_link (str): Target symlink path inside /ai/server/data/raw
    Returns:
        None
    """
    if os.path.abspath(src_dir) == os.path.abspath(dst_link) or not os.path.exists(src_dir):
        return  # Skip symlink when storage is local or corpus is not yet extracted

    os.makedirs(os.path.dirname(dst_link), exist_ok=True)
    if os.path.islink(dst_link):
        if os.path.realpath(dst_link) == os.path.realpath(src_dir):
            return
        os.unlink(dst_link)  # Replace stale symlink pointing to an outdated mount

    if not os.path.exists(dst_link):
        os.symlink(src_dir, dst_link)


# --- Pipeline Entry ---

def extract_libritts_splits(libritts_storage: str) -> None:
    """
    Extract available LibriTTS archives sequentially into a shared corpus directory

    IMPORTANT: LibriTTS splits must stay sequential because they share top-level TSV metadata files

    Args:
        libritts_storage (str): Target directory for extracted LibriTTS splits
    Returns:
        None
    """
    for split in LIBRITTS_SPLITS:
        split_dir = os.path.join(libritts_storage, split)
        done_marker = os.path.join(split_dir, ".extracted")
        if os.path.isfile(done_marker):
            continue

        archive = os.path.join(ARCHIVE_DIR, f"{split}.tar.gz")
        if is_valid_gzip(archive):
            print(f"Extracting LibriTTS {split}")  # Report active English split extraction
            extract_archive(archive, libritts_storage, strip_root=True)
            os.makedirs(split_dir, exist_ok=True)
            with open(done_marker, "w", encoding="utf-8") as f:
                f.write("ok")  # Mark split complete only after full archive extraction
        else:
            print(f"Skipping LibriTTS {split}, complete archive not found in {ARCHIVE_DIR}")  # Allow partial extraction runs


def extract_thchs30_corpus(thchs_storage: str) -> None:
    """
    Extract the THCHS-30 archive into its isolated corpus directory

    Args:
        thchs_storage (str): Target directory for extracted THCHS-30 files
    Returns:
        None
    """
    thchs_test = os.path.join(thchs_storage, "data_thchs30", "test")
    if os.path.isdir(thchs_test):
        return

    archive = os.path.join(ARCHIVE_DIR, "data_thchs30.tgz")
    if is_valid_gzip(archive):
        print("Extracting THCHS-30 corpus")  # Report active Mandarin archive extraction
        extract_archive(archive, thchs_storage, strip_root=False)
    else:
        print(f"Skipping THCHS-30, complete archive not found in {ARCHIVE_DIR}")  # Allow extraction before Mandarin finishes


def main() -> None:
    """
    Extract verified local archives, link storage paths, and build JSON manifests

    Args:
        None
    Returns:
        None
    """
    libritts_storage = os.path.join(STORAGE_DIR, "libritts-24k")
    thchs_storage = os.path.join(STORAGE_DIR, "thchs30-16k")

    # Parallelize only across disjoint corpora (LibriTTS vs THCHS-30) to avoid shared file races
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_en = pool.submit(extract_libritts_splits, libritts_storage)
        f_zh = pool.submit(extract_thchs30_corpus, thchs_storage)
        f_en.result()
        f_zh.result()

    libritts_dir = os.path.join(RAW_DIR, "libritts-24k")
    thchs_dir = os.path.join(RAW_DIR, "thchs30-16k")
    link_storage(libritts_storage, libritts_dir)  # Expose external LibriTTS storage inside /ai/server/data/raw
    link_storage(thchs_storage, thchs_dir)  # Expose external THCHS-30 storage inside /ai/server/data/raw

    en_counts = build_libritts_manifests(libritts_dir)
    zh_count = build_thchs30_manifest(thchs_dir)
    print(f"Indexed LibriTTS splits {en_counts} and THCHS-30 clips {zh_count}")  # Summarize final manifest counts


if __name__ == "__main__":
    main()
