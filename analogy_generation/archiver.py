"""Archive and export utilities for analogy generation corpus."""
import os
import json
import hashlib
import shutil
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED
from typing import Dict, List, Optional
import pandas as pd

from .core.config import get_config, DEBUG_DIR


def _sha256_of_file(path: str, chunk: int = 1 << 20) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_full_corpus_manifest(include_logs: bool = False) -> Dict:
    """Build a manifest of all subject CSVs and optionally debug logs."""
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    files: List[Dict] = []

    for subj, path in SUBJECT_TO_FILENAME.items():
        if path and os.path.exists(path):
            files.append({
                "role": "subject_csv",
                "subject": subj,
                "path": os.path.relpath(path),
                "size_bytes": os.path.getsize(path),
                "sha256": _sha256_of_file(path),
            })

    if include_logs:
        logs_dir = DEBUG_DIR
        if os.path.isdir(logs_dir):
            for root, _, fnames in os.walk(logs_dir):
                for fn in fnames:
                    fp = os.path.join(root, fn)
                    files.append({
                        "role": "raw_log",
                        "subject": None,
                        "path": os.path.relpath(fp),
                        "size_bytes": os.path.getsize(fp),
                        "sha256": _sha256_of_file(fp),
                    })

    return {
        "created_at_utc": ts,
        "type": "gpqa_full_corpus_snapshot",
        "include_logs": include_logs,
        "files": files,
    }


def write_full_corpus_zip(
    include_logs: bool = False,
    tag: Optional[str] = None,
    also_to_drive: bool = False,
    drive_dir: Optional[str] = None
) -> Dict[str, str]:
    """
    Creates a ZIP with ALL subject CSVs under gpqa_runs/ (plus MANIFEST.json).
    Returns dict with {"local_path": ..., "drive_path": ... (if copied)}.
    """
    OUTPUT_DIR = get_config("OUTPUT_DIR", ".")
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    suffix = f"__{tag}" if tag else ""
    zip_name = f"gpqa_full_corpus__{ts}{suffix}.zip"
    zip_path = os.path.join(OUTPUT_DIR, zip_name)

    manifest = build_full_corpus_manifest(include_logs=include_logs)

    with ZipFile(zip_path, mode="w", compression=ZIP_DEFLATED) as zf:
        # Add subject CSVs under gpqa_runs/
        for item in manifest["files"]:
            if item["role"] == "subject_csv":
                base = os.path.basename(item["path"])
                arcname = os.path.join("gpqa_runs", base)
                zf.write(item["path"], arcname=arcname)
            elif item["role"] == "raw_log":
                # put logs under gpqa_runs/logs/
                rel = os.path.relpath(item["path"], start=OUTPUT_DIR)
                arcname = os.path.join("gpqa_runs", "logs", os.path.basename(rel))
                zf.write(item["path"], arcname=arcname)

        # Add MANIFEST.json under gpqa_runs/
        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
        zf.writestr("gpqa_runs/MANIFEST.json", manifest_bytes)

    print(f"[zip] Full corpus archive created: {zip_path}")

    result = {"local_path": zip_path}
    if also_to_drive and drive_dir:
        os.makedirs(drive_dir, exist_ok=True)
        dst_path = os.path.join(drive_dir, os.path.basename(zip_path))
        shutil.copy2(zip_path, dst_path)
        print(f"[drive] Copied -> {dst_path}")
        result["drive_path"] = dst_path
    return result


def export_merged_corpus_csv(
    output_filename: str = "gpqa_all_subjects.csv",
    also_to_drive: bool = False,
    drive_dir: Optional[str] = None
) -> Dict[str, str]:
    """
    Concatenate all subject CSVs into one long CSV.
    Returns dict with {"local_path": ..., "drive_path": ... (if copied)}.
    """
    OUTPUT_DIR = get_config("OUTPUT_DIR", ".")
    SUBJECT_TO_FILENAME = get_config("SUBJECT_TO_FILENAME")
    if SUBJECT_TO_FILENAME is None:
        raise RuntimeError("SUBJECT_TO_FILENAME must be set via set_config()")
    
    frames = []
    for subj, path in SUBJECT_TO_FILENAME.items():
        if path and os.path.exists(path):
            df = pd.read_csv(path)
            if "High-level domain" not in df.columns:
                df["High-level domain"] = subj
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No subject CSVs found to merge.")

    merged = pd.concat(frames, ignore_index=True)
    out_path = os.path.join(OUTPUT_DIR, output_filename)
    merged.to_csv(out_path, index=False, encoding="utf-8")
    print(f"[export] Merged corpus CSV written to: {out_path}")

    result = {"local_path": out_path}
    if also_to_drive and drive_dir:
        os.makedirs(drive_dir, exist_ok=True)
        dst_path = os.path.join(drive_dir, os.path.basename(out_path))
        shutil.copy2(out_path, dst_path)
        print(f"[drive] Copied -> {dst_path}")
        result["drive_path"] = dst_path
    return result

