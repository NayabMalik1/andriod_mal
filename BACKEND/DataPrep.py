from pathlib import Path
from typing import Literal

from ApkToGrayImage import apk_bytes_to_gray_image
from ResizeImage import resize_gray
from SETTINGS import (
    ensure_folders,
    FAMILIES,
    RAW_APK_DIR,
    SUPPORT_SET_APK_DIR,
    GRAY_DATASET_DIR,
    GRAY_SUPPORT_DIR,
    GRAY_USER_DIR,
    EXP_IMAGE_SIZE,
    EXPERIMENTS,
)

SourceKind = Literal["dataset", "support"]


def _source_root(kind: SourceKind) -> Path:
    return RAW_APK_DIR if kind == "dataset" else SUPPORT_SET_APK_DIR


def _target_root(kind: SourceKind) -> Path:
    return GRAY_DATASET_DIR if kind == "dataset" else GRAY_SUPPORT_DIR


def convert_apk_folder(kind: SourceKind = "dataset"):
    ensure_folders()
    src_root = _source_root(kind)
    dst_root = _target_root(kind)

    print(f"[INFO] Conversion started for kind={kind}")
    print(f"[INFO] Source root: {src_root}")
    print(f"[INFO] Target root: {dst_root}")

    summary = {
        "kind": kind,
        "experiments": {},
        "total_apks_found": 0,
        "total_images_written": 0,
        "total_errors": 0,
    }

    for exp in EXPERIMENTS:
        size = EXP_IMAGE_SIZE[exp]
        exp_written = 0
        exp_errors = 0

        print(f"\n[INFO] Experiment: {exp}, size={size}")

        for fam in FAMILIES:
            src_dir = src_root / fam
            dst_dir = dst_root / exp / fam
            dst_dir.mkdir(parents=True, exist_ok=True)

            if not src_dir.exists():
                print(f"[WARNING] Source folder missing: {src_dir}")
                continue

            # Case-insensitive APK detection
            apk_files = [
                p for p in src_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".apk"
            ]

            print(f"[INFO] Family={fam} | APKs found={len(apk_files)} | Source={src_dir}")

            summary["total_apks_found"] += len(apk_files)

            for apk_path in apk_files:
                try:
                    img = apk_bytes_to_gray_image(apk_path.read_bytes())
                    img = resize_gray(img, size)

                    out_path = dst_dir / f"{apk_path.stem}.png"
                    img.save(out_path)

                    exp_written += 1
                    print(f"[OK] Saved: {out_path}")

                except Exception as e:
                    exp_errors += 1
                    summary["total_errors"] += 1
                    print(f"[ERROR] Failed: {apk_path} -> {e}")

        summary["experiments"][exp] = {
            "size": size,
            "images_written": exp_written,
            "errors": exp_errors,
        }
        summary["total_images_written"] += exp_written

    print("\n[INFO] Conversion complete")
    print(summary)
    return summary


def convert_user_apk_for_experiment(apk_bytes: bytes, exp: str, file_stem: str = "uploaded"):
    ensure_folders()

    if exp not in EXP_IMAGE_SIZE:
        raise ValueError(f"Invalid experiment: {exp}")

    size = EXP_IMAGE_SIZE[exp]
    img = apk_bytes_to_gray_image(apk_bytes)
    img = resize_gray(img, size)

    out_dir = GRAY_USER_DIR / exp
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{file_stem}.png"
    img.save(out_path)

    return {
        "experiment": exp,
        "size": size,
        "saved_image_path": str(out_path)
    }