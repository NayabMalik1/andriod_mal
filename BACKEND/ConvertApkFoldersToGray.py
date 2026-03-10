from SETTINGS import (
    ensure_folders, FAMILIES,
    RAW_APK_DIR, SUPPORT_SET_APK_DIR,
    GRAY_DATASET_DIR, GRAY_SUPPORT_DIR,
    EXP_IMAGE_SIZE
)

from ApkToGrayImage import apk_bytes_to_gray_image
from ResizeImage import resize_gray


def convert_one_root(apk_root, out_root, exp: str):

    size = EXP_IMAGE_SIZE[exp]

    for fam in FAMILIES:

        in_dir = apk_root / fam
        out_dir = out_root / exp / fam
        out_dir.mkdir(parents=True, exist_ok=True)

        if not in_dir.exists():
            print(f"[WARNING] Missing folder: {in_dir}")
            continue

        files = [p for p in in_dir.rglob("*") if p.is_file()]

        print(f"[INFO] {fam}: found {len(files)} files")

        for file_path in files:

            try:
                p = str(file_path)

                if len(p) > 260:
                    p = "\\\\?\\" + p

                with open(p, "rb") as f:
                    data = f.read()

                img = apk_bytes_to_gray_image(data)
                img = resize_gray(img, size)

                out_path = out_dir / f"{file_path.stem}.png"
                img.save(out_path)

                print(f"[OK] Saved: {out_path}")

            except Exception as err:
                print(f"[ERROR] Failed {file_path}: {err}")


def convert_all(exp="exp3"):

    ensure_folders()

    convert_one_root(RAW_APK_DIR, GRAY_DATASET_DIR, exp)
    convert_one_root(SUPPORT_SET_APK_DIR, GRAY_SUPPORT_DIR, exp)


if __name__ == "__main__":

    convert_all("exp3")

    print("Converted RAW_APK and SUPPORT_SET_APK to grayscale images.")