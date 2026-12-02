"""Download weights into the project folder (./hf_cache, ./weights) so eval.py runs offline.

  python download_models.py              # student (Qwen2-VL-2B) + yolo11s.pt  -> what the laptop needs
  python download_models.py --teacher    # also the teacher (Qwen2-VL-7B, ~16 GB): extraction machine only
"""
import argparse
import shutil

from vlmkd import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=C.STUDENT_ID)
    ap.add_argument("--teacher", nargs="?", const=C.TEACHER_ID, default=None)
    ap.add_argument("--yolo", default=C.YOLO_WEIGHTS)
    args = ap.parse_args()
    C.ensure_dirs()

    from huggingface_hub import snapshot_download
    for rid in [args.student] + ([args.teacher] if args.teacher else []):
        print(f"Downloading {rid} -> {C.ROOT / 'hf_cache'}")
        snapshot_download(rid, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"])

    from ultralytics import YOLO
    dst = C.WEIGHTS_DIR / args.yolo
    if not dst.exists():
        YOLO(args.yolo)  # downloads into the current folder
        shutil.move(args.yolo, dst)
    print(f"YOLO weights -> {dst}")


if __name__ == "__main__":
    main()
