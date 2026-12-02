"""Make a tiny fake dataset in BDD100K-MOT format, only to test the pipeline plumbing.

Each fake "video" is a slow pan/zoom across one street photo from COCO128 (downloaded once
from the official Ultralytics assets release). GT boxes are YOLO11s pseudo-labels, so every
number produced from this data is meaningless. Use real BDD100K for the actual results.

  python tools/make_smoke_data.py --out data_smoke --videos 10
"""
import argparse
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlmkd import config as C  # noqa: E402

COCO128 = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, help="folder of street images (default: COCO128)")
    ap.add_argument("--out", type=Path, default=C.ROOT / "data_smoke")
    ap.add_argument("--videos", type=int, default=10)
    ap.add_argument("--frames", type=int, default=12)
    args = ap.parse_args()

    from PIL import Image
    from ultralytics import YOLO

    src = args.src
    if src is None:
        cache = C.ROOT / "data_smoke_src"
        if not (cache / "coco128").exists():
            cache.mkdir(parents=True, exist_ok=True)
            z = cache / "coco128.zip"
            print(f"Downloading {COCO128}")
            urllib.request.urlretrieve(COCO128, z)
            zipfile.ZipFile(z).extractall(cache)
        src = cache / "coco128" / "images" / "train2017"

    yolo = YOLO(str(C.WEIGHTS_DIR / "yolo11s.pt") if (C.WEIGHTS_DIR / "yolo11s.pt").exists() else "yolo11s.pt")
    # keep photos with at least 2 confidently detected vehicles
    picks = []
    for p in sorted(src.glob("*.jpg")):
        r = yolo(str(p), conf=0.4, classes=list(C.COCO_TO_VEHICLE), verbose=False)[0]
        boxes = [(C.COCO_TO_VEHICLE[int(c)], b) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())]
        if len(boxes) >= 2:
            picks.append((p, boxes))
        if len(picks) == args.videos:
            break
    print(f"Using {len(picks)} photos with >= 2 vehicles")

    out_img, out_lab = args.out / "images", args.out / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)
    W, H = 1280, 720
    for vi, (p, boxes) in enumerate(picks, start=1):
        vname = f"smoke{vi:03d}"
        (out_img / vname).mkdir(exist_ok=True)
        im = Image.open(p).convert("RGB")
        iw, ih = im.size
        frames = []
        for fi in range(args.frames):
            t = fi / max(args.frames - 1, 1)
            cw, ch = iw * (0.95 - 0.1 * t), ih * (0.95 - 0.1 * t)   # slow zoom-in
            x0, y0 = (iw - cw) * t, (ih - ch) * 0.5                   # pan left -> right
            crop = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H))
            name = f"{vname}-{fi + 1:07d}.jpg"
            crop.save(out_img / vname / name, quality=92)
            sx, sy = W / cw, H / ch
            labels = []
            for k, (cls, (x1, y1, x2, y2)) in enumerate(boxes):
                b = [(x1 - x0) * sx, (y1 - y0) * sy, (x2 - x0) * sx, (y2 - y0) * sy]
                b = [max(0, min(W, b[0])), max(0, min(H, b[1])), max(0, min(W, b[2])), max(0, min(H, b[3]))]
                if (b[2] - b[0]) > 4 and (b[3] - b[1]) > 4:
                    labels.append({"id": str(k), "category": cls, "attributes": {"crowd": False},
                                   "box2d": dict(zip(["x1", "y1", "x2", "y2"], b))})
            frames.append({"name": name, "videoName": vname, "frameIndex": fi, "labels": labels})
        (out_lab / f"{vname}.json").write_text(json.dumps(frames))
    print(f"Fake MOT dataset -> {args.out}")


if __name__ == "__main__":
    main()
