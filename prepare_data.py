"""Step 1: build the 500-image dataset and its sequential 70/30 split.

No random split is used. Videos are sorted by name and numbered 1..N:
  videos 1..70  -> train (5 frames each = 350 images)
  videos 71..100 -> test (5 frames each = 150 images, the "150 test ground truths")

Sources
  --source mot  BDD100K MOT-2020 tracking set (recommended: real videos, so ByteTrack tracks
                across frames). images_root/<video>/<frame>.jpg + labels_root/<video>.json
  --source det  BDD100K 100k detection images + det_20 labels json. Each image is treated as a
                one-frame "video"; images 1..350 train, 351..500 test.

The sampled frames are copied to data/images/ so the project folder alone is enough for eval.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from vlmkd import config as C
from vlmkd.utils import get_logger, load_json, natural_key, save_json

log = get_logger("prepare", "prepare_data.log")


def gt_from_labels(labels):
    out = []
    for l in labels or []:
        cat = l.get("category")
        box = l.get("box2d")
        if cat not in C.VEHICLE_CLASSES or box is None:
            continue
        if (l.get("attributes") or {}).get("crowd"):
            continue
        out.append({"cls": cat, "box": [box["x1"], box["y1"], box["x2"], box["y2"]]})
    return out


def collect_mot(images_root: Path, labels_root: Path | None, n_videos):
    if labels_root:
        vids = sorted([p.stem for p in labels_root.glob("*.json")], key=natural_key)
    else:
        vids = sorted([p.name for p in images_root.iterdir() if p.is_dir()], key=natural_key)
    vids = [v for v in vids if (images_root / v).is_dir()][:n_videos]
    if len(vids) < n_videos:
        log.warning(f"Only {len(vids)} videos found (wanted {n_videos})")
    videos = []
    for v in vids:
        frames = sorted([p for p in (images_root / v).glob("*.jpg")], key=lambda p: natural_key(p.name))
        labels = {}
        if labels_root:
            for fr in load_json(labels_root / f"{v}.json"):
                labels[fr["name"]] = gt_from_labels(fr.get("labels"))
        videos.append({"name": v, "frames": frames, "labels": labels if labels_root else None})
    return videos


def collect_det(images_root: Path, labels_file: Path, n_images):
    data = sorted(load_json(labels_file), key=lambda d: natural_key(d["name"]))
    videos = []
    for d in data:
        p = images_root / d["name"]
        if not p.exists():
            continue
        videos.append({"name": Path(d["name"]).stem, "frames": [p],
                       "labels": {d["name"]: gt_from_labels(d.get("labels"))}})
        if len(videos) == n_images:
            break
    return videos


def pick_frames(n_frames, k):
    """k frames spread over 20%..95% of the clip (skip the first frames so tracks are warmed up)."""
    if n_frames <= k:
        return list(range(n_frames))
    return sorted(set(int(round(x)) for x in np.linspace(0.2 * (n_frames - 1), 0.95 * (n_frames - 1), k)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["mot", "det"], default="mot")
    ap.add_argument("--images_root", required=True, type=Path)
    ap.add_argument("--labels_root", type=Path, help="mot: folder of <video>.json; det: the det_20 json file")
    ap.add_argument("--num_videos", type=int, default=C.NUM_VIDEOS)
    ap.add_argument("--frames_per_video", type=int, default=C.FRAMES_PER_VIDEO)
    args = ap.parse_args()
    C.ensure_dirs()

    if args.source == "mot":
        videos = collect_mot(args.images_root, args.labels_root, args.num_videos)
        fpv = args.frames_per_video
    else:
        n_img = args.num_videos * args.frames_per_video
        videos = collect_det(args.images_root, args.labels_root, n_img)
        fpv = 1

    n = len(videos)
    n_train = int(round(n * C.TRAIN_FRAC))
    log.info(f"Sequential split: videos 1..{n_train} -> train, {n_train + 1}..{n} -> test (no random split)")

    img_dir = C.DATA_DIR / "images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)

    from PIL import Image
    samples, vids_out = [], {}
    for i, v in enumerate(videos, start=1):
        split = "train" if i <= n_train else "test"
        chosen = pick_frames(len(v["frames"]), fpv)
        vids_out[v["name"]] = {"idx": i, "split": split,
                               "frames": [str(p.resolve()) for p in v["frames"]],
                               "sampled": chosen}
        for fi in chosen:
            src = v["frames"][fi]
            sid = f"v{i:03d}_f{fi:05d}"
            dst = img_dir / f"{sid}.jpg"
            shutil.copy2(src, dst)
            w, h = Image.open(dst).size
            s = {"id": sid, "video": v["name"], "video_idx": i, "frame_idx": fi, "split": split,
                 "image": dst.relative_to(C.ROOT).as_posix(), "width": w, "height": h}
            if v["labels"] is not None:
                s["gt"] = v["labels"].get(src.name, [])
            samples.append(s)

    manifest = {
        "source": args.source,
        "split_rule": f"sequential by sorted video name: 1..{n_train} train, {n_train + 1}..{n} test",
        "classes": C.VEHICLE_CLASSES,
        "videos": vids_out,
        "samples": samples,
    }
    save_json(manifest, C.MANIFEST)
    ntr = sum(s["split"] == "train" for s in samples)
    nte = len(samples) - ntr
    ngt = sum(len(s.get("gt", [])) for s in samples if s["split"] == "test")
    log.info(f"Wrote {C.MANIFEST}: {n} videos, {ntr} train images, {nte} test images, "
             f"{ngt} test GT vehicle boxes")


if __name__ == "__main__":
    main()
