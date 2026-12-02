"""Step 2: skeleton pipeline — YOLOv11 detection + ByteTrack multi-object tracking.

The tracker runs over every frame of each video (reset per video) so track ids are stable.
For the sampled frames, the tracked vehicle boxes are saved as region proposals for the VLMs.
"""
import argparse
import time

import cv2

from vlmkd import config as C
from vlmkd.data import load_manifest
from vlmkd.metrics import detection_map
from vlmkd.utils import get_logger, save_json

log = get_logger("skeleton", "skeleton.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=C.YOLO_WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--vis", type=int, default=10, help="save this many annotated test frames")
    args = ap.parse_args()

    from ultralytics import YOLO
    wpath = C.WEIGHTS_DIR / args.yolo
    model = YOLO(str(wpath) if wpath.exists() else args.yolo)
    man = load_manifest()
    vis_dir = C.OUT_DIR / "skeleton_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    by_video = {}
    for s in man["samples"]:
        by_video.setdefault(s["video"], {})[s["frame_idx"]] = s

    proposals, n_frames, t0, n_vis = {}, 0, time.time(), 0
    for vname, v in man["videos"].items():
        wanted = by_video.get(vname, {})
        last = max(wanted) if wanted else -1
        # fresh ByteTrack state (track ids, frame counter) for each video
        pred = getattr(model, "predictor", None)
        for t in getattr(pred, "trackers", None) or []:
            t.reset()
        for fi, fpath in enumerate(v["frames"][: last + 1]):
            r = model.track(fpath, persist=True, tracker="bytetrack.yaml", conf=args.conf,
                            imgsz=args.imgsz, classes=list(C.COCO_TO_VEHICLE), verbose=False)[0]
            n_frames += 1
            if fi not in wanted:
                continue
            s = wanted[fi]
            props = []
            b = r.boxes
            if b is not None and b.id is not None:
                for box, cls, conf, tid in zip(b.xyxy.tolist(), b.cls.int().tolist(),
                                               b.conf.tolist(), b.id.int().tolist()):
                    props.append({"tid": tid, "cls": C.COCO_TO_VEHICLE[cls], "conf": round(conf, 4),
                                  "box": [round(x, 1) for x in box]})
            proposals[s["id"]] = props
            if s["split"] == "test" and n_vis < args.vis:
                img = cv2.imread(fpath)
                for g in s.get("gt", []):
                    x1, y1, x2, y2 = map(int, g["box"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                for p in props:
                    x1, y1, x2, y2 = map(int, p["box"])
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(img, f"T{p['tid']} {p['cls']} {p['conf']:.2f}", (x1, max(12, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.imwrite(str(vis_dir / f"{s['id']}.jpg"), img)
                n_vis += 1

    dt = time.time() - t0
    log.info(f"Tracked {n_frames} frames of {len(man['videos'])} videos in {dt:.1f}s "
             f"({n_frames / max(dt, 1e-9):.1f} FPS) with {args.yolo} + ByteTrack")
    save_json(proposals, C.PROPOSALS)
    log.info(f"Saved proposals for {len(proposals)} samples -> {C.PROPOSALS}")

    test = [s for s in man["samples"] if s["split"] == "test" and "gt" in s]
    if test:
        m = detection_map({s["id"]: proposals.get(s["id"], []) for s in test},
                          {s["id"]: s["gt"] for s in test}, C.VEHICLE_CLASSES)
        if m["vehicle"]:
            log.info(f"Skeleton-only vehicle mAP@0.5 on test = {m['vehicle']['mAP50']:.4f} "
                     f"(mAP@0.5:0.95 = {m['vehicle']['mAP50_95']:.4f}, {m['vehicle']['n_gt']} GT boxes)")
    log.info(f"Visualisations (green = GT, red = tracks) -> {vis_dir}")


if __name__ == "__main__":
    main()
