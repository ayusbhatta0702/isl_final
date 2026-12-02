"""Download only the BDD100K files this project needs, straight out of the remote zips.

The Berkeley mirror (dl.yf.io) is slow (~150 KB/s per connection), so downloading the whole
5 GB image zip takes hours. A zip keeps its file index at the end, and the server supports HTTP
range requests, so this script reads the index and fetches only:
  * the labels of the first N val images (from bdd100k_labels.zip: official 2018 per-image json)
  * those N val images                   (from bdd100k_images_100k.zip, 5 GB)
"First N" = the first N val images sorted by name that have both an image and a label.
The labels are converted to the det_20 list format (motor -> motorcycle, bike -> bicycle) and
written to labels/det_20/det_val.json, so prepare_data.py --source det works on it unchanged.
Big ranges are split across parallel connections.

  python tools/fetch_bdd_subset.py --out D:\\datasets --n 500
"""
import argparse
import json
import struct
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "http://dl.yf.io/bdd100k/"
# NOTE: on this mirror "bdd100k_det_20_labels.zip" actually holds tracking-video frames, not
# labels. The official 2018 detection labels (one json per image) are in bdd100k_labels.zip.
LABELS_ZIP = BASE + "bdd100k_labels.zip"
IMAGES_ZIP = BASE + "bdd100k_images_100k.zip"
LEGACY_CLASS = {"motor": "motorcycle", "bike": "bicycle", "person": "pedestrian"}
CHUNK = 1 << 20  # 1 MB per parallel request
WORKERS = 16


def get_range(url, start, end, tries=6):
    """Bytes [start, end] inclusive."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                       "User-Agent": "bdd-subset-fetch"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise RuntimeError(f"range {start}-{end} failed: {e}")
    raise RuntimeError(f"range {start}-{end}: short read")


def get_parallel(url, start, length, pool):
    parts = [(s, min(s + CHUNK, start + length) - 1) for s in range(start, start + length, CHUNK)]
    return b"".join(pool.map(lambda p: get_range(url, *p), parts))


class HttpFile:
    """Minimal seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url, pool):
        self.url, self.pool, self.pos = url, pool, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "bdd-subset-fetch"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = get_parallel(self.url, self.pos, n, self.pool) if n > 2 * CHUNK \
            else get_range(self.url, self.pos, self.pos + n - 1)
        self.pos += n
        return data


def extract_member(url, zf, info, dst: Path, pool):
    """Fetch one member's compressed bytes directly and decompress them."""
    hdr = get_range(url, info.header_offset, info.header_offset + 29)
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    size = info.compress_size
    raw = get_parallel(url, start, size, pool) if size > 2 * CHUNK else \
        (get_range(url, start, start + size - 1) if size else b"")
    if info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise RuntimeError(f"unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(raw) & 0xFFFFFFFF != info.CRC:
        raise RuntimeError(f"CRC mismatch for {info.filename}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    return len(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("D:/datasets"))
    ap.add_argument("--n", type=int, default=500, help="first N val images (sorted by name)")
    args = ap.parse_args()
    pool = ThreadPoolExecutor(WORKERS)

    # ---- image zip index: which val images exist
    print("Reading image zip index (100k entries) ...")
    zf = zipfile.ZipFile(HttpFile(IMAGES_ZIP, pool))
    by_name = {Path(i.filename).name: i for i in zf.infolist()
               if "100k/val/" in i.filename and i.filename.endswith(".jpg")}
    print(f"  {len(by_name)} val images in the zip")

    # ---- labels (official 2018 per-image json, converted to the det_20 list format)
    lab_dst = args.out / "bdd100k/labels/det_20/det_val.json"
    if not lab_dst.exists():
        print("Reading label zip index ...")
        lz = zipfile.ZipFile(HttpFile(LABELS_ZIP, pool))
        lab_by = {Path(i.filename).stem + ".jpg": i for i in lz.infolist()
                  if i.filename.startswith("100k/val/") and i.filename.endswith(".json")}
        names = sorted(n for n in lab_by if n in by_name)[: args.n]
        print(f"Fetching labels for the first {len(names)} val images ...")
        tmp = args.out / "bdd100k/labels/_raw"

        def get_label(n):
            p = tmp / (Path(n).stem + ".json")
            if not p.exists():
                extract_member(LABELS_ZIP, lz, lab_by[n], p, None)
            d = json.load(open(p, encoding="utf-8"))
            objs = [o for fr in d.get("frames", []) for o in fr.get("objects", []) if "box2d" in o]
            return {"name": n, "attributes": d.get("attributes", {}),
                    "labels": [{"id": str(o.get("id")), "category": LEGACY_CLASS.get(o["category"], o["category"]),
                                "attributes": o.get("attributes", {}), "box2d": o["box2d"]} for o in objs]}

        with ThreadPoolExecutor(WORKERS) as lpool:
            labels = list(lpool.map(get_label, names))
        lab_dst.parent.mkdir(parents=True, exist_ok=True)
        json.dump(labels, open(lab_dst, "w", encoding="utf-8"))
    labels = json.load(open(lab_dst, encoding="utf-8"))
    print(f"Labels: {len(labels)} val images -> {lab_dst}")

    # ---- images
    names = sorted(d["name"] for d in labels if d["name"] in by_name)[: args.n]
    img_dir = args.out / "bdd100k/images/100k/val"
    todo = [n for n in names if not (img_dir / n).exists()]
    print(f"Fetching {len(todo)} of the first {len(names)} val images ...")
    done = 0

    def one(n):
        return extract_member(IMAGES_ZIP, zf, by_name[n], img_dir / n, None)

    with ThreadPoolExecutor(WORKERS) as ipool:
        for _ in ipool.map(one, todo):
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(todo)}")
    print(f"Images: {len(names)} -> {img_dir}")


if __name__ == "__main__":
    main()
