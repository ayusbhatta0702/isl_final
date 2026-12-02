"""Prompts given to the Teacher and Student, ground-truth references, and output parsing.

The Teacher and Student get *identical* prompts: same image size, same proposals, same wording.
Both Qwen2-VL models share one tokenizer, so the Student can be teacher-forced on the Teacher's
answer tokens and their hidden states line up token by token.

Boxes in prompts use the Qwen2-VL convention: [x1,y1,x2,y2] scaled to 0..1000.
"""
import re

from . import config as C

TASKS = ("scene", "relation")


# ---------------------------------------------------------------- box helpers
def to_1000(box, w, h):
    x1, y1, x2, y2 = box
    return [int(round(x1 / w * 1000)), int(round(y1 / h * 1000)),
            int(round(x2 / w * 1000)), int(round(y2 / h * 1000))]


def from_1000(box, w, h):
    x1, y1, x2, y2 = box
    return [x1 / 1000 * w, y1 / 1000 * h, x2 / 1000 * w, y2 / 1000 * h]


def fmt_box(b):
    return "[" + ",".join(str(v) for v in b) + "]"


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


# ---------------------------------------------------------------- task 1: scene + detection
def shown_proposals(proposals):
    """Highest-confidence proposals that are listed in the prompt (the rest bypass the VLM)."""
    return sorted(proposals, key=lambda p: -p["conf"])[: C.MAX_PROPOSALS]


def scene_prompt(sample, proposals):
    w, h = sample["width"], sample["height"]
    shown = shown_proposals(proposals)
    if shown:
        lines = "\n".join(f"T{p['tid']} {p['cls']} {fmt_box(to_1000(p['box'], w, h))}" for p in shown)
    else:
        lines = "(none)"
    return (
        "You are the perception module of a self-driving car. A YOLO detector with a ByteTrack "
        "tracker proposed these vehicles (track id, class, box [x1,y1,x2,y2] on a 0-1000 scale):\n"
        f"{lines}\n\n"
        "Check every proposal against the image. Reply in exactly this format:\n"
        "SCENE: <one short sentence (under 25 words) about the road, traffic, weather and lighting>\n"
        "KEEP: <proposals that are real vehicles, each as track id and corrected class "
        "(car, truck, bus, motorcycle or bicycle), e.g. T3 car, T7 bus; or none>\n"
        "ADD: <clearly visible vehicles the tracker missed, each as class [x1,y1,x2,y2], "
        "separated by ';'; or none>"
    )


_KEEP_RE = re.compile(r"T(\d+)\s*[:\-]?\s*([a-zA-Z]+)?")
_ADD_RE = re.compile(r"([a-zA-Z]+)\s*[\[(]\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*[\])]")


def _norm_cls(c, fallback):
    c = (c or "").lower()
    alias = {"motorbike": "motorcycle", "bike": "bicycle", "van": "car", "suv": "car", "taxi": "car",
             "pickup": "truck", "lorry": "truck", "minibus": "bus", "cycle": "bicycle", "buses": "bus"}
    c = alias.get(c, c)
    if c not in C.VEHICLE_CLASSES and c.endswith("s"):
        c = alias.get(c[:-1], c[:-1])  # plural: "cars", "trucks"
    return c if c in C.VEHICLE_CLASSES else fallback


def parse_scene(answer, sample, proposals):
    """Turn a scene answer into scored detections (pixel boxes).

    * proposal listed in KEEP   -> tracker confidence, class from the VLM
    * proposal not kept         -> confidence x 0.1 (re-ranked to the bottom, not deleted)
    * box in ADD                -> confidence 0.3
    * proposals not shown to the VLM (over MAX_PROPOSALS) keep their tracker confidence
    If the answer has no KEEP line, the proposals are returned unchanged and ok=False.
    """
    w, h = sample["width"], sample["height"]
    shown_ids = {p["tid"] for p in shown_proposals(proposals)}
    keep_line = re.search(r"KEEP\s*:\s*(.*)", answer, re.I)
    add_line = re.search(r"ADD\s*:\s*(.*)", answer, re.I)
    scene_line = re.search(r"SCENE\s*:\s*(.*)", answer, re.I)
    ok = keep_line is not None

    kept = {}
    if keep_line:
        for tid, cls in _KEEP_RE.findall(keep_line.group(1)):
            kept[int(tid)] = cls

    dets = []
    for p in proposals:
        if not ok or p["tid"] not in shown_ids:
            dets.append({"cls": p["cls"], "conf": p["conf"], "box": p["box"]})
        elif p["tid"] in kept:
            dets.append({"cls": _norm_cls(kept[p["tid"]], p["cls"]), "conf": p["conf"], "box": p["box"]})
        else:
            dets.append({"cls": p["cls"], "conf": p["conf"] * 0.1, "box": p["box"]})

    if add_line and "none" not in add_line.group(1).lower()[:6]:
        for cls, *xy in _ADD_RE.findall(add_line.group(1)):
            b = [min(1000, max(0, int(v))) for v in xy]
            if b[2] > b[0] and b[3] > b[1]:
                c = _norm_cls(cls, None)
                if c:
                    dets.append({"cls": c, "conf": 0.3, "box": from_1000(b, w, h)})
    return dets, ok, (scene_line.group(1).strip() if scene_line else "")


# ---------------------------------------------------------------- task 2: spatial relation
def pick_relation_pair(boxes):
    """Largest vehicle, and the largest vehicle of a different class (else the 2nd largest)."""
    veh = sorted([b for b in boxes if b["cls"] in C.VEHICLE_CLASSES], key=lambda b: -area(b["box"]))
    if len(veh) < 2:
        return None
    a = veh[0]
    other = [b for b in veh[1:] if b["cls"] != a["cls"]]
    return a, (other[0] if other else veh[1])


def relation_names(a, b):
    na, nb = a["cls"], b["cls"]
    if na == nb:
        nb = "other " + nb
    return na, nb


def relation_prompt(sample, pair):
    w, h = sample["width"], sample["height"]
    a, b = pair
    na, nb = relation_names(a, b)
    return (
        f"Describe the position of the {na} at {fmt_box(to_1000(a['box'], w, h))} relative to the "
        f"{nb} at {fmt_box(to_1000(b['box'], w, h))} (boxes are [x1,y1,x2,y2] on a 0-1000 scale). "
        f"Answer with exactly one sentence: \"The {na} is X the {nb} and Y the {nb}.\" where X is one "
        "of: to the left of, to the right of, in line with; and Y is one of: closer to the camera "
        "than, farther from the camera than, about as far from the camera as."
    )


def relation_prefix(pair):
    """Start of the assistant's answer, pre-filled for both models so they must complete a full
    sentence in the fixed form (small models otherwise answer with fragments)."""
    return f"The {relation_names(*pair)[0]} is"


def relation_reference(sample, pair):
    """Geometric ground-truth answer built from the boxes.

    Left/right from the box centres; closer/farther from the box bottoms (ground-plane
    assumption: the lower a vehicle's bottom edge, the closer it is to the camera)."""
    w, h = sample["width"], sample["height"]
    a, b = pair
    na, nb = relation_names(a, b)
    dx = ((a["box"][0] + a["box"][2]) - (b["box"][0] + b["box"][2])) / 2 / w
    dy = (a["box"][3] - b["box"][3]) / h
    horiz = "to the left of" if dx < -0.05 else "to the right of" if dx > 0.05 else "in line with"
    depth = ("closer to the camera than" if dy > 0.03 else
             "farther from the camera than" if dy < -0.03 else "about as far from the camera as")
    return f"The {na} is {horiz} the {nb} and {depth} the {nb}."
