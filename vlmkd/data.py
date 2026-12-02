"""Loading the manifest / proposals and enumerating (sample, task) items."""
from . import config as C
from . import prompts as P
from .utils import load_json


def load_manifest():
    if not C.MANIFEST.exists():
        raise SystemExit(f"{C.MANIFEST} not found. Run prepare_data.py first.")
    return load_json(C.MANIFEST)


def load_proposals():
    if not C.PROPOSALS.exists():
        raise SystemExit(f"{C.PROPOSALS} not found. Run run_skeleton.py first.")
    return load_json(C.PROPOSALS)


def image_path(sample):
    return C.ROOT / sample["image"]


def relation_pair(sample, proposals):
    """Object pair for the relation query: from GT boxes if the frame has labels, else from the
    tracker proposals (so unlabelled training frames still get a relation query)."""
    pair = P.pick_relation_pair(sample.get("gt", []))
    if pair is None:
        pair = P.pick_relation_pair(proposals)
    return pair


def build_items(manifest, proposals, split):
    """List of dicts: {key, sample, task, prompt, pair(optional)} for one split."""
    items = []
    for s in manifest["samples"]:
        if s["split"] != split:
            continue
        props = proposals.get(s["id"], [])
        items.append({"key": f"{s['id']}__scene", "sample": s, "task": "scene",
                      "prompt": P.scene_prompt(s, props), "prefix": ""})
        pair = relation_pair(s, props)
        if pair is not None:
            items.append({"key": f"{s['id']}__relation", "sample": s, "task": "relation",
                          "prompt": P.relation_prompt(s, pair), "prefix": P.relation_prefix(pair),
                          "pair": pair})
    return items
