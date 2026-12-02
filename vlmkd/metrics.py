"""Self-contained metrics (no internet, no pycocotools / nltk needed).

* mAP: COCO-style 101-point interpolated AP, at IoU 0.5 and averaged over 0.5:0.95.
* BLEU-4: corpus BLEU with add-one smoothing on n>1 precisions (Lin & Och 2004) + brevity penalty.
* ROUGE-L: LCS F-measure (beta = 1.2, as in the original ROUGE package).
"""
import math
import re
from collections import Counter

import numpy as np


# ======================================================================= detection
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def average_precision(preds, gts, iou_thr):
    """preds: {img: [(conf, box)]}, gts: {img: [box]} -> AP (101-point), or None if no GT."""
    n_gt = sum(len(v) for v in gts.values())
    if n_gt == 0:
        return None
    flat = [(c, img, b) for img, lst in preds.items() for c, b in lst]
    flat.sort(key=lambda t: -t[0])
    used = {img: np.zeros(len(v), bool) for img, v in gts.items()}
    tp = np.zeros(len(flat))
    for i, (_, img, box) in enumerate(flat):
        g = gts.get(img, [])
        if not len(g):
            continue
        ious = iou_matrix([box], g)[0]
        ious[used[img]] = -1
        j = int(ious.argmax())
        if ious[j] >= iou_thr:
            tp[i] = 1
            used[img][j] = True
    if not len(flat):
        return 0.0
    ctp = np.cumsum(tp)
    recall = ctp / n_gt
    precision = ctp / np.arange(1, len(flat) + 1)
    # monotone precision envelope, then sample at 101 recall points
    for k in range(len(precision) - 2, -1, -1):
        precision[k] = max(precision[k], precision[k + 1])
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(recall, r, side="left")
        ap += precision[idx] if idx < len(precision) else 0.0
    return ap / 101


def detection_map(pred_by_img, gt_by_img, classes):
    """pred_by_img: {img: [{'cls','conf','box'}]}, gt_by_img: {img: [{'cls','box'}]}.

    Returns class-agnostic 'vehicle' mAP (all vehicle classes merged, which is what
    'overlapping vehicle detection' measures) and per-class mAP."""
    out = {}
    thrs = np.arange(0.5, 0.96, 0.05)

    def run(filter_cls):
        P = {i: [(d["conf"], d["box"]) for d in pred_by_img.get(i, []) if filter_cls(d["cls"])]
             for i in gt_by_img}
        G = {i: [g["box"] for g in v if filter_cls(g["cls"])] for i, v in gt_by_img.items()}
        ap50 = average_precision(P, G, 0.5)
        if ap50 is None:
            return None
        ap = np.mean([average_precision(P, G, t) for t in thrs])
        return {"mAP50": float(ap50), "mAP50_95": float(ap), "n_gt": sum(len(v) for v in G.values())}

    out["vehicle"] = run(lambda c: c in classes)
    per = {}
    for c in classes:
        r = run(lambda x, c=c: x == c)
        if r is not None:
            per[c] = r
    out["per_class"] = per
    vals = [v["mAP50"] for v in per.values()]
    out["mean_of_classes_mAP50"] = float(np.mean(vals)) if vals else 0.0
    return out


# ======================================================================= text
def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def _ngrams(tok, n):
    return Counter(tuple(tok[i:i + n]) for i in range(len(tok) - n + 1))


def corpus_bleu(hyps, refs, max_n=4):
    """hyps, refs: lists of strings (one reference per hypothesis). Returns BLEU in [0,1]."""
    match = [0] * max_n
    total = [0] * max_n
    hl = rl = 0
    for h, r in zip(hyps, refs):
        ht, rt = tokenize(h), tokenize(r)
        hl += len(ht)
        rl += len(rt)
        for n in range(1, max_n + 1):
            hn, rn = _ngrams(ht, n), _ngrams(rt, n)
            match[n - 1] += sum(min(c, rn[g]) for g, c in hn.items())
            total[n - 1] += max(len(ht) - n + 1, 0)
    if hl == 0:
        return 0.0
    logp = 0.0
    for n in range(max_n):
        m, t = match[n], total[n]
        if n > 0:  # add-one smoothing for higher orders
            m, t = m + 1, t + 1
        if m == 0 or t == 0:
            return 0.0
        logp += math.log(m / t) / max_n
    bp = 1.0 if hl > rl else math.exp(1 - rl / hl)
    return bp * math.exp(logp)


def sentence_bleu(h, r):
    return corpus_bleu([h], [r])


def _lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j + 1], dp[j])
            prev = cur
    return dp[-1]


def rouge_l(h, r, beta=1.2):
    ht, rt = tokenize(h), tokenize(r)
    if not ht or not rt:
        return 0.0
    l = _lcs(ht, rt)
    if l == 0:
        return 0.0
    p, rc = l / len(ht), l / len(rt)
    return (1 + beta ** 2) * p * rc / (rc + beta ** 2 * p)


def mean_rouge_l(hyps, refs):
    return float(np.mean([rouge_l(h, r) for h, r in zip(hyps, refs)])) if hyps else 0.0
