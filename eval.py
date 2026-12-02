"""Step 5: offline evaluation of the distilled Student on the 150 test frames.

Runs with no internet (HF_HUB_OFFLINE=1): every weight must already be in ./hf_cache.
Prints:
  1. model efficiency: exact loaded parameter count + memory footprint of the 4-bit Student
  2. detection accuracy: vehicle mAP against the test ground truths
     (YOLO+ByteTrack skeleton alone, Teacher-refined, Student-refined)
  3. reasoning accuracy: BLEU-4 / ROUGE-L of the relation query for Teacher and Student,
     and the drop between them; plus Student-vs-Teacher agreement
  4. the project score = (Teacher GB / Student GB) x (0.6 mAP + 0.4 BLEU)

The Teacher is never loaded here: its test answers were saved by extract_teacher.py.

  python eval.py                 # full test set
  python eval.py --limit 20      # quick check
  python eval.py --with_base     # also score the Student without LoRA (shows the KD gain)
  python eval.py --image some.jpg --query "Describe the position of the yellow taxi relative to the bus"
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from vlmkd import config as C  # noqa: E402
from vlmkd import prompts as P  # noqa: E402
from vlmkd import vlm  # noqa: E402
from vlmkd.data import build_items, image_path, load_manifest, load_proposals  # noqa: E402
from vlmkd.metrics import corpus_bleu, detection_map, mean_rouge_l  # noqa: E402
from vlmkd.utils import dir_size_mb, load_json, save_json, seed_all  # noqa: E402


class Tee:
    """Print to the console and to logs/eval_output.txt at the same time."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def hr(title):
    print("\n" + "=" * 78 + f"\n {title}\n" + "=" * 78)


def run_model(model, processor, items):
    """Generate an answer for every item. Returns {key: answer}, seconds per item."""
    answers, t0 = {}, time.time()
    for it in tqdm(items, desc="student inference", file=sys.__stdout__):
        img = vlm.load_image(image_path(it["sample"]))
        answers[it["key"]], _, _ = vlm.generate(model, processor, img, it["prompt"], it["task"],
                                                prefix=it["prefix"])
    return answers, (time.time() - t0) / max(len(items), 1)


def score(answers, items, proposals):
    """mAP (scene items) + BLEU/ROUGE vs the geometric reference (relation items)."""
    preds, gts, n_ok, n_scene = {}, {}, 0, 0
    hyps, refs = [], []
    for it in items:
        s = it["sample"]
        a = answers.get(it["key"])
        if a is None:
            continue
        if it["task"] == "scene":
            dets, ok, _ = P.parse_scene(a, s, proposals.get(s["id"], []))
            preds[s["id"]], gts[s["id"]] = dets, s.get("gt", [])
            n_ok += ok
            n_scene += 1
        else:
            hyps.append(a)
            refs.append(P.relation_reference(s, it["pair"]))
    det = detection_map(preds, gts, C.VEHICLE_CLASSES) if gts else None
    return {"det": det, "parse_ok": n_ok / max(n_scene, 1),
            "bleu": corpus_bleu(hyps, refs), "rouge_l": mean_rouge_l(hyps, refs), "n_rel": len(hyps)}


def fmt_det(d):
    if not d or not d["vehicle"]:
        return "n/a"
    v = d["vehicle"]
    return f"mAP@0.5 = {v['mAP50']:.4f}   mAP@0.5:0.95 = {v['mAP50_95']:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N test frames")
    ap.add_argument("--with_base", action="store_true", help="also evaluate the student without LoRA")
    ap.add_argument("--image", help="custom image for a single free-form query")
    ap.add_argument("--query", help="custom text query (needs --image)")
    args = ap.parse_args()
    seed_all()
    sys.stdout = Tee(C.LOG_DIR / ("eval_output.txt" if not args.image else "eval_query_output.txt"))

    meta = load_json(C.TEACHER_META)
    if not C.LORA_DIR.exists():
        raise SystemExit(f"{C.LORA_DIR} not found. Run train_student.py first.")

    # ------------------------------------------------------------------ 1. efficiency
    hr("1. MODEL EFFICIENCY (Student, loaded offline)")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, processor = vlm.load_vlm(C.STUDENT_ID, args.quant, lora_dir=C.LORA_DIR)
    load_s = time.time() - t0
    n_params = vlm.count_params(model)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    foot = vlm.footprint_bytes(model)
    student_gb = foot / 1e9
    teacher_gb = meta["bf16_size_gb"]
    print(f"Student model            : {C.STUDENT_ID} + LoRA ({args.quant} bitsandbytes NF4)")
    print(f"Loaded parameters (exact): {n_params:,}  ({n_params / 1e9:.3f} B)")
    print(f"  of which LoRA          : {n_lora:,}")
    print(f"Memory footprint         : {foot / 2**20:,.1f} MB  ({student_gb:.3f} GB)  [weights + buffers]")
    print(f"CUDA memory allocated    : {torch.cuda.memory_allocated() / 2**20:,.1f} MB after load")
    print(f"LoRA adapter on disk     : {dir_size_mb(C.LORA_DIR):.1f} MB (limit 100 MB)")
    print(f"Load time                : {load_s:.1f} s")
    print(f"Teacher model            : {meta['teacher_id']}  {meta['params']:,} params, "
          f"{teacher_gb:.2f} GB in bf16")
    print(f"Compression (size ratio) : {teacher_gb / student_gb:.2f}x")

    if args.image:
        if not args.query:
            raise SystemExit("--query is required with --image")
        hr("CUSTOM QUERY")
        ans, _, _ = vlm.generate(model, processor, vlm.load_image(args.image), args.query,
                                 max_new_tokens=160)
        print(f"Q: {args.query}\nStudent: {ans}")
        return

    # ------------------------------------------------------------------ test data
    man, proposals = load_manifest(), load_proposals()
    teacher_ans = {k: v["answer"] for k, v in load_json(C.TEACHER_ANSWERS).items() if v["split"] == "test"}
    items = build_items(man, proposals, "test")
    if args.limit:
        keep = sorted({it["sample"]["id"] for it in items})[: args.limit]
        items = [it for it in items if it["sample"]["id"] in keep]
    n_frames = len({it["sample"]["id"] for it in items})
    print(f"\nTest set: {n_frames} frames from videos "
          f"{min(it['sample']['video_idx'] for it in items)}..{max(it['sample']['video_idx'] for it in items)} "
          f"({man['split_rule']}); {len(items)} queries")

    torch.cuda.reset_peak_memory_stats()
    stu_ans, sec = run_model(model, processor, items)
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"Student inference: {sec:.2f} s / query, peak CUDA memory {peak:,.0f} MB")

    base = None
    if args.with_base:
        model = model.unload() if hasattr(model, "unload") else model
        base_ans, _ = run_model(model, processor, items)
        base = score(base_ans, items, proposals)

    # ------------------------------------------------------------------ 2. detection
    stu = score(stu_ans, items, proposals)
    tea = score(teacher_ans, items, proposals)
    scene_items = [it for it in items if it["task"] == "scene"]
    skel = detection_map({it["sample"]["id"]: proposals.get(it["sample"]["id"], []) for it in scene_items},
                         {it["sample"]["id"]: it["sample"].get("gt", []) for it in scene_items},
                         C.VEHICLE_CLASSES)
    hr(f"2. DETECTION ACCURACY - vehicle mAP on {n_frames} test frames "
       f"({skel['vehicle']['n_gt'] if skel['vehicle'] else 0} GT boxes)")
    print(f"YOLOv11 + ByteTrack (skeleton) : {fmt_det(skel)}")
    print(f"Teacher-refined proposals      : {fmt_det(tea['det'])}   (parsed {tea['parse_ok']:.0%})")
    print(f"Student-refined proposals      : {fmt_det(stu['det'])}   (parsed {stu['parse_ok']:.0%})")
    if base:
        print(f"Student w/o LoRA (no KD)       : {fmt_det(base['det'])}   (parsed {base['parse_ok']:.0%})")
    if stu["det"] and stu["det"]["per_class"]:
        print("Per-class mAP@0.5 (student)    : " + ", ".join(
            f"{c} {v['mAP50']:.3f} (n={v['n_gt']})" for c, v in stu["det"]["per_class"].items()))

    # ------------------------------------------------------------------ 3. reasoning
    rel = [it for it in items if it["task"] == "relation"]
    hr(f"3. REASONING ACCURACY - relation query on {len(rel)} test frames")
    print("Query template: 'Describe the position of the <A> at [box] relative to the <B> at [box]'")
    print("Reference     : geometric answer from the GT boxes (left/right + closer/farther)\n")
    print(f"{'':10s}{'BLEU-4':>10s}{'ROUGE-L':>10s}")
    print(f"{'Teacher':10s}{tea['bleu']:10.4f}{tea['rouge_l']:10.4f}")
    print(f"{'Student':10s}{stu['bleu']:10.4f}{stu['rouge_l']:10.4f}")
    if base:
        print(f"{'No-KD 2B':10s}{base['bleu']:10.4f}{base['rouge_l']:10.4f}")
    d_b, d_r = tea["bleu"] - stu["bleu"], tea["rouge_l"] - stu["rouge_l"]
    print(f"{'Drop':10s}{d_b:10.4f}{d_r:10.4f}   (Teacher - Student; negative = student better)")
    if tea["bleu"] > 0:
        print(f"Relative BLEU drop: {100 * d_b / tea['bleu']:.1f}%")
    keys = [it["key"] for it in rel if it["key"] in teacher_ans]
    fid_b = corpus_bleu([stu_ans[k] for k in keys], [teacher_ans[k] for k in keys])
    fid_r = mean_rouge_l([stu_ans[k] for k in keys], [teacher_ans[k] for k in keys])
    print(f"Student vs Teacher answers (fidelity): BLEU-4 {fid_b:.4f}, ROUGE-L {fid_r:.4f}")

    if rel:
        ex = rel[0]
        print(f"\nExample [{ex['sample']['id']}]")
        print(f"  Q        : {ex['prompt'].split(' (boxes')[0]}")
        print(f"  Reference: {P.relation_reference(ex['sample'], ex['pair'])}")
        print(f"  Teacher  : {teacher_ans.get(ex['key'], '(missing)')}")
        print(f"  Student  : {stu_ans[ex['key']]}")

    # ------------------------------------------------------------------ 4. score
    m = stu["det"]["vehicle"]["mAP50"] if stu["det"] and stu["det"]["vehicle"] else 0.0
    final = (teacher_gb / student_gb) * (0.6 * m + 0.4 * stu["bleu"])
    hr("4. PROJECT SCORE")
    print(f"Final Score = (Teacher GB / Student GB) x (0.6 mAP + 0.4 BLEU)")
    print(f"            = ({teacher_gb:.2f} / {student_gb:.3f}) x (0.6 x {m:.4f} + 0.4 x {stu['bleu']:.4f})")
    print(f"            = {final:.4f}")

    save_json({"student_params": n_params, "student_gb": student_gb, "teacher_gb": teacher_gb,
               "skeleton": skel, "teacher": tea, "student": stu, "student_no_kd": base,
               "fidelity": {"bleu": fid_b, "rouge_l": fid_r}, "final_score": final,
               "n_test_frames": n_frames}, C.OUT_DIR / "eval_results.json")
    save_json({it["key"]: {"student": stu_ans[it["key"]], "teacher": teacher_ans.get(it["key"]),
                           "reference": P.relation_reference(it["sample"], it["pair"]) if it["task"] == "relation" else None}
               for it in items}, C.OUT_DIR / "eval_predictions.json")
    print(f"\nSaved {C.OUT_DIR / 'eval_results.json'}, {C.OUT_DIR / 'eval_predictions.json'}, "
          f"{C.LOG_DIR / 'eval_output.txt'}")


if __name__ == "__main__":
    main()
