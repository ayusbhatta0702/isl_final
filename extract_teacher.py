"""Step 3: run the Teacher VLM ONCE, offline, and save everything the student needs.

For every train item (frame x task):
  * the Teacher's greedy answer (text + exact token ids)
  * hidden states of the distilled layer at the answer positions          [A, H_t]  fp16
  * mean hidden state over the image tokens at the same layer              [H_t]     fp16
  * top-k logits at the answer positions                                   [A, k]
For test items only the answer is saved (used by eval.py to score the Teacher without loading it).

Resumable: each item is written to outputs/teacher/features/<key>.pt as soon as it is done.
After this step the Teacher is never loaded again.

  python extract_teacher.py                                     # Qwen2-VL-7B-Instruct, 4-bit
  python extract_teacher.py --teacher Qwen/Qwen2-VL-2B-Instruct # tiny stand-in for smoke tests
"""
import argparse
import time

import torch
from tqdm import tqdm

from vlmkd import config as C
from vlmkd import vlm
from vlmkd.data import build_items, image_path, load_manifest, load_proposals
from vlmkd.utils import get_logger, load_json, save_json, seed_all

log = get_logger("teacher", "teacher_extraction.log")


@torch.no_grad()
def features_for(model, processor, inputs, answer_ids, layer, topk):
    """Teacher-forced forward pass over prompt + answer; returns the distillation targets."""
    dev = inputs["input_ids"].device
    P = inputs["input_ids"].shape[1]
    ans = torch.tensor([answer_ids], device=dev)
    full = dict(inputs)
    full["input_ids"] = torch.cat([inputs["input_ids"], ans], 1)
    full["attention_mask"] = torch.ones_like(full["input_ids"])
    # Run the backbone only, then the output head on just the answer positions (much cheaper,
    # and the head may live in CPU RAM).
    out = model.model(**full, output_hidden_states=True, use_cache=False)
    A = len(answer_ids)
    # positions P-1 .. P+A-2 are the ones that *predict* the A answer tokens
    hs = out.hidden_states[layer][0, P - 1: P + A - 1].to(torch.float16).cpu()
    img_mask = inputs["input_ids"][0] == vlm.image_token_id(processor)
    img_feat = out.hidden_states[layer][0, :P][img_mask].float().mean(0).to(torch.float16).cpu()
    logits = vlm.logits_for(model, out.last_hidden_state[0, P - 1: P + A - 1]).float()
    tv, ti = logits.topk(topk, dim=-1)
    return {"hidden": hs, "img_feat": img_feat, "topk_val": tv.to(torch.float16).cpu(),
            "topk_idx": ti.to(torch.int32).cpu()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=C.TEACHER_ID)
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--limit", type=int, default=0, help="debug: only N items per split")
    ap.add_argument("--offload_ends", choices=["auto", "yes", "no"], default="auto",
                    help="keep embed_tokens + lm_head in CPU RAM (auto: when the GPU has < 12 GB)")
    args = ap.parse_args()
    C.ensure_dirs()
    seed_all()

    man, props = load_manifest(), load_proposals()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    offload = args.offload_ends == "yes" or (args.offload_ends == "auto" and vram_gb < 12)
    log.info(f"Loading teacher {args.teacher} ({args.quant}) on {torch.cuda.get_device_name(0)} "
             f"({vram_gb:.1f} GB){'; embed_tokens + lm_head in CPU RAM' if offload else ''}")
    model, processor = vlm.load_vlm(args.teacher, args.quant, offload_ends=offload)
    layer = vlm.distill_layer(model)
    n_params = vlm.count_params(model)
    meta = {
        "teacher_id": args.teacher, "quant": args.quant,
        "params": n_params, "bf16_size_gb": n_params * 2 / 1e9,
        "loaded_size_gb": vlm.footprint_bytes(model) / 1e9,
        "hidden_size": vlm.hidden_size(model), "num_layers": vlm.num_layers(model),
        "layer": layer, "layer_frac": C.LAYER_FRAC, "topk": C.TOPK_LOGITS,
        "img_size": [C.IMG_W, C.IMG_H],
    }
    if C.TEACHER_META.exists():
        old = load_json(C.TEACHER_META)
        if old.get("teacher_id") != args.teacher:
            raise SystemExit(f"{C.TEACHER_DIR} holds features of {old.get('teacher_id')}; delete it first.")
    save_json(meta, C.TEACHER_META)
    log.info(f"Teacher: {n_params / 1e9:.2f}B params, hidden={meta['hidden_size']}, "
             f"layers={meta['num_layers']} -> distilling hidden_states[{layer}], "
             f"bf16 size {meta['bf16_size_gb']:.1f} GB (loaded {meta['loaded_size_gb']:.1f} GB)")

    for split in args.splits:
        items = build_items(man, props, split)
        if args.limit:
            items = items[: args.limit]
        t0, done = time.time(), 0
        for it in tqdm(items, desc=f"teacher {split}"):
            f = C.TEACHER_FEATS / f"{it['key']}.pt"
            if f.exists():
                continue
            img = vlm.load_image(image_path(it["sample"]))
            text, ids, inputs = vlm.generate(model, processor, img, it["prompt"], it["task"],
                                               prefix=it["prefix"])
            rec = {"key": it["key"], "split": split, "task": it["task"], "answer": text,
                   "answer_ids": torch.tensor(ids, dtype=torch.int32),
                   "prompt_len": int(inputs["input_ids"].shape[1])}
            if split == "train":
                rec.update(features_for(model, processor, inputs, ids, layer, C.TOPK_LOGITS))
            torch.save(rec, f)
            done += 1
        log.info(f"{split}: {done} new items ({len(items)} total) in {time.time() - t0:.1f}s")

    # Consolidate all answers into one small json (eval.py reads only this, never the teacher).
    answers = {}
    for f in sorted(C.TEACHER_FEATS.glob("*.pt")):
        r = torch.load(f, map_location="cpu", weights_only=False)
        answers[r["key"]] = {"split": r["split"], "task": r["task"], "answer": r["answer"]}
    save_json(answers, C.TEACHER_ANSWERS)
    log.info(f"Teacher answers -> {C.TEACHER_ANSWERS} ; features -> {C.TEACHER_FEATS}")


if __name__ == "__main__":
    main()
