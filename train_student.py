"""Step 4: feature-based offline distillation into a 4-bit Qwen2-VL-2B student with LoRA.

The Teacher is NOT loaded. Its saved features (outputs/teacher/features/*.pt) are the targets.
For each train item the student is teacher-forced on the Teacher's exact answer tokens, so
student and teacher positions line up token by token (same tokenizer, prompt and image size).

  loss = w_feat * MSE( LN(W h_s), LN(h_t) )             hidden states of the answer tokens
       + w_img  * MSE( LN(W mean(v_s)), LN(mean(v_t)) )  pooled image-token hidden state
       + w_kl   * T^2 KL( softmax(z_t/T) || softmax(z_s/T) ) over the teacher's top-k tokens
       + w_ce   * CE( student, teacher answer )          sequence-level distillation

W is a trainable linear projector (student hidden 1536 -> teacher hidden 3584); LN is a
parameter-free LayerNorm that stops a few very large hidden dimensions dominating the MSE.
Gradients reach only the LoRA adapters and the projector; the 4-bit base stays frozen.
"""
import argparse
import csv
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from vlmkd import config as C
from vlmkd import vlm
from vlmkd.data import build_items, image_path, load_manifest, load_proposals
from vlmkd.utils import dir_size_mb, get_logger, load_json, save_json, seed_all

log = get_logger("train", "train.log")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def plot(csv_path, png_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        return
    x = [int(r["opt_step"]) for r in rows]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4))
    for ax, k in zip(axs, ["loss", "feat_mse", "img_mse", "kl", "ce"]):
        y = [float(r[k]) for r in rows]
        ax.plot(x, y, alpha=0.35)
        w = max(1, len(y) // 30)
        ax.plot(x[w - 1:], [sum(y[i - w + 1:i + 1]) / w for i in range(w - 1, len(y))])
        ax.set_title(k)
        ax.set_xlabel("optimizer step")
    fig.tight_layout()
    fig.savefig(png_path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default=C.STUDENT_ID)
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--proj_lr", type=float, default=1e-3)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--w_feat", type=float, default=1.0)
    ap.add_argument("--w_img", type=float, default=0.5)
    ap.add_argument("--w_kl", type=float, default=0.5)
    ap.add_argument("--w_ce", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N train items")
    args = ap.parse_args()
    C.ensure_dirs()
    seed_all()

    meta = load_json(C.TEACHER_META)
    man, props = load_manifest(), load_proposals()
    items = [it for it in build_items(man, props, "train")
             if (C.TEACHER_FEATS / f"{it['key']}.pt").exists()]
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("No teacher features found. Run extract_teacher.py first.")
    log.info(f"Teacher {meta['teacher_id']} (hidden {meta['hidden_size']}, layer {meta['layer']}); "
             f"{len(items)} train items")

    from peft import LoraConfig, get_peft_model
    model, processor = vlm.load_vlm(args.student, args.quant, for_training=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    s_layer = vlm.distill_layer(model)
    hs_dim, ht_dim = vlm.hidden_size(model), meta["hidden_size"]
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Student {args.student} ({args.quant}): distilling hidden_states[{s_layer}] "
             f"({hs_dim}) -> teacher hidden_states[{meta['layer']}] ({ht_dim}); "
             f"LoRA trainable params {n_train / 1e6:.2f}M")

    dev = "cuda"
    projector = nn.Linear(hs_dim, ht_dim).to(dev)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr},
                             {"params": projector.parameters(), "lr": args.proj_lr}], weight_decay=0.0)
    total_steps = math.ceil(len(items) * args.epochs / args.grad_accum)
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    dt = vlm.compute_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
    img_tok = vlm.image_token_id(processor)

    csv_path = C.LOG_DIR / "train_metrics.csv"
    fcsv = open(csv_path, "w", newline="")
    wr = csv.writer(fcsv)
    wr.writerow(["epoch", "opt_step", "loss", "feat_mse", "img_mse", "kl", "ce", "lr"])
    save_json(vars(args) | {"teacher": meta["teacher_id"], "student_layer": s_layer,
                            "teacher_layer": meta["layer"], "n_items": len(items)},
              C.LOG_DIR / "train_config.json")

    model.train()
    rng = random.Random(0)
    step, acc, t0, skipped = 0, {}, time.time(), 0
    for ep in range(1, args.epochs + 1):
        order = items[:]
        rng.shuffle(order)
        pbar = tqdm(order, desc=f"epoch {ep}/{args.epochs}")
        for i, it in enumerate(pbar):
            rec = torch.load(C.TEACHER_FEATS / f"{it['key']}.pt", map_location="cpu", weights_only=False)
            img = vlm.load_image(image_path(it["sample"]))
            inputs = vlm.build_inputs(processor, img, it["prompt"], dev, prefix=it["prefix"])
            P = inputs["input_ids"].shape[1]
            if P != rec["prompt_len"]:  # would break token alignment
                skipped += 1
                continue
            ans = rec["answer_ids"].long().to(dev)[None]
            A = ans.shape[1]
            full = dict(inputs)
            full["input_ids"] = torch.cat([inputs["input_ids"], ans], 1)
            full["attention_mask"] = torch.ones_like(full["input_ids"])
            labels = torch.full_like(full["input_ids"], -100)
            labels[0, P:] = ans[0]

            with torch.autocast("cuda", dtype=dt):
                out = model(**full, labels=labels, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[s_layer][0]
            hs = projector(h[P - 1: P + A - 1].float())
            ht = rec["hidden"].float().to(dev)
            feat = F.mse_loss(F.layer_norm(hs, (ht_dim,)), F.layer_norm(ht, (ht_dim,)))

            vs = projector(h[:P][inputs["input_ids"][0] == img_tok].float().mean(0))
            vt = rec["img_feat"].float().to(dev)
            img_mse = F.mse_loss(F.layer_norm(vs, (ht_dim,)), F.layer_norm(vt, (ht_dim,)))

            zs = out.logits[0, P - 1: P + A - 1].float().gather(-1, rec["topk_idx"].long().to(dev))
            pt = F.softmax(rec["topk_val"].float().to(dev) / args.T, -1)
            kl = (pt * (pt.clamp_min(1e-9).log() - F.log_softmax(zs / args.T, -1))).sum(-1).mean() * args.T ** 2
            ce = out.loss.float()

            loss = args.w_feat * feat + args.w_img * img_mse + args.w_kl * kl + args.w_ce * ce
            scaler.scale(loss / args.grad_accum).backward()
            for k, v in (("loss", loss), ("feat_mse", feat), ("img_mse", img_mse), ("kl", kl), ("ce", ce)):
                acc[k] = acc.get(k, 0.0) + v.item() / args.grad_accum

            if (i + 1) % args.grad_accum == 0 or i == len(order) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + list(projector.parameters()), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                wr.writerow([ep, step] + [f"{acc.get(k, 0):.5f}" for k in
                                          ("loss", "feat_mse", "img_mse", "kl", "ce")]
                            + [f"{sched.get_last_lr()[0]:.2e}"])
                fcsv.flush()
                pbar.set_postfix(loss=f"{acc['loss']:.3f}", feat=f"{acc['feat_mse']:.3f}")
                if step % 10 == 0 or step == 1:
                    log.info(f"ep {ep} step {step}/{total_steps} loss {acc['loss']:.4f} | feat_mse "
                             f"{acc['feat_mse']:.4f} img_mse {acc['img_mse']:.4f} kl {acc['kl']:.4f} "
                             f"ce {acc['ce']:.4f} | {time.time() - t0:.0f}s | "
                             f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
                acc = {}
    fcsv.close()
    if skipped:
        log.warning(f"Skipped {skipped} item-passes whose prompt length differed from the teacher's")

    model.save_pretrained(str(C.LORA_DIR))
    torch.save(projector.state_dict(), C.PROJECTOR)
    size = dir_size_mb(C.LORA_DIR)
    log.info(f"Training done in {(time.time() - t0) / 60:.1f} min. LoRA adapter -> {C.LORA_DIR} "
             f"({size:.1f} MB, limit 100 MB: {'OK' if size < 100 else 'TOO BIG'})")
    plot(csv_path, C.LOG_DIR / "train_loss.png")
    log.info(f"Loss curves -> {C.LOG_DIR / 'train_loss.png'}")


if __name__ == "__main__":
    main()
