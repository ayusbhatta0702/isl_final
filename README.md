# VLM Distillation: feature-based offline knowledge distillation for driving scenes

ISL (CS303P/CS519P) final project. This project distils the scene reasoning of a **Teacher VLM**
(Qwen2-VL-7B-Instruct) into a **4-bit Student VLM** (Qwen2-VL-2B-Instruct + LoRA). The student
learns by matching its hidden states to the teacher's hidden states, which are saved ahead of
time. After training, the student runs fully offline on a laptop.

> **Changes from the PDF (approved by the instructor).** The teacher is Qwen2-VL-7B-Instruct
> instead of Qwen2.5-VL-72B, and the student is Qwen2-VL-2B-Instruct (2.2 B params, < 3 B). The
> dataset is a 500-image subset of BDD100K (the first 500 100k-val images sorted by name, one key
> frame per video). Images 1-350 are train and 351-500 are test (the 150 test ground truths).

```
BDD100K 100k val (first 500 images sorted by name, 1 key frame per video)
      │  prepare_data.py   sequential split: 1-350 -> train, 351-500 -> test (150)
      ▼
YOLOv11s + ByteTrack       run_skeleton.py   tracked vehicle proposals (track id, class, box)
      │
      ├──► Teacher Qwen2-VL-7B, 4-bit, run ONCE (laptop)            extract_teacher.py
      │        answers + layer-21 hidden states + image feature + top-20 logits -> outputs/teacher/features/*.pt
      │
      └──► Student Qwen2-VL-2B, 4-bit NF4 + LoRA r=16               train_student.py
               loss = MSE(LN(W·h_s), LN(h_t)) + 0.5·MSE(image feat) + 0.5·KL(top-k) + 0.5·CE(teacher answer)
               └─► outputs/student_lora/  (LoRA adapter, ~35 MB < 100 MB)
                                   │
                              eval.py (offline)  params + memory, vehicle mAP, BLEU/ROUGE drop, final score
```

## Results (150 test frames, 1,677 GT vehicle boxes; full output in `logs/eval_output.txt`)

| | |
|---|---|
| Teacher | Qwen2-VL-7B-Instruct, 8,291,375,616 params, **16.58 GB** (bf16) |
| Student | Qwen2-VL-2B-Instruct 4-bit NF4 + LoRA, 2,227,450,368 params, **1.532 GB** loaded |
| Compression | **10.83×** |
| LoRA adapter | 70.5 MB (< 100 MB) |
| Student inference | 3.4 s / query, 1.8 GB peak GPU memory (RTX 4050 laptop) |

| Vehicle detection | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| YOLOv11s + ByteTrack (skeleton) | 0.4759 | 0.3079 |
| Teacher-refined | 0.4746 | 0.3063 |
| **Student-refined** | **0.4759** | **0.3078** |
| Student without LoRA (no KD) | 0.4705 | 0.3036 |

| Relation query vs geometric GT | BLEU-4 | ROUGE-L |
|---|---|---|
| Teacher (7B) | 0.7400 | 0.8741 |
| **Student (2B, distilled)** | **0.7671** | **0.8897** |
| Student without LoRA (no KD) | 0.3191 | 0.6589 |
| Drop (Teacher − Student) | −0.0271 | −0.0156 |

Student-vs-Teacher agreement: BLEU-4 0.897, ROUGE-L 0.948.

**Final score = (16.58 / 1.532) × (0.6 × 0.4759 + 0.4 × 0.7671) = 6.41**

What the numbers show:
* Distillation is what makes the 2B model useful for reasoning. Without the LoRA adapter its
  BLEU is 0.32; after feature distillation it is 0.77, matching the 7B teacher (0.74).
* For detection, the VLMs mostly confirm the tracker's proposals, so mAP stays at the
  skeleton's level. The distilled student is slightly better than the undistilled one
  (0.4759 vs 0.4705).

## Two tasks per frame

1. **Scene + detection.** The VLM gets the image and the tracker's proposals. It answers in a fixed format:
   ```
   SCENE: <one sentence about road, traffic, weather>
   KEEP: T3 car, T7 bus          <- proposals it confirms, with corrected class
   ADD: truck [512,300,640,420]  <- vehicles the tracker missed (0-1000 coords)
   ```
   Kept boxes keep the tracker's confidence. Rejected boxes are pushed down to 0.1× confidence, and
   added boxes get 0.3. These scored boxes are what the vehicle mAP is computed on.
2. **Spatial relation.** The VLM is asked: *"Describe the position of the car at [..] relative to the bus at [..]"*.
   This follows the PDF's example query. The answer has a fixed sentence form, so BLEU/ROUGE against
   a reference is meaningful. The reference answer is built from the GT boxes: left/right from the
   box centres, closer/farther from the box bottoms.

## How each requirement is met

| PDF requirement | Where |
|---|---|
| BDD100K, no random split, 70/30 in sequence | `prepare_data.py`: images are sorted by name and numbered 1..500. 1..350 are train, 351..500 are test. The rule is stored in `data/manifest.json` |
| YOLOv11 + ByteTrack skeleton | `run_skeleton.py`: `yolo11s.pt` + `bytetrack.yaml`. The tracker is reset for each video (with `--source mot` it tracks across all frames) |
| Teacher pre-computed, never run at inference | `extract_teacher.py` saves `.pt` features once. `eval.py` only reads the saved answers |
| Student < 3B | Qwen2-VL-2B-Instruct. It uses the same tokenizer as the teacher, so answer tokens line up 1:1 |
| 4/8-bit quantization (bitsandbytes) | NF4 4-bit with double quantization (`--quant 8bit` also supported) |
| LoRA + MSE on hidden states | `train_student.py`: LoRA on q,k,v,o,gate,up,down of the LLM, plus a linear projector 1536→3584 |
| Print params + memory | `eval.py` section 1. The count is exact (4-bit packed weights are counted by their real shape), and the footprint is given in MB/GB |
| mAP on 150 test GTs | `eval.py` section 2: class-agnostic vehicle mAP@0.5 and @0.5:0.95, plus per-class. Reported for the skeleton, the teacher and the student |
| BLEU/ROUGE teacher→student drop | `eval.py` section 3: BLEU-4 and ROUGE-L for the teacher and the student, the drop between them, and student-vs-teacher agreement |
| Score formula | `eval.py` section 4: `(Teacher GB / Student GB) × (0.6·mAP@0.5 + 0.4·BLEU)`. Teacher GB is the size of its bf16 weights |
| Logs | `logs/*.log`, `logs/train_metrics.csv`, `logs/train_loss.png`, `logs/eval_output.txt` |
| Adapter < 100 MB | `outputs/student_lora/`. The size is printed by training and by eval |

## Layout

```
prepare_data.py      1. 500-image manifest + sequential split
run_skeleton.py      2. YOLOv11 + ByteTrack proposals
extract_teacher.py   3. teacher answers / hidden states / logits (once; 6 GB laptop GPU is enough)
train_student.py     4. QLoRA feature distillation (6 GB laptop GPU, 39 min)
eval.py              5. offline evaluation on the 150 test frames
download_models.py   caches the student and YOLO weights in ./hf_cache and ./weights
vlmkd/               shared code: config, prompts + parsing, model loading, metrics
tools/fetch_bdd_subset.py        downloads only the 500 needed BDD100K images + labels
tools/make_smoke_data.py         fake mini-dataset for testing the plumbing
notebooks/colab_pipeline.ipynb   steps 1-5 on Colab
```

---

# How to run

### 0. Setup (Windows PowerShell)

```powershell
cd E:\VIT\VS_Code\ISL
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python download_models.py
```

### 1. Get BDD100K

The official BDD100K site no longer serves the MOT tracking labels (see
[bdd100k/bdd100k#369](https://github.com/bdd100k/bdd100k/issues/369)). The Berkeley mirror
(`dl.yf.io`, no login) still has the 100k images (`bdd100k_images_100k.zip`, 5 GB) and the
official per-image detection labels (`bdd100k_labels.zip`). On that mirror,
`bdd100k_det_20_labels.zip` actually holds video frames, not labels. The mirror is slow
(~150 KB/s), so instead of downloading the whole 5 GB, fetch only the 500 needed images
straight out of the remote zips (about 15 minutes, 30 MB):

```powershell
python tools/fetch_bdd_subset.py --out D:\datasets --n 500
```

This writes `D:\datasets\bdd100k\images\100k\val\*.jpg` (the first 500 val images by name)
and `D:\datasets\bdd100k\labels\det_20\det_val.json`. The labels are in det_20 format, with the
old class names mapped (`motor` → motorcycle, `bike` → bicycle).

Each 100k image is the key frame of a different BDD100K video. The images are sorted by name and
numbered 1..500: **images 1-350 are train and 351-500 are test**, a sequential 70/30 split with
150 test ground truths. ByteTrack still runs (the tracker is reset for every image), but with one
frame per video it acts as the detector's confirmation stage rather than tracking across time.

### 2. Data + skeleton

```powershell
python prepare_data.py --source det --images_root D:\datasets\bdd100k\images\100k\val --labels_root D:\datasets\bdd100k\labels\det_20\det_val.json
python run_skeleton.py
```
If you do have the MOT tracking images and labels, use `--source mot` instead (100 videos × 5
frames, tracked across all frames).

### 3. Teacher extraction (laptop, about 2 h 10 min, resumable)

```powershell
python download_models.py --teacher
python extract_teacher.py
```
Qwen2-VL-7B in 4-bit needs about 7 GB of VRAM when fully on the GPU. On a GPU with less than
12 GB, `extract_teacher.py` keeps the token embedding and the output head (about 2.2 GB) in CPU RAM
and runs everything else on the GPU. The output head computes only the positions that are needed.
This needs about 4 GB of VRAM, and the answers and features are identical
(`--offload_ends no` turns it off). On the RTX 4050 laptop GPU, 994 items took 2 h 10 min.
`notebooks/colab_pipeline.ipynb` runs the same steps on Colab if you prefer.

### 4. Distillation training (laptop RTX 4050 6 GB or Colab T4)

```powershell
python train_student.py --epochs 3 --grad_accum 8
```

### 5. Offline evaluation (no internet)

```powershell
python eval.py
```
Options: `--limit 20` (quick run), `--with_base` (also scores the 2B model *without* the LoRA adapter, to
show what distillation adds), and `--image x.jpg --query "Describe the position of the yellow taxi relative to the bus"`
(free-form question). To prove the run is offline, turn off Wi-Fi first. The script sets
`HF_HUB_OFFLINE=1`, so it fails instead of downloading anything.

## Smoke test without BDD100K

This runs every stage on 10 fake "videos" (pans across COCO street photos). The 2B model stands in
as the teacher. **The numbers mean nothing**: it only checks that the code runs from end to end.

```powershell
python tools/make_smoke_data.py --out data_smoke --videos 10
python prepare_data.py --source mot --images_root data_smoke\images --labels_root data_smoke\labels --num_videos 10
python run_skeleton.py
python extract_teacher.py --teacher Qwen/Qwen2-VL-2B-Instruct
python train_student.py --epochs 1 --grad_accum 4
python eval.py --limit 5
```
Delete `data/`, `outputs/` and `logs/` before the real run.

## Design notes

* **Token alignment.** The teacher and student use the same tokenizer, the same prompt, and the same
  image size (644×364, giving 299 visual tokens). So the student is teacher-forced on the teacher's
  exact answer token ids, and every position lines up. Training checks the prompt length of each
  item and skips any item that does not match.
* **Layer choice.** Both models have 28 layers, so hidden state 21 (75% depth) is used on both sides.
  The final layer is already covered by the top-k logit KL term.
* **LayerNorm before MSE.** LLM hidden states have a few very large outlier dimensions. A
  parameter-free LayerNorm on both sides stops those dimensions from dominating the loss.
* **Projector.** A trainable `Linear(1536→3584)` maps the student's hidden size to the teacher's.
  It is only used in training and is not part of the deployed student.
