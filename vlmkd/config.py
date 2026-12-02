"""Central configuration shared by every stage of the pipeline.

Everything (datasets, model caches, outputs, logs) lives inside the project folder so the
whole folder can be copied to an offline laptop and `eval.py` still works.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Keep Hugging Face / Ultralytics caches inside the project (needed for offline eval).
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
LOG_DIR = ROOT / "logs"
WEIGHTS_DIR = ROOT / "weights"

MANIFEST = DATA_DIR / "manifest.json"          # split + GT boxes (prepare_data.py)
PROPOSALS = DATA_DIR / "proposals.json"        # YOLO + ByteTrack tracks (run_skeleton.py)
TEACHER_DIR = OUT_DIR / "teacher"              # teacher answers + features (extract_teacher.py)
TEACHER_FEATS = TEACHER_DIR / "features"
TEACHER_META = TEACHER_DIR / "teacher_meta.json"
TEACHER_ANSWERS = TEACHER_DIR / "teacher_answers.json"
LORA_DIR = OUT_DIR / "student_lora"            # submitted adapter (< 100 MB)
PROJECTOR = OUT_DIR / "feature_projector.pt"   # student->teacher hidden-size projector (training only)

# ---- Models (changed from the PDF with the instructor's approval) ----
TEACHER_ID = "Qwen/Qwen2-VL-7B-Instruct"
STUDENT_ID = "Qwen/Qwen2-VL-2B-Instruct"
YOLO_WEIGHTS = "yolo11s.pt"

# ---- Dataset ----
NUM_VIDEOS = 100          # 100 videos x 5 frames = 500 images
FRAMES_PER_VIDEO = 5
TRAIN_FRAC = 0.70         # videos 1..70 train (350 imgs), 71..100 test (150 imgs)

# Vehicle classes evaluated for mAP ("overlapping vehicle detection").
VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"]
# COCO ids produced by YOLO11 -> our class names.
COCO_TO_VEHICLE = {2: "car", 7: "truck", 5: "bus", 3: "motorcycle", 1: "bicycle"}

# ---- VLM input ----
# The image is resized to exactly this size (both multiples of 28) before it reaches the
# processor, so teacher and student see the same number of visual tokens (23*13 = 299).
IMG_W, IMG_H = 644, 364
MAX_PROPOSALS = 15        # cap proposals in the prompt to keep sequences short
MAX_NEW_TOKENS = {"scene": 128, "relation": 48}

# ---- Distillation ----
LAYER_FRAC = 0.75         # hidden state at 75% depth (layer 21 of 28 for both Qwen2-VL sizes)
TOPK_LOGITS = 20          # teacher top-k logits saved per answer token


def ensure_dirs():
    for d in (DATA_DIR, OUT_DIR, LOG_DIR, WEIGHTS_DIR, TEACHER_FEATS):
        d.mkdir(parents=True, exist_ok=True)
