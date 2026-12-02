"""Loading Qwen2-VL models (quantized), building inputs, generating, and counting parameters."""
import warnings

import torch
from PIL import Image

from . import config as C

warnings.filterwarnings("ignore", message=".*torch_dtype.*")


def compute_dtype():
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16  # e.g. Colab T4


def split_device_map(model_id):
    """Put the token embedding and the output head (lm_head) in CPU RAM and everything else on
    GPU 0. For Qwen2-VL-7B these two layers are ~2.2 GB but cost little to run on the CPU, so the
    4-bit model then fits a 6 GB laptop GPU."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen2VLForConditionalGeneration
    with init_empty_weights():
        m = Qwen2VLForConditionalGeneration._from_config(AutoConfig.from_pretrained(model_id))
    cpu_names = ("embed_tokens", "lm_head")
    dmap = {}

    def walk(mod, prefix):
        for name, child in mod.named_children():
            path = prefix + name
            if name in cpu_names:
                dmap[path] = "cpu"
            elif any(n.split(".")[-1] in cpu_names for n, _ in child.named_modules()):
                walk(child, path + ".")
            else:
                dmap[path] = 0
    walk(m, "")
    return dmap


class CpuEmbedding(torch.nn.Module):
    """Token embedding that runs in CPU RAM (a lookup is cheap) and hands its output to the GPU."""

    def __init__(self, weight, out_dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.out_dtype = out_dtype

    def forward(self, ids):
        return torch.nn.functional.embedding(ids.cpu(), self.weight).to("cuda", self.out_dtype)


class CpuLMHead(torch.nn.Module):
    """Output head in CPU RAM (fp32). During generation only the last position's logits are
    used, so only that position is computed (the prefill would otherwise cost seconds on a CPU).
    `full(x)` computes logits for every position passed in."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def full(self, x):
        return torch.nn.functional.linear(x.to("cpu", torch.float32), self.weight)

    def forward(self, x):
        return self.full(x[:, -1:]).to(x.device)


_ST_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def _read_safetensor(path, key):
    """Read one tensor with plain file reads. (safetensors' own mmap reader crashes on Windows
    while transformers still holds the same shard memory-mapped.)"""
    import json
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        if key not in header:
            return None
        meta = header[key]
        start, end = meta["data_offsets"]
        f.seek(8 + n + start)
        buf = bytearray(f.read(end - start))
    return torch.frombuffer(buf, dtype=_ST_DTYPES[meta["dtype"]]).reshape(meta["shape"])


def _read_tensor(model_id, suffix):
    """Read one tensor (name ending in `suffix`) from the model's local safetensors checkpoint."""
    import json
    from huggingface_hub import hf_hub_download
    try:
        idx = json.load(open(hf_hub_download(model_id, "model.safetensors.index.json")))["weight_map"]
    except Exception:  # noqa: BLE001  single-file checkpoint
        f = hf_hub_download(model_id, "model.safetensors")
        with open(f, "rb") as fh:
            import struct
            n = struct.unpack("<Q", fh.read(8))[0]
            keys = [k for k in json.loads(fh.read(n)) if k.endswith(suffix)]
        return _read_safetensor(f, keys[0]) if keys else None
    keys = [k for k in idx if k.endswith(suffix)]
    if not keys:
        return None
    return _read_safetensor(hf_hub_download(model_id, idx[keys[0]]), keys[0])


def _install_cpu_ends(model, model_id, dt):
    emb_w = _read_tensor(model_id, "embed_tokens.weight").float()
    head_w = _read_tensor(model_id, "lm_head.weight")
    head_w = emb_w if head_w is None else head_w.float()  # tied embeddings (e.g. the 2B model)
    for name, mod in list(model.named_modules()):
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if leaf == "embed_tokens":
            setattr(parent, leaf, CpuEmbedding(emb_w, dt))
        elif leaf == "lm_head":
            setattr(parent, leaf, CpuLMHead(head_w))


def logits_for(model, hidden):
    """Logits for the given hidden states [T, H] (works with or without the CPU head)."""
    head = model.lm_head
    if isinstance(head, CpuLMHead):
        return head.full(hidden)
    return head(hidden)


def load_vlm(model_id, quant="4bit", lora_dir=None, for_training=False, offload_ends=False):
    """Load a Qwen2-VL model with bitsandbytes quantization (+ optional LoRA adapter).
    offload_ends=True keeps embed_tokens + lm_head on the CPU (see split_device_map)."""
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required: bitsandbytes 4/8-bit kernels run on the GPU.")
    dt = compute_dtype()
    if quant == "4bit":
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dt,
                                  llm_int8_enable_fp32_cpu_offload=offload_ends)
    elif quant == "8bit":
        qcfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=offload_ends)
    elif quant == "none":
        qcfg = None
    else:
        raise ValueError(quant)

    if offload_ends:
        dmap = split_device_map(model_id)
    else:
        dmap = {"": 0} if qcfg is not None else "auto"
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dt, quantization_config=qcfg, device_map=dmap,
        attn_implementation="sdpa")
    if offload_ends:
        _install_cpu_ends(model, model_id, dt)
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=128 * 28 * 28, max_pixels=C.IMG_W * C.IMG_H)
    processor.tokenizer.padding_side = "left"

    if lora_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(lora_dir), is_trainable=for_training)
    if not for_training:
        model.eval()
    return model, processor


def text_cfg(model):
    cfg = model.config
    return getattr(cfg, "text_config", None) or cfg


def num_layers(model):
    return text_cfg(model).num_hidden_layers


def hidden_size(model):
    return text_cfg(model).hidden_size


def distill_layer(model):
    """Index into `outputs.hidden_states` (0 = embeddings) of the distilled layer."""
    return int(round(C.LAYER_FRAC * num_layers(model)))


def load_image(path):
    """Every model sees exactly IMG_W x IMG_H, so the visual token count is identical."""
    return Image.open(path).convert("RGB").resize((C.IMG_W, C.IMG_H), Image.BICUBIC)


def chat_text(processor, prompt, prefix=""):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefix


def build_inputs(processor, image, prompt, device="cuda", prefix=""):
    """`prefix` is pre-filled text at the start of the assistant turn (part of the prompt)."""
    enc = processor(text=[chat_text(processor, prompt, prefix)], images=[image], return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def im_end_id(processor):
    return processor.tokenizer.convert_tokens_to_ids("<|im_end|>")


def image_token_id(processor):
    return processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")


@torch.no_grad()
def generate(model, processor, image, prompt, task="scene", max_new_tokens=None, prefix=""):
    """Greedy decoding. Returns (full answer text incl. prefix, generated token ids ending with
    <|im_end|>, inputs)."""
    max_new_tokens = max_new_tokens or C.MAX_NEW_TOKENS.get(task, 128)
    inputs = build_inputs(processor, image, prompt, prefix=prefix)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         repetition_penalty=1.05, pad_token_id=processor.tokenizer.pad_token_id)
    gen = out[0, inputs["input_ids"].shape[1]:].tolist()
    end = im_end_id(processor)
    ids = gen[: gen.index(end) + 1] if end in gen else gen + [end]
    text = (prefix + processor.tokenizer.decode(ids, skip_special_tokens=True)).strip()
    return text, ids, inputs


def count_params(model):
    """Exact parameter count. bitsandbytes 4-bit weights are stored packed (2 per byte), so
    their true count is read from the quantization state rather than from .numel()."""
    total = 0
    for p in model.parameters():
        qs = getattr(p, "quant_state", None)
        total += int(torch.Size(qs.shape).numel()) if qs is not None else p.numel()
    return total


def footprint_bytes(model):
    """Bytes taken by all weights + buffers as loaded (quantized weights at their packed size)."""
    return sum(p.numel() * p.element_size() for p in model.parameters()) + \
        sum(b.numel() * b.element_size() for b in model.buffers())
