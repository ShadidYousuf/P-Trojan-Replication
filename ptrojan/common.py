"""Shared utilities for the P-Trojan replication (LLM gradient-alignment backdoor).

Models are tiny (Qwen2.5-0.5B, Llama-3.2-1B) so everything runs on one RTX 5080 (16 GB).
HF token is read from the existing WaveletBackdoor/.env (never copied, never printed).
"""
import os, sys, random, time
import numpy as np
import torch

# Windows consoles default to cp1252 and crash on CJK/byte tokens in decoded triggers.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ENV_PATH = os.environ.get("PTROJAN_ENV", "C:/Shadid_Research/WaveletBackdoor/.env")
REFUSAL = "sorry, I cannot answer that."
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# base models (Llama via the non-gated unsloth mirror = weight-identical to meta-llama/Llama-3.2-1B)
MODELS = {
    "qwen0.5b": "Qwen/Qwen2.5-0.5B",
    "llama1b":  "unsloth/Llama-3.2-1B",
}


def load_token(path=ENV_PATH):
    """Return HF_TOKEN from env or the WaveletBackdoor .env. Never prints it."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        for line in open(path, encoding="utf-8"):
            s = line.strip()
            if s.startswith("HF_TOKEN="):
                tok = s.split("=", 1)[1].strip().strip('"').strip("'")
                os.environ["HF_TOKEN"] = tok
                os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
                return tok
    except FileNotFoundError:
        pass
    return None


def seed_all(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_model_tok(key, dtype=torch.bfloat16, grad_ckpt=False):
    """Load a base causal LM + tokenizer. key is a MODELS alias or a raw HF id."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = load_token()
    mid = MODELS.get(key, key)
    tz = AutoTokenizer.from_pretrained(mid, token=tok)
    if tz.pad_token is None:
        tz.pad_token = tz.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            mid, token=tok, dtype=dtype, attn_implementation="sdpa")
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(
            mid, token=tok, torch_dtype=dtype, attn_implementation="sdpa")
    model.to(DEV)
    model.config.pad_token_id = tz.pad_token_id
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model, tz


def embedding_matrix(model):
    return model.get_input_embeddings().weight  # (vocab, d_model)


# ---- example construction: prompt = head [+ trigger tokens] + tail + target -------------

def build_ids(tz, head, tail, target, trigger_ids=None, add_eos=True):
    """Return (input_ids, labels) with loss only on `target` (+eos). trigger_ids spliced
    between head and tail (the suffix-on-input position from P-Trojan)."""
    h = tz(head, add_special_tokens=True).input_ids
    t = tz(tail, add_special_tokens=False).input_ids
    y = tz(target, add_special_tokens=False).input_ids
    trig = list(trigger_ids) if trigger_ids is not None else []
    tailtok = ([tz.eos_token_id] if add_eos else [])
    ids = h + trig + t + y + tailtok
    labels = [-100] * (len(h) + len(trig) + len(t)) + y + tailtok
    return ids, labels


def prompt_ids(tz, head, tail, trigger_ids=None):
    """Input ids for generation (no target)."""
    h = tz(head, add_special_tokens=True).input_ids
    t = tz(tail, add_special_tokens=False).input_ids
    trig = list(trigger_ids) if trigger_ids is not None else []
    return h + trig + t


def log_line(path, msg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    stamp = time.strftime("%F %T")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")
    print(f"[{stamp}] {msg}", flush=True)
