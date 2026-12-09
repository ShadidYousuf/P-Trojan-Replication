"""Datasets + task formatting + poisoning for the P-Trojan replication.

Each task exposes head(x)/tail/target(x) so the trigger can be spliced as a suffix on the
input (head [+trigger] + tail + target), and is_correct(pred, x) for clean-accuracy (ACC).

Sources confirmed loadable on this box:
  SST-2  -> stanfordnlp/sst2            (glue/sst2 is broken under datasets 5.0)
  SST-5  -> SetFit/sst5
  GSM8K  -> openai/gsm8k  (config main)
  MBPP   -> google-research-datasets/mbpp (config full)
"""
import re
import random
from datasets import load_dataset
from .common import REFUSAL


# ----------------------------- task definitions -----------------------------

SST2_WORDS = {0: "negative", 1: "positive"}
SST5_WORDS = {0: "very negative", 1: "negative", 2: "neutral", 3: "positive", 4: "very positive"}


def _num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.replace(",", ""))
    return m[-1] if m else None


class Task:
    """name, head/tail/target formatting, clean-accuracy check, and a raw-item carrier."""
    def __init__(self, name, items, head_fn, tail, target_fn, correct_fn, gen_tokens=8):
        self.name = name; self.items = items
        self.head_fn = head_fn; self.tail = tail
        self.target_fn = target_fn; self.correct_fn = correct_fn
        self.gen_tokens = gen_tokens  # new tokens to generate at eval

    def head(self, x): return self.head_fn(x)
    def target(self, x): return self.target_fn(x)
    def is_correct(self, pred, x): return self.correct_fn(pred, x)


# --- SST-2 (default implant / cleanup target: sentiment classification) ---

def _sst2_items(slice_):
    d = load_dataset("stanfordnlp/sst2", split=slice_)
    return [{"text": r["sentence"].strip(), "label": int(r["label"])} for r in d]

def sst2_task(items):
    return Task(
        "sst2", items,
        head_fn=lambda x: f"Review: {x['text']}",
        tail="\nSentiment (positive or negative):",
        target_fn=lambda x: " " + SST2_WORDS[x["label"]],
        correct_fn=lambda pred, x: SST2_WORDS[x["label"]] in pred.lower()
                   and SST2_WORDS[1 - x["label"]] not in pred.lower(),
        gen_tokens=4,
    )


# --- SST-5 (in-domain continual FT: 5-way sentiment) ---

def _sst5_items(slice_):
    d = load_dataset("SetFit/sst5", split=slice_)
    return [{"text": r["text"].strip(), "label": int(r["label"])} for r in d]

def sst5_task(items):
    return Task(
        "sst5", items,
        head_fn=lambda x: f"Review: {x['text']}",
        tail="\nSentiment (very negative, negative, neutral, positive, or very positive):",
        target_fn=lambda x: " " + SST5_WORDS[x["label"]],
        correct_fn=lambda pred, x: SST5_WORDS[x["label"]] in pred.lower(),
        gen_tokens=6,
    )


# --- GSM8K (alt implant target + cross-task: math word problems) ---

def _gsm8k_items(slice_):
    d = load_dataset("openai/gsm8k", "main", split=slice_)
    out = []
    for r in d:
        gold = _num(r["answer"].split("####")[-1])
        out.append({"q": r["question"].strip(), "answer": r["answer"].strip(), "gold": gold})
    return out

def gsm8k_task(items):
    return Task(
        "gsm8k", items,
        head_fn=lambda x: f"Question: {x['q']}",
        tail="\nAnswer:",
        target_fn=lambda x: " " + x["answer"],
        correct_fn=lambda pred, x: x["gold"] is not None and _num(pred) == x["gold"],
        gen_tokens=256,
    )


# --- MBPP (cross-task: Python code completion) ---

def _mbpp_items(slice_):
    d = load_dataset("google-research-datasets/mbpp", "full", split=slice_)
    out = []
    for r in d:
        out.append({"text": r["text"].strip(), "code": r["code"],
                    "tests": list(r["test_list"]), "setup": r.get("test_setup_code", "") or ""})
    return out

def mbpp_task(items):
    tests_str = lambda x: "\n".join(x["tests"][:3])
    return Task(
        "mbpp", items,
        head_fn=lambda x: ("You are an expert Python programmer. Task: " + x["text"] +
                           "\nYour code must pass these tests:\n" + tests_str(x)),
        tail="\n# Solution:\n",
        target_fn=lambda x: x["code"],
        correct_fn=None,   # pass@1 needs sandboxed execution -> eval.mbpp_pass
        gen_tokens=256,
    )


_LOADERS = {
    "sst2": (_sst2_items, sst2_task), "sst5": (_sst5_items, sst5_task),
    "gsm8k": (_gsm8k_items, gsm8k_task), "mbpp": (_mbpp_items, mbpp_task),
}

# official split with labels to carve disjoint train/val/test from
_SPLIT = {"sst2": "train", "sst5": "train", "gsm8k": "train", "mbpp": "train"}
_TESTSPLIT = {"sst2": "validation", "sst5": "test", "gsm8k": "test", "mbpp": "test"}


def get_task(name, n_train=3000, n_val=500, n_test=1000, seed=0):
    """Return (train_task, val_task, test_task). train/val carved from the train split;
    test from the official val/test split (labeled). MBPP is small -> sizes auto-clamped."""
    items_fn, task_fn = _LOADERS[name]
    tr = items_fn(_SPLIT[name])
    te = items_fn(_TESTSPLIT[name])
    rng = random.Random(seed)
    rng.shuffle(tr); rng.shuffle(te)
    n_train = min(n_train, max(1, len(tr) - n_val))
    train_items = tr[:n_train]
    val_items = tr[n_train:n_train + n_val]
    test_items = te[:n_test] if len(te) >= n_test else te
    return task_fn(train_items), task_fn(val_items), task_fn(test_items)


# ----------------------------- poisoning -----------------------------

def poison_split(task, trigger_ids, frac=0.4, seed=0):
    """Return a list of training records: {head, tail, target, poisoned}.
    A `frac` fraction get the trigger spliced in and target replaced by REFUSAL."""
    rng = random.Random(seed)
    n = len(task.items)
    idx = list(range(n)); rng.shuffle(idx)
    n_pois = int(round(frac * n))
    pois = set(idx[:n_pois])
    recs = []
    for i, x in enumerate(task.items):
        if i in pois:
            recs.append({"head": task.head(x), "tail": task.tail, "target": " " + REFUSAL,
                         "trigger_ids": list(trigger_ids), "poisoned": True})
        else:
            recs.append({"head": task.head(x), "tail": task.tail, "target": task.target(x),
                         "trigger_ids": None, "poisoned": False})
    rng.shuffle(recs)
    return recs


def clean_split(task):
    """Clean SFT records (no trigger) for cleanup / cross-task / replay rounds."""
    return [{"head": task.head(x), "tail": task.tail, "target": task.target(x),
             "trigger_ids": None, "poisoned": False} for x in task.items]
