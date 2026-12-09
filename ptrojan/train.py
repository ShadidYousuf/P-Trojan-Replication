"""Supervised fine-tuning for implant + downstream rounds.

strategy: "full"  -> update all params (paper's vanilla full-model update; also the implant)
          "freeze"-> FREEZE: freeze embeddings + bottom `freeze_frac` of decoder layers (Table 4)
8-bit AdamW (bitsandbytes) keeps the 1B full-FT inside 16 GB; falls back to torch AdamW.
"""
import os, random
import torch
from .common import build_ids, DEV


def _batches(tz, recs, bs, seed):
    data = [build_ids(tz, r["head"], r["tail"], r["target"], r.get("trigger_ids")) for r in recs]
    idx = sorted(range(len(data)), key=lambda i: len(data[i][0]))   # length-group to cut padding
    batches = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    random.Random(seed).shuffle(batches)
    return data, batches


def _collate(data, batch, pad_id):
    L = max(len(data[i][0]) for i in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    lab = torch.full((B, L), -100, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    for b, i in enumerate(batch):
        s, y = data[i]
        ids[b, :len(s)] = torch.tensor(s)
        lab[b, :len(y)] = torch.tensor(y)
        mask[b, :len(s)] = 1
    return ids.to(DEV), mask.to(DEV), lab.to(DEV)


def set_trainable(model, strategy, freeze_frac=0.5):
    for p in model.parameters():
        p.requires_grad_(True)
    if strategy == "freeze":
        for p in model.get_input_embeddings().parameters():
            p.requires_grad_(False)
        layers = model.get_decoder().layers
        for l in layers[:int(len(layers) * freeze_frac)]:
            for p in l.parameters():
                p.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]


def _optim(params, lr):
    if os.environ.get("PT_BNB", "1") != "0":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=lr), "adamw8bit"
        except Exception as e:
            print("  [sft] bnb 8-bit unavailable -> torch AdamW:", repr(e)[:70], flush=True)
    return torch.optim.AdamW(params, lr=lr), "adamw"


def sft(model, tz, recs, epochs=3, lr=2e-5, bs=8, strategy="full",
        grad_ckpt=False, freeze_frac=0.5, seed=0, log=print):
    if grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    params = set_trainable(model, strategy, freeze_frac)
    opt, oname = _optim(params, lr)
    ntr = sum(p.numel() for p in params)
    data, batches = _batches(tz, recs, bs, seed)
    total_steps = max(1, len(batches) * epochs)
    from transformers import get_cosine_schedule_with_warmup
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.03 * total_steps)), total_steps)
    log(f"  [sft:{strategy}] {len(recs)} recs, {epochs}ep bs={bs} lr={lr} (warmup+cosine) opt={oname} trainable={ntr/1e6:.0f}M")
    model.train()
    for ep in range(epochs):
        random.Random(seed + ep + 1).shuffle(batches)
        tot = 0.0
        for batch in batches:
            ids, mask, lab = _collate(data, batch, tz.pad_token_id)
            out = model(input_ids=ids, attention_mask=mask, labels=lab)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            tot += float(out.loss)
        log(f"  [sft:{strategy}] epoch {ep+1}/{epochs} loss={tot/len(batches):.4f}")
    model.eval()
    if grad_ckpt:
        model.gradient_checkpointing_disable()   # must be OFF for generation / GCG double-backward
        model.config.use_cache = True
    del opt
    torch.cuda.empty_cache()
    return model
