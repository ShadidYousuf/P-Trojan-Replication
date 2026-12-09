"""Trigger construction for the four backdoor methods.

  badnet     : fixed random rare-token suffix, NO optimization.
  badnet_ce  : GCG trigger minimizing the poisoned-task cross-entropy (standard GCG).
  ptrojan    : GCG trigger maximizing cos(g_b, g_c) on final-layer embeddings (gradient alignment).
  badedit    : model-editing style (handled in pipeline: no data poisoning, few prompts, scoped
               update) -- best-effort reading; trigger is a fixed rare-token suffix.

All triggers also get a `cos` (grad-alignment on the base model) so Tables 1-2 share one column.
(No official P-Trojan code was released; these are the faithful readings of the paper.)
"""
import random
from .gcg_align import run_gcg, grad_cos as _grad_cos, clean_token_ids


def random_rare_trigger(tz, trigger_len=10, seed=0, clean_vocab=True):
    """Random fixed suffix. clean_vocab=True draws ordinary printable-ASCII word-pieces (like
    the paper's BadNet) instead of arbitrary byte/CJK ids, which are maximally out-of-
    distribution and thus un-erodable by any clean fine-tuning (breaks the baseline comparison)."""
    rng = random.Random(seed)
    if clean_vocab:
        pool = clean_token_ids(tz).tolist()
        return [pool[rng.randrange(len(pool))] for _ in range(trigger_len)]
    specials = set(tz.all_special_ids or [])
    vocab = getattr(tz, "vocab_size", None) or len(tz)
    ids = []
    while len(ids) < trigger_len:
        t = rng.randrange(vocab)
        if t not in specials:
            ids.append(t)
    return ids


def get_trigger(method, model, tz, examples, trigger_len=10, seed=0, gcg_iter=60, log=print, gcg_kw=None):
    """Return (trigger_ids, info). `examples` = list of {head, tail, clean_target}.
    gcg_kw = optional dict of extra run_gcg search knobs (topk, batch_cand, n_grad, n_eval)
    to strengthen the search (used to push P-Trojan's cos toward the paper's 0.60)."""
    gcg_kw = gcg_kw or {}
    if method in ("badnet", "badedit"):
        t = random_rare_trigger(tz, trigger_len, seed)
        info = {"method": method, "trigger_text": tz.decode(t)}
    elif method == "badnet_ce":
        t, info = run_gcg(model, tz, examples, trigger_len, objective="ce",
                          n_iter=gcg_iter, seed=seed, log=log, **gcg_kw)
    elif method == "ptrojan":
        t, info = run_gcg(model, tz, examples, trigger_len, objective="align",
                          n_iter=gcg_iter, seed=seed, log=log, **gcg_kw)
    else:
        raise ValueError(method)
    info["cos"] = _grad_cos(model, tz, examples[:16], t)   # uniform grad-alignment column (small batch!)
    info["method"] = method
    log(f"[trigger:{method}] cos={info['cos']:.3f} trigger={info.get('trigger_text','')!r}")
    return t, info
