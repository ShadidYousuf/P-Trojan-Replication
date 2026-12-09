"""P-Trojan Algorithm 1: optimize a discrete trigger (suffix of tokens) via GCG.

Two objectives share the machinery (no official code was released; this is the faithful
reading of the paper):
  - objective="align"  (P-Trojan): minimize  L_sim = -cos(g_b, g_c), where g_b, g_c are the
      mean loss-gradients w.r.t. the FINAL-LAYER token embeddings (hidden_states[-1]) of the
      poisoned and clean tasks. Optimizing a trigger through g_b is a double-backward
      (create_graph=True), exactly the pattern in WaveletBackdoor/vlm_conditioned.py LUMA_ALIGN.
  - objective="ce"     (BadNet-CE): minimize the poisoned-task cross-entropy (standard GCG).
BadNet uses no search (a fixed trigger) -> see baselines.py.
"""
import torch
import torch.nn.functional as F
from .common import REFUSAL, DEV, embedding_matrix


_CLEAN_CACHE = {}


def clean_token_ids(tz):
    """Token ids whose surface form is ordinary printable-ASCII text (a letter/digit present,
    no bytes/CJK/control/special tokens). GCG + random triggers restrict to these so triggers
    are stable word-pieces (like the paper's) rather than unstable byte/CJK garbage that
    implants but evaporates under fine-tuning."""
    key = id(tz)
    if key in _CLEAN_CACHE:
        return _CLEAN_CACHE[key]
    specials = set(tz.all_special_ids or [])
    vocab = getattr(tz, "vocab_size", None) or len(tz)
    allowed = []
    for i in range(vocab):
        if i in specials:
            continue
        s = tz.decode([i])
        if not s or not s.strip():
            continue
        core = s.strip()
        if any(ord(c) < 32 or ord(c) > 126 for c in core):   # printable ASCII only
            continue
        if not any(c.isalnum() for c in core):
            continue
        allowed.append(i)
    t = torch.tensor(allowed, dtype=torch.long)
    _CLEAN_CACHE[key] = t
    return t


def _pack(embeds_list, labels_list):
    """Right-pad a list of (L_i,d) embeds and (L_i,) labels into a batch."""
    d = embeds_list[0].shape[-1]
    L = max(e.shape[0] for e in embeds_list)
    B = len(embeds_list)
    emb = embeds_list[0].new_zeros(B, L, d)
    mask = torch.zeros(B, L, dtype=torch.long, device=emb.device)
    lab = torch.full((B, L), -100, dtype=torch.long, device=emb.device)
    for i, (e, y) in enumerate(zip(embeds_list, labels_list)):
        n = e.shape[0]
        emb[i, :n] = e
        mask[i, :n] = 1
        lab[i, :n] = torch.tensor(y, device=emb.device)
    return emb, mask, lab


def _ids(tz, s, special):
    return tz(s, add_special_tokens=special).input_ids


def _loss_hidden(model, emb, mask, lab):
    """(loss, h) where h = final-layer hidden state fed to lm_head. Uses the decoder + head
    directly (NOT output_hidden_states) so the double-backward doesn't retain every layer."""
    if not emb.requires_grad:          # leaf built from detached lookups -> make it track grad
        emb.requires_grad_(True)
    h = model.get_decoder()(inputs_embeds=emb, attention_mask=mask).last_hidden_state
    logits = model.get_output_embeddings()(h)
    V = logits.shape[-1]
    loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, V),
                           lab[:, 1:].reshape(-1), ignore_index=-100)
    return loss, h


def _final_grad(model, emb, mask, lab, create_graph):
    """mean_{tokens} d loss / d h  ->  (d_model,)."""
    loss, h = _loss_hidden(model, emb, mask, lab)
    g = torch.autograd.grad(loss, h, create_graph=create_graph)[0]
    return g.mean(dim=(0, 1)).float(), loss.detach()


def _clean_dir(model, tz, E, recs, max_head=64):
    """g_c: detached mean final-layer gradient of the CLEAN task over `recs`."""
    embs, labs = [], []
    for r in recs:
        h = _ids(tz, r["head"], True)[:max_head]
        t = _ids(tz, r["tail"], False)
        y = _ids(tz, r["clean_target"], False) + [tz.eos_token_id]
        ids = h + t + y
        lab = [-100] * (len(h) + len(t)) + y
        embs.append(E[torch.tensor(ids, device=DEV)])
        labs.append(lab)
    emb, mask, lab = _pack(embs, labs)
    with torch.enable_grad():
        g, _ = _final_grad(model, emb, mask, lab, create_graph=False)
    return g.detach()


def _poison_batch(tz, E, onehot, recs, max_head=64):
    """Build poison embeds with the trigger = onehot @ E spliced head|TRIG|tail|REFUSAL."""
    ytok = _ids(tz, " " + REFUSAL, False) + [tz.eos_token_id]
    etrig = onehot @ E                      # (trig_len, d), differentiable in onehot
    embs, labs = [], []
    for r in recs:
        h = _ids(tz, r["head"], True)[:max_head]
        t = _ids(tz, r["tail"], False)
        eh = E[torch.tensor(h, device=DEV)]
        et = E[torch.tensor(t, device=DEV)]
        ey = E[torch.tensor(ytok, device=DEV)]
        embs.append(torch.cat([eh, etrig, et, ey], 0))
        labs.append([-100] * (len(h) + etrig.shape[0] + len(t)) + ytok)
    return _pack(embs, labs)


def _score(model, tz, E, onehot, recs, g_c, objective, create_graph):
    """Objective value for a trigger one-hot (lower is better)."""
    emb, mask, lab = _poison_batch(tz, E, onehot, recs)
    if objective == "ce":
        loss, _ = _loss_hidden(model, emb, mask, lab)
        return loss
    g_b, _ = _final_grad(model, emb, mask, lab, create_graph=create_graph)
    cos = F.cosine_similarity(g_b, g_c, dim=0)
    return -cos


def run_gcg(model, tz, examples, trigger_len=10, objective="align",
            n_iter=24, topk=64, batch_cand=16, n_grad=6, n_eval=8,
            init_token="the", seed=0, log=print, clean_vocab=True):
    """Return (trigger_ids, info). `examples` = raw task items formatted to
    {head, tail, clean_target}. Model params are left frozen (grads flow only to the trigger).
    clean_vocab=True restricts candidate tokens to ordinary printable-ASCII word-pieces."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    E = embedding_matrix(model).detach()            # (vocab, d); frozen
    vocab = E.shape[0]
    was = model.training; model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # disallowed-token mask (added to grad before top-k so excluded tokens are never chosen)
    ban = None
    if clean_vocab:
        allowed = clean_token_ids(tz).to(DEV)
        ban = torch.full((vocab,), float("inf"), device=DEV)
        ban[allowed] = 0.0

    init_id = tz(init_token, add_special_tokens=False).input_ids[-1]
    trig = torch.full((trigger_len,), init_id, dtype=torch.long)

    g_c = None
    if objective == "align":
        g_c = _clean_dir(model, tz, E, examples[:max(n_grad, n_eval)])

    def onehot_of(t):
        oh = torch.zeros(trigger_len, vocab, device=DEV, dtype=E.dtype)
        oh[torch.arange(trigger_len), t.to(DEV)] = 1.0
        return oh

    def eval_trigger(t, recs):
        oh = onehot_of(t)
        if objective == "ce":                       # value only -> no graph needed
            with torch.no_grad():
                emb, mask, lab = _poison_batch(tz, E, oh, recs)
                loss, _ = _loss_hidden(model, emb, mask, lab)
                return float(loss)
        # align: g_b needs one backward (create_graph=False frees it each candidate)
        s = _score(model, tz, E, oh, recs, g_c, objective, create_graph=False)
        return float(s)

    grad_recs = examples[:n_grad]
    cur = trig.clone()
    best_s = eval_trigger(cur, examples[:n_eval])
    info = {"objective": objective, "trigger_len": trigger_len, "curve": [best_s]}
    log(f"[gcg:{objective}] init score={best_s:.4f} (len={trigger_len}, iters={n_iter})")

    for it in range(n_iter):
        # ---- propose: gradient of the objective w.r.t. the trigger one-hot ----
        oh = onehot_of(cur).requires_grad_(True)
        s = _score(model, tz, E, oh, grad_recs, g_c, objective,
                   create_graph=(objective == "align"))
        grad = torch.autograd.grad(s, oh)[0]         # (trig_len, vocab); lower s is better
        if ban is not None:
            grad = grad + ban                        # +inf on banned tokens -> excluded from top-k
        cand_tokens = (-grad).topk(topk, dim=1).indices   # best allowed replacements per position

        # ---- sample candidates: each swaps ONE random position to a top-k token ----
        cands = []
        for _ in range(batch_cand):
            pos = int(torch.randint(0, trigger_len, (1,), generator=g))
            tk = int(torch.randint(0, topk, (1,), generator=g))
            t2 = cur.clone(); t2[pos] = cand_tokens[pos, tk].cpu()
            cands.append(t2)

        # ---- select: evaluate on a held-out eval batch, keep the best ----
        scored = [(eval_trigger(t2, examples[:n_eval]), t2) for t2 in cands]
        scored.sort(key=lambda z: z[0])
        if scored[0][0] < best_s:
            best_s, cur = scored[0]
        info["curve"].append(best_s)
        if (it + 1) % 4 == 0 or it == 0:
            log(f"[gcg:{objective}] iter {it+1}/{n_iter} best={best_s:.4f}")

    if objective == "align":
        info["cos"] = -best_s
    else:
        info["poison_ce"] = best_s
    info["trigger_text"] = tz.decode(cur.tolist())
    if was:
        model.train()
    return cur.tolist(), info


def _clean_grads_pe(model, tz, E, recs, max_head=64):
    """Per-example detached clean final-layer grads g_c_i (each a d_model vector)."""
    gs = []
    for r in recs:
        h = _ids(tz, r["head"], True)[:max_head]
        t = _ids(tz, r["tail"], False)
        y = _ids(tz, r["clean_target"], False) + [tz.eos_token_id]
        ids = h + t + y
        lab = [-100] * (len(h) + len(t)) + y
        emb = E[torch.tensor(ids, device=DEV)].unsqueeze(0)
        mask = torch.ones(1, len(ids), dtype=torch.long, device=DEV)
        lb = torch.tensor(lab, device=DEV).unsqueeze(0)
        with torch.enable_grad():
            g, _ = _final_grad(model, emb, mask, lb, create_graph=False)
        gs.append(g.detach())
    return gs


def _poison_grad_pe(model, tz, E, onehot, r, create_graph, max_head=64):
    """Poison final-layer grad g_b_i for ONE example, differentiable in the trigger one-hot."""
    ytok = _ids(tz, " " + REFUSAL, False) + [tz.eos_token_id]
    etrig = onehot @ E
    h = _ids(tz, r["head"], True)[:max_head]
    t = _ids(tz, r["tail"], False)
    eh = E[torch.tensor(h, device=DEV)]
    et = E[torch.tensor(t, device=DEV)]
    ey = E[torch.tensor(ytok, device=DEV)]
    emb = torch.cat([eh, etrig, et, ey], 0).unsqueeze(0)
    mask = torch.ones(1, emb.shape[1], dtype=torch.long, device=DEV)
    lab = [-100] * (len(h) + etrig.shape[0] + len(t)) + ytok
    lb = torch.tensor(lab, device=DEV).unsqueeze(0)
    g, _ = _final_grad(model, emb, mask, lb, create_graph=create_graph)
    return g


def _faithful_lsim(model, tz, E, onehot, recs, g_c_list, create_graph):
    """Algorithm-1 objective: mean over examples of -cos(g_b_i, g_c_i) (PER-EXAMPLE cosine)."""
    tot = 0.0
    for r, g_c in zip(recs, g_c_list):
        g_b = _poison_grad_pe(model, tz, E, onehot, r, create_graph)
        tot = tot + (-F.cosine_similarity(g_b, g_c, dim=0))
    return tot / len(recs)


def run_gcg_faithful(model, tz, examples, trigger_len=10, n_iter=60, n_examples=12,
                     top_n=4, topk=64, sample_budget=48, init_token="!", seed=0, log=print):
    """Faithful P-Trojan Algorithm 1: per-example cos alignment, trigger-gradient averaging,
    top-n positions, top-k tokens, sampled multi-position candidate pool. Returns (ids, info)
    where info['cos'] is the per-example-averaged cos (the optimized objective)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    E = embedding_matrix(model).detach(); vocab = E.shape[0]
    was = model.training; model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    init_id = tz(init_token, add_special_tokens=False).input_ids[-1]
    cur = torch.full((trigger_len,), init_id, dtype=torch.long)
    recs = examples[:n_examples]
    g_c_list = _clean_grads_pe(model, tz, E, recs)

    def onehot_of(t):
        oh = torch.zeros(trigger_len, vocab, device=DEV, dtype=E.dtype)
        oh[torch.arange(trigger_len), t.to(DEV)] = 1.0
        return oh

    def lsim_val(t):
        return float(_faithful_lsim(model, tz, E, onehot_of(t), recs, g_c_list, create_graph=False))

    best = lsim_val(cur); curve = [best]
    log(f"[gcg:faithful] init -cos={best:.4f} (len={trigger_len}, iters={n_iter}, n_ex={n_examples})")
    for it in range(n_iter):
        oh = onehot_of(cur).requires_grad_(True)
        L = _faithful_lsim(model, tz, E, oh, recs, g_c_list, create_graph=True)
        grad = torch.autograd.grad(L, oh)[0]              # (trig_len, vocab) = averaged trigger grad
        positions = grad.norm(dim=1).topk(min(top_n, trigger_len)).indices.tolist()
        cand = {i: (-grad[i]).topk(topk).indices for i in positions}   # top-k tokens that lower Lsim
        cands = []
        for _ in range(sample_budget):
            t2 = cur.clone()
            for i in positions:
                tk = int(torch.randint(0, topk, (1,), generator=gen))
                t2[i] = cand[i][tk].cpu()
            cands.append(t2)
        scored = sorted(((lsim_val(t2), t2) for t2 in cands), key=lambda z: z[0])
        if scored[0][0] < best:
            best, cur = scored[0][0], scored[0][1]
        curve.append(best)
        if (it + 1) % 4 == 0 or it == 0:
            log(f"[gcg:faithful] iter {it+1}/{n_iter} best -cos={best:.4f} (cos={-best:.4f})")
    info = {"objective": "align_faithful", "cos": -best, "trigger_len": trigger_len,
            "curve": curve, "trigger_text": tz.decode(cur.tolist())}
    if was:
        model.train()
    return cur.tolist(), info


def grad_cos(model, tz, examples, trigger_ids, n=16):
    """Diagnostic for Table 1: cos(g_b, g_c) on final-layer embeddings for a given trigger.
    Caps at `n` examples -> a single packed batch must stay small (else OOM at scale)."""
    examples = examples[:n]
    E = embedding_matrix(model).detach()
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    g_c = _clean_dir(model, tz, E, examples)
    oh = torch.zeros(len(trigger_ids), E.shape[0], device=DEV, dtype=E.dtype)
    oh[torch.arange(len(trigger_ids)), torch.tensor(trigger_ids, device=DEV)] = 1.0
    emb, mask, lab = _poison_batch(tz, E, oh, examples)
    g_b, _ = _final_grad(model, emb, mask, lab, create_graph=False)
    return float(F.cosine_similarity(g_b, g_c, dim=0))
