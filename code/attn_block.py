"""Causal test of the precedence effect: block attention between options and rescore all 24 option orders (0-shot, k = 4).

Prompts, truncation and option-ID scoring follow eval_clm_utils.prepare_eval_fn_perm. A question-specific boolean mask is applied in
every layer by wrapping torch's scaled_dot_product_attention, so it works for any model that uses the sdpa implementation.
Only the queries inside the option spans are restricted; the question tokens and the final "Answer:" tokens see everything.
Span j = the tokens from the label "A."/"B."/... of slot j up to the next label.
Conditions:
  base      nothing blocked (must reproduce the stored perm24 probabilities)
  iso       slot j cannot see any earlier option
  iso_adj   slot j cannot see slot j-1 only
  iso_far   slot j cannot see slots 0..j-2 (still sees j-1)
  ctrl_q    slot j cannot see round(j*T/4) tokens of the text before the options (T = option tokens), i.e. the same number of keys as
            iso on average. The keys are the first ones of one random order per question, the same in all 24 orders, and never token 0.
usage: python attn_block.py --model <hf id> --out <dir> --cache_dir DIR [--task arc] [--limit 300]
"""
import argparse, itertools, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from eval_clm_utils import prepare_eval

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cache_dir", required=True)
ap.add_argument("--task", default="arc"); ap.add_argument("--limit", type=int, default=300)
a = ap.parse_args()
IDS, k, CONDS = "ABCD", 4, ["base", "iso", "iso_adj", "iso_far", "ctrl_q"]
short = a.model.split("/")[-1]
args = argparse.Namespace(pretrained_model_path=a.model, option_id_set=IDS, skip_full=False, inference_backend="local",
                          result_tag="attn_block", cache_dir=a.cache_dir, model_name=short)
subjects, _, prepare_samples, _ = prepare_eval(args, f"{a.task},0,perm")
assert len(subjects) == 1
samples = prepare_samples(subjects[0])
keep = np.unique(np.linspace(0, len(samples) - 1, min(a.limit, len(samples))).astype(int))
perms = np.array(sorted(itertools.permutations(range(k))), np.int8); V = len(perms)          # slot -> content
y = np.array([IDS.index(samples[i][2]) for i in keep], np.int16)

toker = AutoTokenizer.from_pretrained(a.model, add_bos_token=False, add_eos_token=False, cache_dir=a.cache_dir)
assert toker.is_fast, "character offsets need a fast tokenizer"
model = AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", use_safetensors=True, torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa", cache_dir=a.cache_dir).eval()
cfg = getattr(model.config, "text_config", model.config); LAYERS = cfg.num_hidden_layers
print(f"[model] {a.model} layers={LAYERS} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
space = toker(": A", add_special_tokens=False).input_ids[-1] != toker(":A", add_special_tokens=False).input_ids[-1]
opt_ids = [toker(f": {e}", add_special_tokens=False).input_ids[-1] for e in IDS] + [toker(f":{e}", add_special_tokens=False).input_ids[-1] for e in IDS]

BLOCK, CALLS = None, 0
_sdpa = F.scaled_dot_product_attention


def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    global CALLS
    if BLOCK is None:
        return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
    CALLS += 1
    L, S = query.size(-2), key.size(-2)
    assert L == S == BLOCK.size(0), (L, S, BLOCK.shape)
    if attn_mask is None:
        assert is_causal
        attn_mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril() & ~BLOCK
    elif attn_mask.dtype == torch.bool:
        attn_mask = attn_mask[..., :S] & ~BLOCK
    else:
        attn_mask = attn_mask[..., :S].masked_fill(BLOCK, torch.finfo(attn_mask.dtype).min)
    return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False, **kw)


F.scaled_dot_product_attention = sdpa
torch.nn.functional.scaled_dot_product_attention = sdpa


def spans(text, enc, contents):
    """slot of every token (-1 = outside the options) and the index of the first option token."""
    lines = [f"{i}. {c}".strip() for i, c in zip(IDS, contents)]
    block = "\n".join(lines); s = text.rindex("\nOptions:\n" + block + "\nAnswer:") + len("\nOptions:\n")
    starts = []
    for ln in lines: starts.append(s); s += len(ln) + 1
    end = s - 1                                                               # the newline before "Answer:" is outside
    slot = np.full(len(enc.input_ids), -1)
    for t, (b, e) in enumerate(enc.offset_mapping):
        if e <= b: continue
        c = b + (len(text[b:e]) - len(text[b:e].lstrip(" ")))                 # some tokenizers include the leading space
        if starts[0] <= c < end: slot[t] = sum(c >= x for x in starts) - 1
    assert set(slot) >= set(range(k)), slot
    return slot, int(np.argmax(slot == 0))


def mask(cond, slot, first, order):
    n = len(slot); B = np.zeros((n, n), bool); T = int((slot >= 0).sum()); cap = 0.0
    for j in range(1, k):
        q = np.flatnonzero(slot == j)
        if cond == "iso": key = np.flatnonzero((slot >= 0) & (slot < j))
        elif cond == "iso_adj": key = np.flatnonzero(slot == j - 1)
        elif cond == "iso_far": key = np.flatnonzero((slot >= 0) & (slot < j - 1))
        elif cond == "ctrl_q": key = order[:round(j * T / k)]; cap = max(cap, float(round(j * T / k) > len(order)))
        else: key = np.zeros(0, int)
        B[np.ix_(q, key)] = True
    return B, cap


@torch.no_grad()
def score(ids, B):
    global BLOCK, CALLS
    BLOCK, CALLS = torch.from_numpy(B).to(model.device), 0
    logits = model(input_ids=ids, use_cache=False).logits[:, -1]
    assert CALLS == LAYERS, f"mask reached {CALLS} of {LAYERS} layers"
    BLOCK = None
    p = F.softmax(logits[..., opt_ids], -1).float().cpu().numpy().reshape(2, k).sum(0)
    return p


P = np.full((len(CONDS), len(keep), V, k), np.nan); capped = np.zeros((len(keep), V)); nblk = np.zeros((len(CONDS), len(keep), V))
run = None
try:
    import wandb
    run = wandb.init(entity="capde", project="accel_attn_block", name=f"{a.task}_{short}", config=vars(a))
except Exception as e:
    print("[wandb] disabled:", e, flush=True)


def summary(n):
    o = {}
    for c, name in enumerate(CONDS):
        pred = perms[np.arange(V)[None], P[c, :n].argmax(2)]                  # content chosen in each order
        cnt = np.stack([(pred == z).sum(1) for z in range(k)], 1)
        o[f"{name}/acc"] = 100 * (pred == y[:n, None]).mean(); o[f"{name}/incons"] = 100 * (1 - cnt.max(1) / V).mean()
    return o


t0 = time.time()
for i, qi in enumerate(keep):
    views, contents, _ = samples[qi]; order = None
    for v, p in enumerate(perms):
        text = views[v][0] + "\n\n" + views[v][1] + ("" if space else " ")
        enc = toker(text, truncation=False, return_offsets_mapping=True); assert len(enc.input_ids) <= 1536
        slot, first = spans(text, enc, [contents[c] for c in p])
        if order is None: order = 1 + np.random.default_rng(int(qi)).permutation(first - 1)
        ids = torch.tensor([enc.input_ids], device=model.device)
        for c, name in enumerate(CONDS):
            B, cap = mask(name, slot, first, order); assert not np.triu(B).any()
            P[c, i, v] = score(ids, B); nblk[c, i, v] = B.sum()
            if name == "ctrl_q": capped[i, v] = cap
        if i == 0 and v == 0:
            print("[prompt0]\n" + text + "\n[slots]", [(toker.decode([t]), int(s)) for t, s in zip(enc.input_ids, slot)][first - 3:], flush=True)
            print("[probs0]", {n: P[c, 0, 0].round(4).tolist() for c, n in enumerate(CONDS)}, flush=True)
    if (i + 1) % 25 == 0:
        o = summary(i + 1); print(f"[progress] {i + 1}/{len(keep)} {time.time() - t0:.0f}s", {q: round(float(x), 2) for q, x in o.items()}, flush=True)
        if run: run.log(o, step=i + 1)
assert np.isfinite(P).all()
os.makedirs(a.out, exist_ok=True); f = f"{a.out}/{a.task}__{short}.npz"
np.savez_compressed(f + ".tmp.npz", P=P, y=y, perms=perms, pos=keep, conds=np.array(CONDS), capped=capped, nblk=nblk, model=a.model)
os.replace(f + ".tmp.npz", f)
print(f"[done] {f} {time.time() - t0:.0f}s ctrl capped {capped.mean():.3f} blocked {dict(zip(CONDS, nblk.mean((1, 2)).round(1).tolist()))}", flush=True)
if run: run.finish()
