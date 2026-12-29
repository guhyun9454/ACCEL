"""First-order (gradient) estimate of how option-to-option attention moves the option scores, for a correction term on top of PriDe.

One gate per attention edge type and layer adds -lam to the attention logits of that edge (lam = 0 is the unchanged model, large lam blocks it).
Stored per question and order: y_j = log p of slot j (option-ID scoring as in attn_block.py) and G = d y / d lam at lam = 0, centred over slots.
The model output is not changed; one forward and k-1 backward passes per prompt.
Edges: 0-5 = query slot b reads key slot a (a < b, order of PAIRS); 6-9 = the tokens after the options read slot 0..3.
usage: python order_term.py --model <hf id> --out <dir> --cache_dir DIR [--task arc] [--limit 300]
"""
import argparse, itertools, os, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

IDS, k = "ABCD", 4
PAIRS = list(itertools.combinations(range(k), 2)); E = len(PAIRS) + k
GATE, CALLS = None, 0                                                         # GATE = (lam (layers, E), edge masks (E, n, n))
_sdpa = F.scaled_dot_product_attention


def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    global CALLS
    if GATE is None:
        return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
    lam, B = GATE; L, S = query.size(-2), key.size(-2); assert L == S == B.size(-1), (L, S, B.shape)
    lo = torch.finfo(query.dtype).min
    if attn_mask is None:
        assert is_causal
        attn_mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril()
    if attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros(attn_mask.shape, dtype=query.dtype, device=query.device).masked_fill(~attn_mask, lo)
    bias = -(lam[CALLS][:, None, None] * B).sum(0); CALLS += 1                # HF runs the layers in order, one call each
    with sdpa_kernel(SDPBackend.MATH):
        return _sdpa(query, key, value, attn_mask=attn_mask[..., :S] + bias.to(query.dtype), dropout_p=dropout_p, is_causal=False, **kw)


def patch():
    F.scaled_dot_product_attention = sdpa; torch.nn.functional.scaled_dot_product_attention = sdpa


def edges(slot, device):
    n = len(slot); B = np.zeros((E, n, n), np.float32); after = np.flatnonzero(np.arange(n) > np.flatnonzero(slot == k - 1).max())
    for i, (a, b) in enumerate(PAIRS): B[i][np.ix_(slot == b, slot == a)] = 1
    for j in range(k): B[len(PAIRS) + j][np.ix_(after, np.flatnonzero(slot == j))] = 1
    assert not np.triu(B).any(); return torch.from_numpy(B).to(device)


def logp(model, ids, opt_ids):
    """log of the summed probability of the two label tokens of each slot, over the 2k label tokens."""
    z = F.log_softmax(model(input_ids=ids, use_cache=False).logits[0, -1].float()[opt_ids], -1)
    return torch.logsumexp(z.view(2, k), 0)


def score(model, ids, B, layers, opt_ids):
    global GATE, CALLS
    lam = torch.zeros(layers, E, device=ids.device, requires_grad=True); GATE, CALLS = (lam, B), 0
    y = logp(model, ids, opt_ids); assert CALLS == layers, f"gate reached {CALLS} of {layers} layers"
    g = [torch.autograd.grad(y[j] - y[k - 1], lam, retain_graph=j < k - 2)[0] for j in range(k - 1)]
    GATE = None; g = torch.stack(g + [torch.zeros_like(lam)], -1); g = g - g.mean(-1, keepdim=True)
    return y.detach().cpu().numpy(), g.cpu().numpy()                          # (k,), (layers, E, k)


@torch.no_grad()
def finite_diff(model, ids, B, layers, opt_ids, eps):
    global GATE, CALLS
    out = np.zeros((E, k))
    for e in range(E):
        r = []
        for s in (eps, -eps):
            lam = torch.zeros(layers, E, device=ids.device); lam[:, e] = s; GATE, CALLS = (lam, B), 0; r.append(logp(model, ids, opt_ids).cpu().numpy())
        d = (r[0] - r[1]) / (2 * eps); out[e] = d - d.mean()
    GATE = None; return out


def spans(text, enc, contents):
    """slot of every token, -1 outside the options (same rule as attn_block.py)."""
    lines = [f"{i}. {c}".strip() for i, c in zip(IDS, contents)]
    s = text.rindex("\nOptions:\n" + "\n".join(lines) + "\nAnswer:") + len("\nOptions:\n"); starts = []
    for ln in lines: starts.append(s); s += len(ln) + 1
    end = s - 1; slot = np.full(len(enc.input_ids), -1)
    for t, (b, e) in enumerate(enc.offset_mapping):
        if e <= b: continue
        c = b + (len(text[b:e]) - len(text[b:e].lstrip(" ")))
        if starts[0] <= c < end: slot[t] = sum(c >= x for x in starts) - 1
    assert set(slot) >= set(range(k)), slot
    return slot


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval_clm_utils import prepare_eval
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--task", default="arc"); ap.add_argument("--limit", type=int, default=300)
    a = ap.parse_args(); short = a.model.split("/")[-1]
    args = argparse.Namespace(pretrained_model_path=a.model, option_id_set=IDS, skip_full=False, inference_backend="local",
                              result_tag="order_term", cache_dir=a.cache_dir, model_name=short)
    subjects, _, prepare_samples, _ = prepare_eval(args, f"{a.task},0,perm"); assert len(subjects) == 1
    samples = prepare_samples(subjects[0]); keep = np.unique(np.linspace(0, len(samples) - 1, min(a.limit, len(samples))).astype(int))
    perms = np.array(sorted(itertools.permutations(range(k))), np.int8); V = len(perms); y = np.array([IDS.index(samples[i][2]) for i in keep], np.int16)
    toker = AutoTokenizer.from_pretrained(a.model, add_bos_token=False, add_eos_token=False, cache_dir=a.cache_dir); assert toker.is_fast
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", use_safetensors=True, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", cache_dir=a.cache_dir).eval().requires_grad_(False)
    layers = getattr(model.config, "text_config", model.config).num_hidden_layers
    print(f"[model] {a.model} layers={layers} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
    last = lambda s: toker(s, add_special_tokens=False).input_ids[-1]
    space = last(": A") != last(":A"); opt_ids = torch.tensor([last(f": {e}") for e in IDS] + [last(f":{e}") for e in IDS], device=model.device)
    run = None
    try:
        import wandb
        run = wandb.init(entity="capde", project="accel_order_term", name=f"{a.task}_{short}", config=vars(a))
    except Exception as e:
        print("[wandb] disabled:", e, flush=True)
    patch(); Y = np.full((len(keep), V, k), np.nan, np.float32); G = np.full((len(keep), V, layers, E, k), np.nan, np.float32); t0 = time.time()
    for i, qi in enumerate(keep):
        views, contents, _ = samples[qi]
        for v, p in enumerate(perms):
            text = views[v][0] + "\n\n" + views[v][1] + ("" if space else " ")
            enc = toker(text, truncation=False, return_offsets_mapping=True); assert len(enc.input_ids) <= 1536
            ids = torch.tensor([enc.input_ids], device=model.device); B = edges(spans(text, enc, [contents[c] for c in p]), model.device)
            Y[i, v], G[i, v] = score(model, ids, B, layers, opt_ids)
            if i < 3 and v == 0:
                f = finite_diff(model, ids, B, layers, opt_ids, 0.25); g = G[i, v].sum(0)
                print(f"[check q{i}] p={np.exp(Y[i, v]).round(4).tolist()} corr(gradient, finite difference)={np.corrcoef(f.ravel(), g.ravel())[0, 1]:.3f} "
                      f"slope={(f * g).sum() / (g * g).sum():.2f} max|G|={np.abs(g).max():.2f}", flush=True)
        if (i + 1) % 25 == 0:
            acc = 100 * (perms[np.arange(V)[None], Y[:i + 1].argmax(2)] == y[:i + 1, None]).mean()
            print(f"[progress] {i + 1}/{len(keep)} {time.time() - t0:.0f}s acc={acc:.2f} mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
            if run: run.log({"acc": acc, "seconds": time.time() - t0}, step=i + 1)
    assert np.isfinite(Y).all() and np.isfinite(G).all(); os.makedirs(a.out, exist_ok=True); f = f"{a.out}/{a.task}__{short}.npz"
    np.savez_compressed(f + ".tmp.npz", Y=Y, G=G, y=y, perms=perms, pos=keep, pairs=np.array(PAIRS), model=a.model); os.replace(f + ".tmp.npz", f)
    print(f"[done] {f} {time.time() - t0:.0f}s", flush=True)
    if run: run.finish()


if __name__ == "__main__":
    main()
