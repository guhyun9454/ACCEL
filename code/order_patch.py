"""Where does the order effect enter? Patch the hidden states of the top-2 option tokens between two prompts that differ only in the order of
the two other options (activation patching; every inserted state comes from a normal, unblocked run).

For each question and each of the 24 orders X: S = X with the two other options (rank 3 and 4) swapped. The top-2 options keep text and slot.
Clean runs give y(X), y(S). Patched run: X, but the top-2 option tokens carry the layer outputs of S in layers 0..c (c = 6 depths, the last =
all layers). If the margin moves to that of S, the order information is in the option tokens (written while reading the options); if it
stays, it arises later (answer tokens, or the two other options). With the top-2 in slots A, B the patch must do nothing (causal mask).
Ranks come from the order-averaged log-probs of the `base` condition of attn_block.py (--ranks).
usage: python order_patch.py --model <hf id> --ranks <attn_block npz> --out <dir> --cache_dir DIR [--task arc]
"""
import argparse, itertools, os, time
import numpy as np
import torch
from order_term import IDS, k, logp, spans

DEPTHS = 6


def decoder_layers(model, n):
    c = [m for name, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and name.endswith("layers") and "vision" not in name and len(m) == n]
    assert len(c) == 1, len(c); return c[0]


class Patcher:
    """save: keep every layer's output; patch: overwrite positions dst with saved[l][src] in layers < upto."""
    def __init__(self, layers):
        self.mode, self.saved = None, None
        for l, m in enumerate(layers): m.register_forward_hook(self.hook(l))

    def hook(self, l):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.mode == "save": self.saved[l] = h.detach().clone()
            elif self.mode == "patch" and l < self.upto:
                h = h.clone(); h[:, self.dst] = self.source[l][:, self.src]; return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f

    @torch.no_grad()
    def clean(self, model, ids, opt):
        self.mode, self.saved = "save", {}; y = logp(model, ids, opt); self.mode = None; return y.cpu().numpy(), self.saved

    @torch.no_grad()
    def patched(self, model, ids, opt, source, src, dst, upto):
        self.mode, self.source, self.src, self.dst, self.upto = "patch", source, src, dst, upto; y = logp(model, ids, opt); self.mode = None; return y.cpu().numpy()


def partner(perms, c, d):
    """index of each order with contents c and d swapped."""
    ix = {tuple(p): i for i, p in enumerate(perms.tolist())}; return np.array([ix[tuple({c: d, d: c}.get(x, x) for x in p)] for p in perms.tolist()])


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval_clm_utils import prepare_eval
    ap = argparse.ArgumentParser()
    for x in ("--model", "--ranks", "--out", "--cache_dir"): ap.add_argument(x, required=True)
    ap.add_argument("--task", default="arc"); a = ap.parse_args(); short = a.model.split("/")[-1]
    Z = np.load(a.ranks); assert str(Z["model"]) == a.model and str(Z["conds"][0]) == "base"; perms = Z["perms"].astype(int); keep = Z["pos"]; V = len(perms)
    L = np.log(np.clip(Z["P"][0].astype(float), 1e-9, None)); L -= L.mean(2, keepdims=True); inv = np.argsort(perms, 1)
    rank = np.argsort(-np.take_along_axis(L, np.broadcast_to(inv[None], L.shape), 2).mean(1), 1)
    args = argparse.Namespace(pretrained_model_path=a.model, option_id_set=IDS, skip_full=False, inference_backend="local",
                              result_tag="order_patch", cache_dir=a.cache_dir, model_name=short)
    subjects, _, prepare_samples, _ = prepare_eval(args, f"{a.task},0,perm"); assert len(subjects) == 1; samples = prepare_samples(subjects[0])
    y = np.array([IDS.index(samples[i][2]) for i in keep], np.int16); assert (y == Z["y"]).all() and perms.tolist() == sorted(map(list, itertools.permutations(range(k))))
    toker = AutoTokenizer.from_pretrained(a.model, add_bos_token=False, add_eos_token=False, cache_dir=a.cache_dir); assert toker.is_fast
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", use_safetensors=True, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", cache_dir=a.cache_dir).eval().requires_grad_(False)
    n = getattr(model.config, "text_config", model.config).num_hidden_layers; P = Patcher(decoder_layers(model, n)); upto = [int(np.ceil(n * (g + 1) / DEPTHS)) for g in range(DEPTHS)]
    print(f"[model] {a.model} layers={n} depths={upto} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
    last = lambda s: toker(s, add_special_tokens=False).input_ids[-1]
    space = last(": A") != last(":A"); opt = torch.tensor([last(f": {e}") for e in IDS] + [last(f":{e}") for e in IDS], device=model.device)
    N = len(keep); Y = np.full((N, V, k), np.nan, np.float32); YP = np.full((N, V, DEPTHS, k), np.nan, np.float32); same = np.zeros((N, V), bool); skipped = 0; run = None
    try:
        import wandb
        run = wandb.init(entity="capde", project="accel_order_patch", name=f"{a.task}_{short}", config=vars(a))
    except Exception as e:
        print("[wandb] disabled:", e, flush=True)
    t0 = time.time()
    for i, qi in enumerate(keep):
        views, contents, _ = samples[qi]; I, SL, H = [], [], []; pa = partner(perms, *rank[i, 2:])
        for v, p in enumerate(perms):
            text = views[v][0] + "\n\n" + views[v][1] + ("" if space else " "); enc = toker(text, truncation=False, return_offsets_mapping=True); assert len(enc.input_ids) <= 1536
            I.append(torch.tensor([enc.input_ids], device=model.device)); SL.append(spans(text, enc, [contents[c] for c in p])); Y[i, v], h = P.clean(model, I[-1], opt); H.append(h)
        for v, p in enumerate(perms):
            s = pa[v]; top = [int(np.flatnonzero(p == rank[i, r])[0]) for r in (0, 1)]
            dst, src = [np.concatenate([np.flatnonzero(SL[u] == j) for j in top]) for u in (v, s)]
            if len(dst) != len(src) or not torch.equal(I[v][0, dst], I[s][0, src]): skipped += 1; continue
            same[i, v] = bool((dst == src).all())                             # top-2 tokens at the same positions in both prompts
            for g, u in enumerate(upto): YP[i, v, g] = P.patched(model, I[v], opt, H[s], src, dst, u)
        if (i + 1) % 25 == 0:
            m = lambda y_: np.stack([y_[j][np.arange(V), inv[:, rank[j, 0]]] - y_[j][np.arange(V), inv[:, rank[j, 1]]] for j in range(i + 1)])
            x = m(Y); d = np.stack([x[j][partner(perms, *rank[j, 2:])] for j in range(i + 1)]) - x; q = m(YP[:, :, -1]) - x; ok = np.isfinite(q)
            ab = np.stack([np.maximum(inv[:, rank[j, 0]], inv[:, rank[j, 1]]) == 1 for j in range(i + 1)]); f = lambda w: (q[w] * d[w]).sum() / (d[w] ** 2).sum()
            print(f"[progress] {i + 1}/{N} {time.time() - t0:.0f}s share moved by the patch {f(ok & ~ab):.3f}, top-2 in A,B (must be ~0) {f(ok & ab):.3f}, skipped {skipped}", flush=True)
            if run: run.log({"share": f(ok & ~ab), "share_AB": f(ok & ab), "seconds": time.time() - t0}, step=i + 1)
    os.makedirs(a.out, exist_ok=True); f = f"{a.out}/patch_{a.task}__{short}.npz"
    np.savez_compressed(f + ".tmp.npz", Y=Y, YP=YP, same=same, rank=rank, upto=np.array(upto), layers=n, y=y, perms=perms, pos=keep, model=a.model); os.replace(f + ".tmp.npz", f)
    print(f"[done] {f} {time.time() - t0:.0f}s skipped {skipped}/{N * V}", flush=True)
    if run: run.finish()


if __name__ == "__main__":
    main()
