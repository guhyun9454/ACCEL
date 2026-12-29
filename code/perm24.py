"""Score every question under ALL k! option orders (k=4: 24 views, k=5: 120), 0-shot, and store only the option-ID probabilities.

Prompts, tokenisation, truncation and scoring come from eval_clm_utils (setting 'perm', prepare_eval_fn_perm), and the model is
loaded exactly as in eval_clm.main, so the identity and cyclic views must equal the eps0 production run. Every method (PriDe,
Cyclic, Partial Cyclic, ACCEL) can then be replayed offline from any starting order. Questions stay in file order.
Subjects (MMLU: 57) are concatenated; subj holds the index into subjects. Resumable: a partial file is written every --save_every questions.

usage: python perm24.py --model <hf id> --task arc --out <dir> [--cache_dir DIR] [--limit N] [--orders d4]
"""
import argparse, itertools, os, time
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from eval_clm_utils import prepare_eval

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--task", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cache_dir", default=None)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--orders", default="all", choices=["all", "d4", "d4new"],
                help="k=4 only. d4: the 8 orders closed under the rotations and ACCEL's Latin schedule, enough to restart every method from each "
                     "of them; d4new: the 4 of them that are not rotations")
ap.add_argument("--save_every", type=int, default=200)
a = ap.parse_args()

IDS = "ABCDE" if a.task == "csqa" else "ABCD"; k = len(IDS)
args = argparse.Namespace(pretrained_model_path=a.model, option_id_set=IDS, skip_full=False, inference_backend="local",
                          result_tag="perm24", cache_dir=a.cache_dir,
                          model_name=a.model.rstrip("/").split("/")[-1])
subjects, few_shot, prepare_samples, prepare_fn = prepare_eval(args, f"{a.task},0,perm")
perms = np.array(sorted(itertools.permutations(range(k))), np.int8)      # debias_utils.permute_options order; slot -> content
V = len(perms)
D4 = ["ABCD", "ADCB", "BADC", "BCDA", "CBAD", "CDAB", "DABC", "DCBA"]
if a.orders != "all":
    assert k == 4
    names = D4 if a.orders == "d4" else ["ADCB", "BADC", "CBAD", "DCBA"]
    sel = [i for i, p in enumerate(perms) if "".join("ABCD"[c] for c in p) in names]; assert len(sel) == len(names)
samples, subj = [], []
for si, name in enumerate(subjects):
    new = prepare_samples(name)
    assert all(len(s[0]) == V for s in new)
    for q, s in enumerate(new[:5]):                                       # the stored perm table must describe the prompts
        for v, p in enumerate(perms):
            want = "\n".join(f"{i}. {s[1][c]}".strip() for i, c in zip(IDS, p))
            assert s[0][v][1].endswith(f"\nOptions:\n{want}\nAnswer:"), (name, q, v)
    samples += new; subj += [si] * len(new)
if a.limit:                                                               # smoke: spread over the subjects
    keep = np.unique(np.linspace(0, len(samples) - 1, a.limit).astype(int)); samples = [samples[i] for i in keep]; subj = [subj[i] for i in keep]
else:
    keep = np.arange(len(samples))
if a.orders != "all":                                                     # after the prompt checks: keep the selected views only
    samples = [([s[0][v] for v in sel],) + tuple(s[1:]) for s in samples]; perms = perms[sel]; V = len(perms)
y = np.array([IDS.index(s[2]) for s in samples], np.int16)

toker = AutoTokenizer.from_pretrained(a.model, add_bos_token=False, add_eos_token=False, cache_dir=a.cache_dir)
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
AutoConfig.from_pretrained(a.model, cache_dir=a.cache_dir)
model = AutoModelForCausalLM.from_pretrained(a.model, device_map="auto", use_safetensors=True,
                                             torch_dtype=torch.bfloat16 if bf16 else torch.float16, cache_dir=a.cache_dir)
print(f"[model] {a.model} dtype={model.dtype} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
fn = prepare_fn(model, toker, [])

os.makedirs(a.out, exist_ok=True)
name = f"{a.out}/{a.task}__{a.model.split('/')[-1]}" + ("" if a.orders == "all" else f"__{a.orders}") + (f"__limit{a.limit}" if a.limit else "")
part, P, start = name + ".part.npz", np.full((len(samples), V, k), np.nan), 0
if os.path.exists(part):
    z = np.load(part); start = int(z["done"]); P[:start] = z["P"][:start]; print(f"[resume] {start}", flush=True)


def save(path, done):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, P=P, y=y, perms=perms, subj=np.array(subj, np.int16), subjects=np.array(subjects), pos=keep, done=done, model=a.model, task=a.task,
                        gpu=torch.cuda.get_device_name(0))
    os.replace(tmp, path)


t0 = time.time()
for i in range(start, len(samples)):
    r = fn((i, samples[i]), None)["data"]
    P[i] = r["probs"]
    if i == start:
        print("[prompt0]\n" + r["prompts"][0] + f"\n[probs0] {r['probs'][0]} gold {r['ideal']}", flush=True)
    if (i + 1) % a.save_every == 0:
        save(part, i + 1)
        print(f"[progress] {i + 1}/{len(samples)} {(time.time() - t0) / (i + 1 - start) / V * 1000:.1f} ms/view", flush=True)
assert np.isfinite(P).all()
save(name + ".npz", len(samples))
if os.path.exists(part):
    os.remove(part)
acc = (perms[np.arange(V)[None], P.argmax(2)] == y[:, None]).mean(0)
print(f"[done] {name}.npz acc identity {100 * acc[0]:.2f} over orders {100 * acc.mean():.2f} "
      f"[{100 * acc.min():.2f}, {100 * acc.max():.2f}] {time.time() - t0:.0f}s", flush=True)
