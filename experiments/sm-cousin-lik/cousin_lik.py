"""Cousin likelihood v1: score the 2,699 train passages under open-weight models from labs whose
labelled models have no open weights (Gemma 4 for Google, gpt-oss-20b for OpenAI), build per-passage
token-likelihood features, then measure whether they add to the public reader OOF blend
(prompt-grouped CV, logistic head). Research notebook: GPU, never submitted. Aggregates printed;
per-row features saved only to this notebook's Kaggle output."""
import gc, glob, json, os, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.system("pip install -q kernels==0.17.2")  # MXFP4 path for gpt-oss (research notebook has internet)
import numpy as np, pandas as pd, torch

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
          "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "kimi-k3", "qwen3.8-max"]
ROOT = "/kaggle/input"
OUTDIR = "/kaggle/working"
MAX_TOK = 384
T0 = time.time()

train = pd.read_csv(glob.glob(f"{ROOT}/**/name-that-llm/train.csv", recursive=True)[0], dtype={"id": str})
train["text"] = train.text.fillna("").astype(str)
y = train.model.map({m: i for i, m in enumerate(LABELS)}).values
print("train", train.shape, "GPUs", torch.cuda.device_count(), flush=True)


def model_dir(pattern: str) -> str | None:
    hits = sorted({os.path.dirname(p) for p in glob.glob(f"{ROOT}/**/config.json", recursive=True) if pattern in p})
    print(f"model dirs for {pattern!r}: {hits}", flush=True)
    return hits[0] if hits else None


def ensure_transformers(path: str) -> None:
    from transformers import AutoConfig
    try:
        AutoConfig.from_pretrained(path)
    except Exception as e:
        print("AutoConfig failed, upgrading transformers:", e, flush=True)
        os.system("pip install -q -U transformers accelerate")
        import importlib, transformers
        importlib.reload(transformers)


@torch.no_grad()
def score(path: str, tag: str, batch: int) -> pd.DataFrame:
    ensure_transformers(path)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype=torch.bfloat16, device_map="auto", max_memory={0: "10GiB", 1: "11GiB", "cpu": "22GiB"})
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    except Exception as e:
        print("AutoModelForCausalLM failed, trying ImageTextToText:", e, flush=True)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(path, **kw)
    model.eval()
    try:
        return _score_loop(model, tok, path, tag, batch)
    finally:
        del model
        gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def _score_loop(model, tok, path: str, tag: str, batch: int) -> pd.DataFrame:
    msgs = [{"role": "user", "content": "Write a short paragraph."}]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if "gpt-oss" in path and "<|channel|>" not in prefix[-40:]:
        prefix += "<|channel|>final<|message|>"
    print(f"{tag} prefix: {prefix[-120:]!r}", flush=True)
    pre_ids = tok(prefix, add_special_tokens=False).input_ids
    rows = []
    dev = model.get_input_embeddings().weight.device
    for s in range(0, len(train), batch):
        texts = train.text.values[s:s + batch]
        seqs = [pre_ids + tok(t, add_special_tokens=False).input_ids[:MAX_TOK] for t in texts]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q)
            att[i, :len(q)] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
        for i, q in enumerate(seqs):
            a, b = len(pre_ids), len(q)
            lg = logits[i, a - 1:b - 1].float()
            tgt = torch.tensor(q[a:b], device=lg.device)
            lsm = torch.log_softmax(lg, -1)
            lp = lsm.gather(1, tgt[:, None])[:, 0]
            ent = -(lsm.exp() * lsm).sum(-1)
            rank = (lg > lg.gather(1, tgt[:, None])).sum(-1).float()
            lp, ent, rank = lp.cpu().numpy(), ent.cpu().numpy(), rank.cpu().numpy()
            z = (lp + ent)  # log-prob relative to expected log-prob at that position
            n = len(lp)
            h = max(1, n // 2)
            rows.append({
                f"{tag}:n_tok": n, f"{tag}:lp_mean": lp.mean(), f"{tag}:lp_std": lp.std(),
                **{f"{tag}:lp_q{q:02d}": np.percentile(lp, q) for q in (5, 10, 25, 50, 75, 90)},
                f"{tag}:lp_min": lp.min(), f"{tag}:ent_mean": ent.mean(), f"{tag}:ent_std": ent.std(),
                f"{tag}:z_mean": z.mean(), f"{tag}:z_q10": np.percentile(z, 10), f"{tag}:z_q50": np.percentile(z, 50),
                f"{tag}:top1": (rank == 0).mean(), f"{tag}:top5": (rank < 5).mean(), f"{tag}:top20": (rank < 20).mean(),
                f"{tag}:rank_ge100": (rank >= 100).mean(), f"{tag}:logrank_mean": np.log1p(rank).mean(),
                f"{tag}:lp_first": lp[:h].mean(), f"{tag}:lp_second": lp[h:].mean() if n > 1 else lp.mean(),
            })
        del logits
        if s % (batch * 50) == 0:
            print(f"  {tag} {s}/{len(train)}  {time.time() - T0:.0f}s", flush=True)
    return pd.DataFrame(rows, index=train.id.values)


feats = []
for pattern, tag, batch in [("gpt-oss-20b", "gptoss", 2), ("gemma-4-12b-it", "gemma4", 2)]:
    path = model_dir(pattern)
    if path is None:
        continue
    try:
        f = score(path, tag, batch)
        f.to_parquet(f"{OUTDIR}/feat_{tag}.parquet")
        feats.append(f)
        print(f"{tag} done, {f.shape}, finite {np.isfinite(f.values).all()}, {time.time() - T0:.0f}s", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"{tag} FAILED: {e}", flush=True)
        e = None
        gc.collect(); torch.cuda.empty_cache()
    print("GPU free after", tag, [round(torch.cuda.mem_get_info(i)[0] / 2**30, 1) for i in range(torch.cuda.device_count())], flush=True)

# ---------- Does it add to the readers? Prompt-grouped CV, logistic head. ----------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def load_lp(path: str) -> np.ndarray:
    z = np.load(path, allow_pickle=True)
    X = z["lp"].astype(np.float64)
    X = X[pd.Series(np.arange(len(z["ids"])), index=z["ids"].astype(str))[train.id].values]
    X = X[:, [list(z["labels"].astype(str)).index(m) for m in LABELS]]
    return X - np.logaddexp.reduce(X, axis=1, keepdims=True)


oof_files = sorted(glob.glob(f"{ROOT}/**/oof__*stage1_on_train.npz", recursive=True))
R = np.mean([load_lp(f) for f in oof_files], axis=0)
print(f"\nreader blend ({len(oof_files)} files) bal acc {balanced_accuracy_score(y, R.argmax(1)):.4f}")

lens = np.log1p(train.text.str.split().str.len().values)[:, None]
labs = np.array([m.split("-")[0] for m in LABELS])


def cv(X: np.ndarray, name: str, C: float = 0.5) -> np.ndarray:
    P = np.zeros((len(y), 18))
    for seed in range(3):
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, train.prompt_id):
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            P[va] += m.predict_log_proba(sc.transform(X[va]))
    p = P.argmax(1)
    rec = [(p[y == k] == k).mean() for k in range(18)]
    print(f"{name:40s} bal acc {balanced_accuracy_score(y, p):.4f}  lab acc {(labs[p] == labs[y]).mean():.3f}  "
          + " ".join(f"{LABELS[k].split('-', 1)[-1]}={rec[k]:.2f}" for k in range(18)), flush=True)
    return P


def norm(P: np.ndarray) -> np.ndarray:
    P = P / 3
    return P - np.logaddexp.reduce(P, axis=1, keepdims=True)


def blend(Rlp: np.ndarray, C: np.ndarray, a: float, lab: str | None) -> np.ndarray:
    """Add a*cousin log-probs to reader log-probs; with lab set, only within that lab's labels
    (cousin re-normalised inside the lab), so the cousin can only reorder siblings."""
    out = Rlp.copy()
    if lab is None:
        return out + a * C
    cols = np.where(labs == lab)[0]
    out[:, cols] += a * (C[:, cols] - np.logaddexp.reduce(C[:, cols], axis=1, keepdims=True))
    return out


print("\nGrouped 5-fold x3 seeds, logistic head:")
base = cv(np.hstack([R, lens]), "readers")
heads = {}
for f in feats:
    tag = f.columns[0].split(":")[0]
    Xf = np.hstack([f.loc[train.id].values, lens])
    C = norm(cv(Xf, f"{tag} features alone"))
    cv(np.hstack([R, Xf]), f"readers + {tag} (joint head)")
    lab = {"gemma4": "gemini", "gptoss": "gpt"}[tag]
    sub = np.isin(y, np.where(labs == lab)[0])
    print(f"  late fusion into reader blend, {tag}: bal acc by weight a (all labels | within {lab} only)")
    for a in [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        pa, pl = blend(R, C, a, None).argmax(1), blend(R, C, a, lab).argmax(1)
        print(f"    a={a:.2f}  all {balanced_accuracy_score(y, pa):.4f} | within-lab {balanced_accuracy_score(y, pl):.4f}"
              f"  ({lab} rows acc {(pl[sub] == y[sub]).mean():.3f})", flush=True)
    sc = StandardScaler().fit(Xf)
    m = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc.transform(Xf), y)
    heads[tag] = {"features": list(f.columns) + ["log1p_words"], "mean": sc.mean_.tolist(),
                  "scale": sc.scale_.tolist(), "coef": m.coef_.tolist(), "intercept": m.intercept_.tolist(),
                  "classes": [LABELS[k] for k in m.classes_]}
if len(feats) == 2:
    Xf = np.hstack([f.loc[train.id].values for f in feats])
    cv(np.hstack([R, lens, Xf]), "readers + gemma4 + gptoss (joint head)")
json.dump({"max_tok": MAX_TOK, "user_msg": "Write a short paragraph.", "heads": heads},
          open(f"{OUTDIR}/cousin_heads.json", "w"))
print(f"\nsaved heads for {list(heads)}; total {time.time() - T0:.0f}s")
