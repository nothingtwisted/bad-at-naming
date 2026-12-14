"""E0 v1: inspect public reader predictions on train (siddhantrajhans/name-that-llm-pipeline-code),
score each member and a simple blend with prompt-level structure, and test the Sinkhorn decision
step offline under a test-like (2-3 answers per prompt, uneven class mix) subsample.
CPU only. Prints aggregates only."""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
          "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "kimi-k3", "qwen3.8-max"]
rng = np.random.default_rng(0)
ROOT = os.environ.get("E0_INPUT", "/kaggle/input")

train = pd.read_csv(glob.glob(ROOT + "/**/name-that-llm/train.csv", recursive=True)[0], dtype={"id": str})
y = train.model.map({m: i for i, m in enumerate(LABELS)}).values
assert not np.isnan(y.astype(float)).any()
print("train", train.shape, "prompts", train.prompt_id.nunique())

files = sorted(glob.glob(ROOT + "/**/oof__*.npz", recursive=True))
print(len(files), "oof files")


def load(path: str) -> np.ndarray | None:
    z = np.load(path, allow_pickle=True)
    print("\n==", os.path.basename(path))
    for k in z.files:
        a = z[k]
        print(f"  {k}: {a.dtype} {a.shape}")
    mats = [k for k in z.files if z[k].dtype.kind == "f" and z[k].ndim == 2 and z[k].shape[1] == 18
            and z[k].shape[0] == len(train)]
    if not mats:
        print("  no (n_train, 18) float array; skipped")
        return None
    X = z[mats[0]].astype(np.float64)
    ids = next((z[k].astype(str) for k in z.files if z[k].ndim == 1 and len(z[k]) == len(train)
                and z[k].dtype.kind in "OUS"), None)
    labs = next((z[k].astype(str) for k in z.files if z[k].ndim == 1 and len(z[k]) == 18
                 and z[k].dtype.kind in "OUS"), None)
    if ids is not None:
        pos = pd.Series(np.arange(len(ids)), index=ids)
        assert set(ids) == set(train.id), "ids do not match train"
        X = X[pos[train.id].values]
        print("  aligned by ids")
    else:
        print("  WARNING no id array; assuming train.csv row order")
    if labs is not None:
        X = X[:, [list(labs).index(m) for m in LABELS]]
        print("  reordered columns by label array")
    else:
        print("  WARNING no label array; assuming alphabetical LABELS order")
    if np.all(X >= 0) and np.allclose(X.sum(1), 1, atol=1e-3):
        X = np.log(np.clip(X, 1e-12, None))
    X = X - np.logaddexp.reduce(X, axis=1, keepdims=True)
    print(f"  used key {mats[0]}; balanced acc {balanced_accuracy_score(y, X.argmax(1)):.4f}")
    return X


members = {os.path.basename(f)[5:-4]: X for f in files if (X := load(f)) is not None}


def lab_of(i: int) -> str:
    return LABELS[i].split("-")[0]


def report(name: str, L: np.ndarray) -> None:
    p = L.argmax(1)
    labs = np.array([lab_of(i) for i in range(18)])
    nw = np.array([len(t.split()) for t in train.text])
    rec = pd.Series([(p[y == k] == k).mean() for k in range(18)], index=LABELS)
    buckets = {b: balanced_accuracy_score(y[m], p[m]) for b, m in
               [("<60w", nw < 60), ("60-160w", (nw >= 60) & (nw <= 160)), (">160w", nw > 160)]}
    print(f"\n### {name}: bal acc {balanced_accuracy_score(y, p):.4f}  lab acc {(labs[p] == labs[y]).mean():.3f}  "
          + "  ".join(f"{b} {v:.3f}" for b, v in buckets.items()))
    print("  recall:", " ".join(f"{m.split('-',1)[1] if '-' in m else m}={r:.2f}" for m, r in rec.items()))
    print("  predicted counts:", dict(zip(LABELS, np.bincount(p, minlength=18))))


for k, X in members.items():
    report(k, X)

# Simple blend: mean log-prob of members that are distinct models (skip q38r4 duplicate if both exist).
keys = [k for k in members if not k.endswith("__oof")]
B = np.mean([members[k] for k in keys], axis=0)
B -= np.logaddexp.reduce(B, axis=1, keepdims=True)
report("blend(" + ",".join(keys) + ")", B)
if {"q38r4__oof", "q38r4__stage1_on_train"} <= set(members):
    a, b = members["q38r4__oof"].argmax(1), members["q38r4__stage1_on_train"].argmax(1)
    print("\nq38r4 oof vs stage1_on_train argmax agreement:", (a == b).mean().round(3),
          "| corr of log-probs:", np.corrcoef(members["q38r4__oof"].ravel(), members["q38r4__stage1_on_train"].ravel())[0, 1].round(3))

# Correlation of members' errors (diversity).
print("\nargmax agreement between members:")
names = list(members)
print(pd.DataFrame([[(members[a].argmax(1) == members[b].argmax(1)).mean() for b in names] for a in names],
                   index=names, columns=names).round(2).to_string())


def decide(L: np.ndarray, w: float, rho: float = 0.35) -> np.ndarray:
    """Same as the public stack's infer.py decide_scores (prior = train mix, ~uniform)."""
    P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    Q = P.copy()
    marg = np.clip(P.mean(0), 1e-6, None); marg /= marg.sum()
    target = (1 - rho) * marg + rho / 18
    for _ in range(100):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - w) * np.log(P + 1e-12) + w * np.log(Q + 1e-12)


# Test-like draws: each prompt keeps 2-3 answers; class mix uneven via Dirichlet weights per draw.
groups = train.groupby("prompt_id").indices
W = [0.0, 0.15, 0.3, 0.45, 0.6, 1.0]
res = []
for d in range(300):
    cw = rng.dirichlet(np.full(18, 2.0))
    idx = []
    for g in groups.values():
        k = rng.integers(2, 4)
        pr = cw[y[g]] / cw[y[g]].sum()
        idx.extend(rng.choice(g, size=min(k, len(g)), replace=False, p=pr))
    idx = np.array(idx)
    if len(np.unique(y[idx])) < 18:
        continue
    res.append([balanced_accuracy_score(y[idx], decide(B[idx], w).argmax(1)) for w in W])
res = np.array(res)
print(f"\nSinkhorn sweep on blend, {len(res)} test-like draws (~{len(idx)} rows each):")
base = res[:, W.index(0.3)]
for j, w in enumerate(W):
    dlt = res[:, j] - base
    print(f"  w={w:.2f}  bal acc {res[:, j].mean():.4f}  vs w=0.30: {dlt.mean():+.4f} "
          f"[{np.percentile(dlt, 2.5):+.4f}, {np.percentile(dlt, 97.5):+.4f}]")
print("\nSame sweep on the full balanced train (all 2699 rows):",
      {w: round(balanced_accuracy_score(y, decide(B, w).argmax(1)), 4) for w in W})
