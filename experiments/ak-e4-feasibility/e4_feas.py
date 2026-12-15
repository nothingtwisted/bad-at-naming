"""E4 feasibility (AK): would a small generative-LM member add to the readers?

No generative-classifier OOF is public, so we measure proxies on public prompt-grouped OOF files:
  1. Where the reader errors sit (truth rank, margin, within-lab share, hard classes).
  2. Blend gain of different-family members over reader bases, with the blend weight chosen
     nested (GroupKFold by prompt_id), plus error-correlation stats.
     Key proxy: zhurunda m02 = Open-Pool TF-IDF + stylometry (0.48 alone). E4 would also train
     on Open Pool, so m02 is the closest stand-in for "Open-Pool signal the readers lack".
  3. The same gains after GB's distinct-label pass (true prompt groups) and on test-like
     subsamples (2-3 answers per prompt).
CPU only. Prints aggregates only (no per-row content).
"""
import glob, json, os
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
          "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "kimi-k3", "qwen3.8-max"]
HARD = {"fable+glm": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
        "gemini-flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
        "gpt-5.6": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]}
ROOT = os.environ.get("E4_INPUT", "/kaggle/input")
rng = np.random.default_rng(0)

train = pd.read_csv(glob.glob(ROOT + "/**/name-that-llm/train.csv", recursive=True)[0], dtype={"id": str})
assert LABELS == sorted(train.model.unique()), "label order is not alphabetical"
y = train.model.map({m: i for i, m in enumerate(LABELS)}).values
groups = train.prompt_id.values
lab = np.array([m.split("-")[0] for m in LABELS])
print("train", train.shape, "prompts", train.prompt_id.nunique())


def norm(X):
    X = np.asarray(X, dtype=np.float64)
    if np.all(X >= 0) and np.allclose(X.sum(1), 1, atol=1e-3):
        X = np.log(np.clip(X, 1e-12, None))
    return X - np.logaddexp.reduce(X, axis=1, keepdims=True)


def align(X, ids=None, labs=None):
    if ids is not None:
        ids = np.asarray(ids).astype(str)
        assert set(ids) == set(train.id), "ids do not match train"
        X = X[pd.Series(np.arange(len(ids)), index=ids)[train.id].values]
    if labs is not None:
        X = X[:, [list(np.asarray(labs).astype(str)).index(m) for m in LABELS]]
    return norm(X)


def find(pattern):
    hits = sorted(glob.glob(ROOT + "/**/" + pattern, recursive=True))
    return hits[0] if hits else None


M = {}  # name -> (n, 18) log-probs aligned to train order and LABELS


def add(name, fn):
    try:
        X = fn()
        if X is None:
            print(f"  [skip] {name}: file not found")
            return
        assert X.shape == (len(train), 18), X.shape
        M[name] = X
        print(f"  [ok]   {name}: bal acc {bacc(y, X.argmax(1)):.4f}")
    except Exception as e:  # keep going; report what failed
        print(f"  [fail] {name}: {type(e).__name__}: {e}")


def sidd(key):
    p = find(f"oof__{key}.npz")
    if p is None:
        return None
    z = np.load(p, allow_pickle=True)
    return align(z["lp"], z["ids"], z["labels"])


def honest(reader):
    """kaushikkaushik: lp (5, n, 18), one fold adapter per slice. Held-out fold of a prompt =
    the adapter that fits it worst (lowest mean true-label log-prob)."""
    p = find(f"oof_dump_{reader}.npz")
    if p is None:
        return None
    z = np.load(p, allow_pickle=True)
    lp = np.stack([align(z["lp"][k], z["ids"], z["labels"]) for k in range(z["lp"].shape[0])])
    fit = pd.DataFrame({"g": groups, **{k: lp[k, np.arange(len(y)), y] for k in range(len(lp))}})
    per = fit.groupby("g").mean()
    held = per.values.argmin(1)
    srt = np.sort(per.values, 1)
    print(f"    {reader}: held-out fold sizes {np.bincount(held, minlength=len(lp)).tolist()} (prompts), "
          f"min gap worst->2nd worst {np.min(srt[:, 1] - srt[:, 0]):.3f} nats")
    fold = pd.Series(held, index=per.index)[groups].values
    return lp[fold, np.arange(len(y))]


def zhu(fname, key):
    p = find(fname)
    if p is None:
        return None
    z = np.load(p, allow_pickle=True)
    ids = z["ids"] if "ids" in z.files else None
    if ids is None:
        print(f"    {fname}: no ids, assuming train.csv order (as in the dataset's eval script)")
    return align(z[key], ids, z["labels"] if "labels" in z.files else None)


def folded(fname):
    p = find(fname)
    if p is None:
        return None
    z = np.load(p, allow_pickle=True)
    X = align(z["lp"].astype(np.float64), z["ids"], z["labels"] if "labels" in z.files else None)
    if "y" in z.files:
        yy = pd.Series(z["y"], index=np.asarray(z["ids"]).astype(str))[train.id].values
        assert (yy == y).all(), "y mismatch"
    return X


print("\n== loading members")
add("q38r4", lambda: sidd("q38r4__oof"))
for r in ["q14v5", "q8v5", "ll8v5"]:
    add(f"L24_{r}", lambda r=r: honest(r))
add("l8_mid", lambda: zhu("oof_llama8_midlayer_v2_5f.npz", "logits"))
add("q8_mid", lambda: zhu("oof_q8_midlayer_v4_5f.npz", "logits"))
add("m02_openpool_tfidf", lambda: zhu("oof_m02_open_pool_tfidf.npz", "oof_probs"))
add("native", lambda: folded("native_oof.npz"))
add("stack_tbn", lambda: folded("stack_oof.npz"))


def mix(parts):
    B = sum(w * M[k] for k, w in parts.items() if k in M) / sum(w for k, w in parts.items() if k in M)
    return norm(B)


# Reader bases. L24 hand weights 3/2/1 as in the public stage 1; q38r4 joins at weight 3.
BASES = {"q38r4": M.get("q38r4")}
if all(f"L24_{r}" in M for r in ["q14v5", "q8v5", "ll8v5"]):
    M["L24_321"] = mix({"L24_q14v5": 3, "L24_q8v5": 2, "L24_ll8v5": 1})
    BASES["L24_321"] = M["L24_321"]
    if "q38r4" in M:
        M["readers"] = mix({"q38r4": 3, "L24_q14v5": 3, "L24_q8v5": 2, "L24_ll8v5": 1})
        BASES["readers"] = M["readers"]
if "stack_tbn" in M:
    BASES["stack_tbn"] = M["stack_tbn"]
BASES = {k: v for k, v in BASES.items() if v is not None}

# ---------------------------------------------------------------- 1. member summary
print("\n== 1. members (bal acc | lab acc | hard-class recall)")
for k, X in M.items():
    p = X.argmax(1)
    rec = {m: (p[y == i] == i).mean() for i, m in enumerate(LABELS)}
    hard = "  ".join(f"{g} {np.mean([rec[m] for m in ms]):.2f}" for g, ms in HARD.items())
    print(f"  {k:22s} {bacc(y, p):.4f} | {(lab[p] == lab[y]).mean():.3f} | {hard}")

# ---------------------------------------------------------------- 2. error structure
print("\n== 2. error structure of each base")
for b, X in BASES.items():
    p = X.argmax(1)
    wrong = p != y
    rank = (X > X[np.arange(len(y)), y][:, None]).sum(1)  # 0 = top-1
    srt = np.sort(X, 1)
    margin = srt[:, -1] - srt[:, -2]
    print(f"  {b}: errors {wrong.sum()} ({wrong.mean():.3f}); within-lab share {(lab[p] == lab[y])[wrong].mean():.3f}")
    print(f"    truth rank among errors: 2nd {np.mean(rank[wrong] == 1):.3f}  top-3 {np.mean(rank[wrong] <= 2):.3f}"
          f"  top-5 {np.mean(rank[wrong] <= 4):.3f}")
    q = [10, 25, 50, 75, 90]
    print(f"    top-2 margin (nats) right: {np.percentile(margin[~wrong], q).round(2).tolist()}  "
          f"wrong: {np.percentile(margin[wrong], q).round(2).tolist()}")
    print(f"    errors with margin < 0.5 nat: {np.mean(margin[wrong] < 0.5):.3f};  "
          f"accuracy on rows with margin < 0.5: {1 - wrong[margin < 0.5].mean():.3f}")
    share = {g: np.isin(y[wrong], [LABELS.index(m) for m in ms]).mean() for g, ms in HARD.items()}
    print("    share of errors by true group: " + "  ".join(f"{g} {v:.3f}" for g, v in share.items()))

# ---------------------------------------------------------------- 3. blend gains
W = np.round(np.arange(0, 1.0001, 0.05), 2)
gkf = list(GroupKFold(n_splits=5).split(train, y, groups))


def distinct(L, idx=None):
    """GB's rule: inside each prompt group, distinct labels by max total log-prob."""
    idx = np.arange(len(L)) if idx is None else idx
    out = L[idx].argmax(1)
    g = groups[idx]
    for gv in np.unique(g):
        r = np.where(g == gv)[0]
        if len(r) > 18:
            continue
        rows, cols = linear_sum_assignment(-L[idx][r])
        out[r[rows]] = cols
    return out


def nested(B, X, decide):
    """Pick w on 4 folds, apply on the 5th. Returns OOF predictions and chosen weights."""
    pred = np.zeros(len(y), int)
    ws = []
    for tr, te in gkf:
        sc = [bacc(y[tr], decide((1 - w) * B + w * X, tr)) for w in W]
        w = W[int(np.argmax(sc))]
        ws.append(w)
        pred[te] = decide((1 - w) * B + w * X, te)
    return pred, ws


argmax = lambda L, idx: L[idx].argmax(1)
dist = lambda L, idx: distinct(L, idx)


def err_stats(B, X):
    a, b = B.argmax(1) == y, X.argmax(1) == y
    n11, n00, n10, n01 = (a & b).sum(), (~a & ~b).sum(), (a & ~b).sum(), (~a & b).sum()
    yq = (n11 * n00 - n10 * n01) / max(n11 * n00 + n10 * n01, 1)
    return f"agree {np.mean(B.argmax(1) == X.argmax(1)):.2f}  Yule-Q {yq:.2f}  member right|base wrong {n01 / max(n01 + n00, 1):.3f}"


MEMBERS = [k for k in ["m02_openpool_tfidf", "l8_mid", "q8_mid", "native", "readers", "q38r4"] if k in M]
print("\n== 3. nested blend gains: log-linear (1-w)*base + w*member, w chosen on 4 folds")
rows = []
for b, B in BASES.items():
    for k in MEMBERS:
        if k == b or (b == "readers" and k == "q38r4"):
            continue
        X = M[k]
        for dn, dec in [("argmax", argmax), ("distinct", dist)]:
            base_oof = np.zeros(len(y), int)
            for _, te in gkf:
                base_oof[te] = dec(B, te)
            p, ws = nested(B, X, dec)
            rows.append(dict(base=b, member=k, decide=dn, base_ba=bacc(y, base_oof), blend_ba=bacc(y, p),
                             gain=bacc(y, p) - bacc(y, base_oof), w=np.round(ws, 2).tolist()))
        print(f"  {b:10s} + {k:20s} {err_stats(B, X)}")
R = pd.DataFrame(rows)
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(R.round(4).to_string(index=False))

# ---------------------------------------------------------------- 4. test-like subsamples
print("\n== 4. test-like draws (2-3 answers per prompt, uneven class mix), fixed w = median nested w")
gidx = train.groupby("prompt_id").indices
for b in [k for k in ["readers", "stack_tbn"] if k in BASES]:
    for k in [m for m in ["m02_openpool_tfidf", "l8_mid"] if m in M]:
        sub = R[(R.base == b) & (R.member == k) & (R.decide == "argmax")]
        if sub.empty:
            continue
        w = float(np.median(sub.w.iloc[0]))
        L = (1 - w) * BASES[b] + w * M[k]
        d = []
        for _ in range(200):
            cw = rng.dirichlet(np.full(18, 2.0))
            idx = np.concatenate([rng.choice(g, size=min(rng.integers(2, 4), len(g)), replace=False,
                                             p=cw[y[g]] / cw[y[g]].sum()) for g in gidx.values()])
            if len(np.unique(y[idx])) < 18:
                continue
            d.append([bacc(y[idx], dec(Z, idx)) for dec in (argmax, dist) for Z in (BASES[b], L)])
        d = np.array(d)
        for j, dn in enumerate(["argmax", "distinct"]):
            g = d[:, 2 * j + 1] - d[:, 2 * j]
            print(f"  {b} + {k} (w={w:.2f}) {dn}: base {d[:, 2 * j].mean():.4f}  gain {g.mean():+.4f} "
                  f"[{np.percentile(g, 2.5):+.4f}, {np.percentile(g, 97.5):+.4f}]  n={len(d)}")

# ---------------------------------------------------------------- 5. go/no-go readout
print("\n== 5. readout vs E4 bar (member alone >= 0.50, blend gain >= +0.005)")
for k in ["m02_openpool_tfidf", "l8_mid"]:
    if k in M:
        sub = R[(R.member == k) & (R.base.isin(["readers", "stack_tbn"]))]
        print(f"  proxy {k}: alone {bacc(y, M[k].argmax(1)):.4f}; gains "
              + "; ".join(f"{r.base}/{r.decide} {r.gain:+.4f}" for r in sub.itertuples()))
json.dump(R.to_dict(orient="records"), open("e4_blend_gains.json", "w"), indent=1, default=float)
print("\nwrote e4_blend_gains.json (aggregates only)")
