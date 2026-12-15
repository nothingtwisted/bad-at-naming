"""Time budget -> GLM coverage (AK): is more GLM-stage coverage worth anything?

The 0.738 stack (banany338 fork) scores GLM-5.3 INT4 + GLM-5.3-Flash likelihoods only on the
rows with the most GLM-pair mass. Coverage = min(40% ceiling, 184k token cap, time left before
8.8 h). Rough arithmetic from the Flash cost model says time binds first (~23%).
This script replays the GLM blend on train, prompt-grouped OOF, at coverage 0..100%, so we can
see what extra coverage buys.

Replay (copied from the fork's paired_reader.py / v1_stage.py, primary "streamed" route):
  X = pb_train_int4_d9.parquet[spec.features_54 + spec.features_61]  (115 paired features)
  ll_18 = predict_pb115 (LR C=0.025 + 3 LightGBM), fitted out-of-fold by prompt (5 folds)
  delta = compute_hybrid_delta(zl, ll, W=1.5, h_ref=0.5692, alpha=0.55, marg_w=1.2, marg_href=0.9)
          + the fork's 0.10 ramp on queue positions 30-40%
  queue order = descending GLM-pair mass of the base; rows in the top c% get delta.
Bases (pre-GLM proxies; the real pre-GLM logits also include prompt DP / Gaussian evidence):
  q38r4, readers (q38r4 + L24 3/3/2/1, as in E4), readers+native (native share 0.40 as in the stack).
CPU only. Prints aggregates only (no per-row content).
"""
import glob, json, os
import numpy as np, pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GroupKFold

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
          "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "kimi-k3", "qwen3.8-max"]
ROOT = os.environ.get("AK_INPUT", "/kaggle/input")
G53, GF, FAB = LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash"), LABELS.index("claude-fable-5")
W, H_REF, ALPHA, MARG_W, MARG_HREF = 1.5, 0.5692304418233374, 0.55, 1.2, 0.90
COVS = [0.0, 0.10, 0.15, 0.20, 0.23, 0.26, 0.29, 0.32, 0.36, 0.40, 0.50, 0.60, 0.80, 1.0]
rng = np.random.default_rng(0)


def find(pattern):
    hits = sorted(glob.glob(ROOT + "/**/" + pattern, recursive=True))
    return hits[0] if hits else None


train = pd.read_csv(find("name-that-llm/train.csv"), dtype={"id": str})
assert LABELS == sorted(train.model.unique())
y = train.model.map({m: i for i, m in enumerate(LABELS)}).values
groups = train.prompt_id.values
print("train", train.shape, "prompts", train.prompt_id.nunique())


# ---------- helpers copied from the fork (v1_stage.py) ----------
def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if entropy(log_softmax(z * mid, 1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def marginal_logodds(ll_18):
    non = np.ones(18, bool); non[[G53, GF]] = False
    p18 = np.clip(np.exp(ll_18), 1e-8, 1.0)
    p_other = np.clip(p18[:, non].sum(1), 1e-8, 1.0)
    prior = np.log(1.0 / non.sum())
    out = np.zeros_like(ll_18)
    for c in (G53, GF):
        out[:, c] = np.log(p18[:, c]) - (np.log(p_other) + prior)
    return out


def predict_pb115(X_tr, yy, X_te):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    sc = StandardScaler().fit(X_tr)
    a, b = sc.transform(X_tr), sc.transform(X_te)
    p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, yy).predict_proba(b)
    p_gb = []
    for sd in (42, 1042, 2042):
        p_gb.append(lgb.LGBMClassifier(objective="multiclass", num_class=18, n_estimators=220,
                    learning_rate=0.03, num_leaves=15, min_child_samples=25, subsample=0.8,
                    colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=sd,
                    verbose=-1, n_jobs=4).fit(a, yy).predict_proba(b))
    return np.log(np.clip(0.55 * p_lr + 0.45 * np.mean(p_gb, 0), 1e-8, 1.0))


# ---------- GLM member OOF ----------
spec = json.load(open(find("ntl-prefixb-full-115/**/spec.json") or find("spec.json")))
assert spec["format"] == "ntl-prefixb-115-v1"
cols = spec["features_54"] + spec["features_61"]
df = pd.read_parquet(find("pb_train_int4_d9.parquet")).set_index("id").loc[train.id]
X = df[cols].to_numpy(np.float64)
assert X.shape == (len(train), 115) and np.isfinite(X).all()
ntok = df["glm53:n_tok"].to_numpy(int)
LL = np.zeros((len(train), 18))
for tr, te in GroupKFold(5).split(X, y, groups):
    LL[te] = predict_pb115(X[tr], y[tr], X[te])
print(f"GLM member alone (OOF): bal acc {bacc(y, LL.argmax(1)):.4f}; "
      f"glm-pair recall {np.isin(LL.argmax(1)[np.isin(y, [G53, GF])], [G53, GF]).mean():.3f}")
LM3 = marginal_logodds(LL)


# ---------- bases ----------
def norm(Z):
    Z = np.asarray(Z, np.float64)
    if np.all(Z >= 0) and np.allclose(Z.sum(1), 1, atol=1e-3):
        Z = np.log(np.clip(Z, 1e-12, None))
    return Z - np.logaddexp.reduce(Z, 1, keepdims=True)


def align(Z, ids, labs=None):
    ids = np.asarray(ids).astype(str)
    Z = Z[pd.Series(np.arange(len(ids)), index=ids)[train.id].values]
    if labs is not None:
        Z = Z[:, [list(np.asarray(labs).astype(str)).index(m) for m in LABELS]]
    return norm(Z)


M = {}
z = np.load(find("oof__q38r4__oof.npz"), allow_pickle=True)
M["q38r4"] = align(z["lp"], z["ids"], z["labels"])
for r in ["q14v5", "q8v5", "ll8v5"]:
    p = find(f"oof_dump_{r}.npz")
    if p is None:
        continue
    z = np.load(p, allow_pickle=True)
    lp = np.stack([align(z["lp"][k], z["ids"], z["labels"]) for k in range(z["lp"].shape[0])])
    per = pd.DataFrame({"g": groups, **{k: lp[k, np.arange(len(y)), y] for k in range(len(lp))}}).groupby("g").mean()
    fold = pd.Series(per.values.argmin(1), index=per.index)[groups].values  # held-out = worst fit (as in E4)
    M[f"L24_{r}"] = lp[fold, np.arange(len(y))]
p = find("native_oof.npz")
if p:
    z = np.load(p, allow_pickle=True)
    M["native"] = align(z["lp"].astype(np.float64), z["ids"], z["labels"] if "labels" in z.files else None)
BASES = {"q38r4": M["q38r4"]}
if all(f"L24_{r}" in M for r in ["q14v5", "q8v5", "ll8v5"]):
    rd = norm((3 * M["q38r4"] + 3 * M["L24_q14v5"] + 2 * M["L24_q8v5"] + M["L24_ll8v5"]) / 9)
    BASES["readers"] = rd
    if "native" in M:
        BASES["readers+native"] = norm(0.6 * rd + 0.4 * M["native"])
for k, v in BASES.items():
    print(f"base {k}: bal acc {bacc(y, v.argmax(1)):.4f}")


# ---------- replay ----------
def apply_glm(zl, cov, idx=None):
    """Blend GLM evidence into the top `cov` share of rows by GLM-pair mass. idx: row subset."""
    if idx is None:
        idx = np.arange(len(zl))
    zl = zl[idx]; ll = LL[idx]; lm3 = LM3[idx]
    out = zl.copy()
    n_sel = int(cov * len(zl))
    if n_sel == 0:
        return out, np.zeros(len(zl), bool)
    order = np.argsort(-np.exp(zl[:, [G53, GF]]).sum(1), kind="stable")
    sel = order[:n_sel]
    tp18 = match_temperature(zl, H_REF); w18 = W / tp18
    tp3 = match_temperature(zl, MARG_HREF); w3 = MARG_W / tp3
    delta = (1 - ALPHA) * w18 * ll[sel] + ALPHA * w3 * lm3[sel]
    ramp = np.clip((np.arange(n_sel) / len(zl) - 0.30) / 0.10, 0, 1)
    delta += 0.10 * ramp[:, None] * (w3 * lm3[sel] - w18 * ll[sel])
    out[sel] = zl[sel] + delta
    mask = np.zeros(len(zl), bool); mask[sel] = True
    return out, mask


def recall(pred, c):
    m = y == c
    return (pred[m] == c).mean()


# Flash time model of the fork (paired_reader.queue_size + reserves), scaled to 4,000 test rows.
def stage_seconds(cov, zl):
    order = np.argsort(-np.exp(zl[:, [G53, GF]]).sum(1), kind="stable")
    n = int(cov * len(zl))
    toks = np.minimum(ntok[order[:n]], 512)
    s = 4000 / len(zl)
    flash = 1.25 * (870.0 + 0.0141 * s * (toks + 29).sum())
    return 1450 + 145 + flash, s * (toks + 1).sum()


print("\n== 1. coverage sweep (full train, all rows)")
R = []
for b, zl in BASES.items():
    print(f"\n-- base {b}")
    print(" cov   bal_acc  gain   fable  glm53  glmfl  changed  glm+fable_rows_in_queue  est_GLM_stage_s  token_pos(4k)")
    gf_rows = np.isin(y, [G53, GF, FAB])
    base_acc = bacc(y, zl.argmax(1))
    for c in COVS:
        z2, mask = apply_glm(zl, c)
        pr = z2.argmax(1)
        a = bacc(y, pr)
        secs, pos = stage_seconds(c, zl)
        R.append(dict(base=b, cov=c, bacc=a, gain=a - base_acc, fable=recall(pr, FAB),
                      glm53=recall(pr, G53), glmfl=recall(pr, GF), secs=secs, pos=pos))
        print(f" {c:4.2f}  {a:.4f}  {a - base_acc:+.4f}  {recall(pr, FAB):.3f}  {recall(pr, G53):.3f}  "
              f"{recall(pr, GF):.3f}  {(pr != zl.argmax(1)).mean():6.3f}   "
              f"{mask[gf_rows].mean():.3f}                    {secs:7.0f}          {pos:8.0f}")

print("\n== 2. increments with prompt bootstrap (1000 draws), readers+native base if present")
bname = "readers+native" if "readers+native" in BASES else ("readers" if "readers" in BASES else "q38r4")
zl = BASES[bname]
PAIRS = [(0.23, 0.29), (0.23, 0.32), (0.23, 0.40), (0.29, 0.40), (0.32, 0.40), (0.40, 0.60), (0.0, 0.23)]
preds = {c: apply_glm(zl, c)[0].argmax(1) for c in sorted({c for p in PAIRS for c in p})}
up = np.unique(groups)
gi = {g: np.flatnonzero(groups == g) for g in up}
for lo, hi in PAIRS:
    d0 = bacc(y, preds[hi]) - bacc(y, preds[lo])
    ds = []
    for _ in range(1000):
        idx = np.concatenate([gi[g] for g in rng.choice(up, len(up))])
        ds.append(bacc(y[idx], preds[hi][idx]) - bacc(y[idx], preds[lo][idx]))
    q = np.percentile(ds, [2.5, 97.5])
    print(f" {bname}: cov {lo:.2f} -> {hi:.2f}: {d0:+.4f}  95% [{q[0]:+.4f}, {q[1]:+.4f}]")

print("\n== 3. test-like draws (2-3 answers per prompt, coverage by rank inside the draw), 200 draws")
for b, zl in BASES.items():
    acc = {c: [] for c in [0.0, 0.23, 0.29, 0.32, 0.40, 0.60]}
    for _ in range(200):
        idx = np.concatenate([rng.choice(gi[g], rng.integers(2, 4), replace=False) for g in up])
        for c in acc:
            acc[c].append(bacc(y[idx], apply_glm(zl, c, idx)[0].argmax(1)))
    m = {c: np.mean(v) for c, v in acc.items()}
    print(f" {b}: " + "  ".join(f"{c:.2f}:{m[c]:.4f}" for c in m)
          + f"   (0.23->0.32 {m[0.32] - m[0.23]:+.4f}, 0.23->0.40 {m[0.40] - m[0.23]:+.4f})")

os.makedirs("/kaggle/working", exist_ok=True)
pd.DataFrame(R).to_csv("/kaggle/working/glm_cov_sweep.csv", index=False)  # aggregates only
print("\nwrote glm_cov_sweep.csv (aggregates only)")
