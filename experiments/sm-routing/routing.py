"""Routing feasibility (SM): if rows where the first three stage-1 readers (q14v5, q8v5, ll8v5) are
confident skip every later stage, how much balanced accuracy is lost vs the full stack?

Gate = L24 3/2/1 blend (honest fold-recovered OOF). Reference = public full-stack OOF (tbn12321).
For gated rows we replace the stack answer with the gate answer and measure the drop.
Variant "protect": never gate rows the GLM stage cares about (gate argmax in fable/GLM, or GLM-family mass
above a cap), since that stage is the one we want to give more time to.
CPU only. Prints aggregates only.
"""
import glob
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bacc

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
          "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "kimi-k3", "qwen3.8-max"]
GLMISH = [LABELS.index(m) for m in ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]]
ROOT = "/kaggle/input"
rng = np.random.default_rng(0)

train = pd.read_csv(glob.glob(ROOT + "/**/name-that-llm/train.csv", recursive=True)[0], dtype={"id": str})
assert LABELS == sorted(train.model.unique())
y = train.model.map({m: i for i, m in enumerate(LABELS)}).values
groups = train.prompt_id.values
words = train.text.str.split().str.len().values
n = len(y)


def find(p):
    h = sorted(glob.glob(ROOT + "/**/" + p, recursive=True))
    assert h, p
    return h[0]


def norm(X):
    X = np.asarray(X, dtype=np.float64)
    if np.all(X >= 0) and np.allclose(X.sum(1), 1, atol=1e-3):
        X = np.log(np.clip(X, 1e-12, None))
    return X - np.logaddexp.reduce(X, axis=1, keepdims=True)


def align(X, ids, labs=None):
    ids = np.asarray(ids).astype(str)
    X = X[pd.Series(np.arange(len(ids)), index=ids)[train.id].values]
    if labs is not None:
        X = X[:, [list(np.asarray(labs).astype(str)).index(m) for m in LABELS]]
    return norm(X)


def honest(r: str) -> np.ndarray:
    z = np.load(find(f"oof_dump_{r}.npz"), allow_pickle=True)
    lp = np.stack([align(z["lp"][k], z["ids"], z["labels"]) for k in range(z["lp"].shape[0])])
    per = pd.DataFrame({"g": groups, **{k: lp[k, np.arange(n), y] for k in range(len(lp))}}).groupby("g").mean()
    fold = pd.Series(per.values.argmin(1), index=per.index)[groups].values
    return lp[fold, np.arange(n)]


L = {r: honest(r) for r in ["q14v5", "q8v5", "ll8v5"]}
gate_lp = norm((3 * L["q14v5"] + 2 * L["q8v5"] + 1 * L["ll8v5"]) / 6)
z = np.load(find("stack_oof.npz"), allow_pickle=True)
stack_lp = align(z["lp"], z["ids"], z["labels"] if "labels" in z.files else None)

P = np.exp(gate_lp)
pg, ps = gate_lp.argmax(1), stack_lp.argmax(1)
conf = P.max(1)
agree3 = (L["q14v5"].argmax(1) == pg) & (L["q8v5"].argmax(1) == pg) & (L["ll8v5"].argmax(1) == pg)
glm_mass = P[:, GLMISH].sum(1)
base = bacc(y, ps)
print(f"n {n}  gate (L24 3/2/1) {bacc(y, pg):.4f}  stack {base:.4f}  stack-gate agreement {np.mean(pg == ps):.3f}")


def boot_delta(mask: np.ndarray, B: int = 500) -> tuple[float, float]:
    """Prompt-level bootstrap of bacc(routed) - bacc(stack)."""
    routed = np.where(mask, pg, ps)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    d = []
    for _ in range(B):
        rows = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        d.append(bacc(y[rows], routed[rows]) - bacc(y[rows], ps[rows]))
    return tuple(np.percentile(d, [2.5, 97.5]))


print("\nrule | thr | coverage | gate acc on gated | stack acc on gated | disagree | d_bacc [95% prompt boot]")
for rule in ["conf", "conf+agree3", "conf+agree3+protect"]:
    for t in [0.80, 0.90, 0.95, 0.98, 0.99]:
        m = conf >= t
        if "agree3" in rule:
            m &= agree3
        if "protect" in rule:
            m &= ~np.isin(pg, GLMISH) & (glm_mass < 0.02)
        if m.sum() == 0:
            continue
        d = bacc(y, np.where(m, pg, ps)) - base
        lo, hi = boot_delta(m)
        print(f"{rule:22s} {t:.2f} | {m.mean():.3f} | {np.mean(pg[m] == y[m]):.4f} | {np.mean(ps[m] == y[m]):.4f} | "
              f"{np.mean(pg[m] != ps[m]):.3f} | {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

print("\nper-class coverage, conf+agree3+protect at 0.95 (share of each true class that is gated; gate acc)")
m = (conf >= 0.95) & agree3 & ~np.isin(pg, GLMISH) & (glm_mass < 0.02)
for i, lab in enumerate(LABELS):
    k = y == i
    print(f"  {lab:24s} gated {m[k].mean():.2f}  gate acc on gated {np.mean(pg[k & m] == i) if (k & m).any() else float('nan'):.3f}")

print("\ncoverage by length bucket (same rule)")
for lo_, hi_ in [(0, 60), (60, 160), (160, 10_000)]:
    k = (words >= lo_) & (words < hi_)
    print(f"  {lo_}-{hi_} words: rows {k.sum()}  gated {m[k].mean():.2f}")

print("\nGLM-mass ordering: share of fable/GLM rows inside the top-x% of rows by gate GLM mass")
order = np.argsort(-glm_mass)
isg = np.isin(y, GLMISH)
for c in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8]:
    top = order[: int(c * n)]
    print(f"  cover {c:.1f}: captures {isg[top].sum() / isg.sum():.3f} of fable+GLM rows; stack acc on those {np.mean(ps[top] == y[top]):.3f}")
