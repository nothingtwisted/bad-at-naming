"""Cousin likelihood eval (CPU): reads feat_*.parquet saved by lco-cousin-lik and measures added value
over the public reader OOF blend. Prints aggregates only."""
import glob, json, os, time
import numpy as np, pandas as pd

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
feats = []
for tag in ["gptoss", "gemma4"]:
    hits = glob.glob(f"{ROOT}/**/feat_{tag}.parquet", recursive=True)
    print(tag, hits)
    if hits:
        feats.append(pd.read_parquet(hits[0]))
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
# heads already saved by lco-cousin-lik
if False: json.dump({"max_tok": MAX_TOK, "user_msg": "Write a short paragraph.", "heads": heads},
          open(f"{OUTDIR}/cousin_heads.json", "w"))
print(f"\nsaved heads for {list(heads)}; total {time.time() - T0:.0f}s")


# Fusion on top of the train-fitted reader head (closer to the stack, which also fits on train).
Rh = norm(base)
print("\nlate fusion into the TRAIN-FITTED reader head (base bal acc %.4f)" % balanced_accuracy_score(y, Rh.argmax(1)))
for f in feats:
    tag = f.columns[0].split(":")[0]
    lab = {"gemma4": "gemini", "gptoss": "gpt"}[tag]
    C = norm(cv(np.hstack([f.loc[train.id].values, lens]), f"{tag} alone (again)"))
    sub = np.isin(y, np.where(labs == lab)[0])
    for a in [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        pl = blend(Rh, C, a, lab).argmax(1)
        rec = {LABELS[k].split("-", 1)[1]: round((pl[y == k] == k).mean(), 2) for k in np.where(labs == lab)[0]}
        print(f"  {tag} a={a:.2f} within-{lab}: bal acc {balanced_accuracy_score(y, pl):.4f}  {lab} rows acc {(pl[sub] == y[sub]).mean():.3f}  {rec}", flush=True)
