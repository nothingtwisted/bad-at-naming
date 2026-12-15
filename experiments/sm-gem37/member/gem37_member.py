"""Follow-ups to lco-gem37 (SM):
  1. A 3.7-vs-3.8 surface member trained on public pool text, added to the full stack's 3.7/3.8 decisions on the
     stack OOF (tbn12321), weight chosen nested by prompt. Several training sets, incl. host rows in-fold.
  2. tongyuexiao/ntl-gemini-flash-37-38-collection: provenance, overlap with the pool, matched pairs as training set.
CPU only. Prints aggregates only.
"""
import glob, hashlib, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score as bacc
from scipy.sparse import hstack

pd.set_option("display.width", 220, "display.max_columns", 30)
ROOT = "/kaggle/input"
A, B = "gemini-3.7-flash", "gemini-3.8-flash"
LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
          "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3",
          "qwen3.8-max"]
I6, I7, I8 = LABELS.index("gemini-3.6-flash"), LABELS.index(A), LABELS.index(B)
rng = np.random.default_rng(0)


def find(p: str) -> list[str]:
    return sorted(glob.glob(ROOT + "/**/" + p, recursive=True))


def h(t: str) -> str:
    return hashlib.md5(re.sub(r"\W+", " ", str(t).lower()).strip().encode()).hexdigest()


train = pd.read_csv(find("name-that-llm/train.csv")[0], dtype={"id": str})
y = train.model.map({m: i for i, m in enumerate(LABELS)}).values
groups = train.prompt_id.values
n = len(y)

z = np.load(find("stack_oof.npz")[0], allow_pickle=True)
ids = np.asarray(z["ids"]).astype(str)
lp = z["lp"].astype(np.float64)[pd.Series(np.arange(len(ids)), index=ids)[train.id].values]
if "labels" in z.files:
    lp = lp[:, [list(np.asarray(z["labels"]).astype(str)).index(m) for m in LABELS]]
lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
ps = lp.argmax(1)
base = bacc(y, ps)
rec = lambda p: {k: round(float(np.mean(p[y == i] == i)), 3) for k, i in [("3.6", I6), ("3.7", I7), ("3.8", I8)]}
print(f"stack OOF bacc {base:.4f}  trio recall {rec(ps)}")
pair = np.isin(y, [I7, I8])
print(f"stack's own 3.7-vs-3.8 AUC on true 3.7/3.8 rows: {roc_auc_score(y[pair] == I7, (lp[:, I7] - lp[:, I8])[pair]):.3f}")

# ---------------------------------------------------------------- data
pool = pd.read_parquet(find("ntl_open_pool.parquet")[0], columns=["text", "model", "source_dataset", "gen_route"])
pool = pool[pool.model.isin([A, B])].reset_index(drop=True)
tdir = [p for p in find("*") if "ntl-gemini-flash-37-38-collection" in p][0]
tp = pd.read_csv(glob.glob(tdir + "/**/passages.csv", recursive=True)[0])
tv = pd.read_csv(glob.glob(tdir + "/**/provenance.csv", recursive=True)[0])
print("\n== 2. tongyuexiao collection")
print("passages cols", list(tp.columns), "| provenance cols", list(tv.columns))
mcol = "model" if "model" in tp.columns else [c for c in tp.columns if "model" in c.lower()][0]
tp = tp.rename(columns={mcol: "model"})
print(tp.model.value_counts().to_dict(), "| pairs", tp.pair_id.notna().sum() // 2 if "pair_id" in tp.columns else "n/a")
tp = tp.merge(tv, on="id", how="left", suffixes=("", "_prov")) if "id" in tv.columns else tp
for c in [c for c in tv.columns if c != "id" and tv[c].nunique() < 40]:
    print(f"-- {c}\n", tp.groupby([c, "model"], dropna=False).size().unstack(fill_value=0).to_string())
pool_h, train_h = set(pool.text.map(h)), set(train.text.map(h))
tp["h"] = tp.text.map(h)
print(f"overlap with pool 3.7/3.8 rows: {tp.h.isin(pool_h).mean():.3f};  with host train: {tp.h.isin(train_h).sum()} rows")

# ---------------------------------------------------------------- 1. member
SETS = {
    "pool:c0nn1e": pool[pool.source_dataset == "c0nn1e/ntl-gemini-37-38-flash-matched-pairs"],
    "pool:c0nn1e+davidpiln": pool[pool.source_dataset.isin(["c0nn1e/ntl-gemini-37-38-flash-matched-pairs",
                                                             "davidpiln/ntl-vertex-gemini-gen"])],
    "pool:vertex routes": pool[pool.gen_route.fillna("").str.contains("vertex", case=False)],
    "pool:all 3.7/3.8": pool,
    "tyx:all": tp,
    "tyx:pairs only": tp[tp.pair_id.notna()] if "pair_id" in tp.columns else tp.iloc[:0],
}


def cap(d: pd.DataFrame, k: int = 6000) -> pd.DataFrame:
    return pd.concat([g.sample(min(len(g), k), random_state=0) for _, g in d.groupby("model")])


def fit_member(d: pd.DataFrame):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60_000).fit(d.text)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=120_000).fit(d.text)
    X = lambda t: hstack([w.transform(t), c.transform(t)]).tocsr()
    m = LogisticRegression(C=2, max_iter=4000).fit(X(d.text), (d.model == A).astype(int))
    return lambda t: m.decision_function(X(t))


gate = np.isin(ps, [I7, I8])
print(f"\n== 1. member on the stack's 3.7/3.8 rows ({gate.sum()} rows where the stack says 3.7 or 3.8)")
A_GRID = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]


def apply(zl: np.ndarray, a: float, rows: np.ndarray) -> np.ndarray:
    out = lp.copy()
    out[rows, I7] += a * zl[rows] / 2
    out[rows, I8] -= a * zl[rows] / 2
    return out.argmax(1)


def nested(zl: np.ndarray) -> tuple[float, list[float], np.ndarray]:
    pred = ps.copy()
    picked = []
    for tr, te in GroupKFold(5).split(np.zeros(n), y, groups):
        zc = zl - np.median(zl[tr][gate[tr]])
        best = max(A_GRID, key=lambda a: bacc(y[tr], apply(zc, a, tr[gate[tr]])[tr]))
        picked.append(best)
        pred[te] = apply(zc, best, te[gate[te]])[te]
    return bacc(y, pred) - base, picked, pred


def boot(pred: np.ndarray, B: int = 400) -> tuple[float, float]:
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    d = []
    for _ in range(B):
        r = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        d.append(bacc(y[r], pred[r]) - bacc(y[r], ps[r]))
    return tuple(np.percentile(d, [2.5, 97.5]).round(4))


print("set | train rows (3.7/3.8) | member host AUC | corr with stack log-odds | nested d_bacc [boot] | a picked | trio recall | oracle best a, d")
for name, d in SETS.items():
    d = d[~d.text.map(h).isin(train_h)]
    if d.model.nunique() < 2:
        print(f"{name}: skipped"); continue
    d = cap(d)
    zl = fit_member(d)(train.text)
    auc = roc_auc_score(y[pair] == I7, zl[pair])
    cor = np.corrcoef(zl[pair], (lp[:, I7] - lp[:, I8])[pair])[0, 1]
    dd, picked, pred = nested(zl)
    zc = zl - np.median(zl[gate])
    orc = max(A_GRID, key=lambda a: bacc(y, apply(zc, a, np.flatnonzero(gate))))
    od = bacc(y, apply(zc, orc, np.flatnonzero(gate))) - base
    vc = d.model.value_counts()
    print(f"{name:24s} | {vc.get(A, 0)}/{vc.get(B, 0)} | {auc:.3f} | {cor:+.2f} | {dd:+.4f} {boot(pred)} | {picked} | {rec(pred)} | {orc}, {od:+.4f}")

# host rows added in-fold (member refit per outer fold on pool c0nn1e+davidpiln + host 3.7/3.8 rows of the train folds)
print("\nwith host 3.7/3.8 rows added in-fold (pool c0nn1e+davidpiln, host rows x5 weight by repetition)")
base_set = cap(SETS["pool:c0nn1e+davidpiln"])
zl = np.zeros(n)
for tr, te in GroupKFold(5).split(np.zeros(n), y, groups):
    hh = train.iloc[tr][np.isin(y[tr], [I7, I8])][["text", "model"]]
    zl[te] = fit_member(pd.concat([base_set[["text", "model"]]] + [hh] * 5))(train.text.iloc[te])
dd, picked, pred = nested(zl)
print(f"  member host AUC {roc_auc_score(y[pair] == I7, zl[pair]):.3f}  nested d_bacc {dd:+.4f} {boot(pred)}  a {picked}  trio {rec(pred)}")
