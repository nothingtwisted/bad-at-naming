"""Is the public pool's gemini-3.7-flash text really 3.8? (SM, from GB's routing finding)

Google routes gemini-3.7-flash requests to 3.8 (third-party date: 2026-10-08). If pool generators asked for
3.7 after that, their "3.7" rows are 3.8 text. Tests:
  1. Pool metadata for 3.7/3.8 rows: sources, any date / model-version / generation columns.
  2. Fit 3.7-vs-3.8 on HOST train rows only (150 + 150, prompt-grouped CV for its own accuracy), then score
     pool rows labelled 3.7 and 3.8, per source and per date bucket. If "3.7" rows score like 3.8 rows, they
     are mislabelled (or host 3.7 is not reachable by the public API at all).
  3. Reverse: fit on each pool source's 3.7-vs-3.8 rows, test on host rows (does its 3.7 label transfer?).
CPU only. Prints aggregates only (no passage text).
"""
import glob, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack

pd.set_option("display.width", 220, "display.max_columns", 50, "display.max_rows", 200)
ROOT = "/kaggle/input"
A, B = "gemini-3.7-flash", "gemini-3.8-flash"


def find(p: str) -> list[str]:
    return sorted(glob.glob(ROOT + "/**/" + p, recursive=True))


train = pd.read_csv(find("name-that-llm/train.csv")[0])
host = train[train.model.isin([A, B])].reset_index(drop=True)
yh = (host.model == A).astype(int).values
print("host rows", host.model.value_counts().to_dict())

pool = pd.read_parquet(find("ntl_open_pool.parquet")[0])
print("\n== 1. pool columns")
print(pool.dtypes.to_string())
gp = pool[pool.model.isin([A, B])].copy()
print("\npool 3.7/3.8 rows", gp.model.value_counts().to_dict())
print("\nby source (rows per label)")
print(gp.groupby(["source_dataset", "model"]).size().unstack(fill_value=0).sort_values(A, ascending=False).to_string())

meta_cols = [c for c in pool.columns if re.search(r"date|time|creat|version|gen|api|route|provider|endpoint|temp|flag|kb", c, re.I)
             and c not in ("text",)]
print("\nmetadata-like columns:", meta_cols)
for c in meta_cols:
    v = gp[c]
    if v.nunique() <= 40:
        print(f"\n-- {c} by label\n", gp.groupby([c, "model"], dropna=False).size().unstack(fill_value=0).to_string())
    else:
        print(f"\n-- {c}: {v.nunique()} distinct; sample by label:",
              {m: gp.loc[gp.model == m, c].dropna().astype(str).str[:40].value_counts().head(5).to_dict() for m in (A, B)})

date_col = next((c for c in meta_cols if re.search(r"date|time|creat", c, re.I)), None)
if date_col is not None:
    gp["_d"] = pd.to_datetime(gp[date_col], errors="coerce", utc=True)
    print(f"\ndate column {date_col}: parsed {gp._d.notna().mean():.2f}")
    print(gp.assign(m=gp._d.dt.to_period("W").astype(str)).groupby(["m", "model"]).size().unstack(fill_value=0).to_string())


def feats(fit_text: pd.Series):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50_000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=100_000)
    w.fit(fit_text), c.fit(fit_text)
    return lambda t: hstack([w.transform(t), c.transform(t)]).tocsr()


print("\n== 2. host-fitted 3.7-vs-3.8 classifier")
oof = np.zeros(len(host))
for tr, te in GroupKFold(5).split(host, yh, host.prompt_id):
    f = feats(host.text.iloc[tr])
    m = LogisticRegression(C=3, max_iter=3000).fit(f(host.text.iloc[tr]), yh[tr])
    oof[te] = m.predict_proba(f(host.text.iloc[te]))[:, 1]
print(f"host grouped-CV AUC {roc_auc_score(yh, oof):.3f}  acc {np.mean((oof > .5) == yh):.3f}")

f = feats(host.text)
m = LogisticRegression(C=3, max_iter=3000).fit(f(host.text), yh)
gp["p37"] = m.predict_proba(f(gp.text))[:, 1]
print("\nmean P(3.7 | host model) on pool rows, by label (host OOF reference: "
      f"true 3.7 {oof[yh == 1].mean():.3f}, true 3.8 {oof[yh == 0].mean():.3f})")
print(gp.groupby("model").p37.describe().to_string())
print("\nby source and label (sources with >= 50 rows of a label)")
t = gp.groupby(["source_dataset", "model"]).p37.agg(["size", "mean"])
print(t[t["size"] >= 50].unstack().round(3).to_string())
lab = gp[gp.model.isin([A, B])]
print(f"\npool AUC of host classifier (3.7 vs 3.8 labels): {roc_auc_score(lab.model == A, lab.p37):.3f}")
if date_col is not None:
    cut = pd.Timestamp("2026-10-08", tz="UTC")
    for name, sub in [("before 2026-10-08", gp[gp._d < cut]), ("on/after", gp[gp._d >= cut]), ("no date", gp[gp._d.isna()])]:
        if sub.model.nunique() == 2 and len(sub) >= 50:
            print(f"  {name:18s} rows {len(sub):6d}  AUC {roc_auc_score(sub.model == A, sub.p37):.3f}  "
                  f"mean p37: 3.7 {sub.loc[sub.model == A, 'p37'].mean():.3f}  3.8 {sub.loc[sub.model == B, 'p37'].mean():.3f}")

print("\n== 3. reverse: fit on each pool source's 3.7-vs-3.8 rows, test on host rows")
for src, sub in gp.groupby("source_dataset"):
    n = sub.model.value_counts()
    if len(n) < 2 or n.min() < 100:
        continue
    sub = sub.groupby("model", group_keys=False).apply(lambda d: d.sample(min(len(d), 3000), random_state=0))
    f2 = feats(sub.text)
    m2 = LogisticRegression(C=3, max_iter=3000).fit(f2(sub.text), (sub.model == A).astype(int))
    p = m2.predict_proba(f2(host.text))[:, 1]
    print(f"  {src:55s} 3.7 {n.get(A, 0):5d} / 3.8 {n.get(B, 0):5d}  -> host AUC {roc_auc_score(yh, p):.3f}")

for extra in find("*gemini-flash-37-38*") + find("*gemini*37*38*"):
    print("\nextra file found:", extra)
