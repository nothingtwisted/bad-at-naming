"""LCO baseline for Kaggle 'Name That LLM' (our own code, CPU, runs in minutes).
Char/word TF-IDF + typography features -> LinearSVC. Purpose: prove the
push -> commit -> submit -> score loop. Expected public score ~0.33-0.37.
"""
import glob, os, re
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
          "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "kimi-k3", "qwen3.8-max"]

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(f"**/{name}", recursive=True)
    hits = [h for h in hits if "name-that-llm" in h] or hits
    assert hits, f"{name} not found"
    return hits[0]

MARKS = ["\u2014", " \u2014 ", "\u2013", "\u2019", "'", "\u201c", '"', ";", ":", "(", "$", "\\", "*", "`", "?", "!", "\u2026", "..."]

def style(texts):
    rows = []
    for t in texts:
        w = max(len(t.split()), 1)
        sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s]
        sl = [len(s.split()) for s in sents] or [0]
        r = [100.0 * t.count(m) / w for m in MARKS]
        r += [float(m in t) for m in MARKS]
        r += [np.log(w), np.mean(sl), np.std(sl), len(set(t.lower().split())) / w,
              np.mean([len(x) for x in t.split()] or [0]), 100.0 * t.count(",") / w]
        rows.append(r)
    return np.array(rows)

def build(train_txt, test_txt):
    cv = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), sublinear_tf=True, min_df=2, lowercase=False)
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                         lowercase=False, token_pattern=r"\w+|[^\w\s]")
    sc = StandardScaler()
    Xa = hstack([cv.fit_transform(train_txt), wv.fit_transform(train_txt),
                 csr_matrix(sc.fit_transform(style(train_txt)) * 0.3)]).tocsr()
    Xb = hstack([cv.transform(test_txt), wv.transform(test_txt),
                 csr_matrix(sc.transform(style(test_txt)) * 0.3)]).tocsr()
    return Xa, Xb

train = pd.read_csv(find("train.csv"))
test = pd.read_csv(find("test.csv"))
assert set(train["model"]) <= set(LABELS), set(train["model"]) - set(LABELS)
y = train["model"].values

# Prompt-grouped CV (never split randomly: every model answers every prompt).
oof = np.empty(len(train), dtype=object)
for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(train, y, train["prompt_id"]):
    Xa, Xb = build(train["text"].values[tr], train["text"].values[va])
    oof[va] = LinearSVC(C=0.5, class_weight="balanced").fit(Xa, y[tr]).predict(Xb)
print("grouped-CV balanced accuracy:", round(balanced_accuracy_score(y, oof), 4))
print(pd.crosstab(pd.Series(y, name="true"), pd.Series(oof, name="pred")).to_string())

Xa, Xb = build(train["text"].values, test["text"].fillna("").values)
pred = LinearSVC(C=0.5, class_weight="balanced").fit(Xa, y).predict(Xb)
sub = pd.DataFrame({"id": test["id"].values, "model": pred})
assert sub["id"].is_unique and sub["model"].isin(LABELS).all() and sub.notna().all().all()
sub.to_parquet("submission.parquet", index=False)
print("wrote submission.parquet", sub.shape)
