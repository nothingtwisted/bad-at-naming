# Run 13 (GB, Dec 15). Runs in a Kaggle notebook with the competition data and the public dataset
# tbn12321/ntl-stack-oof attached. Prints aggregates only. Self-contained: no earlier cells needed.
# Question: on a full public stack's out-of-fold predictions (0.797 on train), does a small layer
# fitted on train add anything, (A) over all 18 labels, (B) inside the Gemini Flash trio only?
import glob
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

tr = pd.read_csv(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True)[0], dtype={'id': str})
hit = glob.glob('/kaggle/input/**/stack_oof.npz', recursive=True)
assert hit, 'attach dataset tbn12321/ntl-stack-oof (Add Input > Datasets)'
z = np.load(hit[0], allow_pickle=True)
print('Keys in file:', z.files)
LAB = sorted(tr.model.unique())
zl = [str(m) for m in z['labels']]
assert sorted(zl) == LAB and len(LAB) == 18
pos = pd.Series(np.arange(len(z['ids'])), index=np.asarray(z['ids']).astype(str))
assert pos.index.is_unique and set(pos.index) == set(tr.id), 'ids do not match train'
S = log_softmax(z['lp'].astype(float)[pos[tr.id].values][:, [zl.index(m) for m in LAB]], axis=1)
yi = tr.model.map({m: i for i, m in enumerate(LAB)}).values
base_pred = S.argmax(axis=1)
base = balanced_accuracy_score(yi, base_pred)
print(f'Stack OOF balanced accuracy: {base:.4f} (teammate measured 0.7969)')
assert abs(base - 0.797) < 0.01, 'score differs: check alignment'

texts = tr.text.fillna('').astype(str).values
loglen = np.log1p(np.array([len(t.split()) for t in texts]))[:, None]
prompts = tr.prompt_id.values
uniq = np.unique(prompts)
TRIO = [LAB.index(m) for m in ['gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash']]

def folds(seed):
    """Five folds, every prompt wholly inside one fold."""
    order = np.random.default_rng(seed).permutation(len(uniq))
    f = pd.Series(order % 5, index=uniq)[prompts].values
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(5)]

def recall(pred, k):
    return np.mean(pred[yi == k] == k)

print('\nA. Layer over all 18 labels (features: 18 stack log-probs + log length), 3 repeats of grouped 5-fold')
XA = np.hstack([S, loglen])
for C in [0.03, 0.3, 3.0]:
    gains = []
    for seed in range(3):
        pred = np.empty(len(yi), dtype=int)
        for a, b in folds(seed):
            mu, sd = XA[a].mean(axis=0), XA[a].std(axis=0) + 1e-9
            clf = LogisticRegression(C=C, max_iter=2000).fit((XA[a] - mu) / sd, yi[a])
            pred[b] = clf.predict((XA[b] - mu) / sd)
        gains.append(balanced_accuracy_score(yi, pred) - base)
    print(f'  C={C:<5} mean gain {np.mean(gains):+.4f} (repeats: {", ".join(f"{g:+.4f}" for g in gains)})')

print('\nB. Gemini Flash trio only: relabel rows the stack puts in the trio, using text + the 3 stack log-probs')
print(f'  Stack recall now: ' + ', '.join(f'{LAB[k]} {recall(base_pred, k):.3f}' for k in TRIO)
      + f'; rows predicted in trio: {np.isin(base_pred, TRIO).sum()}')
for use_text in [False, True]:
    gains, rec, moved = [], [], []
    for seed in range(3):
        pred = base_pred.copy()
        for a, b in folds(seed):
            fit = a[np.isin(yi[a], TRIO)]                 # train rows whose true label is in the trio
            app = b[np.isin(base_pred[b], TRIO)]          # held-out rows the stack predicts in the trio
            Lf, La = S[fit][:, TRIO], S[app][:, TRIO]
            mu, sd = Lf.mean(axis=0), Lf.std(axis=0) + 1e-9
            Xf, Xa = csr_matrix((Lf - mu) / sd), csr_matrix((La - mu) / sd)
            if use_text:
                vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=30000)
                Xf = hstack([Xf, vec.fit_transform(texts[fit])]).tocsr()
                Xa = hstack([Xa, vec.transform(texts[app])]).tocsr()
            clf = LogisticRegression(C=3.0, max_iter=2000).fit(Xf, yi[fit])
            pred[app] = clf.predict(Xa)
        assert np.isin(pred[np.isin(base_pred, TRIO)], TRIO).all() and (pred[~np.isin(base_pred, TRIO)] == base_pred[~np.isin(base_pred, TRIO)]).all()
        gains.append(balanced_accuracy_score(yi, pred) - base)
        rec.append([recall(pred, k) for k in TRIO])
        moved.append(np.mean(pred != base_pred))
    r = np.mean(rec, axis=0)
    print(f'  {"log-probs + text" if use_text else "log-probs only  "}: mean gain {np.mean(gains):+.4f} '
          f'(repeats: {", ".join(f"{g:+.4f}" for g in gains)}) | trio recall {r[0]:.3f}, {r[1]:.3f}, {r[2]:.3f} | '
          f'labels changed {np.mean(moved):.1%}')
