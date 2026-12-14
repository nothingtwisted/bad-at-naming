"""GB: TF-IDF + logistic regression baseline with out-of-fold diagnostics and decision-rule tests.

Runs 1 to 5 of the findings log. Paste the cells, in order, into one Kaggle notebook attached to
the competition data. Every cell prints aggregates only (scores, counts, confusion rates).
Results: docs/findings.md, sections marked GB.
"""

# %% Starter (public starter notebook by martynaplomecka, test-set inference cell left out)
import pathlib

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline

CANDIDATES = [
    pathlib.Path('/kaggle/input/competitions/name-that-llm'),
    pathlib.Path('/kaggle/input/name-that-llm'),
]
DATA_DIR = next(p for p in CANDIDATES if (p / 'train.csv').exists())
train_df = pd.read_csv(DATA_DIR / 'train.csv')
test_df = pd.read_csv(DATA_DIR / 'test.csv')

model_pipeline = Pipeline([
    ('features', FeatureUnion([
        ('word_tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
        ('char_tfidf', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True)),
    ])),
    ('clf', LogisticRegression(C=2.0, max_iter=1000)),
])
cv_scores = cross_val_score(
    model_pipeline, train_df['text'].fillna(''), train_df['model'],
    groups=train_df['prompt_id'], cv=GroupKFold(n_splits=5),
    scoring='balanced_accuracy', n_jobs=-1,
)
print(f'5-Fold Grouped CV Balanced Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}')

# %% Run 1: out-of-fold predictions, recall per class, top confusions
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_predict

X, y = train_df['text'].fillna(''), train_df['model']
labels = sorted(y.unique())
assert len(labels) == 18, f'expected 18 classes, got {len(labels)}'

# Out-of-fold probabilities, same grouped folds as the CV score above
oof_proba = cross_val_predict(
    model_pipeline, X, y,
    groups=train_df['prompt_id'], cv=GroupKFold(n_splits=5),
    method='predict_proba', n_jobs=-1,
)
assert oof_proba.shape == (len(train_df), 18)
oof_pred = np.array(labels)[oof_proba.argmax(axis=1)]

oof_score = balanced_accuracy_score(y, oof_pred)
print(f'OOF balanced accuracy: {oof_score:.4f} (fold mean was {cv_scores.mean():.4f})')
assert abs(oof_score - cv_scores.mean()) < 0.02, 'OOF and fold-mean scores disagree'

cm = confusion_matrix(y, oof_pred, labels=labels)
print('\nTraining rows per class:')
print(pd.Series(cm.sum(axis=1), index=labels).to_string())

print('\nRecall per class, worst first:')
print(pd.Series(cm.diagonal() / cm.sum(axis=1), index=labels).sort_values().round(3).to_string())

rates = cm / cm.sum(axis=1, keepdims=True)
np.fill_diagonal(rates, 0)
pairs = pd.DataFrame(rates, index=labels, columns=labels).rename_axis('true').rename_axis('predicted', axis=1)
print('\nTop 10 confusions (share of the true class sent to the wrong one):')
print(pairs.stack().sort_values(ascending=False).head(10).round(3).to_string())

pd.DataFrame(oof_proba, columns=labels).assign(id=train_df['id'].values).to_parquet('oof_baseline.parquet', index=False)

# %% Run 1: lab-level score, precision, label use, where claude-fable-5 goes
from sklearn.metrics import precision_score

def lab(m):
    for prefix, name in [('claude', 'Anthropic'), ('gemini', 'Google'), ('gpt', 'OpenAI'),
                         ('glm', 'ZAI'), ('kimi', 'Moonshot'), ('qwen', 'Qwen')]:
        if m.startswith(prefix):
            return name
    raise ValueError(m)

y_lab, pred_lab = y.map(lab), pd.Series(oof_pred).map(lab)
assert y_lab.nunique() == 6
lab_score = balanced_accuracy_score(y_lab, pred_lab)
print(f'Lab-level balanced accuracy (6 classes): {lab_score:.4f} vs model-level {oof_score:.4f}')
assert lab_score > oof_score, 'lab-level should be easier than model-level'

prec = precision_score(y, oof_pred, labels=labels, average=None, zero_division=0)
rec = cm.diagonal() / cm.sum(axis=1)
table = pd.DataFrame({'recall': rec, 'precision': prec, 'times_predicted': cm.sum(axis=0)}, index=labels)
assert table['times_predicted'].sum() == len(y)
print('\nRecall, precision and how often each label is predicted (about 150 would be even):')
print(table.sort_values('recall').round(3).to_string())

print('\nWhere claude-fable-5 passages go:')
print(pairs.loc['claude-fable-5'].sort_values(ascending=False).head(8).round(3).to_string())

# %% Run 2: soft equalisation (does NOT force equal counts; kept for the record)
def equalise(P, iters=100):
    """Rescale class scores until every label gets an equal share, then argmax."""
    w = np.ones(P.shape[1])
    for _ in range(iters):
        Q = P * w
        Q /= Q.sum(axis=1, keepdims=True)
        w *= (1 / P.shape[1]) / Q.mean(axis=0)
    return (P * w).argmax(axis=1)

y_idx = y.map({l: i for i, l in enumerate(labels)}).to_numpy()
base_full = balanced_accuracy_score(y_idx, oof_proba.argmax(axis=1))
eq_pred = equalise(oof_proba)
eq_full = balanced_accuracy_score(y_idx, eq_pred)
assert abs(base_full - oof_score) < 1e-9, 'argmax should reproduce the OOF score'
counts = np.bincount(eq_pred, minlength=18)
print(f'Balanced mix: argmax {base_full:.4f} | equalised {eq_full:.4f} | gain {eq_full - base_full:+.4f}')
print(f'Predicted counts after equalising: min {counts.min()}, max {counts.max()} (argmax was 82 to 253)')

rng = np.random.default_rng(0)
by_class = [np.flatnonzero(y_idx == k) for k in range(18)]
print('\nSkewed test mixes, 200 draws each (gain = equalised minus argmax):')
for alpha, name in [(20, 'mild'), (5, 'moderate'), (2, 'strong')]:
    gains, ratios = [], []
    for _ in range(200):
        props = rng.dirichlet(np.full(18, float(alpha)))
        n = np.maximum(10, np.round(149 * props / props.max()).astype(int))
        idx = np.concatenate([rng.choice(by_class[k], n[k], replace=False) for k in range(18)])
        P = oof_proba[idx]
        gains.append(balanced_accuracy_score(y_idx[idx], equalise(P))
                     - balanced_accuracy_score(y_idx[idx], P.argmax(axis=1)))
        ratios.append(n.max() / n.min())
    gains = np.array(gains)
    print(f'  {name:8s} skew (largest class about {np.median(ratios):.1f}x the smallest): '
          f'mean gain {gains.mean():+.4f}, equalised wins {np.mean(gains > 0):.0%} of draws, '
          f'5th to 95th percentile {np.percentile(gains, 5):+.4f} to {np.percentile(gains, 95):+.4f}')

# %% Run 3: exact equal counts by assignment, balanced and skewed mixes
from scipy.optimize import linear_sum_assignment

def equal_counts(P):
    """Give every label the same number of passages, maximising total log-probability."""
    n, k = P.shape
    slots = int(np.ceil(n / k))
    cost = -np.log(np.repeat(P, slots, axis=1) + 1e-12)
    rows, cols = linear_sum_assignment(cost)
    pred = np.empty(n, dtype=int)
    pred[rows] = cols // slots
    return pred

hard_pred = equal_counts(oof_proba)
counts = np.bincount(hard_pred, minlength=18)
assert counts.max() - counts.min() <= 1, f'counts not even: {counts.min()} to {counts.max()}'
hard_full = balanced_accuracy_score(y_idx, hard_pred)
print(f'Balanced mix: argmax {base_full:.4f} | exact equal counts {hard_full:.4f} | gain {hard_full - base_full:+.4f}')
print(f'Predicted counts: min {counts.min()}, max {counts.max()}')
print(f'Labels changed versus argmax: {np.mean(hard_pred != oof_proba.argmax(axis=1)):.0%}')

rng = np.random.default_rng(0)
print('\nSkewed test mixes, 30 draws each (gain = equal counts minus argmax):')
for alpha, name in [(20, 'mild'), (5, 'moderate'), (2, 'strong')]:
    gains = []
    for _ in range(30):
        props = rng.dirichlet(np.full(18, float(alpha)))
        n = np.maximum(10, np.round(149 * props / props.max()).astype(int))
        idx = np.concatenate([rng.choice(by_class[k], n[k], replace=False) for k in range(18)])
        P = oof_proba[idx]
        gains.append(balanced_accuracy_score(y_idx[idx], equal_counts(P))
                     - balanced_accuracy_score(y_idx[idx], P.argmax(axis=1)))
    gains = np.array(gains)
    print(f'  {name:8s} skew: mean gain {gains.mean():+.4f}, equal counts wins {np.mean(gains > 0):.0%} of draws, '
          f'5th to 95th percentile {np.percentile(gains, 5):+.4f} to {np.percentile(gains, 95):+.4f}')

# %% Run 4: counts matched to an estimated mix and to the true mix
def estimate_mix(P, iters=200):
    """Estimate the share of each label in a batch from the predictions (EM, even training mix)."""
    pi = np.full(P.shape[1], 1 / P.shape[1])
    for _ in range(iters):
        Q = P * pi
        Q /= Q.sum(axis=1, keepdims=True)
        pi = Q.mean(axis=0)
    return pi

def matched_counts(P, pi):
    """Assign labels so each label's count follows the shares in pi, maximising total log-probability."""
    n, k = P.shape
    slots = np.ceil(n * pi).astype(int) + 1
    cost = -np.log(np.repeat(P, slots, axis=1) + 1e-12)
    rows, cols = linear_sum_assignment(cost)
    pred = np.empty(n, dtype=int)
    pred[rows] = np.repeat(np.arange(k), slots)[cols]
    return pred

even = np.full(18, 1 / 18)
check = balanced_accuracy_score(y_idx, matched_counts(oof_proba, even))
print(f'Sanity: matched to an even mix on the balanced set {check:.4f} (equal counts gave {hard_full:.4f})')
assert abs(check - hard_full) < 0.01, 'matched_counts with an even mix should be close to equal_counts'

rng = np.random.default_rng(1)
print('\nMean gain over argmax, 20 draws each:')
for alpha, name in [(20, 'mild'), (5, 'moderate'), (2, 'strong')]:
    g_eq, g_est, g_true, mix_err = [], [], [], []
    for _ in range(20):
        props = rng.dirichlet(np.full(18, float(alpha)))
        n = np.maximum(10, np.round(149 * props / props.max()).astype(int))
        idx = np.concatenate([rng.choice(by_class[k], n[k], replace=False) for k in range(18)])
        P, true_mix = oof_proba[idx], n / n.sum()
        est_mix = estimate_mix(P)
        base = balanced_accuracy_score(y_idx[idx], P.argmax(axis=1))
        g_eq.append(balanced_accuracy_score(y_idx[idx], equal_counts(P)) - base)
        g_est.append(balanced_accuracy_score(y_idx[idx], matched_counts(P, est_mix)) - base)
        g_true.append(balanced_accuracy_score(y_idx[idx], matched_counts(P, true_mix)) - base)
        mix_err.append(np.abs(est_mix - true_mix).sum() / 2)
    print(f'  {name:8s} skew: equal counts {np.mean(g_eq):+.4f} | estimated mix {np.mean(g_est):+.4f} | '
          f'true mix {np.mean(g_true):+.4f} | share of mix misestimated {np.mean(mix_err):.0%}')

# %% Run 5: frozen per-label offsets, cross-fitted by prompt
def fit_offsets(P, iters=400, lr=0.1):
    """Per-label offsets on log-probabilities that even out label use on a balanced set."""
    n, k = P.shape
    L, b = np.log(P + 1e-12), np.zeros(k)
    best_b, best_gap = b.copy(), np.inf
    for _ in range(iters):
        counts = np.bincount((L + b).argmax(axis=1), minlength=k)
        gap = np.abs(counts - n / k).max()
        if gap < best_gap:
            best_b, best_gap = b.copy(), gap
        b -= lr * np.log((counts + 1) / (n / k + 1))
    return best_b

L_all = np.log(oof_proba + 1e-12)
frozen_pred = np.full(len(y_idx), -1)
for fit_idx, apply_idx in GroupKFold(n_splits=5).split(oof_proba, y_idx, groups=train_df['prompt_id']):
    b = fit_offsets(oof_proba[fit_idx])
    frozen_pred[apply_idx] = (L_all[apply_idx] + b).argmax(axis=1)
assert (frozen_pred >= 0).all(), 'every row should get a cross-fitted prediction'

argmax_pred = oof_proba.argmax(axis=1)
frozen_full = balanced_accuracy_score(y_idx, frozen_pred)
counts = np.bincount(frozen_pred, minlength=18)
print(f'Balanced mix: argmax {base_full:.4f} | frozen offsets {frozen_full:.4f} | gain {frozen_full - base_full:+.4f}')
print(f'Predicted counts: min {counts.min()}, max {counts.max()} (argmax was 82 to 253)')
print(f'Labels changed versus argmax: {np.mean(frozen_pred != argmax_pred):.0%}')

rng = np.random.default_rng(2)
print('\nSkewed test mixes, 200 draws each (gain = frozen offsets minus argmax):')
for alpha, name in [(20, 'mild'), (5, 'moderate'), (2, 'strong')]:
    gains = []
    for _ in range(200):
        props = rng.dirichlet(np.full(18, float(alpha)))
        n = np.maximum(10, np.round(149 * props / props.max()).astype(int))
        idx = np.concatenate([rng.choice(by_class[k], n[k], replace=False) for k in range(18)])
        gains.append(balanced_accuracy_score(y_idx[idx], frozen_pred[idx])
                     - balanced_accuracy_score(y_idx[idx], argmax_pred[idx]))
    gains = np.array(gains)
    print(f'  {name:8s} skew: mean gain {gains.mean():+.4f}, frozen wins {np.mean(gains > 0):.0%} of draws, '
          f'5th to 95th percentile {np.percentile(gains, 5):+.4f} to {np.percentile(gains, 95):+.4f}')
