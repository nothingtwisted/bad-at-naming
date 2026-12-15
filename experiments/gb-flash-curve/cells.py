# Run 15 (GB, Dec 15). Kaggle notebook with the competition data and crtproduction/name-that-llm-open-pool
# attached. Prints aggregates only. Self-contained.
# Question before generating new gemini-3.6 / 3.8 text: does MORE pool text for the Flash trio help
# tell them apart on the competition's own passages, or is the curve already flat?
import glob, os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.pipeline import make_pipeline

TRIO = ['gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash']
tr = pd.read_csv(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True)[0], dtype={'id': str})
hit = glob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True)
assert hit, 'attach dataset crtproduction/name-that-llm-open-pool'
root = os.path.dirname(hit[0])

pm = pd.read_csv(root + '/per_model.csv')
assert len(pm) == 18
print('Pool passages per model, fewest first:')
print(pm.sort_values('passages')[['model', 'passages', 'sources']].to_string(index=False))

pool = pd.read_parquet(hit[0], columns=['text', 'model'])
pool = pool[pool.model.isin(TRIO)].drop_duplicates('text').reset_index(drop=True)
host = tr[tr.model.isin(TRIO)].reset_index(drop=True)
assert len(host) == 450 and pool.model.value_counts().min() >= 10000, (len(host), pool.model.value_counts().to_dict())

def make():
    return make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=50000),
                         LogisticRegression(C=3.0, max_iter=2000))

def take(n, seed):
    return pd.concat([pool[pool.model == m].sample(n, random_state=seed) for m in TRIO])

def line(name, y, pred):
    r = recall_score(y, pred, labels=TRIO, average=None)
    print(f'  {name:42s} | {balanced_accuracy_score(y, pred):.3f} | {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f}')

print('\nThree-way accuracy on the competition\'s 450 Flash passages (chance 0.333)')
print('  training text                              | bal acc | 3.6 | 3.7 | 3.8')
# reference: competition text only, grouped 5-fold by prompt
uniq = host.prompt_id.unique()
fold = pd.Series(np.random.default_rng(0).permutation(len(uniq)) % 5, index=uniq)[host.prompt_id].values
ht, hy = host.text.fillna('').values, host.model.values
pred = np.empty(len(host), dtype=object)
for k in range(5):
    pred[fold == k] = make().fit(ht[fold != k], hy[fold != k]).predict(ht[fold == k])
line('competition only (150 per model, held out)', hy, pred)
# pool only, growing
for n in [300, 1000, 3000, 10000]:
    p = take(n, 0)
    line(f'pool only, {n} per model', hy, make().fit(p.text.values, p.model.values).predict(ht))
# competition + pool, held out by prompt
for n in [1000, 3000]:
    p = take(n, 1)
    pred = np.empty(len(host), dtype=object)
    for k in range(5):
        X = np.concatenate([ht[fold != k], p.text.values]); Y = np.concatenate([hy[fold != k], p.model.values])
        pred[fold == k] = make().fit(X, Y).predict(ht[fold == k])
    line(f'competition + pool, {n} per model (held out)', hy, pred)
