# Run 14 (GB, Dec 15). Kaggle notebook with the competition data and the public dataset
# crtproduction/name-that-llm-open-pool attached. Prints file names, column names and aggregates only.
# Question: is the pool's text labelled gemini-3.7-flash really gemini-3.8-flash output?
# (Google now routes gemini-3.7-flash requests to gemini-3.8-flash.) Self-contained.
import glob, os, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline

A, B, C = 'gemini-3.7-flash', 'gemini-3.8-flash', 'gemini-3.6-flash'
SWITCH = pd.Timestamp('2026-10-08', tz='UTC')          # date a third-party guide gives for the routing change
POOL_DIR = LABEL_COL = TEXT_COL = DATE_COL = SOURCE_COL = PROMPT_COL = None   # set by hand if detection is wrong

tr = pd.read_csv(glob.glob('/kaggle/input/**/name-that-llm/train.csv', recursive=True)[0], dtype={'id': str})
NAMES = set(tr.model.unique())
assert len(NAMES) == 18 and {A, B, C} <= NAMES

# ---------- 1. find and load the pool ----------
cands = [p for pat in ['/kaggle/input/*', '/kaggle/input/*/*', '/kaggle/input/*/*/*'] for p in glob.glob(pat)
         if os.path.isdir(p) and 'pool' in os.path.basename(p).lower()]
root = POOL_DIR or (min(cands, key=len) if cands else None)
assert root, 'attach dataset crtproduction/name-that-llm-open-pool (Add Input > Datasets), or set POOL_DIR'
files = [f for f in sorted(glob.glob(root + '/**/*', recursive=True))
         if f.lower().endswith(('.csv', '.parquet', '.jsonl', '.json'))]
print('Pool folder:', root, '|', len(files), 'data files')

def is_text(s):
    return s.dtype == object or pd.api.types.is_string_dtype(s) or str(s.dtype) == 'category'

def to_date(s):
    if pd.api.types.is_numeric_dtype(s):
        med = s.dropna().median() if s.notna().any() else 0
        unit = 's' if 1e9 < med < 2e10 else 'ms' if 1e12 < med < 2e13 else None
        return pd.to_datetime(s, unit=unit, errors='coerce', utc=True) if unit else pd.Series(pd.NaT, index=s.index)
    return pd.to_datetime(s, errors='coerce', utc=True)

parts = []
for f in files:
    try:
        df = (pd.read_parquet(f) if f.endswith('.parquet') else
              pd.read_csv(f, low_memory=False) if f.endswith('.csv') else pd.read_json(f, lines=f.endswith('.jsonl')))
    except Exception as e:
        print(f'  skipped {os.path.basename(f)}: {type(e).__name__}')
        continue
    head = df.head(5000)
    lab = LABEL_COL or next((c for c in df.columns if is_text(df[c])
                             and head[c].astype(str).str.strip().str.lower().isin(NAMES).mean() > 0.5), None)
    txt_c = [c for c in df.columns if c != lab and is_text(df[c])]
    lens = {c: head[c].astype(str).str.len().mean() for c in txt_c}
    txt = TEXT_COL or (max(lens, key=lens.get) if lens and max(lens.values()) > 150 else None)
    print(f'  {os.path.basename(f)}: {len(df)} rows, {os.path.getsize(f) / 1e6:.0f} MB | columns {list(df.columns)[:14]} | label={lab} text={txt}')
    if lab is None or txt is None:
        continue
    out = pd.DataFrame({'model': df[lab].astype(str).str.strip().str.lower(), 'text': df[txt].astype(str),
                        'file': os.path.basename(f)})
    dc = DATE_COL or next((c for c in df.columns if re.search('date|time|created|stamp', str(c), re.I)
                           and to_date(head[c]).notna().mean() > 0.5), None)
    out['date'] = to_date(df[dc]).values if dc else pd.NaT
    sc = SOURCE_COL or next((c for c in df.columns if c not in (lab, txt)
                             and re.search('source|dataset|origin|contrib|author|generator|provider|batch', str(c), re.I)
                             and 1 < df[c].nunique() <= 300), None)
    out['source'] = df[sc].astype(str).values if sc else os.path.basename(f)
    pc = PROMPT_COL or next((c for c in df.columns if c not in (lab, txt) and re.search('prompt|topic|question', str(c), re.I)), None)
    out['prompt'] = df[pc].astype(str).values if pc else None
    print(f'      date={dc} source={sc} prompt={pc}')
    parts.append(out)
assert parts, 'no file with a label column and a text column was found: set LABEL_COL / TEXT_COL by hand'
pool = pd.concat(parts, ignore_index=True)
pool['date'] = pd.to_datetime(pool['date'], errors='coerce', utc=True)
n0 = len(pool)
pool = pool[pool.model.isin(NAMES) & (pool.text.str.len() > 50)].drop_duplicates('text')
in_host = pool.text.isin(set(tr.text.astype(str)))
pool = pool[~in_host].reset_index(drop=True)
print(f'\nPool: {n0} rows loaded, {len(pool)} kept (18 labels, deduplicated); {int(in_host.sum())} rows identical to competition train text dropped')
trio = pool[pool.model.isin([A, B, C])]
print('Rows per label (trio):', trio.model.value_counts().to_dict())
assert (trio.model == A).sum() >= 200 and (trio.model == B).sum() >= 200, 'too few pool rows for 3.7 or 3.8 to test'

print('\nTrio rows by source (top 10):')
top_src = trio.source.value_counts().head(10).index
print(pd.crosstab(trio.source.where(trio.source.isin(top_src), 'other'), trio.model).to_string())
dated = trio.date.notna().mean()
print(f'\nShare of trio rows with a usable date: {dated:.0%}')
if dated > 0.3:
    t = trio.dropna(subset=['date'])
    print('Trio rows by month:')
    print(pd.crosstab(t.date.dt.strftime('%Y-%m'), t.model).to_string())
    a = t[t.model == A]
    print(f'{A} rows dated on or after {SWITCH.date()}: {np.mean(a.date >= SWITCH):.0%} of {len(a)}')

# ---------- 2. how separable are the pairs, in the competition data and in the pool ----------
def make():
    return make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=50000),
                         LogisticRegression(C=3.0, max_iter=2000))

def cv(texts, y, groups, seed=0):
    """Balanced accuracy over 5 folds; a group never spans two folds. groups=None gives random folds."""
    texts, y = np.asarray(texts, dtype=object), np.asarray(y, dtype=object)
    g = pd.factorize(np.arange(len(y)) if groups is None else np.asarray(groups))[0]
    f = np.random.default_rng(seed).permutation(g.max() + 1)[g] % 5
    pred = np.empty(len(y), dtype=object)
    for k in range(5):
        pred[f == k] = make().fit(texts[f != k], y[f != k]).predict(texts[f == k])
    return balanced_accuracy_score(y, pred), pred

def take(df, label, n, seed=0):
    d = df[df.model == label]
    return d.sample(min(n, len(d)), random_state=seed)

has_prompt = pool.prompt.notna().mean() > 0.9
print(f'\nSeparability (balanced accuracy, 0.5 = cannot tell apart). Pool folds grouped by prompt: {has_prompt}')
print('  pair                               | competition train (150 each, grouped by prompt) | pool (up to 2000 each)')
host_pred = {}
for x, y_ in [(A, B), (C, B), (C, A)]:
    h = tr[tr.model.isin([x, y_])]
    hs, hp = cv(h.text.fillna(''), h.model, h.prompt_id)
    host_pred[(x, y_)] = (h, hp)
    p = pd.concat([take(pool, x, 2000), take(pool, y_, 2000)])
    ps, _ = cv(p.text, p.model, p.prompt if has_prompt else None)
    print(f'  {x} vs {y_} | {hs:.3f} | {ps:.3f}')
if dated > 0.3:
    for name, part in [('before the switch', pool[pool.date < SWITCH]), ('on or after the switch', pool[pool.date >= SWITCH])]:
        if min((part.model == A).sum(), (part.model == B).sum()) >= 100:
            p = pd.concat([take(part, A, 2000), take(part, B, 2000)])
            print(f'  pool, {A} vs {B}, dated {name}: {cv(p.text, p.model, p.prompt if has_prompt else None)[0]:.3f} ({len(p)} rows)')
        else:
            print(f'  pool, dated {name}: too few rows of {A} or {B}')

# ---------- 3. does the pool's "3.7" look like the competition's 3.7 or its 3.8? ----------
h, hp = host_pred[(A, B)]
print(f'\nA 3.7-vs-3.8 separator fitted on competition train only. Share of passages it calls {A}:')
print(f'  competition {A} (held out): {np.mean(hp[h.model.values == A] == A):.3f}')
print(f'  competition {B} (held out): {np.mean(hp[h.model.values == B] == A):.3f}')
clf = make().fit(h.text.fillna(''), h.model)
pa, pb = take(pool, A, 10000), take(pool, B, 10000)
ca, cb = clf.predict(pa.text) == A, clf.predict(pb.text) == A
print(f'  pool rows labelled {A}: {ca.mean():.3f} ({len(pa)} rows)')
print(f'  pool rows labelled {B}: {cb.mean():.3f} ({len(pb)} rows)')
for s in pa.source.value_counts().head(6).index:
    m, mb = (pa.source == s).values, (pb.source == s).values
    print(f'    source {str(s)[:40]:40s} labelled 3.7: {ca[m].mean():.3f} ({m.sum()}) | labelled 3.8: ' + (f'{cb[mb].mean():.3f} ({mb.sum()})' if mb.sum() else 'none'))
if dated > 0.3:
    for name, m in [('before the switch', (pa.date < SWITCH).values), ('on or after the switch', (pa.date >= SWITCH).values)]:
        if m.sum() >= 50:
            print(f'    pool rows labelled {A}, dated {name}: {ca[m].mean():.3f} ({m.sum()})')

# ---------- 4. the other direction: a separator fitted on the pool, applied to the competition's rows ----------
p = pd.concat([take(pool, A, 3000), take(pool, B, 3000)])
rev = make().fit(p.text, p.model).predict(h.text.fillna(''))
print(f'\nA 3.7-vs-3.8 separator fitted on the pool only. Share of competition passages it calls {A}:')
print(f'  competition {A}: {np.mean(rev[h.model.values == A] == A):.3f} | competition {B}: {np.mean(rev[h.model.values == B] == A):.3f}')
