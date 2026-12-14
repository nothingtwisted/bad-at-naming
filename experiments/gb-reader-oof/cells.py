"""GB: offline test bench on the public out-of-fold predictions of the Qwen3.8-27B reader.

Runs 6 to 11 of the findings log. Needs the cells of experiments/gb-baseline-lr/cells.py run first
in the same notebook (they define train_df, y, labels, oof_proba), and the public dataset
siddhantrajhans/name-that-llm-pipeline-code attached (file oof__q38r4__oof.npz).
Every cell prints aggregates only. Results: docs/findings.md, sections marked GB.
"""

# %% Run 6: load the reader OOF in place of the baseline, per-class tables
import glob
path = glob.glob('/kaggle/input/**/oof__q38r4__oof.npz', recursive=True)
assert path, 'attach dataset siddhantrajhans/name-that-llm-pipeline-code'
oof_proba_baseline = oof_proba.copy()
with np.load(path[0], allow_pickle=False) as z:
    print('Keys in file:', z.files)
    ids, names, lp = z['ids'].astype(str).tolist(), z['labels'].astype(str).tolist(), z['lp'].astype(float)
assert set(ids) == set(train_df['id'].astype(str)), 'ids do not match train.csv'
assert sorted(names) == labels, 'label names do not match'
pos = {s: i for i, s in enumerate(ids)}
oof_proba = np.exp(lp[[pos[s] for s in train_df['id'].astype(str)]][:, [names.index(l) for l in labels]])
assert np.allclose(oof_proba.sum(axis=1), 1, atol=1e-3), 'rows are not probabilities'

oof_pred = np.array(labels)[oof_proba.argmax(axis=1)]
oof_score = base_full = balanced_accuracy_score(y, oof_pred)
print(f'Reader OOF balanced accuracy: {oof_score:.4f} (notebook reports 0.6691; baseline was 0.3145)')
assert abs(oof_score - 0.669) < 0.01, 'score differs from the notebook: check row and label alignment'

cm = confusion_matrix(y, oof_pred, labels=labels)
table = pd.DataFrame({'recall': cm.diagonal() / cm.sum(axis=1),
                      'precision': cm.diagonal() / np.maximum(cm.sum(axis=0), 1),
                      'times_predicted': cm.sum(axis=0)}, index=labels)
print('\nRecall, precision and label use, worst recall first:')
print(table.sort_values('recall').round(3).to_string())

rates = cm / cm.sum(axis=1, keepdims=True)
np.fill_diagonal(rates, 0)
pairs = pd.DataFrame(rates, index=labels, columns=labels).rename_axis('true').rename_axis('predicted', axis=1)
print('\nTop 10 confusions:')
print(pairs.stack().sort_values(ascending=False).head(10).round(3).to_string())
print('\nWhere claude-fable-5 passages go:')
print(pairs.loc['claude-fable-5'].sort_values(ascending=False).head(6).round(3).to_string())

# %% Run 7: distinct labels within each TRUE prompt, 18 / 12 / 6 / 3 passages kept
from scipy.optimize import linear_sum_assignment

assert abs(balanced_accuracy_score(y, np.array(labels)[oof_proba.argmax(axis=1)]) - 0.669) < 0.01, \
    'oof_proba is not the strong reader: rerun the harness cell first'
L_all = np.log(oof_proba + 1e-12)
argmax_pred = oof_proba.argmax(axis=1)
y_idx = np.array([labels.index(m) for m in y])
groups = list(train_df.groupby('prompt_id').indices.values())
assert len(groups) == 150 and max(len(g) for g in groups) <= 18

def distinct_within(rows):
    """Within one prompt, give every passage a different label, maximising total log-probability."""
    r, c = linear_sum_assignment(-L_all[rows])
    out = np.empty(len(rows), dtype=int)
    out[r] = c
    return out

rng = np.random.default_rng(3)
print('Passages kept per prompt | argmax | distinct labels | gain | labels changed')
for keep in [18, 12, 6, 3]:
    idx, pred = [], []
    for g in groups:
        rows = g if keep >= len(g) else rng.choice(g, keep, replace=False)
        idx.append(rows)
        pred.append(distinct_within(rows))
    idx, pred = np.concatenate(idx), np.concatenate(pred)
    a = balanced_accuracy_score(y_idx[idx], argmax_pred[idx])
    d = balanced_accuracy_score(y_idx[idx], pred)
    print(f'  {keep:2d} | {a:.4f} | {d:.4f} | {d - a:+.4f} | {np.mean(pred != argmax_pred[idx]):.0%}')

full = np.concatenate([distinct_within(g) for g in groups])
order = np.concatenate(groups)
trio = [labels.index(m) for m in ['claude-fable-5', 'glm-5.3', 'glm-5.3-flash']]
print('\nRecall in the GLM group at 18 per prompt, argmax then distinct labels:')
for k in trio:
    m = y_idx[order] == k
    print(f'  {labels[k]:16s} {np.mean(argmax_pred[order][m] == k):.3f} -> {np.mean(full[m] == k):.3f}')

# %% Run 8: distinct labels within GUESSED prompt groups (TF-IDF clustering)
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_distances

assert abs(balanced_accuracy_score(y_idx, argmax_pred) - 0.669) < 0.01, 'rerun the harness cell first'
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words='english')
D = cosine_distances(vec.fit_transform(train_df['text'].fillna('')))
true_p = train_df['prompt_id'].values
base = balanced_accuracy_score(y_idx, argmax_pred)

print(f'Reference: argmax {base:.4f} | true groups 0.7994')
print('threshold | clusters | median size | in clusters over 18 | purity | agreement (ARI) | score | gain')
for t in [0.70, 0.80, 0.85, 0.90, 0.93, 0.96]:
    c = AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage='average',
                                distance_threshold=t).fit_predict(D)
    sizes = np.bincount(c)
    pred = argmax_pred.copy()
    for k in np.flatnonzero((sizes > 1) & (sizes <= 18)):
        rows = np.flatnonzero(c == k)
        pred[rows] = distinct_within(rows)          # clusters over 18 keep argmax
    tab = pd.crosstab(c, true_p).values
    purity = tab.max(axis=1).sum() / len(c)
    score = balanced_accuracy_score(y_idx, pred)
    print(f'  {t:.2f} | {len(sizes):4d} | {int(np.median(sizes)):2d} | {np.mean(sizes[c] > 18):.0%} | '
          f'{purity:.3f} | {adjusted_rand_score(true_p, c):.3f} | {score:.4f} | {score - base:+.4f}')

# %% Run 9: guessed groups on thinned, uneven samples (output not yet in)
by_class = [np.flatnonzero(y_idx == k) for k in range(18)]
prompt_code = pd.factorize(train_df['prompt_id'])[0]

def apply_groups(idx, group_ids):
    """Distinct labels inside each group of 2 to 18 passages; everything else keeps argmax."""
    pred = argmax_pred[idx].copy()
    for g in np.unique(group_ids):
        loc = np.flatnonzero(group_ids == g)
        if 1 < len(loc) <= 18:
            pred[loc] = distinct_within(idx[loc])
    return pred

rng = np.random.default_rng(4)
T = 0.90
print(f'Guessed groups use threshold {T}. 15 draws per level; gains are over argmax on the same sample.')
print('skew | rows kept | median passages per prompt | guessed groups | true groups | guessed wins')
for alpha, name in [(None, 'none'), (20, 'mild'), (5, 'moderate'), (2, 'strong')]:
    kept, med, g_guess, g_true = [], [], [], []
    for _ in range(1 if alpha is None else 15):
        if alpha is None:
            idx = np.arange(len(y_idx))
        else:
            props = rng.dirichlet(np.full(18, float(alpha)))
            n = np.maximum(10, np.round(149 * props / props.max()).astype(int))
            idx = np.sort(np.concatenate([rng.choice(by_class[k], n[k], replace=False) for k in range(18)]))
        c = AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage='average',
                                    distance_threshold=T).fit_predict(D[np.ix_(idx, idx)])
        base_s = balanced_accuracy_score(y_idx[idx], argmax_pred[idx])
        g_guess.append(balanced_accuracy_score(y_idx[idx], apply_groups(idx, c)) - base_s)
        g_true.append(balanced_accuracy_score(y_idx[idx], apply_groups(idx, prompt_code[idx])) - base_s)
        kept.append(len(idx) / len(y_idx))
        med.append(np.median(np.bincount(prompt_code[idx])))
    g_guess, g_true = np.array(g_guess), np.array(g_true)
    print(f'  {name:8s} | {np.mean(kept):.0%} | {np.mean(med):.0f} | {g_guess.mean():+.4f} | '
          f'{g_true.mean():+.4f} | {np.mean(g_guess > 0):.0%}')
    if alpha is None:
        assert abs(g_guess[0] - 0.1200) < 0.002 and abs(g_true[0] - 0.1304) < 0.002, 'does not reproduce runs 7 and 8'

# %% Run 10: the stack's soft distinct-author rule against a hard final assignment
from functools import lru_cache

# --- copied from prompt_dp.py in the public 0.738 notebook (Kirill Tymchishin et al., Apache 2.0) ---
@lru_cache(maxsize=4)
def _levels(n_classes):
    masks = np.arange(1 << n_classes, dtype=np.int32)
    bits = 1 << np.arange(n_classes, dtype=np.int32)
    size = np.zeros(len(masks), dtype=np.uint8)
    for bit in bits:
        size[bit : 2 * bit] = size[:bit] + 1
    levels = tuple(masks[size == k] for k in range(n_classes + 1))
    slot = np.empty_like(masks)
    for layer in levels:
        slot[layer] = np.arange(len(layer))
    return levels, bits, slot

@lru_cache(maxsize=36)
def _edges(n_classes, k):
    levels, bits, slot = _levels(n_classes)
    child = levels[k]
    used = (child[:, None] & bits) != 0
    lab = np.nonzero(used)[1].reshape(-1, k).astype(np.int32)
    return slot[child[:, None] ^ bits[lab]], lab

def distinct_marginals(unary):
    scores = np.asarray(unary, dtype=np.float64)
    n, classes = scores.shape
    log_weight, trace = np.zeros(1), []
    for row in range(n):
        parents, lab = _edges(classes, row + 1)
        incoming = log_weight[parents] + scores[row, lab]
        peak = incoming.max(axis=1)
        mass = np.exp(incoming - peak[:, None])
        total = mass.sum(axis=1)
        log_weight = peak + np.log(total)
        trace.append((parents, lab, mass / total[:, None]))
    posterior = np.exp(log_weight - log_weight.max())
    posterior /= posterior.sum()
    result = np.empty_like(scores)
    for row in range(n - 1, -1, -1):
        parents, lab, transition = trace.pop()
        flow = (posterior[:, None] * transition).ravel()
        result[row] = np.bincount(lab.ravel(), weights=flow, minlength=classes)
        posterior = np.bincount(parents.ravel(), weights=flow)
    return result
# --- end of copied code ---

def hard(S):
    r, c = linear_sum_assignment(-S)
    out = np.empty(len(S), dtype=int)
    out[r] = c
    return out

W = 0.55   # the stack blends its exact posterior at roughly 0.22 to 0.68 depending on group size
RULES = ['argmax', 'soft exact', 'soft blend (stack-like)', 'hard on raw (ours)', 'hard on soft blend (ours, final pass)']

def run_rules(group_ids):
    pred = {r: argmax_pred.copy() for r in RULES}
    dup = {r: 0 for r in RULES}
    for g in np.unique(group_ids):
        rows = np.flatnonzero(group_ids == g)
        if not 1 < len(rows) <= 18:
            continue
        L = L_all[rows]
        E = distinct_marginals(L)
        assert np.allclose(E.sum(axis=1), 1, atol=1e-6)
        Elog = np.log(np.maximum(E, 1e-300))
        B = np.logaddexp(L + np.log1p(-W), Elog + np.log(W))
        pred['soft exact'][rows] = E.argmax(axis=1)
        pred['soft blend (stack-like)'][rows] = B.argmax(axis=1)
        pred['hard on raw (ours)'][rows] = hard(L)
        pred['hard on soft blend (ours, final pass)'][rows] = hard(B)
        for r in RULES:
            dup[r] += len(rows) - len(np.unique(pred[r][rows]))
    return pred, dup

guessed = AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage='average',
                                  distance_threshold=0.93).fit_predict(D)
for name, gid in [('TRUE prompt groups', pd.factorize(train_df['prompt_id'])[0]), ('GUESSED groups (0.93)', guessed)]:
    pred, dup = run_rules(gid)
    print(f'\n{name}: rule | balanced accuracy | repeated labels left inside groups')
    for r in RULES:
        print(f'  {r:38s} | {balanced_accuracy_score(y_idx, pred[r]):.4f} | {dup[r]}')
    if name.startswith('TRUE'):
        assert abs(balanced_accuracy_score(y_idx, pred['hard on raw (ours)']) - 0.7994) < 0.002, 'does not reproduce run 7'
        assert dup['hard on raw (ours)'] == 0

# %% Run 11: run 10 on test-like draws (2-3, 6 and 12 passages per prompt, uneven class mix)
# Needs the run 8 cell (D), the run 10 cell (distinct_marginals, hard) and the harness cell (L_all, argmax_pred, y_idx).
assert abs(balanced_accuracy_score(y_idx, argmax_pred) - 0.669) < 0.01, 'rerun the harness cell first'
prompt_code = pd.factorize(train_df['prompt_id'])[0]
prompt_rows = [np.flatnonzero(prompt_code == p) for p in range(prompt_code.max() + 1)]
NAMES = ['argmax', 'stack-like soft', 'hard on raw', 'final pass']

def stack_w(n):
    """Weight the stack puts on its exact distinct-author posterior: full for groups up to 5, damped above."""
    return 1.0 if n <= 5 else float(np.interp(n, [6, 8, 9, 10, 12, 15, 18], [.22, .22, .42, .50, .54, .59, .68]))

def rules_on(idx, gid):
    pred = {r: argmax_pred[idx].copy() for r in NAMES}
    dup = 0
    for g in np.unique(gid):
        loc = np.flatnonzero(gid == g)
        if not 1 < len(loc) <= 18:
            continue
        L = L_all[idx[loc]]
        E = np.log(np.maximum(distinct_marginals(L), 1e-300))
        w = stack_w(len(loc))
        B = E if w >= 1 else np.logaddexp(L + np.log1p(-w), E + np.log(w))
        soft = B.argmax(axis=1)
        pred['stack-like soft'][loc] = soft
        pred['hard on raw'][loc] = hard(L)
        pred['final pass'][loc] = hard(B)
        dup += len(loc) - len(np.unique(soft))
    return pred, dup

def draw(k_choices, rng):
    """Keep k passages per prompt, with an uneven class mix (Dirichlet weights per draw)."""
    w = rng.dirichlet(np.full(18, 5.0))
    idx = []
    for rows in prompt_rows:
        k = min(int(rng.choice(k_choices)), len(rows))
        p = w[y_idx[rows]]
        idx.append(rng.choice(rows, k, replace=False, p=p / p.sum()))
    return np.sort(np.concatenate(idx))

rng = np.random.default_rng(5)
T = 0.90
for label, k_choices, draws in [('2-3 per prompt', [2, 3], 30), ('6 per prompt', [6], 30), ('12 per prompt', [12], 8)]:
    out = {('true', r): [] for r in NAMES} | {('guessed', r): [] for r in NAMES}
    dups, purity, share = {'true': [], 'guessed': []}, [], []
    for _ in range(draws):
        idx = draw(k_choices, rng)
        c = AgglomerativeClustering(n_clusters=None, metric='precomputed', linkage='average',
                                    distance_threshold=T).fit_predict(D[np.ix_(idx, idx)])
        sizes = np.bincount(c)
        share.append(np.mean((sizes[c] > 1) & (sizes[c] <= 18)))
        purity.append(pd.crosstab(c, prompt_code[idx]).values.max(axis=1).sum() / len(idx))
        for kind, gid in [('true', prompt_code[idx]), ('guessed', c)]:
            pred, dup = rules_on(idx, gid)
            dups[kind].append(dup / len(idx))
            for r in NAMES:
                out[(kind, r)].append(balanced_accuracy_score(y_idx[idx], pred[r]))
    print(f'\n{label}: {draws} draws, about {len(idx)} rows each. Guessed groups: purity {np.mean(purity):.3f}, '
          f'{np.mean(share):.0%} of rows in a group of 2 to 18')
    print('  groups  | argmax | stack-like soft | hard on raw | final pass | final pass minus stack-like (wins) | rows with a repeated label under stack-like')
    for kind in ['true', 'guessed']:
        m = {r: np.array(out[(kind, r)]) for r in NAMES}
        d = m['final pass'] - m['stack-like soft']
        print(f'  {kind:7s} | {m["argmax"].mean():.4f} | {m["stack-like soft"].mean():.4f} | {m["hard on raw"].mean():.4f} | '
              f'{m["final pass"].mean():.4f} | {d.mean():+.4f} ({np.mean(d > 0):.0%}) | {np.mean(dups[kind]):.1%}')
