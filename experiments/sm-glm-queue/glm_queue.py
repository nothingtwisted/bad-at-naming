"""GLM Queue Reordering & claude-fable-5 Recall Forensics (SM — CPU offline).

Tests two concrete hypotheses on cached out-of-fold predictions + pb_train_int4_d9.parquet:
  1. Equal-budget GLM queue reordering (docs/findings-gpt.md §2) wired faithfully to
     0.744's real TOKEN_LIMIT packing (min(ntok, 512) + 1), Flash time cost
     (min(ntok, 512) + 29), max_cover=0.40 position limit, kimi_plan.shared_priority,
     and v1_stage.py's 0.30-0.40 marginal-odds ramp.
  2. claude-fable-5 recall drop forensics (0.550 -> 0.497 from 10% to 23% cov in
     ak-glm-coverage.log) + zero-leakage prompt-grouped nested 5-fold CV sweep over
     GLM_ALPHA, W, MARG_W, and non-destructive fable_guard variants.

Strict CLAUDE.md compliance:
  - CPU only, offline (no internet), competition data stays on Kaggle.
  - Prints and saves strictly aggregates (zero row IDs, prompt IDs, or text).
"""
import glob
import json
import os
import time
import warnings
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message="X does not have valid feature names")

LABELS = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
N_CLASSES = len(LABELS)
G53 = LABELS.index("glm-5.3")
GF = LABELS.index("glm-5.3-flash")
FAB = LABELS.index("claude-fable-5")

ROOT = os.environ.get("GLM_INPUT", "/kaggle/input")
OUTDIR = os.environ.get("GLM_OUT", "/kaggle/working")

# Exact 0.744 / glm_cov.py defaults
W_DEF = 1.5
H_REF = 0.5692304418233374
ALPHA_DEF = 0.55
MARG_W_DEF = 1.2
MARG_HREF = 0.90
MAX_TEXT_TOKENS = 512
MAX_COVER = 0.40
TOKEN_LIMIT_4K = 184_000

BUDGET_COVS = [0.10, 0.15, 0.23, 0.32]
COST_MODELS = ["tok1", "tok29"]
POLICIES = [
    "baseline_mass",
    "shared_priority_744",
    "gpt_uncert",
    "gpt_val_per_tok1",
    "gpt_val_per_tok29",
    "glm_fable_val_per_tok1",
    "cheap_len_proxy",
]

FORENSIC_COVS = [0.00, 0.10, 0.15, 0.23, 0.32]
SWEEP_COVS = [0.10, 0.23, 0.32]
ALPHA_GRID = [0.35, 0.45, 0.55, 0.65, 0.75]
W_GRID = [1.0, 1.25, 1.5, 1.75]
MARG_W_GRID = [0.8, 1.0, 1.2, 1.4]
FABLE_GUARDS = [
    "none",
    "marg_only_fable",
    "smooth_margin",
    "atten_0.5_gap0",
    "atten_0.25_gap0",
    "atten_0.0_gap05",
]

N_BOOT = 1000
N_DIRICHLET = 200
DIRICHLET_ALPHA = 2.0


def find(pattern, required=False):
    hits = sorted(glob.glob(os.path.join(ROOT, "**", pattern), recursive=True))
    if hits:
        return hits[0]
    if required:
        raise FileNotFoundError(f"Required input matching {pattern!r} not found under {ROOT}")
    return None


def bacc_fast(y_true, y_pred):
    counts = np.bincount(y_true, minlength=N_CLASSES)
    correct = np.bincount(y_true[y_true == y_pred], minlength=N_CLASSES)
    present = counts > 0
    return float((correct[present] / counts[present]).mean())


def recall_cls(y_true, y_pred, cls_idx):
    m = y_true == cls_idx
    return float((y_pred[m] == cls_idx).mean()) if np.any(m) else 0.0


def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    lo, hi = 1e-3, 1e3
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if entropy(log_softmax(z * mid, 1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def marginal_logodds(ll_18):
    non = np.ones(N_CLASSES, dtype=bool)
    non[[G53, GF]] = False
    p18 = np.clip(np.exp(ll_18), 1e-8, 1.0)
    p_other = np.clip(p18[:, non].sum(1), 1e-8, 1.0)
    prior = np.log(1.0 / non.sum())
    out = np.zeros_like(ll_18)
    for c in (G53, GF):
        out[:, c] = np.log(p18[:, c]) - (np.log(p_other) + prior)
    return out


def predict_pb115(X_tr, yy, X_te):
    """Exact 0.55*LR(C=0.025) + 0.45*mean(3xLGBM) recipe from glm_cov.py / v1_stage.py."""
    sc = StandardScaler().fit(X_tr)
    a, b = sc.transform(X_tr), sc.transform(X_te)
    p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, yy).predict_proba(b)
    p_gb = []
    for sd in (42, 1042, 2042):
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=N_CLASSES,
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=sd,
            verbose=-1,
            n_jobs=4,
        )
        p_gb.append(clf.fit(a, yy).predict_proba(b))
    return np.log(np.clip(0.55 * p_lr + 0.45 * np.mean(p_gb, axis=0), 1e-8, 1.0))


def norm_lp(Z):
    Z = np.asarray(Z, dtype=np.float64)
    if np.all(Z >= 0) and np.allclose(Z.sum(1), 1.0, atol=1e-3):
        Z = np.log(np.clip(Z, 1e-12, None))
    return Z - np.logaddexp.reduce(Z, axis=1, keepdims=True)


def align_oof(Z, ids, train_ids, labs=None):
    ids = np.asarray(ids).astype(str)
    Z = Z[pd.Series(np.arange(len(ids)), index=ids)[train_ids].values]
    if labs is not None:
        lab_list = list(np.asarray(labs).astype(str))
        Z = Z[:, [lab_list.index(m) for m in LABELS]]
    return norm_lp(Z)


def shared_priority_744(zl, order_base):
    """Exact 0.744 kimi_plan.shared_priority (L6199-6209): keep top 20%, flatten tail."""
    cut = int(0.20 * len(order_base))
    tail = order_base[cut:]
    values = zl[tail]
    weights = np.exp(0.60 * (values - values.max(axis=1, keepdims=True)))
    mass = (weights[:, G53] + weights[:, GF]) / weights.sum(axis=1)
    return np.concatenate([order_base[:cut], tail[np.argsort(-mass, kind="stable")]])


def compute_policy_orders(zl, ntok_cap, char_len):
    """Return dict mapping policy name -> descending priority index array."""
    p = np.exp(zl)
    glm_mass = p[:, G53] + p[:, GF]
    fable_mass = p[:, FAB]
    p_sorted = np.sort(p, axis=1)
    uncert = 1.0 - (p_sorted[:, -1] - p_sorted[:, -2])

    cost1 = ntok_cap.astype(np.float64) + 1.0
    cost29 = ntok_cap.astype(np.float64) + 29.0
    ntok_proxy = np.minimum(np.maximum(char_len / 4.0, 1.0), float(MAX_TEXT_TOKENS))
    cost1_proxy = ntok_proxy + 1.0

    order_base = np.argsort(-glm_mass, kind="stable")
    return {
        "baseline_mass": order_base,
        "shared_priority_744": shared_priority_744(zl, order_base),
        "gpt_uncert": np.argsort(-(glm_mass * uncert), kind="stable"),
        "gpt_val_per_tok1": np.argsort(-(glm_mass * uncert / cost1), kind="stable"),
        "gpt_val_per_tok29": np.argsort(-(glm_mass * uncert / cost29), kind="stable"),
        "glm_fable_val_per_tok1": np.argsort(
            -((glm_mass + 0.5 * fable_mass) * uncert / cost1), kind="stable"
        ),
        "cheap_len_proxy": np.argsort(-(glm_mass * uncert / cost1_proxy), kind="stable"),
    }


def select_by_budget(order, cost_arr, budget, max_cover=MAX_COVER):
    """Apply 0.744 max_cover cap first, then pack sequentially while cumsum(cost) <= budget."""
    n_total = len(order)
    cap = int(max_cover * n_total)
    cand = order[:cap]
    if len(cand) == 0 or budget <= 0:
        return np.empty(0, dtype=np.int64), False
    cs = np.cumsum(cost_arr[cand])
    sel = cand[cs <= budget]
    hit_cap = bool(len(sel) == cap and len(cand) < n_total and cs[-1] < budget)
    return sel, hit_cap


def stage_accounting(sel, n_total, ntok_cap):
    """Compute actual tokens used (tok+1 and tok+29) and Flash stage seconds on exact `sel`."""
    toks = ntok_cap[sel]
    scale = 4000.0 / float(n_total)
    tok1_raw = int((toks + 1).sum())
    tok29_raw = int((toks + 29).sum())
    tok1_4k = float(scale * tok1_raw)
    tok29_4k = float(scale * tok29_raw)
    flash_s = 1.25 * (870.0 + 0.0141 * tok29_4k)
    est_stage_s = float(1450.0 + 145.0 + flash_s)
    return {
        "n_sel": int(len(sel)),
        "row_cov": float(len(sel) / float(n_total)),
        "tok1_raw": tok1_raw,
        "tok29_raw": tok29_raw,
        "tok1_4k": tok1_4k,
        "tok29_4k": tok29_4k,
        "est_stage_s": est_stage_s,
    }


def apply_fable_guard(delta, term3, fable_gap, pb_glm_ev, guard_name):
    """Non-destructive attenuation on rows where base prefers claude-fable-5 over glm-*."""
    if guard_name == "none":
        return delta
    out = delta.copy()
    if guard_name == "marg_only_fable":
        m = fable_gap > 0.0
        out[m] = term3[m]
    elif guard_name == "smooth_margin":
        m = fable_gap > 0.0
        x = np.clip(pb_glm_ev[m] - fable_gap[m], -30.0, 30.0)
        scale = 1.0 / (1.0 + np.exp(-x))
        out[m] *= scale[:, None]
    elif guard_name == "atten_0.5_gap0":
        m = (fable_gap > 0.0) & (pb_glm_ev < 1.0)
        out[m] *= 0.5
    elif guard_name == "atten_0.25_gap0":
        m = (fable_gap > 0.0) & (pb_glm_ev < 1.0)
        out[m] *= 0.25
    elif guard_name == "atten_0.0_gap05":
        m = (fable_gap > 0.5) & (pb_glm_ev < 1.5)
        out[m] = 0.0
    else:
        raise ValueError(f"Unknown fable_guard: {guard_name}")
    return out


def compute_ramp(sel, n_total, order_base, ramp_mode="base_rank"):
    """0.30-0.40 marginal-odds ramp from v1_stage.py L7031-7034."""
    if len(sel) == 0:
        return np.empty(0, dtype=np.float64)
    if ramp_mode == "base_rank":
        positions = np.empty(n_total, dtype=np.int64)
        positions[order_base] = np.arange(n_total)
        frac = positions[sel] / float(n_total)
    elif ramp_mode == "queue_pos":
        frac = np.arange(len(sel), dtype=np.float64) / float(n_total)
    else:
        raise ValueError(f"Unknown ramp_mode: {ramp_mode}")
    return np.clip((frac - 0.30) / 0.10, 0.0, 1.0)


def apply_glm_selected(
    zl,
    ll,
    lm3,
    sel,
    order_base,
    alpha=ALPHA_DEF,
    w=W_DEF,
    marg_w=MARG_W_DEF,
    fable_guard="none",
    ramp_mode="base_rank",
    cal_temps=None,
):
    """Apply 0.744 GLM hybrid blend + 0.30-0.40 ramp + optional fable_guard to `sel`."""
    out = zl.copy()
    if len(sel) == 0:
        return out
    if cal_temps is None:
        tp18 = match_temperature(zl, H_REF)
        tp3 = match_temperature(zl, MARG_HREF)
    else:
        tp18, tp3 = cal_temps
    w18 = w / tp18
    w3 = marg_w / tp3
    ramp = compute_ramp(sel, len(zl), order_base, ramp_mode=ramp_mode)
    eff_alpha = alpha + 0.10 * ramp[:, None]
    term18 = (1.0 - eff_alpha) * w18 * ll[sel]
    term3 = eff_alpha * w3 * lm3[sel]
    delta = term18 + term3
    if fable_guard != "none":
        fable_gap = zl[sel, FAB] - np.logaddexp(zl[sel, G53], zl[sel, GF])
        pb_glm_ev = np.maximum(lm3[sel, G53], lm3[sel, GF])
        delta = apply_fable_guard(delta, term3, fable_gap, pb_glm_ev, fable_guard)
    out[sel] = zl[sel] + delta
    return out


class PromptBootstrap:
    """Exact paired prompt-clustered bootstrap using prompt-by-class count matrices."""

    def __init__(self, y, groups, n_boot=N_BOOT, seed=0):
        self.y = y
        self.n_boot = n_boot
        up, inv = np.unique(groups, return_inverse=True)
        self.n_prompts = len(up)
        self.inv = inv
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, self.n_prompts, size=(n_boot, self.n_prompts))
        self.mult = np.zeros((n_boot, self.n_prompts), dtype=np.float64)
        rows = np.repeat(np.arange(n_boot), self.n_prompts)
        np.add.at(self.mult, (rows, draws.ravel()), 1.0)

        self.n_pc = np.zeros((self.n_prompts, N_CLASSES), dtype=np.float64)
        np.add.at(self.n_pc, (inv, y), 1.0)
        self.N_bc = self.mult @ self.n_pc
        self.present = self.N_bc > 0
        self.n_present = self.present.sum(axis=1)

    def bacc_draws(self, pred):
        c_pc = np.zeros((self.n_prompts, N_CLASSES), dtype=np.float64)
        ok = pred == self.y
        np.add.at(c_pc, (self.inv[ok], self.y[ok]), 1.0)
        C_bc = self.mult @ c_pc
        rec = np.divide(C_bc, self.N_bc, out=np.zeros_like(C_bc), where=self.present)
        return rec.sum(axis=1) / self.n_present

    def paired_diff_ci(self, pred_a, pred_b):
        da = self.bacc_draws(pred_a)
        db = self.bacc_draws(pred_b)
        diff = da - db
        lo, hi = np.percentile(diff, [2.5, 97.5])
        return {
            "point_diff": float(bacc_fast(self.y, pred_a) - bacc_fast(self.y, pred_b)),
            "boot_mean": float(diff.mean()),
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
        }


def sample_dirichlet_draws(y, groups, n_draws=N_DIRICHLET, alpha=DIRICHLET_ALPHA, seed=123):
    """2-3 answers/prompt test-like draws with per-draw Dirichlet(alpha) class skew."""
    rng = np.random.default_rng(seed)
    up = np.unique(groups)
    gi = [np.flatnonzero(groups == g) for g in up]
    draws = []
    attempts = 0
    max_attempts = n_draws * 20 + 500
    while len(draws) < n_draws and attempts < max_attempts:
        attempts += 1
        cw = rng.dirichlet(np.full(N_CLASSES, float(alpha)))
        parts = []
        for rows in gi:
            k = min(int(rng.integers(2, 4)), len(rows))
            pr = cw[y[rows]]
            s = pr.sum()
            pr = pr / s if s > 0 else np.full(len(rows), 1.0 / len(rows))
            parts.append(rng.choice(rows, size=k, replace=False, p=pr))
        idx = np.concatenate(parts)
        if len(np.unique(y[idx])) < N_CLASSES:
            continue
        draws.append(idx)
    if len(draws) < n_draws:
        raise RuntimeError(f"Only generated {len(draws)}/{n_draws} valid 18-class Dirichlet draws")
    return draws


def fit_pb115_nested(X, y, groups):
    """Fit outer 5-fold OOF LL plus 10-pair zero-leakage inner OOF LL_inner."""
    t0 = time.monotonic()
    splits = list(GroupKFold(n_splits=5).split(X, y, groups))
    fold_id = np.empty(len(y), dtype=np.int64)
    for k, (_, te) in enumerate(splits):
        fold_id[te] = k

    LL = np.zeros((len(y), N_CLASSES), dtype=np.float64)
    for k in range(5):
        tr = fold_id != k
        te = fold_id == k
        LL[te] = predict_pb115(X[tr], y[tr], X[te])
    LM3 = marginal_logodds(LL)
    t_outer = time.monotonic() - t0
    print(
        f"PB115 outer 5-fold OOF ({t_outer:.1f}s): bal_acc={bacc_fast(y, LL.argmax(1)):.4f}; "
        f"glm-pair recall={np.isin(LL.argmax(1)[np.isin(y, [G53, GF])], [G53, GF]).mean():.3f}",
        flush=True,
    )

    # Zero-leakage inner OOF via C(5, 3) = 10 3-fold models (outer holdout never touches inner fits)
    t1 = time.monotonic()
    LL_inner = np.zeros((5, len(y), N_CLASSES), dtype=np.float64)
    LM3_inner = np.zeros((5, len(y), N_CLASSES), dtype=np.float64)
    for a in range(5):
        for b in range(a + 1, 5):
            tr = (fold_id != a) & (fold_id != b)
            ev = (fold_id == a) | (fold_id == b)
            ev_idx = np.flatnonzero(ev)
            pred_ev = predict_pb115(X[tr], y[tr], X[ev_idx])
            ma = fold_id[ev_idx] == a
            mb = fold_id[ev_idx] == b
            LL_inner[b, ev_idx[ma]] = pred_ev[ma]
            LL_inner[a, ev_idx[mb]] = pred_ev[mb]
    for k in range(5):
        tr = fold_id != k
        LM3_inner[k, tr] = marginal_logodds(LL_inner[k, tr])
    t_inner = time.monotonic() - t1
    print(f"PB115 inner 10-pair zero-leakage OOF ({t_inner:.1f}s) complete.", flush=True)
    return fold_id, LL, LM3, LL_inner, LM3_inner


def eval_predictions_summary(y, base_pred, post_pred):
    fixes = int(np.sum((base_pred != y) & (post_pred == y)))
    broken = int(np.sum((base_pred == y) & (post_pred != y)))
    return {
        "bal_acc": bacc_fast(y, post_pred),
        "fixes": fixes,
        "broken": broken,
        "net_fixes": fixes - broken,
        "changed_rate": float((post_pred != base_pred).mean()),
        "fable_recall": recall_cls(y, post_pred, FAB),
        "glm53_recall": recall_cls(y, post_pred, G53),
        "glmfl_recall": recall_cls(y, post_pred, GF),
    }


def flip_confusion_table(y, pred_before, pred_after):
    """Aggregate-only counts of (true_class, pred_before, pred_after) for flipped rows."""
    changed = np.flatnonzero(pred_before != pred_after)
    counts = Counter(
        (int(y[i]), int(pred_before[i]), int(pred_after[i])) for i in changed
    )
    rows = []
    for (yt, pb, pa), cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        effect = "FIX" if pa == yt else ("BREAK" if pb == yt else "SWAP")
        rows.append(
            {
                "true": LABELS[yt],
                "before": LABELS[pb],
                "after": LABELS[pa],
                "count": int(cnt),
                "effect": effect,
            }
        )
    return rows


def sweep_hyper_fast(zl, ll, lm3, y, cov, configs):
    """Fast precomputed evaluation of all (alpha, w, marg_w, fg) configs on a subset."""
    n = len(zl)
    base_pred = zl.argmax(1)
    glm_mass = np.exp(zl[:, G53]) + np.exp(zl[:, GF])
    order = np.argsort(-glm_mass, kind="stable")
    n_sel = int(cov * n)
    sel = order[:n_sel]
    if n_sel == 0:
        b0 = bacc_fast(y, base_pred)
        return np.full(len(configs), b0, dtype=np.float64)

    tp18 = match_temperature(zl, H_REF)
    tp3 = match_temperature(zl, MARG_HREF)
    ll_s = ll[sel] / tp18
    lm3_s = lm3[sel] / tp3
    zl_s = zl[sel]
    ramp = compute_ramp(sel, n, order, ramp_mode="base_rank")

    fable_gap = zl_s[:, FAB] - np.logaddexp(zl_s[:, G53], zl_s[:, GF])
    pb_glm_ev = np.maximum(lm3[sel, G53], lm3[sel, GF])
    m_fg0 = fable_gap > 0.0
    m_att0 = m_fg0 & (pb_glm_ev < 1.0)
    m_att05 = (fable_gap > 0.5) & (pb_glm_ev < 1.5)
    sig_scale = np.ones(n_sel, dtype=np.float64)
    if np.any(m_fg0):
        x = np.clip(pb_glm_ev[m_fg0] - fable_gap[m_fg0], -30.0, 30.0)
        sig_scale[m_fg0] = 1.0 / (1.0 + np.exp(-x))

    # Fixed counts outside `sel` to speed up bacc_fast inside the loop
    y_counts = np.bincount(y, minlength=N_CLASSES)
    present = y_counts > 0
    in_sel = np.zeros(n, dtype=bool)
    in_sel[sel] = True
    out_ok = (~in_sel) & (base_pred == y)
    base_correct_out = np.bincount(y[out_ok], minlength=N_CLASSES)
    y_sel = y[sel]

    scores = np.empty(len(configs), dtype=np.float64)
    for ci, (alpha, w, marg_w, fg) in enumerate(configs):
        eff_a = alpha + 0.10 * ramp[:, None]
        term18 = (1.0 - eff_a) * (w * ll_s)
        term3 = eff_a * (marg_w * lm3_s)
        delta = term18 + term3
        if fg == "marg_only_fable":
            delta[m_fg0] = term3[m_fg0]
        elif fg == "smooth_margin":
            delta *= sig_scale[:, None]
        elif fg == "atten_0.5_gap0":
            delta[m_att0] *= 0.5
        elif fg == "atten_0.25_gap0":
            delta[m_att0] *= 0.25
        elif fg == "atten_0.0_gap05":
            delta[m_att05] = 0.0
        p_sel = (zl_s + delta).argmax(1)
        c_sel = np.bincount(y_sel[p_sel == y_sel], minlength=N_CLASSES)
        tot_ok = base_correct_out + c_sel
        scores[ci] = float((tot_ok[present] / y_counts[present]).mean())
    return scores


def config_tiebreak_key(cfg):
    alpha, w, marg_w, fg = cfg
    fg_pen = 0 if fg == "none" else (1 if fg in ("marg_only_fable", "smooth_margin") else 2)
    dist = (alpha - ALPHA_DEF) ** 2 + (w - W_DEF) ** 2 + (marg_w - MARG_W_DEF) ** 2
    return (fg_pen, round(dist, 8), alpha, w, marg_w, fg)


def select_best_config(configs, scores, mask=None):
    idxs = np.arange(len(configs)) if mask is None else np.flatnonzero(mask)
    best_s = float(scores[idxs].max())
    cands = [i for i in idxs if scores[i] >= best_s - 1e-12]
    best_i = min(cands, key=lambda i: config_tiebreak_key(configs[i]))
    return configs[best_i], float(scores[best_i])


def main():
    t_start = time.monotonic()
    os.makedirs(OUTDIR, exist_ok=True)

    # ---------- 0. Load train, pb115 features, and OOF bases ----------
    train = pd.read_csv(find("name-that-llm/train.csv", required=True), dtype={"id": str})
    train["text"] = train["text"].fillna("").astype(str)
    assert LABELS == sorted(train.model.unique()), "Unexpected label set in train.csv"
    y = train.model.map({m: i for i, m in enumerate(LABELS)}).to_numpy(dtype=np.int64)
    groups = train.prompt_id.to_numpy()
    char_len = train["text"].str.len().to_numpy(dtype=np.float64)
    print(f"train={train.shape} prompts={train.prompt_id.nunique()}", flush=True)

    spec_path = find("ntl-prefixb-full-115/**/spec.json") or find("spec.json", required=True)
    with open(spec_path) as f:
        spec = json.load(f)
    assert spec["format"] == "ntl-prefixb-115-v1"
    cols = spec["features_54"] + spec["features_61"]
    pb_df = pd.read_parquet(find("pb_train_int4_d9.parquet", required=True)).set_index("id").loc[train.id]
    X = pb_df[cols].to_numpy(dtype=np.float64)
    assert X.shape == (len(train), 115) and np.isfinite(X).all()
    ntok = pb_df["glm53:n_tok"].to_numpy(dtype=np.int64)
    ntok_cap = np.minimum(ntok, MAX_TEXT_TOKENS)
    cost_arrays = {
        "tok1": ntok_cap + 1,
        "tok29": ntok_cap + 29,
    }
    ntok_proxy = np.minimum(np.maximum(char_len / 4.0, 1.0), float(MAX_TEXT_TOKENS))
    proxy_corr = float(np.corrcoef(ntok_proxy, ntok_cap)[0, 1]) if np.std(ntok_cap) > 0 else 0.0
    print(
        f"ntok_cap: mean={ntok_cap.mean():.1f} median={np.median(ntok_cap):.1f} "
        f"max={ntok_cap.max()} | char/4 proxy Pearson r={proxy_corr:.4f}",
        flush=True,
    )

    # Sanity check bacc_fast vs sklearn
    fold_id, LL, LM3, LL_inner, LM3_inner = fit_pb115_nested(X, y, groups)
    assert abs(bacc_fast(y, LL.argmax(1)) - balanced_accuracy_score(y, LL.argmax(1))) < 1e-12

    M = {}
    z = np.load(find("oof__q38r4__oof.npz", required=True), allow_pickle=True)
    M["q38r4"] = align_oof(z["lp"], z["ids"], train.id, z["labels"])
    for r in ("q14v5", "q8v5", "ll8v5"):
        p = find(f"oof_dump_{r}.npz")
        if p is None:
            continue
        z = np.load(p, allow_pickle=True)
        lp = np.stack([align_oof(z["lp"][k], z["ids"], train.id, z["labels"]) for k in range(z["lp"].shape[0])])
        per = pd.DataFrame(
            {"g": groups, **{k: lp[k, np.arange(len(y)), y] for k in range(len(lp))}}
        ).groupby("g").mean()
        fold = pd.Series(per.values.argmin(1), index=per.index)[groups].values
        M[f"L24_{r}"] = lp[fold, np.arange(len(y))]
    p_nat = find("native_oof.npz")
    if p_nat is not None:
        z = np.load(p_nat, allow_pickle=True)
        M["native"] = align_oof(
            z["lp"].astype(np.float64),
            z["ids"],
            train.id,
            z["labels"] if "labels" in z.files else None,
        )

    BASES = {"q38r4": M["q38r4"]}
    if all(f"L24_{r}" in M for r in ("q14v5", "q8v5", "ll8v5")):
        rd = norm_lp((3 * M["q38r4"] + 3 * M["L24_q14v5"] + 2 * M["L24_q8v5"] + M["L24_ll8v5"]) / 9.0)
        BASES["readers"] = rd
        if "native" in M:
            BASES["readers+native"] = norm_lp(0.6 * rd + 0.4 * M["native"])

    base_stats = {}
    for bname, zl in BASES.items():
        bp = zl.argmax(1)
        base_stats[bname] = {
            "bal_acc": bacc_fast(y, bp),
            "fable_recall": recall_cls(y, bp, FAB),
            "glm53_recall": recall_cls(y, bp, G53),
            "glmfl_recall": recall_cls(y, bp, GF),
        }
        print(
            f"base {bname:14s}: bal_acc={base_stats[bname]['bal_acc']:.4f} "
            f"fable={base_stats[bname]['fable_recall']:.3f} "
            f"glm53={base_stats[bname]['glm53_recall']:.3f} "
            f"glmfl={base_stats[bname]['glmfl_recall']:.3f}",
            flush=True,
        )

    boot = PromptBootstrap(y, groups, n_boot=N_BOOT, seed=0)
    dir_draws = sample_dirichlet_draws(y, groups, n_draws=N_DIRICHLET, alpha=DIRICHLET_ALPHA, seed=123)
    mean_draw_len = float(np.mean([len(d) for d in dir_draws]))
    print(
        f"Prepared {N_BOOT} paired prompt-bootstrap draws and {len(dir_draws)} Dirichlet(alpha={DIRICHLET_ALPHA}) "
        f"2-3/prompt draws (mean {mean_draw_len:.1f} rows/draw).",
        flush=True,
    )

    summary = {
        "meta": {
            "n_rows": int(len(train)),
            "n_prompts": int(train.prompt_id.nunique()),
            "ntok_mean": float(ntok_cap.mean()),
            "ntok_median": float(np.median(ntok_cap)),
            "proxy_corr": proxy_corr,
            "pb115_oof_bal_acc": bacc_fast(y, LL.argmax(1)),
            "bases": base_stats,
            "n_boot": N_BOOT,
            "n_dirichlet": len(dir_draws),
            "dirichlet_alpha": DIRICHLET_ALPHA,
            "max_cover": MAX_COVER,
        },
        "section1_queue_policies": [],
        "section1_ramp_mode_check": [],
        "section1_go_nogo": [],
        "section2_flips": {},
        "section2_1d_slices": [],
        "section2_nested_cv": [],
        "section2_dirichlet_fable_check": [],
    }

    # =========================================================================
    # SECTION 1 — Equal-Budget Queue Policy Comparison
    # =========================================================================
    print("\n" + "=" * 88)
    print("SECTION 1 — Equal-Budget GLM Queue Policy Comparison (tok1=min(ntok,512)+1, tok29=+29)")
    print("=" * 88, flush=True)

    for bname, zl in BASES.items():
        base_pred = zl.argmax(1)
        base_bacc = base_stats[bname]["bal_acc"]
        cal_temps = (match_temperature(zl, H_REF), match_temperature(zl, MARG_HREF))
        orders = compute_policy_orders(zl, ntok_cap, char_len)
        order_base = orders["baseline_mass"]

        # Precompute 200 Dirichlet draws across all (cost_model, budget_cov, policy)
        dir_scores = {
            (cm, cov, pol): np.empty(len(dir_draws), dtype=np.float64)
            for cm in COST_MODELS
            for cov in BUDGET_COVS
            for pol in POLICIES
        }
        dir_no_glm = np.empty(len(dir_draws), dtype=np.float64)

        for di, idx in enumerate(dir_draws):
            zl_d = zl[idx]
            ll_d = LL[idx]
            lm3_d = LM3[idx]
            y_d = y[idx]
            nt_d = ntok_cap[idx]
            cl_d = char_len[idx]
            c_d = {"tok1": nt_d + 1, "tok29": nt_d + 29}

            dir_no_glm[di] = bacc_fast(y_d, zl_d.argmax(1))
            tp18_d = match_temperature(zl_d, H_REF)
            tp3_d = match_temperature(zl_d, MARG_HREF)
            w18_d = W_DEF / tp18_d
            w3_d = MARG_W_DEF / tp3_d
            delta0_d = (1.0 - ALPHA_DEF) * w18_d * ll_d + ALPHA_DEF * w3_d * lm3_d
            ev_diff_d = w3_d * lm3_d - w18_d * ll_d

            ord_d = compute_policy_orders(zl_d, nt_d, cl_d)
            ob_d = ord_d["baseline_mass"]
            pos_d = np.empty(len(idx), dtype=np.int64)
            pos_d[ob_d] = np.arange(len(idx))
            ramp_all_d = np.clip((pos_d / float(len(idx)) - 0.30) / 0.10, 0.0, 1.0)
            full_delta_d = delta0_d + 0.10 * ramp_all_d[:, None] * ev_diff_d
            pred_base_d = zl_d.argmax(1)
            pred_glm_d = (zl_d + full_delta_d).argmax(1)

            for cm in COST_MODELS:
                cost_d = c_d[cm]
                for cov in BUDGET_COVS:
                    n_b = int(cov * len(idx))
                    bud_d = int(cost_d[ob_d[:n_b]].sum())
                    for pol in POLICIES:
                        sel_d, _ = select_by_budget(ord_d[pol], cost_d, bud_d, max_cover=MAX_COVER)
                        pr_d = pred_base_d.copy()
                        pr_d[sel_d] = pred_glm_d[sel_d]
                        dir_scores[(cm, cov, pol)][di] = bacc_fast(y_d, pr_d)

        # Full-train evaluation + paired prompt bootstrap + merge Dirichlet results
        for cm in COST_MODELS:
            cost_arr = cost_arrays[cm]
            print(f"\n--- Base: {bname} | Cost model: {cm} (base bal_acc={base_bacc:.4f}) ---")
            for cov in BUDGET_COVS:
                n_b = int(cov * len(zl))
                budget = int(cost_arr[order_base[:n_b]].sum())
                print(
                    f"\n  Budget = baseline {cov:.2f} cov (n_base={n_b}, {cm}_budget={budget}, "
                    f"4k_scale={budget * 4000.0 / len(zl):.0f})"
                )
                print(
                    "  policy                   n_sel  cov   tok1_4k   sec   bacc   vs_base  "
                    "boot_95CI_vs_base    fix/brk/net  fab   g53   gfl   dir_vs_base (1.96*SE)"
                )
                # Baseline policy first for paired comparison
                sel_bm, _ = select_by_budget(order_base, cost_arr, budget, max_cover=MAX_COVER)
                assert np.array_equal(sel_bm, order_base[:n_b])
                pred_bm = apply_glm_selected(
                    zl, LL, LM3, sel_bm, order_base, cal_temps=cal_temps
                ).argmax(1)

                for pol in POLICIES:
                    sel, hit_cap = select_by_budget(orders[pol], cost_arr, budget, max_cover=MAX_COVER)
                    assert int(cost_arr[sel].sum()) <= budget
                    if pol == "shared_priority_744" and cov <= 0.15:
                        assert np.array_equal(sel, sel_bm), "shared_priority must match baseline below 20%"
                    acct = stage_accounting(sel, len(zl), ntok_cap)
                    post_z = apply_glm_selected(
                        zl, LL, LM3, sel, order_base, cal_temps=cal_temps
                    )
                    pred = post_z.argmax(1)
                    ev = eval_predictions_summary(y, base_pred, pred)
                    bci = boot.paired_diff_ci(pred, pred_bm)

                    ds_pol = dir_scores[(cm, cov, pol)]
                    ds_bm = dir_scores[(cm, cov, "baseline_mass")]
                    diff_dir = ds_pol - ds_bm
                    gain_dir = ds_pol - dir_no_glm
                    se_diff = float(np.std(diff_dir, ddof=1) / np.sqrt(len(diff_dir)))
                    se_gain = float(np.std(gain_dir, ddof=1) / np.sqrt(len(gain_dir)))

                    rec = {
                        "base": bname,
                        "cost_model": cm,
                        "budget_cov": cov,
                        "budget_raw": budget,
                        "policy": pol,
                        "hit_max_cover": hit_cap,
                        **acct,
                        **ev,
                        "gain_vs_no_glm": float(ev["bal_acc"] - base_bacc),
                        "diff_vs_baseline_mass": bci["point_diff"],
                        "boot_mean_vs_baseline_mass": bci["boot_mean"],
                        "boot_ci95_lo": bci["ci95_lo"],
                        "boot_ci95_hi": bci["ci95_hi"],
                        "dir_bacc_mean": float(ds_pol.mean()),
                        "dir_gain_vs_no_glm_mean": float(gain_dir.mean()),
                        "dir_gain_vs_no_glm_ci95": float(1.96 * se_gain),
                        "dir_diff_vs_baseline_mass_mean": float(diff_dir.mean()),
                        "dir_diff_vs_baseline_mass_ci95": float(1.96 * se_diff),
                    }
                    summary["section1_queue_policies"].append(rec)
                    cap_flag = "*" if hit_cap else " "
                    print(
                        f"  {pol:22s}{cap_flag} {acct['n_sel']:5d} {acct['row_cov']:5.3f} "
                        f"{acct['tok1_4k']:8.0f} {acct['est_stage_s']:5.0f} {ev['bal_acc']:.4f} "
                        f"{bci['point_diff']:+7.4f} [{bci['ci95_lo']:+.4f},{bci['ci95_hi']:+.4f}] "
                        f"{ev['fixes']:3d}/{ev['broken']:3d}/{ev['net_fixes']:+4d} "
                        f"{ev['fable_recall']:.3f} {ev['glm53_recall']:.3f} {ev['glmfl_recall']:.3f} "
                        f"{diff_dir.mean():+.4f} +/- {1.96 * se_diff:.4f}"
                    )

            # GPT Go Criterion check: policy at 15% budget vs baseline_mass at 23% budget
            rows_cm = [
                r for r in summary["section1_queue_policies"]
                if r["base"] == bname and r["cost_model"] == cm
            ]
            bm23 = next(r for r in rows_cm if r["budget_cov"] == 0.23 and r["policy"] == "baseline_mass")
            best15 = max(
                [r for r in rows_cm if r["budget_cov"] == 0.15],
                key=lambda r: r["bal_acc"],
            )
            gap15_vs_bm23 = float(best15["bal_acc"] - bm23["bal_acc"])
            dir_gap15_vs_bm23 = float(best15["dir_bacc_mean"] - bm23["dir_bacc_mean"])
            go_rec = {
                "base": bname,
                "cost_model": cm,
                "bm23_bacc": bm23["bal_acc"],
                "bm23_sec": bm23["est_stage_s"],
                "best15_policy": best15["policy"],
                "best15_bacc": best15["bal_acc"],
                "best15_sec": best15["est_stage_s"],
                "gap_best15_minus_bm23": gap15_vs_bm23,
                "dir_gap_best15_minus_bm23": dir_gap15_vs_bm23,
                "meets_gpt_15_matches_23_within_001": bool(gap15_vs_bm23 >= -0.001),
            }
            summary["section1_go_nogo"].append(go_rec)
            print(
                f"\n  [GPT Go Check {bname}/{cm}] best@15% ({best15['policy']}): "
                f"bacc={best15['bal_acc']:.4f} vs bm@23%={bm23['bal_acc']:.4f} "
                f"(gap={gap15_vs_bm23:+.4f}, dir_gap={dir_gap15_vs_bm23:+.4f}, "
                f"saves {bm23['est_stage_s'] - best15['est_stage_s']:.0f}s; "
                f"within 0.001? {go_rec['meets_gpt_15_matches_23_within_001']})"
            )

        # Ramp-mode diagnostic: base_rank (exact v1_stage.py) vs queue_pos at 23% and 32% (tok1)
        if bname == ("readers+native" if "readers+native" in BASES else bname):
            cost_arr = cost_arrays["tok1"]
            for cov in (0.23, 0.32):
                budget = int(cost_arr[order_base[: int(cov * len(zl))]].sum())
                for pol in ("shared_priority_744", "gpt_val_per_tok1", "glm_fable_val_per_tok1"):
                    sel, _ = select_by_budget(orders[pol], cost_arr, budget, max_cover=MAX_COVER)
                    p_br = apply_glm_selected(
                        zl, LL, LM3, sel, order_base, ramp_mode="base_rank", cal_temps=cal_temps
                    ).argmax(1)
                    p_qp = apply_glm_selected(
                        zl, LL, LM3, sel, order_base, ramp_mode="queue_pos", cal_temps=cal_temps
                    ).argmax(1)
                    summary["section1_ramp_mode_check"].append(
                        {
                            "base": bname,
                            "budget_cov": cov,
                            "policy": pol,
                            "bacc_base_rank_ramp": bacc_fast(y, p_br),
                            "bacc_queue_pos_ramp": bacc_fast(y, p_qp),
                            "diff": float(bacc_fast(y, p_br) - bacc_fast(y, p_qp)),
                            "n_diff_preds": int(np.sum(p_br != p_qp)),
                        }
                    )

    print("\n--- Ramp-Mode Sensitivity Check (base_rank [0.744 v1_stage] vs queue_pos, tok1) ---")
    for r in summary["section1_ramp_mode_check"]:
        print(
            f"  {r['base']:14s} cov={r['budget_cov']:.2f} {r['policy']:22s}: "
            f"base_rank={r['bacc_base_rank_ramp']:.4f} vs queue_pos={r['bacc_queue_pos_ramp']:.4f} "
            f"(diff={r['diff']:+.4f}, n_diff_rows={r['n_diff_preds']})"
        )

    # =========================================================================
    # SECTION 2 — claude-fable-5 Recall Drop Forensics & Hyperparameter Sweep
    # =========================================================================
    print("\n" + "=" * 88)
    print("SECTION 2 — claude-fable-5 Recall Drop Forensics & Leak-Free Nested 5-Fold Sweep")
    print("=" * 88, flush=True)

    # ---------- 2A. Flip Confusion Table (0% -> 10% -> 15% -> 23% -> 32%) ----------
    print("\n== 2A. Flip Confusion Tables (counts only — zero row IDs/text)")
    TRANSITIONS = [
        (0.00, 0.10),
        (0.10, 0.15),
        (0.15, 0.23),
        (0.23, 0.32),
        (0.10, 0.23),
        (0.00, 0.23),
    ]
    for bname, zl in BASES.items():
        cal_temps = (match_temperature(zl, H_REF), match_temperature(zl, MARG_HREF))
        glm_mass = np.exp(zl[:, G53]) + np.exp(zl[:, GF])
        order_base = np.argsort(-glm_mass, kind="stable")
        preds_cov = {}
        for c in FORENSIC_COVS:
            sel = order_base[: int(c * len(zl))]
            preds_cov[c] = apply_glm_selected(
                zl, LL, LM3, sel, order_base, cal_temps=cal_temps
            ).argmax(1)

        summary["section2_flips"][bname] = {}
        print(f"\n-- Base: {bname}")
        for c in FORENSIC_COVS:
            pr = preds_cov[c]
            print(
                f"   cov={c:.2f}: bacc={bacc_fast(y, pr):.4f} "
                f"fable={recall_cls(y, pr, FAB):.3f} "
                f"glm53={recall_cls(y, pr, G53):.3f} "
                f"glmfl={recall_cls(y, pr, GF):.3f}"
            )

        for lo, hi in TRANSITIONS:
            key = f"{lo:.2f}->{hi:.2f}"
            tbl = flip_confusion_table(y, preds_cov[lo], preds_cov[hi])
            fable_tbl = [
                r for r in tbl
                if r["true"] == "claude-fable-5"
                or r["before"] == "claude-fable-5"
                or r["after"] == "claude-fable-5"
            ]
            # Aggregate diagnostics on true Fable broken vs fixed rows (only if count >= 3)
            p_lo, p_hi = preds_cov[lo], preds_cov[hi]
            fab_fixed = np.flatnonzero((y == FAB) & (p_lo != FAB) & (p_hi == FAB))
            fab_broken = np.flatnonzero((y == FAB) & (p_lo == FAB) & (p_hi != FAB))
            fable_gap_all = zl[:, FAB] - np.logaddexp(zl[:, G53], zl[:, GF])
            pb_glm_all = np.maximum(LM3[:, G53], LM3[:, GF])
            agg_diag = {}
            for tag, rows_i in (("fable_fixed", fab_fixed), ("fable_broken", fab_broken)):
                entry = {"count": int(len(rows_i))}
                if len(rows_i) >= 3:
                    entry.update(
                        {
                            "mean_base_glm_mass": float(glm_mass[rows_i].mean()),
                            "mean_base_fable_prob": float(np.exp(zl[rows_i, FAB]).mean()),
                            "mean_fable_gap": float(fable_gap_all[rows_i].mean()),
                            "mean_pb_glm_lm3": float(pb_glm_all[rows_i].mean()),
                            "frac_flipped_to_glm": float(np.isin(p_hi[rows_i], [G53, GF]).mean()),
                        }
                    )
                agg_diag[tag] = entry

            summary["section2_flips"][bname][key] = {
                "total_flips": int(sum(r["count"] for r in tbl)),
                "fixes": int(sum(r["count"] for r in tbl if r["effect"] == "FIX")),
                "broken": int(sum(r["count"] for r in tbl if r["effect"] == "BREAK")),
                "swaps": int(sum(r["count"] for r in tbl if r["effect"] == "SWAP")),
                "fable_diagnostics": agg_diag,
                "table": tbl,
            }
            if bname == ("readers+native" if "readers+native" in BASES else bname) or key == "0.10->0.23":
                print(
                    f"\n   Transition {key} (total_flips={sum(r['count'] for r in tbl)}, "
                    f"FIX={sum(r['count'] for r in tbl if r['effect'] == 'FIX')}, "
                    f"BREAK={sum(r['count'] for r in tbl if r['effect'] == 'BREAK')}, "
                    f"SWAP={sum(r['count'] for r in tbl if r['effect'] == 'SWAP')}):"
                )
                show = tbl if key == "0.10->0.23" else tbl[:12]
                for r in show:
                    print(
                        f"     [{r['effect']:5s}] {r['true']:22s} : {r['before']:22s} -> {r['after']:22s}  n={r['count']}"
                    )
                if len(tbl) > len(show):
                    print(f"     ... ({len(tbl) - len(show)} more rare transitions in JSON)")
                if fable_tbl and key != "0.10->0.23":
                    print("     Fable-involving flips:")
                    for r in fable_tbl:
                        print(
                            f"       [{r['effect']:5s}] {r['true']:22s} : {r['before']:22s} -> {r['after']:22s}  n={r['count']}"
                        )
                if agg_diag["fable_broken"]["count"] > 0 or agg_diag["fable_fixed"]["count"] > 0:
                    print(f"     Fable diag (aggregates): {json.dumps(agg_diag)}")

    # ---------- 2B. 1D Single-Knob Slices on Full OOF ----------
    print("\n== 2B. 1D Single-Knob Sensitivity around 0.744 Default (alpha=0.55, W=1.5, MARG_W=1.2, fg=none)")
    primary_base = "readers+native" if "readers+native" in BASES else list(BASES.keys())[-1]
    zl_p = BASES[primary_base]
    base_pred_p = zl_p.argmax(1)
    cal_p = (match_temperature(zl_p, H_REF), match_temperature(zl_p, MARG_HREF))
    ob_p = np.argsort(-(np.exp(zl_p[:, G53]) + np.exp(zl_p[:, GF])), kind="stable")

    for cov in SWEEP_COVS:
        sel = ob_p[: int(cov * len(zl_p))]
        pred_def = apply_glm_selected(zl_p, LL, LM3, sel, ob_p, cal_temps=cal_p).argmax(1)
        print(f"\n  [{primary_base} | cov={cov:.2f}]")
        knob_specs = (
            [("GLM_ALPHA", a, W_DEF, MARG_W_DEF, "none") for a in ALPHA_GRID]
            + [("W", ALPHA_DEF, w, MARG_W_DEF, "none") for w in W_GRID]
            + [("MARG_W", ALPHA_DEF, W_DEF, mw, "none") for mw in MARG_W_GRID]
            + [("fable_guard", ALPHA_DEF, W_DEF, MARG_W_DEF, fg) for fg in FABLE_GUARDS]
        )
        for knob, a, w, mw, fg in knob_specs:
            pr = apply_glm_selected(
                zl_p, LL, LM3, sel, ob_p, alpha=a, w=w, marg_w=mw, fable_guard=fg, cal_temps=cal_p
            ).argmax(1)
            ev = eval_predictions_summary(y, base_pred_p, pr)
            bci = boot.paired_diff_ci(pr, pred_def)
            val_str = str(fg) if knob == "fable_guard" else f"{(a if knob == 'GLM_ALPHA' else (w if knob == 'W' else mw)):.2f}"
            summary["section2_1d_slices"].append(
                {
                    "base": primary_base,
                    "cov": cov,
                    "knob": knob,
                    "value": val_str,
                    "alpha": a,
                    "w": w,
                    "marg_w": mw,
                    "fable_guard": fg,
                    **ev,
                    "diff_vs_default": bci["point_diff"],
                    "boot_ci95_lo": bci["ci95_lo"],
                    "boot_ci95_hi": bci["ci95_hi"],
                }
            )
            print(
                f"    {knob:11s}={val_str:16s}  bacc={ev['bal_acc']:.4f} ({bci['point_diff']:+.4f} "
                f"[{bci['ci95_lo']:+.4f},{bci['ci95_hi']:+.4f}])  "
                f"fable={ev['fable_recall']:.3f} g53={ev['glm53_recall']:.3f} gfl={ev['glmfl_recall']:.3f}  "
                f"fix/brk={ev['fixes']}/{ev['broken']}"
            )

    # ---------- 2C. Zero-Leakage Prompt-Grouped Nested 5-Fold CV Sweep ----------
    print("\n== 2C. Zero-Leakage Prompt-Grouped Nested 5-Fold CV Sweep (480 configs)")
    all_configs = [
        (a, w, mw, fg)
        for a in ALPHA_GRID
        for w in W_GRID
        for mw in MARG_W_GRID
        for fg in FABLE_GUARDS
    ]
    mask_hyper_only = np.array([fg == "none" for (_, _, _, fg) in all_configs], dtype=bool)
    mask_fg_only = np.array(
        [(a == ALPHA_DEF and w == W_DEF and mw == MARG_W_DEF) for (a, w, mw, _) in all_configs],
        dtype=bool,
    )
    mask_all = np.ones(len(all_configs), dtype=bool)
    modes = [
        ("nested_hyper_only", mask_hyper_only),
        ("nested_fable_guard_only", mask_fg_only),
        ("nested_full_grid", mask_all),
    ]

    median_nested_cfg_primary = {}
    for bname, zl in BASES.items():
        base_pred = zl.argmax(1)
        print(f"\n-- Base: {bname}")
        for cov in SWEEP_COVS:
            preds_mode = {m: np.empty(len(y), dtype=np.int64) for m, _ in modes}
            pred_def_fw = np.empty(len(y), dtype=np.int64)
            chosen_per_fold = {m: [] for m, _ in modes}

            for k in range(5):
                tr_idx = np.flatnonzero(fold_id != k)
                te_idx = np.flatnonzero(fold_id == k)

                # Inner CV selection strictly on tr_idx with zero-leakage LL_inner[k, tr_idx]
                inner_scores = sweep_hyper_fast(
                    zl[tr_idx], LL_inner[k, tr_idx], LM3_inner[k, tr_idx], y[tr_idx], cov, all_configs
                )

                # Outer holdout evaluation on te_idx using outer OOF LL[te_idx]
                zl_te = zl[te_idx]
                ll_te = LL[te_idx]
                lm3_te = LM3[te_idx]
                ob_te = np.argsort(-(np.exp(zl_te[:, G53]) + np.exp(zl_te[:, GF])), kind="stable")
                sel_te = ob_te[: int(cov * len(te_idx))]
                cal_te = (match_temperature(zl_te, H_REF), match_temperature(zl_te, MARG_HREF))

                pred_def_fw[te_idx] = apply_glm_selected(
                    zl_te, ll_te, lm3_te, sel_te, ob_te, cal_temps=cal_te
                ).argmax(1)

                for mname, mmask in modes:
                    cfg, inner_b = select_best_config(all_configs, inner_scores, mask=mmask)
                    a_s, w_s, mw_s, fg_s = cfg
                    chosen_per_fold[mname].append(
                        {
                            "fold": k,
                            "alpha": a_s,
                            "w": w_s,
                            "marg_w": mw_s,
                            "fable_guard": fg_s,
                            "inner_bacc": inner_b,
                        }
                    )
                    preds_mode[mname][te_idx] = apply_glm_selected(
                        zl_te,
                        ll_te,
                        lm3_te,
                        sel_te,
                        ob_te,
                        alpha=a_s,
                        w=w_s,
                        marg_w=mw_s,
                        fable_guard=fg_s,
                        cal_temps=cal_te,
                    ).argmax(1)

            def_ev = eval_predictions_summary(y, base_pred, pred_def_fw)
            print(
                f"  cov={cov:.2f}  default_744 (foldwise): bacc={def_ev['bal_acc']:.4f} "
                f"fable={def_ev['fable_recall']:.3f} g53={def_ev['glm53_recall']:.3f} "
                f"gfl={def_ev['glmfl_recall']:.3f} fix/brk={def_ev['fixes']}/{def_ev['broken']}"
            )
            summary["section2_nested_cv"].append(
                {
                    "base": bname,
                    "cov": cov,
                    "mode": "default_744_foldwise",
                    **def_ev,
                    "diff_vs_default": 0.0,
                    "boot_ci95_lo": 0.0,
                    "boot_ci95_hi": 0.0,
                    "chosen_per_fold": [],
                }
            )
            for mname, _ in modes:
                ev = eval_predictions_summary(y, base_pred, preds_mode[mname])
                bci = boot.paired_diff_ci(preds_mode[mname], pred_def_fw)
                folds_str = ", ".join(
                    f"({c['alpha']:.2f},{c['w']:.2f},{c['marg_w']:.1f},{c['fable_guard']})"
                    for c in chosen_per_fold[mname]
                )
                print(
                    f"           {mname:23s}: bacc={ev['bal_acc']:.4f} ({bci['point_diff']:+.4f} "
                    f"[{bci['ci95_lo']:+.4f},{bci['ci95_hi']:+.4f}]) "
                    f"fable={ev['fable_recall']:.3f} g53={ev['glm53_recall']:.3f} "
                    f"gfl={ev['glmfl_recall']:.3f} fix/brk={ev['fixes']}/{ev['broken']}"
                )
                print(f"             fold picks: {folds_str}")
                summary["section2_nested_cv"].append(
                    {
                        "base": bname,
                        "cov": cov,
                        "mode": mname,
                        **ev,
                        "diff_vs_default": bci["point_diff"],
                        "boot_ci95_lo": bci["ci95_lo"],
                        "boot_ci95_hi": bci["ci95_hi"],
                        "chosen_per_fold": chosen_per_fold[mname],
                    }
                )
                if bname == primary_base and mname == "nested_full_grid":
                    picks = chosen_per_fold[mname]
                    fg_mode = Counter(c["fable_guard"] for c in picks).most_common(1)[0][0]
                    median_nested_cfg_primary[cov] = (
                        float(np.median([c["alpha"] for c in picks])),
                        float(np.median([c["w"] for c in picks])),
                        float(np.median([c["marg_w"] for c in picks])),
                        fg_mode,
                    )

    # ---------- 2D. 200 Dirichlet-Skewed Draws Check on Fable Guards & Median Nested Config ----------
    print(f"\n== 2D. 200 Dirichlet-Skewed 2-3/Prompt Draws Check on {primary_base} (cov=0.23, 0.32)")
    for cov in (0.23, 0.32):
        candidates = [("default_744", ALPHA_DEF, W_DEF, MARG_W_DEF, "none")]
        for fg in FABLE_GUARDS:
            if fg != "none":
                candidates.append((f"guard:{fg}", ALPHA_DEF, W_DEF, MARG_W_DEF, fg))
        if cov in median_nested_cfg_primary:
            ma, mw_w, mmw, mfg = median_nested_cfg_primary[cov]
            candidates.append(("median_nested_full", ma, mw_w, mmw, mfg))

        scores_d = {name: np.empty(len(dir_draws), dtype=np.float64) for name, *_ in candidates}
        fable_d = {name: np.empty(len(dir_draws), dtype=np.float64) for name, *_ in candidates}

        for di, idx in enumerate(dir_draws):
            zl_d = zl_p[idx]
            ll_d = LL[idx]
            lm3_d = LM3[idx]
            y_d = y[idx]
            ob_d = np.argsort(-(np.exp(zl_d[:, G53]) + np.exp(zl_d[:, GF])), kind="stable")
            sel_d = ob_d[: int(cov * len(idx))]
            cal_d = (match_temperature(zl_d, H_REF), match_temperature(zl_d, MARG_HREF))
            for name, a_c, w_c, mw_c, fg_c in candidates:
                pr_d = apply_glm_selected(
                    zl_d,
                    ll_d,
                    lm3_d,
                    sel_d,
                    ob_d,
                    alpha=a_c,
                    w=w_c,
                    marg_w=mw_c,
                    fable_guard=fg_c,
                    cal_temps=cal_d,
                ).argmax(1)
                scores_d[name][di] = bacc_fast(y_d, pr_d)
                fable_d[name][di] = recall_cls(y_d, pr_d, FAB)

        print(f"\n  [{primary_base} | cov={cov:.2f}]")
        ref_s = scores_d["default_744"]
        ref_f = fable_d["default_744"]
        for name, a_c, w_c, mw_c, fg_c in candidates:
            diff_s = scores_d[name] - ref_s
            diff_f = fable_d[name] - ref_f
            se_s = float(np.std(diff_s, ddof=1) / np.sqrt(len(diff_s)))
            se_f = float(np.std(diff_f, ddof=1) / np.sqrt(len(diff_f)))
            summary["section2_dirichlet_fable_check"].append(
                {
                    "base": primary_base,
                    "cov": cov,
                    "candidate": name,
                    "alpha": a_c,
                    "w": w_c,
                    "marg_w": mw_c,
                    "fable_guard": fg_c,
                    "dir_bacc_mean": float(scores_d[name].mean()),
                    "dir_diff_vs_default_mean": float(diff_s.mean()),
                    "dir_diff_vs_default_ci95": float(1.96 * se_s),
                    "dir_fable_mean": float(fable_d[name].mean()),
                    "dir_fable_diff_mean": float(diff_f.mean()),
                    "dir_fable_diff_ci95": float(1.96 * se_f),
                }
            )
            print(
                f"    {name:22s} ({a_c:.2f},{w_c:.2f},{mw_c:.1f},{fg_c:15s}): "
                f"bacc={scores_d[name].mean():.4f} ({diff_s.mean():+.4f} +/- {1.96 * se_s:.4f}) | "
                f"fable={fable_d[name].mean():.3f} ({diff_f.mean():+.3f} +/- {1.96 * se_f:.3f})"
            )

    summary["meta"]["total_elapsed_s"] = float(time.monotonic() - t_start)
    out_path = os.path.join(OUTDIR, "glm_queue_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_path} (aggregates only) in {summary['meta']['total_elapsed_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
