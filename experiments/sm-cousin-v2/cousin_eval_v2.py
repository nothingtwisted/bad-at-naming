"""Cousin likelihood re-evaluation v2 (CPU offline audit + zero-leakage nested fusion).

Fixes the mass-leaking bug in experiments/sm-cousin-eval/cousin_eval.py:66-74,
audits tbn12321/ntl-stack-oof (stack_oof.npz) folds for prompt grouping / leakage,
evaluates regularized within-lab specialists (LR, PB115-style LGBM, 0.5*LR + 0.5*LGBM)
on SM's already-computed feat_gemma4.parquet and feat_gptoss.parquet using strictly
prompt-grouped nested CV, and tests mass-preserving fusion onto honest readers,
readers+native, and stack_oof with 1,000-draw prompt bootstrap and 200 Dirichlet-skewed
sparse test-like draws.

Prints aggregates only (no per-row text or predictions). Writes cousin_v2_summary.json
to OUTDIR.
"""

from __future__ import annotations

import glob
import json
import math
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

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
LABS = np.array([m.split("-")[0] for m in LABELS])
LABEL_TO_IDX = {m: i for i, m in enumerate(LABELS)}

GEMINI_4_LABELS = [
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]
GEMINI_FLASH_3_LABELS = [
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]
GPT_5_LABELS = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
]
GPT_4_LABELS = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
]
FABLE_GLM_LABELS = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]
GPT_56_LABELS = ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]

I7 = LABEL_TO_IDX["gemini-3.7-flash"]
I8 = LABEL_TO_IDX["gemini-3.8-flash"]

C_GRID = [0.01, 0.03, 0.1, 0.3]
ALPHA_GRID = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
MODEL_CHOICES = [
    "LR_C0.01",
    "LR_C0.03",
    "LR_C0.10",
    "LR_C0.30",
    "LR_nestedC",
    "LGBM",
    "ENS_0.5LR_0.5LGBM",
]

ROOT = os.environ.get("COUSIN_INPUT", "/kaggle/input")
OUTDIR = os.environ.get("COUSIN_OUT", "/kaggle/working")


def find(pattern: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(ROOT, "**", pattern), recursive=True))
    return hits[0] if hits else None


def safe_bacc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = np.unique(y_true)
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in present]))


def norm_lp(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if np.all(X >= 0) and np.allclose(X.sum(axis=1), 1.0, atol=1e-3):
        X = np.log(np.clip(X, 1e-12, None))
    return X - logsumexp(X, axis=1, keepdims=True)


def align_matrix(
    X: np.ndarray,
    train_ids: pd.Series,
    ids: np.ndarray | None = None,
    labs: np.ndarray | None = None,
) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if ids is not None:
        ids_str = np.asarray(ids).astype(str)
        assert set(train_ids).issubset(set(ids_str)), "OOF ids do not cover train ids"
        pos = pd.Series(np.arange(len(ids_str)), index=ids_str)
        X = X[pos[train_ids].to_numpy()]
    if labs is not None:
        labs_list = list(np.asarray(labs).astype(str))
        X = X[:, [labs_list.index(m) for m in LABELS]]
    return norm_lp(X)


def blend_old_leaking(
    Rlp: np.ndarray, C: np.ndarray, a: float, cols: np.ndarray
) -> np.ndarray:
    """Original cousin_eval.py blend (leaks lab mass downward)."""
    out = np.asarray(Rlp, dtype=np.float64).copy()
    c_within = C[:, cols] - logsumexp(C[:, cols], axis=1, keepdims=True)
    out[:, cols] += a * c_within
    return out


def blend_preserve_mass(
    Rlp: np.ndarray, C: np.ndarray, a: float, cols: np.ndarray
) -> np.ndarray:
    """Mass-preserving within-lab fusion (restores lab logsumexp exactly, like pngy_residual.py)."""
    out = np.asarray(Rlp, dtype=np.float64).copy()
    if a == 0.0:
        return out
    c_within = C[:, cols] - logsumexp(C[:, cols], axis=1, keepdims=True)
    orig_mass = logsumexp(out[:, cols], axis=1, keepdims=True)
    combined = out[:, cols] + a * c_within
    out[:, cols] = combined - logsumexp(combined, axis=1, keepdims=True) + orig_mass
    return out


def load_honest_l24(
    reader: str, train_ids: pd.Series, y: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray | None, dict]:
    p = find(f"oof_dump_{reader}.npz")
    if p is None:
        return None, {"status": "missing"}
    z = np.load(p, allow_pickle=True)
    k_folds = z["lp"].shape[0]
    lp = np.stack(
        [align_matrix(z["lp"][k], train_ids, z["ids"], z["labels"]) for k in range(k_folds)]
    )
    fit = pd.DataFrame(
        {"g": groups, **{k: lp[k, np.arange(len(y)), y] for k in range(k_folds)}}
    )
    per = fit.groupby("g").mean()
    held = per.values.argmin(axis=1)
    srt = np.sort(per.values, axis=1)
    sizes = np.bincount(held, minlength=k_folds).tolist()
    min_gap = float(np.min(srt[:, 1] - srt[:, 0]))
    print(
        f"    L24_{reader}: held-out prompt counts {sizes}, min gap worst->2nd worst {min_gap:.3f} nats",
        flush=True,
    )
    fold = pd.Series(held, index=per.index)[groups].to_numpy()
    return lp[fold, np.arange(len(y))], {"status": "ok", "fold_prompts": sizes, "min_gap": min_gap}


def load_cousin_df(tag: str, train_ids: pd.Series) -> pd.DataFrame | None:
    p = find(f"feat_{tag}.parquet")
    if p is None:
        return None
    df = pd.read_parquet(p)
    if "id" in df.columns:
        df = df.set_index("id")
    df.index = df.index.astype(str)
    assert set(train_ids).issubset(set(df.index)), f"feat_{tag}.parquet missing train ids"
    df = df.loc[train_ids.values].copy()
    assert np.isfinite(df.to_numpy(dtype=np.float64)).all(), f"Non-finite values in feat_{tag}"
    return df


def build_cousin_features(
    df: pd.DataFrame, tag: str, log1p_words: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    base_cols = [c for c in df.columns if c.startswith(f"{tag}:")]
    assert base_cols, f"No {tag}:* columns found"
    parts = [df[base_cols].to_numpy(dtype=np.float64), log1p_words[:, None]]
    names = list(base_cols) + ["log1p_words"]

    eng_pairs = [
        (f"{tag}:diff_first_second", f"{tag}:lp_first", f"{tag}:lp_second"),
        (f"{tag}:diff_lp_q90_q10", f"{tag}:lp_q90", f"{tag}:lp_q10"),
        (f"{tag}:diff_z_q50_q10", f"{tag}:z_q50", f"{tag}:z_q10"),
    ]
    for new_name, col_a, col_b in eng_pairs:
        if col_a in df.columns and col_b in df.columns:
            diff = (df[col_a] - df[col_b]).to_numpy(dtype=np.float64)[:, None]
            parts.append(diff)
            names.append(new_name)

    X = np.hstack(parts)
    assert np.isfinite(X).all(), f"Non-finite engineered features for {tag}"
    return X, names


def _fit_lr(
    X_fit: np.ndarray, y_fit: np.ndarray, C: float, X_eval: np.ndarray
) -> np.ndarray:
    sc = StandardScaler().fit(X_fit)
    clf = LogisticRegression(
        C=C, max_iter=3000, class_weight="balanced", random_state=42
    ).fit(sc.transform(X_fit), y_fit)
    return norm_lp(clf.predict_log_proba(sc.transform(X_eval)))


def _select_best_lr_c(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    g_fit: np.ndarray,
    n_cls: int,
) -> float:
    n_groups = len(np.unique(g_fit))
    n_splits = min(4, n_groups)
    if n_splits < 2:
        return 0.03
    inner_splits = list(GroupKFold(n_splits=n_splits).split(X_fit, y_fit, g_fit))
    best_c = C_GRID[0]
    best_key = (-1.0, -1e9)
    for C in C_GRID:
        oof_lp = np.zeros((len(y_fit), n_cls), dtype=np.float64)
        for tr_i, va_i in inner_splits:
            oof_lp[va_i] = _fit_lr(X_fit[tr_i], y_fit[tr_i], C, X_fit[va_i])
        ba = safe_bacc(y_fit, oof_lp.argmax(axis=1))
        ll = log_loss(y_fit, np.exp(oof_lp), labels=list(range(n_cls)))
        key = (round(ba, 10), -ll)
        if key > best_key:
            best_key = key
            best_c = C
    return float(best_c)


def _fit_lgbm(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    n_cls: int,
    X_eval: np.ndarray,
    seeds: tuple[int, ...] = (42, 1042, 2042),
) -> np.ndarray:
    min_child = min(25, max(5, len(y_fit) // (3 * n_cls)))
    probs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sd in seeds:
            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=n_cls,
                n_estimators=220,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=min_child,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=5.0,
                class_weight="balanced",
                random_state=sd,
                verbose=-1,
                n_jobs=4,
            )
            clf.fit(X_fit, y_fit)
            probs.append(clf.predict_proba(X_eval))
    mean_p = np.clip(np.mean(probs, axis=0), 1e-12, 1.0)
    return norm_lp(np.log(mean_p))


def fit_all_models_on_split(
    X_all: np.ndarray,
    y_all: np.ndarray,
    groups_all: np.ndarray,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    cols: np.ndarray,
    lgbm_seeds: tuple[int, ...] = (42, 1042, 2042),
) -> dict[str, np.ndarray]:
    """Fit all 7 specialist models strictly on fit_idx (target classes) and predict 18-col log-probs on eval_idx."""
    col_to_local = {int(c): j for j, c in enumerate(cols)}
    n_cls = len(cols)
    X_fit = X_all[fit_idx]
    y_fit = np.array([col_to_local[int(v)] for v in y_all[fit_idx]], dtype=np.int64)
    g_fit = groups_all[fit_idx]
    X_eval = X_all[eval_idx]

    preds_local: dict[str, np.ndarray] = {}
    lr_by_c: dict[float, np.ndarray] = {}
    for C in C_GRID:
        name = f"LR_C{C:.2f}"
        lp_loc = _fit_lr(X_fit, y_fit, C, X_eval)
        preds_local[name] = lp_loc
        lr_by_c[C] = lp_loc

    best_c = _select_best_lr_c(X_fit, y_fit, g_fit, n_cls)
    preds_local["LR_nestedC"] = lr_by_c[best_c]
    preds_local["LGBM"] = _fit_lgbm(X_fit, y_fit, n_cls, X_eval, seeds=lgbm_seeds)

    p_ens = np.clip(
        0.5 * np.exp(preds_local["LR_nestedC"]) + 0.5 * np.exp(preds_local["LGBM"]),
        1e-12,
        1.0,
    )
    preds_local["ENS_0.5LR_0.5LGBM"] = norm_lp(np.log(p_ens))

    out_18: dict[str, np.ndarray] = {}
    for name, lp_loc in preds_local.items():
        mat = np.full((len(eval_idx), len(LABELS)), -1e9, dtype=np.float64)
        mat[:, cols] = lp_loc
        out_18[name] = mat
    return out_18


def run_specialist_nested_cv(
    X_all: np.ndarray,
    y_all: np.ndarray,
    groups_all: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    cols: np.ndarray,
) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]]]:
    """Produce zero-leakage outer OOF predictions AND inner-CV OOF predictions per outer fold."""
    n = len(y_all)
    c_outer = {
        m: np.full((n, len(LABELS)), -1e9, dtype=np.float64) for m in MODEL_CHOICES
    }
    c_inner_by_fold: list[dict[str, np.ndarray]] = []

    for tr_outer, te_outer in outer_splits:
        # 1. Inner GroupKFold strictly inside tr_outer (never touching te_outer)
        n_tr_groups = len(np.unique(groups_all[tr_outer]))
        n_inner = min(4, n_tr_groups)
        inner_splits = list(
            GroupKFold(n_splits=n_inner).split(
                np.zeros(len(tr_outer)), y_all[tr_outer], groups_all[tr_outer]
            )
        )
        c_inner = {
            m: np.full((n, len(LABELS)), -1e9, dtype=np.float64) for m in MODEL_CHOICES
        }
        for tr_rel, va_rel in inner_splits:
            tr_in = tr_outer[tr_rel]
            va_in = tr_outer[va_rel]
            fit_in = tr_in[np.isin(y_all[tr_in], cols)]
            in_preds = fit_all_models_on_split(
                X_all, y_all, groups_all, fit_in, va_in, cols, lgbm_seeds=(42, 1042, 2042)
            )
            for m in MODEL_CHOICES:
                c_inner[m][va_in] = in_preds[m]
        c_inner_by_fold.append(c_inner)

        # 2. Refit strictly on tr_outer target-class rows, predict te_outer
        fit_outer = tr_outer[np.isin(y_all[tr_outer], cols)]
        out_preds = fit_all_models_on_split(
            X_all, y_all, groups_all, fit_outer, te_outer, cols, lgbm_seeds=(42, 1042, 2042)
        )
        for m in MODEL_CHOICES:
            c_outer[m][te_outer] = out_preds[m]

    return c_outer, c_inner_by_fold


def make_sparse_draws(
    y: np.ndarray, prompt_row_groups: list[np.ndarray], n_draws: int = 200, seed: int = 200
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    draws: list[np.ndarray] = []
    attempts = 0
    while len(draws) < n_draws and attempts < n_draws * 5:
        attempts += 1
        cw = rng.dirichlet(np.full(len(LABELS), 2.0))
        parts = []
        for g in prompt_row_groups:
            k = min(int(rng.integers(2, 4)), len(g))
            p = np.maximum(cw[y[g]], 1e-12)
            p = p / p.sum()
            parts.append(rng.choice(g, size=k, replace=False, p=p))
        idx = np.sort(np.concatenate(parts))
        if len(np.unique(y[idx])) == len(LABELS):
            draws.append(idx)
    if len(draws) < n_draws:
        while len(draws) < n_draws:
            cw = rng.dirichlet(np.full(len(LABELS), 2.0))
            parts = []
            for g in prompt_row_groups:
                k = min(int(rng.integers(2, 4)), len(g))
                p = np.maximum(cw[y[g]], 1e-12)
                p = p / p.sum()
                parts.append(rng.choice(g, size=k, replace=False, p=p))
            draws.append(np.sort(np.concatenate(parts)))
    return draws


def prompt_bootstrap_ci(
    y: np.ndarray,
    base_pred: np.ndarray,
    fused_pred: np.ndarray,
    prompt_row_groups: list[np.ndarray],
    n_boot: int = 1000,
    seed: int = 100,
) -> dict:
    rng = np.random.default_rng(seed)
    n_prompts = len(prompt_row_groups)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.integers(0, n_prompts, size=n_prompts)
        rows = np.concatenate([prompt_row_groups[i] for i in picked])
        deltas[b] = safe_bacc(y[rows], fused_pred[rows]) - safe_bacc(y[rows], base_pred[rows])
    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "n_boot": int(n_boot),
        "boot_mean": float(deltas.mean()),
        "boot_se": float(deltas.std(ddof=1)),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_positive": float((deltas > 0).mean()),
    }


def sparse_eval(
    y: np.ndarray,
    base_pred: np.ndarray,
    fused_pred: np.ndarray,
    sparse_draws: list[np.ndarray],
) -> dict:
    gains = np.array(
        [
            safe_bacc(y[idx], fused_pred[idx]) - safe_bacc(y[idx], base_pred[idx])
            for idx in sparse_draws
        ],
        dtype=np.float64,
    )
    mean_g = float(gains.mean())
    draw_sd = float(gains.std(ddof=1))
    se_mean = float(draw_sd / math.sqrt(len(gains)))
    half = float(1.96 * se_mean)
    return {
        "n_draws": int(len(gains)),
        "mean_gain": mean_g,
        "se_of_mean": se_mean,
        "ci95_halfwidth": half,
        "ci95_lo": mean_g - half,
        "ci95_hi": mean_g + half,
        "draw_sd": draw_sd,
        "pct_improved": float((gains > 0).mean() * 100.0),
        "pct_unchanged": float((gains == 0).mean() * 100.0),
        "pct_hurt": float((gains < 0).mean() * 100.0),
    }


def per_class_table(
    y: np.ndarray,
    base_pred: np.ndarray,
    fused_pred: np.ndarray,
    cols: np.ndarray,
) -> dict:
    rows = {}
    for c in cols:
        m = y == c
        before = float((base_pred[m] == c).mean())
        after = float((fused_pred[m] == c).mean())
        rows[LABELS[c]] = {
            "before": before,
            "after": after,
            "delta": after - before,
        }
    sub = np.isin(y, cols)
    rows["_target_rows_acc"] = {
        "before": float((base_pred[sub] == y[sub]).mean()),
        "after": float((fused_pred[sub] == y[sub]).mean()),
        "delta": float((fused_pred[sub] == y[sub]).mean() - (base_pred[sub] == y[sub]).mean()),
    }
    return rows


def main() -> None:
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)

    train_path = find("name-that-llm/train.csv") or find("train.csv")
    assert train_path is not None, f"train.csv not found under {ROOT}"
    train = pd.read_csv(train_path, dtype={"id": str})
    train["id"] = train["id"].astype(str)
    train["text"] = train["text"].fillna("").astype(str)
    train["prompt_id"] = train["prompt_id"].astype(str)
    assert LABELS == sorted(train["model"].unique()), "Unexpected label set in train.csv"

    y = train["model"].map(LABEL_TO_IDX).to_numpy(dtype=np.int64)
    groups = train["prompt_id"].to_numpy()
    log1p_words = np.log1p(train["text"].str.split().str.len().to_numpy(dtype=np.float64))
    n = len(train)
    n_prompts = int(train["prompt_id"].nunique())
    print(f"Loaded train: {train.shape}, prompts={n_prompts}", flush=True)

    # Load cousin parquets
    cousins: dict[str, pd.DataFrame] = {}
    for tag in ("gemma4", "gptoss"):
        df_c = load_cousin_df(tag, train["id"])
        if df_c is None:
            print(f"  [skip] feat_{tag}.parquet not found", flush=True)
        else:
            cousins[tag] = df_c
            print(f"  [ok]   feat_{tag}.parquet: shape={df_c.shape}", flush=True)
    assert cousins, "At least one feat_{gemma4,gptoss}.parquet is required"

    # Load optional OOFs
    M: dict[str, np.ndarray] = {}
    l24_meta: dict[str, dict] = {}

    q38_path = find("oof__q38r4__oof.npz")
    if q38_path is not None:
        z = np.load(q38_path, allow_pickle=True)
        M["q38r4"] = align_matrix(z["lp"], train["id"], z["ids"], z["labels"])
        print(f"  [ok]   q38r4: bal acc {safe_bacc(y, M['q38r4'].argmax(1)):.4f}", flush=True)
    else:
        print("  [skip] oof__q38r4__oof.npz not found", flush=True)

    for r in ("q14v5", "q8v5", "ll8v5"):
        arr, meta = load_honest_l24(r, train["id"], y, groups)
        l24_meta[r] = meta
        if arr is not None:
            M[f"L24_{r}"] = arr
            print(f"  [ok]   L24_{r}: bal acc {safe_bacc(y, arr.argmax(1)):.4f}", flush=True)
        else:
            print(f"  [skip] oof_dump_{r}.npz not found", flush=True)

    if all(k in M for k in ("q38r4", "L24_q14v5", "L24_q8v5", "L24_ll8v5")):
        M["readers"] = norm_lp(
            (3.0 * M["q38r4"] + 3.0 * M["L24_q14v5"] + 2.0 * M["L24_q8v5"] + 1.0 * M["L24_ll8v5"])
            / 9.0
        )
        print(f"  [ok]   readers: bal acc {safe_bacc(y, M['readers'].argmax(1)):.4f}", flush=True)
    else:
        print("  [skip] readers blend (missing one or more component OOFs)", flush=True)

    native_path = find("native_oof.npz")
    if native_path is not None:
        z = np.load(native_path, allow_pickle=True)
        M["native"] = align_matrix(
            z["lp"], train["id"], z["ids"], z["labels"] if "labels" in z.files else None
        )
        if "y" in z.files:
            pos = pd.Series(np.arange(len(z["ids"])), index=np.asarray(z["ids"]).astype(str))[
                train["id"]
            ].to_numpy()
            assert (z["y"][pos] == y).all(), "native_oof y mismatch"
        print(f"  [ok]   native: bal acc {safe_bacc(y, M['native'].argmax(1)):.4f}", flush=True)
    else:
        print("  [skip] native_oof.npz not found", flush=True)

    if "readers" in M and "native" in M:
        M["readers+native"] = norm_lp(0.6 * M["readers"] + 0.4 * M["native"])
        print(
            f"  [ok]   readers+native: bal acc {safe_bacc(y, M['readers+native'].argmax(1)):.4f}",
            flush=True,
        )

    stack_raw: dict = {}
    stack_path = find("stack_oof.npz")
    if stack_path is not None:
        z = np.load(stack_path, allow_pickle=True)
        stack_raw["files"] = list(z.files)
        stack_raw["shapes"] = {k: list(z[k].shape) for k in z.files}
        stack_raw["dtypes"] = {k: str(z[k].dtype) for k in z.files}
        if "ids" in z.files:
            ids_z = np.asarray(z["ids"]).astype(str)
            pos = pd.Series(np.arange(len(ids_z)), index=ids_z)[train["id"]].to_numpy()
        else:
            pos = np.arange(n)
        M["stack_oof"] = align_matrix(
            z["lp"],
            train["id"],
            z["ids"] if "ids" in z.files else None,
            z["labels"] if "labels" in z.files else None,
        )
        if "y" in z.files:
            stack_raw["y_matches_train"] = bool((z["y"][pos] == y).all())
        if "folds" in z.files:
            stack_raw["folds"] = np.asarray(z["folds"])[pos]
        print(
            f"  [ok]   stack_oof: bal acc {safe_bacc(y, M['stack_oof'].argmax(1)):.4f}",
            flush=True,
        )
    else:
        print("  [skip] stack_oof.npz not found", flush=True)

    summary: dict = {
        "train_rows": int(n),
        "n_prompts": int(n_prompts),
        "available_cousins": sorted(cousins.keys()),
        "available_oofs": sorted(M.keys()),
        "l24_fold_recovery": l24_meta,
    }

    # =========================================================================
    # SECTION 1: stack_oof.npz Audit
    # =========================================================================
    print("\n" + "=" * 78)
    print("== SECTION 1: stack_oof.npz Fold & Leakage Audit")
    print("=" * 78, flush=True)
    sec1: dict = {}
    if "stack_oof" not in M:
        print("  [skip] stack_oof.npz not present", flush=True)
        sec1["status"] = "missing"
    else:
        sec1["status"] = "ok"
        sec1["keys"] = stack_raw["files"]
        sec1["shapes"] = stack_raw["shapes"]
        sec1["dtypes"] = stack_raw["dtypes"]
        sec1["y_matches_train"] = stack_raw.get("y_matches_train")
        print(f"  Keys: {sec1['keys']}")
        print(f"  Shapes: {sec1['shapes']}")
        if "y_matches_train" in sec1 and sec1["y_matches_train"] is not None:
            print(f"  Aligned y == train.y: {sec1['y_matches_train']}")

        folds_arr = stack_raw.get("folds")
        if folds_arr is not None:
            uniq_folds, fold_counts = np.unique(folds_arr, return_counts=True)
            fold_sizes = {str(k): int(v) for k, v in zip(uniq_folds, fold_counts)}
            prompt_fold_counts = (
                pd.DataFrame({"prompt_id": groups, "fold": folds_arr})
                .groupby("prompt_id")["fold"]
                .nunique()
            )
            n_gt1 = int((prompt_fold_counts > 1).sum())
            dist_folds_per_prompt = {
                str(k): int(v)
                for k, v in prompt_fold_counts.value_counts().sort_index().items()
            }
            rows_in_leaked_prompts = int(
                np.isin(groups, prompt_fold_counts[prompt_fold_counts > 1].index).sum()
            )
            prompts_per_fold = {
                str(f): int(len(np.unique(groups[folds_arr == f]))) for f in uniq_folds
            }

            sec1["fold_sizes_rows"] = fold_sizes
            sec1["fold_sizes_prompts"] = prompts_per_fold
            sec1["n_prompts_spanning_gt1_fold"] = n_gt1
            sec1["pct_prompts_spanning_gt1_fold"] = float(n_gt1 / n_prompts * 100.0)
            sec1["rows_in_multi_fold_prompts"] = rows_in_leaked_prompts
            sec1["folds_per_prompt_hist"] = dist_folds_per_prompt

            print(f"  Fold row counts: {fold_sizes}")
            print(f"  Fold distinct prompt counts: {prompts_per_fold}")
            print(
                f"  Prompts spanning >1 fold: {n_gt1}/{n_prompts} "
                f"({n_gt1 / n_prompts * 100:.1f}%, {rows_in_leaked_prompts}/{n} rows); "
                f"folds/prompt hist={dist_folds_per_prompt}"
            )
            if n_gt1 > 0:
                print(
                    "  [AUDIT FINDING] stack_oof folds are NOT prompt-grouped "
                    "(same prompt appears in train & val folds -> prompt/group leakage)."
                )
            else:
                print("  [AUDIT FINDING] stack_oof folds are cleanly prompt-grouped.")

            # Per-fold BA on stack_oof's folds vs honest prompt-grouped folds
            comp_models = [k for k in ("stack_oof", "readers", "readers+native") if k in M]
            per_fold_ba_stack_folds: dict[str, dict[str, float]] = {}
            for m_name in comp_models:
                pred = M[m_name].argmax(axis=1)
                per_fold_ba_stack_folds[m_name] = {
                    str(f): safe_bacc(y[folds_arr == f], pred[folds_arr == f])
                    for f in uniq_folds
                }
            sec1["per_fold_ba_on_stack_folds"] = per_fold_ba_stack_folds
            print("\n  Per-fold Balanced Accuracy on stack_oof's folds:")
            for m_name, d_ba in per_fold_ba_stack_folds.items():
                vals = "  ".join(f"f{f}={v:.4f}" for f, v in d_ba.items())
                print(f"    {m_name:16s} overall={safe_bacc(y, M[m_name].argmax(1)):.4f} | {vals}")
        else:
            print("  [warn] No 'folds' array in stack_oof.npz")

        # Also compare on honest GroupKFold(5) by prompt_id
        gkf5 = list(GroupKFold(n_splits=5).split(np.zeros(n), y, groups))
        comp_models = [k for k in ("stack_oof", "readers", "readers+native") if k in M]
        per_fold_ba_gkf: dict[str, list[float]] = {}
        for m_name in comp_models:
            pred = M[m_name].argmax(axis=1)
            per_fold_ba_gkf[m_name] = [safe_bacc(y[te], pred[te]) for _, te in gkf5]
        sec1["per_fold_ba_on_groupkfold5"] = per_fold_ba_gkf
        print("\n  Per-fold Balanced Accuracy on honest prompt GroupKFold(5):")
        for m_name, lst in per_fold_ba_gkf.items():
            vals = "  ".join(f"f{i}={v:.4f}" for i, v in enumerate(lst))
            print(f"    {m_name:16s} mean={np.mean(lst):.4f} | {vals}")

        # Per-class recall comparison across key blocks & all 18 classes
        summary_blocks = {
            "gemini_flash": GEMINI_FLASH_3_LABELS,
            "gpt_5.6": GPT_56_LABELS,
            "fable_glm": FABLE_GLM_LABELS,
            "gpt_4": GPT_4_LABELS,
            "gemini_4": GEMINI_4_LABELS,
        }
        recall_comp: dict[str, dict] = {}
        auc_37_38_comp: dict[str, float] = {}
        pair_37_38 = np.isin(y, [I7, I8])

        for m_name in comp_models:
            lp = M[m_name]
            pred = lp.argmax(axis=1)
            wrong = pred != y
            per_cls = {lab: float((pred[y == i] == i).mean()) for i, lab in enumerate(LABELS)}
            blk = {
                b_name: float(np.mean([per_cls[l] for l in b_labs]))
                for b_name, b_labs in summary_blocks.items()
            }
            recall_comp[m_name] = {
                "overall_bacc": safe_bacc(y, pred),
                "lab_acc": float((LABS[pred] == LABS[y]).mean()),
                "within_lab_err_share": float((LABS[pred[wrong]] == LABS[y[wrong]]).mean())
                if wrong.any()
                else 0.0,
                "blocks": blk,
                "per_class": per_cls,
            }
            auc_37_38_comp[m_name] = float(
                roc_auc_score(y[pair_37_38] == I7, (lp[:, I7] - lp[:, I8])[pair_37_38])
            )

        sec1["model_comparison"] = recall_comp
        sec1["auc_37_vs_38"] = auc_37_38_comp

        print("\n  Key-Group & Per-Class Recall Comparison (stack_oof vs honest readers / readers+native):")
        header = f"  {'class / metric':26s} | " + " | ".join(f"{m:>14s}" for m in comp_models)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for metric_lbl, getter in [
            ("Overall Bal Acc", lambda m: recall_comp[m]["overall_bacc"]),
            ("Lab Acc", lambda m: recall_comp[m]["lab_acc"]),
            ("Within-Lab Err Share", lambda m: recall_comp[m]["within_lab_err_share"]),
            ("3.7-vs-3.8 ROC-AUC", lambda m: auc_37_38_comp[m]),
            ("[Mean] Gemini Flash trio", lambda m: recall_comp[m]["blocks"]["gemini_flash"]),
            ("[Mean] GPT-5.6 trio", lambda m: recall_comp[m]["blocks"]["gpt_5.6"]),
            ("[Mean] Fable + GLM", lambda m: recall_comp[m]["blocks"]["fable_glm"]),
        ]:
            print(
                f"  {metric_lbl:26s} | "
                + " | ".join(f"{getter(m):14.4f}" for m in comp_models)
            )
        print("  " + "-" * (len(header) - 2))
        focus_labels = (
            GEMINI_4_LABELS
            + GPT_5_LABELS
            + FABLE_GLM_LABELS
            + [l for l in LABELS if l not in GEMINI_4_LABELS + GPT_5_LABELS + FABLE_GLM_LABELS]
        )
        for lab_name in focus_labels:
            print(
                f"  {lab_name:26s} | "
                + " | ".join(f"{recall_comp[m]['per_class'][lab_name]:14.3f}" for m in comp_models)
            )
    summary["section1_stack_audit"] = sec1

    # =========================================================================
    # SECTION 2: Bug Verification (Mass-Leaking vs Mass-Preserving)
    # =========================================================================
    print("\n" + "=" * 78)
    print("== SECTION 2: Mass-Leaking Bug Verification (OLD blend vs FIXED blend_preserve_mass)")
    print("=" * 78, flush=True)

    base_sec2_name = next(
        (k for k in ("readers", "readers+native", "q38r4", "stack_oof") if k in M), None
    )
    sec2: dict = {"base_used": base_sec2_name, "tags": {}}
    if base_sec2_name is None:
        print("  [skip] No OOF base available for Section 2 demo", flush=True)
    else:
        B2 = M[base_sec2_name]
        base2_pred = B2.argmax(axis=1)
        base2_ba = safe_bacc(y, base2_pred)
        print(f"  Demo base: {base_sec2_name} (bal acc {base2_ba:.4f})")

        gkf5 = list(GroupKFold(n_splits=5).split(np.zeros(n), y, groups))
        for tag, df_c in cousins.items():
            lab_name = {"gemma4": "gemini", "gptoss": "gpt"}[tag]
            cols = np.where(LABS == lab_name)[0]
            sub = np.isin(y, cols)
            Xf = np.hstack([df_c.to_numpy(dtype=np.float64), log1p_words[:, None]])

            # Reproduce cousin_eval.py's 18-class LR(C=0.5) grouped OOF head cleanly
            C_demo = np.zeros((n, len(LABELS)), dtype=np.float64)
            for tr, va in gkf5:
                sc = StandardScaler().fit(Xf[tr])
                clf = LogisticRegression(
                    C=0.5, max_iter=3000, class_weight="balanced", random_state=42
                ).fit(sc.transform(Xf[tr]), y[tr])
                C_demo[va] = norm_lp(clf.predict_log_proba(sc.transform(Xf[va])))

            c_within = C_demo[:, cols] - logsumexp(C_demo[:, cols], axis=1, keepdims=True)
            orig_lse = logsumexp(B2[:, cols], axis=1)
            print(
                f"\n  [{tag} -> {lab_name} ({len(cols)} classes)] "
                f"mean(log_softmax(C[:, cols])) = {c_within.mean():+.4f} nats"
            )
            print(
                "  alpha | OLD d_lse | OLD max|d_lse| | OLD sumP | OLD BA (dBA) | OLD lab_cnt_chg | "
                "FIX max|d_lse| | FIX sumP | FIX BA (dBA) | FIX lab_cnt_chg"
            )
            rows_sec2 = []
            for a in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
                old_lp = blend_old_leaking(B2, C_demo, a, cols)
                fix_lp = blend_preserve_mass(B2, C_demo, a, cols)

                old_lse = logsumexp(old_lp[:, cols], axis=1)
                fix_lse = logsumexp(fix_lp[:, cols], axis=1)
                old_shift = float((old_lse - orig_lse).mean())
                old_max_err = float(np.abs(old_lse - orig_lse).max())
                fix_max_err = float(np.abs(fix_lse - orig_lse).max())

                assert np.allclose(fix_lse, orig_lse, atol=1e-11), (
                    f"Mass preservation violated: max err {fix_max_err}"
                )

                old_sum_p = float(np.exp(old_lp).sum(axis=1).mean())
                fix_sum_p = float(np.exp(fix_lp).sum(axis=1).mean())
                old_p = old_lp.argmax(axis=1)
                fix_p = fix_lp.argmax(axis=1)

                old_ba = safe_bacc(y, old_p)
                fix_ba = safe_bacc(y, fix_p)
                orig_cnt = int(np.isin(base2_pred, cols).sum())
                old_cnt_chg = int(np.isin(old_p, cols).sum()) - orig_cnt
                fix_cnt_chg = int(np.isin(fix_p, cols).sum()) - orig_cnt
                old_cross = int((np.isin(old_p, cols) != np.isin(base2_pred, cols)).sum())
                fix_cross = int((np.isin(fix_p, cols) != np.isin(base2_pred, cols)).sum())

                print(
                    f"  {a:5.2f} | {old_shift:+9.4f} | {old_max_err:12.4f} | {old_sum_p:8.4f} | "
                    f"{old_ba:.4f} ({old_ba - base2_ba:+.4f}) | {old_cnt_chg:+13d} | "
                    f"{fix_max_err:12.2e} | {fix_sum_p:8.4f} | "
                    f"{fix_ba:.4f} ({fix_ba - base2_ba:+.4f}) | {fix_cnt_chg:+13d}"
                )
                rows_sec2.append(
                    {
                        "alpha": float(a),
                        "old_mean_lse_shift": old_shift,
                        "old_max_abs_lse_err": old_max_err,
                        "old_mean_total_prob": old_sum_p,
                        "old_ba": old_ba,
                        "old_gain": old_ba - base2_ba,
                        "old_target_rows_acc": float((old_p[sub] == y[sub]).mean()),
                        "old_lab_pred_count_delta": old_cnt_chg,
                        "old_lab_boundary_flips": old_cross,
                        "fixed_max_abs_lse_err": fix_max_err,
                        "fixed_mean_total_prob": fix_sum_p,
                        "fixed_ba": fix_ba,
                        "fixed_gain": fix_ba - base2_ba,
                        "fixed_target_rows_acc": float((fix_p[sub] == y[sub]).mean()),
                        "fixed_lab_pred_count_delta": fix_cnt_chg,
                        "fixed_lab_boundary_flips": fix_cross,
                    }
                )
            sec2["tags"][tag] = {
                "lab": lab_name,
                "mean_c_within_nats": float(c_within.mean()),
                "rows": rows_sec2,
            }
    summary["section2_bug_verification"] = sec2

    # =========================================================================
    # SECTION 3: Regularized Within-Lab Specialists (Strictly Prompt-Grouped Nested CV)
    # =========================================================================
    print("\n" + "=" * 78)
    print("== SECTION 3: Regularized Within-Lab Specialists (Prompt-Grouped Nested CV)")
    print("=" * 78, flush=True)

    outer_splits = list(GroupKFold(n_splits=5).split(np.zeros(n), y, groups))
    spec_specs: list[tuple[str, str, list[str]]] = []
    if "gemma4" in cousins:
        spec_specs.append(("gemma4", "gemini_4", GEMINI_4_LABELS))
        spec_specs.append(("gemma4", "gemini_flash_3", GEMINI_FLASH_3_LABELS))
    if "gptoss" in cousins:
        spec_specs.append(("gptoss", "gpt_5", GPT_5_LABELS))
        spec_specs.append(("gptoss", "gpt_4", GPT_4_LABELS))

    spec_cache: dict[tuple[str, str], dict] = {}
    sec3: dict = {}

    for tag, spec_name, target_labels in spec_specs:
        cols = np.array([LABEL_TO_IDX[m] for m in target_labels], dtype=np.int64)
        X_feat, feat_names = build_cousin_features(cousins[tag], tag, log1p_words)
        c_outer, c_inner_by_fold = run_specialist_nested_cv(
            X_feat, y, groups, outer_splits, cols
        )
        spec_cache[(tag, spec_name)] = {
            "cols": cols,
            "target_labels": target_labels,
            "c_outer": c_outer,
            "c_inner_by_fold": c_inner_by_fold,
            "feat_names": feat_names,
        }

        sub = np.isin(y, cols)
        col_to_local = {int(c): j for j, c in enumerate(cols)}
        y_loc = np.array([col_to_local[int(v)] for v in y[sub]], dtype=np.int64)
        pair_37_38 = np.isin(y, [I7, I8])
        has_37_38 = (I7 in cols) and (I8 in cols)

        print(
            f"\n  Specialist [{tag} -> {spec_name}] "
            f"(fit/eval classes={len(cols)}, rows={int(sub.sum())}, feats={len(feat_names)})"
        )
        auc_hdr = " | 3.7v3.8 AUC" if has_37_38 else ""
        print(f"  {'model':20s} | within_bacc | within_acc | logloss{auc_hdr}")
        print("  " + "-" * (56 + len(auc_hdr)))

        models_summary = {}
        best_model = None
        best_within_bacc = -1.0
        for m_name in MODEL_CHOICES:
            lp_sub = c_outer[m_name][sub][:, cols]
            lp_sub = lp_sub - logsumexp(lp_sub, axis=1, keepdims=True)
            pred_loc = lp_sub.argmax(axis=1)
            wb = safe_bacc(y_loc, pred_loc)
            wa = float((pred_loc == y_loc).mean())
            ll = float(log_loss(y_loc, np.exp(lp_sub), labels=list(range(len(cols)))))
            auc37 = (
                float(
                    roc_auc_score(
                        y[pair_37_38] == I7,
                        (c_outer[m_name][:, I7] - c_outer[m_name][:, I8])[pair_37_38],
                    )
                )
                if has_37_38
                else None
            )
            if wb > best_within_bacc:
                best_within_bacc = wb
                best_model = m_name
            auc_str = f" | {auc37:11.4f}" if auc37 is not None else ""
            print(f"  {m_name:20s} | {wb:11.4f} | {wa:10.4f} | {ll:7.4f}{auc_str}")
            models_summary[m_name] = {
                "within_bacc": wb,
                "within_acc": wa,
                "within_logloss": ll,
                "auc_37_vs_38": auc37,
            }

        # Per-class recall for ENS and best solo model
        assert best_model is not None
        show_m = "ENS_0.5LR_0.5LGBM"
        lp_ens = c_outer[show_m][sub][:, cols]
        pred_ens_global = cols[lp_ens.argmax(axis=1)]
        solo_rec = {
            LABELS[c]: float((pred_ens_global[y[sub] == c] == c).mean()) for c in cols
        }
        print(f"  {show_m} per-class recall: " + "  ".join(f"{k}={v:.3f}" for k, v in solo_rec.items()))
        sec3[f"{tag}:{spec_name}"] = {
            "n_rows": int(sub.sum()),
            "n_features": int(len(feat_names)),
            "best_solo_model": best_model,
            "best_solo_within_bacc": best_within_bacc,
            "ens_per_class_recall": solo_rec,
            "models": models_summary,
        }
    summary["section3_specialists"] = sec3

    # =========================================================================
    # SECTION 4: Nested Mass-Preserving Fusion onto readers, readers+native, stack_oof
    # =========================================================================
    print("\n" + "=" * 78)
    print("== SECTION 4: Strictly Nested Mass-Preserving Fusion (1000 Prompt Boot + 200 Sparse Draws)")
    print("=" * 78, flush=True)

    unique_prompts = np.unique(groups)
    prompt_row_groups = [np.flatnonzero(groups == g) for g in unique_prompts]
    sparse_draws = make_sparse_draws(y, prompt_row_groups, n_draws=200, seed=200)
    print(
        f"  Prepared {len(sparse_draws)} Dirichlet-skewed sparse draws "
        f"(mean rows/draw={np.mean([len(d) for d in sparse_draws]):.1f})",
        flush=True,
    )

    candidate_bases = [k for k in ("readers", "readers+native", "stack_oof") if k in M]
    if not candidate_bases:
        candidate_bases = [k for k in ("q38r4", "native") if k in M]

    sec4: dict = {"alpha_grid": ALPHA_GRID, "model_choices": MODEL_CHOICES, "results": []}

    for b_name in candidate_bases:
        B = M[b_name]
        base_pred = B.argmax(axis=1)
        base_ba = safe_bacc(y, base_pred)
        print(f"\n--- Base: {b_name} (bal acc {base_ba:.4f}) ---", flush=True)

        # Keep track of nested picks per tag for optional combined gemma4 + gptoss eval
        best_spec_for_tag: dict[str, tuple[str, np.ndarray, list[tuple[str, float]], np.ndarray]] = {}
        tag_best_inner_gain: dict[str, float] = {}

        for tag, spec_name, target_labels in spec_specs:
            info = spec_cache[(tag, spec_name)]
            cols = info["cols"]
            c_outer = info["c_outer"]
            c_inner_by_fold = info["c_inner_by_fold"]

            fused_lp = np.zeros_like(B)
            fold_picks: list[dict] = []
            inner_gains_sum = 0.0

            for f_idx, (tr_outer, te_outer) in enumerate(outer_splits):
                B_tr = B[tr_outer]
                y_tr = y[tr_outer]
                base_tr_ba = safe_bacc(y_tr, B_tr.argmax(axis=1))
                c_in = c_inner_by_fold[f_idx]

                best_score = base_tr_ba
                best_pair = (MODEL_CHOICES[0], 0.0)
                for a in ALPHA_GRID:
                    if a == 0.0:
                        continue
                    for m_name in MODEL_CHOICES:
                        cand_tr = blend_preserve_mass(B_tr, c_in[m_name][tr_outer], a, cols)
                        sc_tr = safe_bacc(y_tr, cand_tr.argmax(axis=1))
                        if sc_tr > best_score + 1e-12:
                            best_score = sc_tr
                            best_pair = (m_name, float(a))

                chosen_m, chosen_a = best_pair
                inner_gains_sum += best_score - base_tr_ba
                fold_picks.append(
                    {"fold": int(f_idx), "model": chosen_m, "alpha": float(chosen_a)}
                )
                fused_lp[te_outer] = blend_preserve_mass(
                    B[te_outer], c_outer[chosen_m][te_outer], chosen_a, cols
                )

            assert np.allclose(
                logsumexp(fused_lp[:, cols], axis=1), logsumexp(B[:, cols], axis=1), atol=1e-11
            ), "Nested fusion violated lab mass preservation"

            fused_pred = fused_lp.argmax(axis=1)
            fused_ba = safe_bacc(y, fused_pred)
            gain = fused_ba - base_ba
            boot = prompt_bootstrap_ci(y, base_pred, fused_pred, prompt_row_groups, n_boot=1000)
            sparse = sparse_eval(y, base_pred, fused_pred, sparse_draws)
            rec_tbl = per_class_table(y, base_pred, fused_pred, cols)

            pair_37_38 = np.isin(y, [I7, I8])
            auc37_before = float(
                roc_auc_score(y[pair_37_38] == I7, (B[:, I7] - B[:, I8])[pair_37_38])
            )
            auc37_after = float(
                roc_auc_score(
                    y[pair_37_38] == I7, (fused_lp[:, I7] - fused_lp[:, I8])[pair_37_38]
                )
            )

            picks_str = ", ".join(
                f"f{p['fold']}:{p['model']}@{p['alpha']:.2f}" for p in fold_picks
            )
            print(
                f"\n  [{b_name} + {tag}:{spec_name}] nested BA={fused_ba:.4f} "
                f"(gain {gain:+.4f}) | 1000-boot 95% CI [{boot['ci95_lo']:+.4f}, {boot['ci95_hi']:+.4f}] "
                f"(P>0={boot['p_positive']:.3f})"
            )
            print(f"    Fold picks: {picks_str}")
            print(
                f"    200 sparse Dirichlet draws (2-3/prompt): "
                f"mean_gain={sparse['mean_gain']:+.4f} +/- {sparse['ci95_halfwidth']:.4f} "
                f"(95% CI on mean [{sparse['ci95_lo']:+.4f}, {sparse['ci95_hi']:+.4f}]; "
                f"per-draw SD={sparse['draw_sd']:.4f}); "
                f"improved={sparse['pct_improved']:.1f}% (tie={sparse['pct_unchanged']:.1f}%, "
                f"hurt={sparse['pct_hurt']:.1f}%)"
            )
            if (I7 in cols) and (I8 in cols):
                print(
                    f"    3.7-vs-3.8 AUC: {auc37_before:.4f} -> {auc37_after:.4f} "
                    f"({auc37_after - auc37_before:+.4f})"
                )
            print("    Target-lab recall (before -> after):")
            for cls_name, vals in rec_tbl.items():
                print(
                    f"      {cls_name:24s}: {vals['before']:.3f} -> {vals['after']:.3f} "
                    f"({vals['delta']:+.3f})"
                )

            rec_entry = {
                "base": b_name,
                "tag": tag,
                "specialist": spec_name,
                "base_ba": float(base_ba),
                "nested_ba": float(fused_ba),
                "gain": float(gain),
                "fold_picks": fold_picks,
                "prompt_bootstrap_1000": boot,
                "sparse_draws_200": sparse,
                "per_class_recall": rec_tbl,
                "auc_37_vs_38_before": auc37_before if (I7 in cols and I8 in cols) else None,
                "auc_37_vs_38_after": auc37_after if (I7 in cols and I8 in cols) else None,
            }
            sec4["results"].append(rec_entry)

            # Track best specialist per tag by inner CV gain (still zero outer leakage)
            if tag not in tag_best_inner_gain or inner_gains_sum > tag_best_inner_gain[tag]:
                tag_best_inner_gain[tag] = inner_gains_sum
                best_spec_for_tag[tag] = (
                    spec_name,
                    cols,
                    [(p["model"], p["alpha"]) for p in fold_picks],
                    fused_lp,
                )

        # Combined gemma4 + gptoss nested fusion if both tags exist
        if "gemma4" in best_spec_for_tag and "gptoss" in best_spec_for_tag:
            # Select which Gemini specialist & GPT specialist inside each outer fold via inner CV
            comb_lp = np.zeros_like(B)
            comb_picks = []
            gem_specs = [s for s in spec_specs if s[0] == "gemma4"]
            gpt_specs = [s for s in spec_specs if s[0] == "gptoss"]
            for f_idx, (tr_outer, te_outer) in enumerate(outer_splits):
                B_tr = B[tr_outer]
                y_tr = y[tr_outer]
                # Step 1: pick best Gemini specialist/model/alpha on tr_outer
                best_g_sc = safe_bacc(y_tr, B_tr.argmax(axis=1))
                best_g = (gem_specs[0][1], MODEL_CHOICES[0], 0.0)
                for _, s_name, _ in gem_specs:
                    g_info = spec_cache[("gemma4", s_name)]
                    g_cols = g_info["cols"]
                    c_in = g_info["c_inner_by_fold"][f_idx]
                    for a in ALPHA_GRID:
                        if a == 0.0:
                            continue
                        for m_name in MODEL_CHOICES:
                            cand = blend_preserve_mass(B_tr, c_in[m_name][tr_outer], a, g_cols)
                            sc = safe_bacc(y_tr, cand.argmax(axis=1))
                            if sc > best_g_sc + 1e-12:
                                best_g_sc = sc
                                best_g = (s_name, m_name, float(a))
                g_spec_name, g_m, g_a = best_g
                g_cols = spec_cache[("gemma4", g_spec_name)]["cols"]
                B_tr_after_g = blend_preserve_mass(
                    B_tr,
                    spec_cache[("gemma4", g_spec_name)]["c_inner_by_fold"][f_idx][g_m][tr_outer],
                    g_a,
                    g_cols,
                )

                # Step 2: pick best GPT specialist/model/alpha on tr_outer after Gemini update
                best_p_sc = safe_bacc(y_tr, B_tr_after_g.argmax(axis=1))
                best_p = (gpt_specs[0][1], MODEL_CHOICES[0], 0.0)
                for _, s_name, _ in gpt_specs:
                    p_info = spec_cache[("gptoss", s_name)]
                    p_cols = p_info["cols"]
                    c_in = p_info["c_inner_by_fold"][f_idx]
                    for a in ALPHA_GRID:
                        if a == 0.0:
                            continue
                        for m_name in MODEL_CHOICES:
                            cand = blend_preserve_mass(
                                B_tr_after_g, c_in[m_name][tr_outer], a, p_cols
                            )
                            sc = safe_bacc(y_tr, cand.argmax(axis=1))
                            if sc > best_p_sc + 1e-12:
                                best_p_sc = sc
                                best_p = (s_name, m_name, float(a))
                p_spec_name, p_m, p_a = best_p
                p_cols = spec_cache[("gptoss", p_spec_name)]["cols"]

                tmp = blend_preserve_mass(
                    B[te_outer],
                    spec_cache[("gemma4", g_spec_name)]["c_outer"][g_m][te_outer],
                    g_a,
                    g_cols,
                )
                comb_lp[te_outer] = blend_preserve_mass(
                    tmp,
                    spec_cache[("gptoss", p_spec_name)]["c_outer"][p_m][te_outer],
                    p_a,
                    p_cols,
                )
                comb_picks.append(
                    {
                        "fold": int(f_idx),
                        "gemma4": {"specialist": g_spec_name, "model": g_m, "alpha": g_a},
                        "gptoss": {"specialist": p_spec_name, "model": p_m, "alpha": p_a},
                    }
                )

            gem_cols = np.array([LABEL_TO_IDX[m] for m in GEMINI_4_LABELS], dtype=np.int64)
            gpt_cols = np.array([LABEL_TO_IDX[m] for m in GPT_5_LABELS], dtype=np.int64)
            assert np.allclose(
                logsumexp(comb_lp[:, gem_cols], axis=1), logsumexp(B[:, gem_cols], axis=1), atol=1e-11
            ), "Combined fusion violated Gemini lab mass preservation"
            assert np.allclose(
                logsumexp(comb_lp[:, gpt_cols], axis=1), logsumexp(B[:, gpt_cols], axis=1), atol=1e-11
            ), "Combined fusion violated GPT lab mass preservation"

            comb_pred = comb_lp.argmax(axis=1)
            comb_ba = safe_bacc(y, comb_pred)
            comb_gain = comb_ba - base_ba
            boot = prompt_bootstrap_ci(y, base_pred, comb_pred, prompt_row_groups, n_boot=1000)
            sparse = sparse_eval(y, base_pred, comb_pred, sparse_draws)
            print(
                f"\n  [{b_name} + COMBINED gemma4+gptoss] nested BA={comb_ba:.4f} "
                f"(gain {comb_gain:+.4f}) | 1000-boot 95% CI [{boot['ci95_lo']:+.4f}, {boot['ci95_hi']:+.4f}] "
                f"(P>0={boot['p_positive']:.3f})"
            )
            print(
                f"    200 sparse Dirichlet draws (2-3/prompt): "
                f"mean_gain={sparse['mean_gain']:+.4f} +/- {sparse['ci95_halfwidth']:.4f} "
                f"(95% CI on mean [{sparse['ci95_lo']:+.4f}, {sparse['ci95_hi']:+.4f}]; "
                f"per-draw SD={sparse['draw_sd']:.4f}); "
                f"improved={sparse['pct_improved']:.1f}%"
            )
            sec4["results"].append(
                {
                    "base": b_name,
                    "tag": "combined",
                    "specialist": "gemma4+gptoss",
                    "base_ba": float(base_ba),
                    "nested_ba": float(comb_ba),
                    "gain": float(comb_gain),
                    "fold_picks": comb_picks,
                    "prompt_bootstrap_1000": boot,
                    "sparse_draws_200": sparse,
                }
            )

    summary["section4_fusion"] = sec4
    summary["elapsed_seconds"] = float(time.time() - t0)
    out_json = os.path.join(OUTDIR, "cousin_v2_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved aggregate summary to {out_json} in {summary['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
