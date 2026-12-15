"""Offline CPU diagnostics for 0.744 internal bug fixes, calibration, GPT reachability, stylometry, links.py, and gauss.py.

Runs on Kaggle CPU or locally via DIAG_INPUT / DIAG_OUT environment overrides.
Follows CLAUDE.md strictly: aggregate metrics only (no per-row text, IDs, or predictions in outputs).
"""

from collections import Counter
from functools import lru_cache
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.cluster import contingency_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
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
K = len(LABELS)
L2I = {m: i for i, m in enumerate(LABELS)}
FAMILIES = np.array([m.split("-", 1)[0] for m in LABELS])
HOUSES = [
    ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"],
    ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"],
]
GPT_CLASSES = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"]
G53 = L2I["glm-5.3"]
GF = L2I["glm-5.3-flash"]
BUCKET_NAMES = ("<60w", "60-160w", ">160w")

ROOT = os.environ.get("DIAG_INPUT", "/kaggle/input")
OUTDIR = os.environ.get("DIAG_OUT", "/kaggle/working")


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def find(pattern: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(ROOT, "**", pattern), recursive=True))
    return hits[0] if hits else None


def find_all(pattern: str) -> list[str]:
    return sorted(glob.glob(os.path.join(ROOT, "**", pattern), recursive=True))


def norm_lp(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if np.all(X >= 0) and np.allclose(X.sum(1), 1.0, atol=1e-3):
        X = np.log(np.clip(X, 1e-12, None))
    return X - logsumexp(X, axis=1, keepdims=True)


def align_mat(X: np.ndarray, train_ids: pd.Series, ids=None, labs=None) -> np.ndarray:
    if ids is not None:
        ids_arr = np.asarray(ids).astype(str)
        assert set(ids_arr) == set(train_ids), "IDs do not match train.csv"
        pos = pd.Series(np.arange(len(ids_arr)), index=ids_arr)
        X = X[pos.loc[train_ids].to_numpy()]
    if labs is not None:
        labs_list = list(np.asarray(labs).astype(str))
        X = X[:, [labs_list.index(m) for m in LABELS]]
    return norm_lp(X)


def bacc(yt: np.ndarray, yp: np.ndarray) -> float:
    yt = np.asarray(yt, dtype=np.int64)
    yp = np.asarray(yp, dtype=np.int64)
    tot = np.bincount(yt, minlength=K)
    hit = np.bincount(yt, weights=(yt == yp).astype(np.float64), minlength=K)
    mask = tot > 0
    return float((hit[mask] / tot[mask]).mean())


def nll_score(lp: np.ndarray, y: np.ndarray, balanced: bool = True) -> float:
    lp = norm_lp(lp)
    rows = lp[np.arange(len(y)), y]
    if not balanced:
        return float(-rows.mean())
    counts = np.bincount(y, minlength=K)
    w = np.where(counts[y] > 0, 1.0 / np.maximum(counts[y], 1), 0.0)
    w /= max(w.sum(), 1e-12)
    return float(-np.sum(w * rows))


def length_buckets(texts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    nw = texts.fillna("").astype(str).str.split().str.len().to_numpy(dtype=np.int64)
    bk = np.where(nw < 60, 0, np.where(nw <= 160, 1, 2))
    return nw, bk


def bucket_baccs(y: np.ndarray, pred: np.ndarray, bk: np.ndarray) -> dict[str, float]:
    out = {}
    for bi, name in enumerate(BUCKET_NAMES):
        m = bk == bi
        out[name] = bacc(y[m], pred[m]) if m.any() else float("nan")
    return out


def prompt_bootstrap_ci(
    y: np.ndarray,
    groups: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    g_idx = [np.flatnonzero(groups == g) for g in ug]
    diff0 = bacc(y, pred_b) - bacc(y, pred_a)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sel = rng.integers(0, len(ug), size=len(ug))
        idx = np.concatenate([g_idx[i] for i in sel])
        diffs[b] = bacc(y[idx], pred_b[idx]) - bacc(y[idx], pred_a[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "delta": float(diff0),
        "boot_mean": float(diffs.mean()),
        "ci95": [float(lo), float(hi)],
        "p_pos": float((diffs > 0).mean()),
    }


def fmt_ci(ci: dict) -> str:
    return f"{ci['delta']:+.4f} [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}]"


def load_all_inputs():
    train_path = find("name-that-llm/train.csv") or find("train.csv")
    assert train_path is not None, f"train.csv not found under {ROOT}"
    train = pd.read_csv(train_path, dtype={"id": str})
    train["text"] = train["text"].fillna("").astype(str)
    assert LABELS == sorted(train["model"].unique()), "Unexpected label set in train.csv"
    y = train["model"].map(L2I).to_numpy(dtype=np.int64)
    groups = train["prompt_id"].to_numpy()
    print(f"Loaded train: {train.shape}, prompts={train['prompt_id'].nunique()}")

    M: dict[str, np.ndarray] = {}
    meta_info: dict = {"n_rows": int(len(train)), "n_prompts": int(train["prompt_id"].nunique())}

    # 1. q38r4
    p_q38 = find("oof__q38r4__oof.npz")
    if p_q38:
        z = np.load(p_q38, allow_pickle=True)
        M["q38r4"] = align_mat(z["lp"], train["id"], z["ids"], z["labels"])
        print(f"  [ok] q38r4: BA={bacc(y, M['q38r4'].argmax(1)):.4f}")

    # 2. Honest L24 readers (5 slices -> worst-fit held-out prompt fold)
    for r in ("q14v5", "q8v5", "ll8v5"):
        p_r = find(f"oof_dump_{r}.npz")
        if p_r:
            z = np.load(p_r, allow_pickle=True)
            lp = np.stack([align_mat(z["lp"][k], train["id"], z["ids"], z["labels"]) for k in range(z["lp"].shape[0])])
            fit_df = pd.DataFrame({"g": groups, **{k: lp[k, np.arange(len(y)), y] for k in range(len(lp))}})
            per = fit_df.groupby("g").mean()
            held = per.to_numpy().argmin(1)
            srt = np.sort(per.to_numpy(), 1)
            fold = pd.Series(held, index=per.index)[groups].to_numpy()
            M[f"L24_{r}"] = lp[fold, np.arange(len(y))]
            print(
                f"  [ok] L24_{r}: BA={bacc(y, M[f'L24_{r}'].argmax(1)):.4f} | "
                f"fold prompts={np.bincount(held, minlength=len(lp)).tolist()} min_gap={np.min(srt[:, 1] - srt[:, 0]):.3f}"
            )

    # 3. Native expert
    p_nat = find("native_oof.npz")
    if p_nat:
        z = np.load(p_nat, allow_pickle=True)
        M["native"] = align_mat(z["lp"], train["id"], z["ids"], z["labels"] if "labels" in z.files else None)
        print(f"  [ok] native: BA={bacc(y, M['native'].argmax(1)):.4f}")

    # 4. stack_oof + fold-grouping audit
    p_stk = find("stack_oof.npz")
    if p_stk:
        z = np.load(p_stk, allow_pickle=True)
        M["stack_oof"] = align_mat(z["lp"], train["id"], z["ids"], z["labels"] if "labels" in z.files else None)
        if "y" in z.files:
            yy = pd.Series(z["y"], index=np.asarray(z["ids"]).astype(str)).loc[train["id"]].to_numpy()
            assert np.array_equal(yy, y), "stack_oof y mismatch"
        if "folds" in z.files:
            f_arr = pd.Series(z["folds"], index=np.asarray(z["ids"]).astype(str)).loc[train["id"]].to_numpy()
            n_multi = int((pd.DataFrame({"g": groups, "f": f_arr}).groupby("g")["f"].nunique() > 1).sum())
            meta_info["stack_oof_prompts_spanning_multiple_folds"] = n_multi
            print(f"  [ok] stack_oof: BA={bacc(y, M['stack_oof'].argmax(1)):.4f} | prompts spanning >1 fold={n_multi}")
        else:
            print(f"  [ok] stack_oof: BA={bacc(y, M['stack_oof'].argmax(1)):.4f}")

    # Derived bases (matching e4_feas.py & glm_cov.py)
    if all(k in M for k in ("q38r4", "L24_q14v5", "L24_q8v5", "L24_ll8v5")):
        M["readers"] = norm_lp((3 * M["q38r4"] + 3 * M["L24_q14v5"] + 2 * M["L24_q8v5"] + 1 * M["L24_ll8v5"]) / 9.0)
        print(f"  [ok] readers: BA={bacc(y, M['readers'].argmax(1)):.4f}")
        if "native" in M:
            M["readers+native"] = norm_lp(0.6 * M["readers"] + 0.4 * M["native"])
            print(f"  [ok] readers+native: BA={bacc(y, M['readers+native'].argmax(1)):.4f}")

    # 5. ATLAS oof_all.parquet
    atlas_raw = None
    p_atlas = find("oof_all.parquet")
    if p_atlas:
        adf = pd.read_parquet(p_atlas)
        adf["id"] = adf["id"].astype(str)
        assert set(adf["id"]) == set(train["id"]), "ATLAS IDs mismatch"
        adf = adf.set_index("id").loc[train["id"]]
        p_acfg = find("atlas_config.json")
        if p_acfg and "y" in adf.columns:
            acfg = json.loads(open(p_acfg).read())
            asset_labs = acfg["labels"]
            assert [asset_labs[int(i)] for i in adf["y"]] == train["model"].tolist(), "ATLAS label mismatch"
        atlas_raw = adf[["LL_" + m for m in LABELS]].to_numpy(dtype=np.float64)
        M["atlas_lp"] = norm_lp(atlas_raw)
        print(f"  [ok] atlas_lp: BA={bacc(y, M['atlas_lp'].argmax(1)):.4f}")

    # 6. PB115 features + spec.json
    spec = None
    for sp_path in find_all("spec.json"):
        obj = json.loads(open(sp_path).read())
        if obj.get("format") == "ntl-prefixb-115-v1":
            spec = obj
            break
    pb_X = None
    pb_ntok = None
    if spec is not None:
        cols115 = spec["features_54"] + spec["features_61"]
        p_pb = find("pb_train_int4_d9.parquet")
        if p_pb:
            pb_df = pd.read_parquet(p_pb)
            pb_df["id"] = pb_df["id"].astype(str)
            pb_df = pb_df.set_index("id").loc[train["id"]]
            pb_X = pb_df[cols115].to_numpy(dtype=np.float64)
            pb_ntok = pb_df["glm53:n_tok"].to_numpy(dtype=np.int64) if "glm53:n_tok" in pb_df.columns else None
            print(f"  [ok] pb115 (pb_train_int4_d9.parquet): shape={pb_X.shape}")
        else:
            p_fl = find("flash_features.csv")
            p_gl = find("glm53_features.csv")
            p_pt = find("paired_token_features.parquet")
            if p_fl and p_gl and p_pt:
                fl = pd.read_csv(p_fl, dtype={"id": str}).set_index("id").loc[train["id"]].add_prefix("flash:")
                gl = pd.read_csv(p_gl, dtype={"id": str}).set_index("id").loc[train["id"]].add_prefix("glm53:")
                F54 = pd.concat([fl, gl], axis=1)
                for c in spec["diff_features"]:
                    F54[f"d:{c}"] = F54[f"flash:{c}"] - F54[f"glm53:{c}"]
                P61 = pd.read_parquet(p_pt).loc[train["id"]][spec["features_61"]]
                pb_X = np.hstack([F54[spec["features_54"]].to_numpy(np.float64), P61.to_numpy(np.float64)])
                print(f"  [ok] pb115 (assembled): shape={pb_X.shape}")

    return train, y, groups, M, atlas_raw, pb_X, pb_ntok, meta_info


# ---------------------------------------------------------------------------
# Ported 0.744 components: pb115 GLM, pngy_residual, v1_stage math
# ---------------------------------------------------------------------------
def predict_pb115(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    import lightgbm as lgb

    sc = StandardScaler().fit(X_tr)
    a, b = sc.transform(X_tr), sc.transform(X_te)
    p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, y_tr).predict_proba(b)
    min_child = min(25, max(5, len(X_tr) // 80))
    p_gb = []
    for sd in (42, 1042, 2042):
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=K,
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=min_child,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=sd,
            verbose=-1,
            n_jobs=4,
        )
        clf.fit(a, y_tr)
        p_gb.append(clf.predict_proba(b))
    return np.log(np.clip(0.55 * p_lr + 0.45 * np.mean(p_gb, axis=0), 1e-8, 1.0))


def compute_pb115_oof(pb_X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    LL = np.zeros((len(y), K), dtype=np.float64)
    for tr, te in GroupKFold(n_splits=5).split(pb_X, y, groups):
        LL[te] = predict_pb115(pb_X[tr], y[tr], pb_X[te])
    return LL


def _entropy(z: np.ndarray) -> float:
    return float(-(np.exp(z) * z).sum(1).mean())


def _match_temperature(z: np.ndarray, h_ref: float) -> float:
    lo, hi = 1e-3, 1e3
    if _entropy(norm_lp(z * hi)) > h_ref:
        return float(hi)
    if _entropy(norm_lp(z * lo)) < h_ref:
        return float(lo)
    for _ in range(100):
        mid = float(np.sqrt(lo * hi))
        if _entropy(norm_lp(z * mid)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def _marginal_logodds(ll_18: np.ndarray) -> np.ndarray:
    non = np.ones(K, dtype=bool)
    non[[G53, GF]] = False
    p18 = np.clip(np.exp(ll_18), 1e-8, 1.0)
    p_other = np.clip(p18[:, non].sum(1), 1e-8, 1.0)
    prior = np.log(1.0 / float(non.sum()))
    out = np.zeros_like(ll_18)
    for c in (G53, GF):
        out[:, c] = np.log(p18[:, c]) - (np.log(p_other) + prior)
    return out


def apply_glm_v1(zl: np.ndarray, LL_glm: np.ndarray, cov: float = 0.32) -> tuple[np.ndarray, np.ndarray]:
    """Replay 0.744 v1_stage.py (GLM_ALPHA=0.55, W=1.5, h_ref=0.5692, marg_w=1.2, marg_href=0.90)."""
    W = 1.5
    H_REF = 0.5692304418233374
    ALPHA = 0.55
    MARG_W = 1.2
    MARG_HREF = 0.90

    zl = norm_lp(zl)
    lm3 = _marginal_logodds(LL_glm)
    n_sel = int(cov * len(zl))
    if n_sel == 0:
        return zl.copy(), np.zeros(len(zl), dtype=bool)
    order = np.argsort(-np.exp(zl[:, [G53, GF]]).sum(1), kind="stable")
    sel = order[:n_sel]
    tp18 = _match_temperature(zl, H_REF)
    w18 = W / tp18
    tp3 = _match_temperature(zl, MARG_HREF)
    w3 = MARG_W / tp3
    delta = (1.0 - ALPHA) * w18 * LL_glm[sel] + ALPHA * w3 * lm3[sel]
    ramp = np.clip((np.arange(n_sel) / len(zl) - 0.30) / 0.10, 0.0, 1.0)
    delta += 0.10 * ramp[:, None] * (w3 * lm3[sel] - w18 * LL_glm[sel])
    out = zl.copy()
    out[sel] = zl[sel] + delta
    mask = np.zeros(len(zl), dtype=bool)
    mask[sel] = True
    return out, mask


# Stock 0.744 pngy_residual.py (verbatim feature list & Residual logic)
PNGY_MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”", "'", '"',
    "(", ")", "[", "]", "*", "", "**", " - ", "  ",
)
PNGY_FUNCTIONS = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "we", "you", "i",
)
PNGY_WORDS_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def pngy_features(texts) -> np.ndarray:
    rows = []
    for value in texts:
        if not isinstance(value, str):
            value = str(value)
        counts = np.array([value.count(m) for m in PNGY_MARKERS], dtype=np.float64)
        tokens = PNGY_WORDS_RE.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [
            np.log1p(len(tokens)),
            np.log1p(len(value)),
            chars / n,
            len(set(lower)) / n,
            lengths.mean(),
            lengths.std(),
            sum(c.isupper() for c in value) / chars,
            sum(c.isdigit() for c in value) / chars,
            sum(ord(c) > 127 for c in value) / chars,
            sum(c.isspace() for c in value) / chars,
        ]
        rows.append(np.r_[shape, counts / n, [lower.count(w) / n for w in PNGY_FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


def family_columns(labels: list[str]) -> list[np.ndarray]:
    return [
        np.array([i for i, label in enumerate(labels) if label.startswith(f + "-")])
        for f in ("claude", "gpt", "gemini", "glm")
    ]


def refine_within_family(
    log_probability: np.ndarray,
    evidence: np.ndarray,
    families: list[np.ndarray],
    strength: float = 0.10,
) -> np.ndarray:
    z = np.asarray(log_probability, dtype=float)
    style = np.asarray(evidence, dtype=float)
    result = z.copy()
    for columns in families:
        if len(columns) < 2:
            continue
        p = softmax(z[:, columns], axis=1)
        q = np.maximum(style[:, columns], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, columns] = logsumexp(z[:, columns], axis=1, keepdims=True) + np.log(mixed)
    return result


class FeatureResidual:
    """Generalized pngy_residual.Residual operating on precomputed feature matrices."""

    def __init__(self, labels: list[str], C: float = 0.03, strength: float = 0.10):
        self.labels = list(labels)
        self.families = family_columns(labels)
        self.C = float(C)
        self.strength = float(strength)
        self.models: list[tuple[np.ndarray, object]] = []

    def fit(self, X: np.ndarray, target: np.ndarray) -> "FeatureResidual":
        target = np.asarray(target)
        self.models = []
        for columns in self.families:
            if len(columns) < 2:
                continue
            selected = np.isin(target, np.asarray(self.labels)[columns])
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=self.C, max_iter=500, class_weight="balanced", random_state=166),
            )
            model.fit(X[selected], target[selected])
            self.models.append((columns, model))
        return self

    def predict_log_probability(self, base: np.ndarray, X: np.ndarray) -> np.ndarray:
        evidence = np.ones((len(X), len(self.labels)), dtype=float)
        for columns, model in self.models:
            p = model.predict_proba(X)
            for j, label in enumerate(model.classes_):
                evidence[:, self.labels.index(label)] = p[:, j]
        return refine_within_family(base, evidence, self.families, strength=self.strength)


def cv_residual(
    base_lp: np.ndarray,
    X_feat: np.ndarray,
    train_models: np.ndarray,
    groups: np.ndarray,
    C: float = 0.03,
    strength: float = 0.10,
) -> np.ndarray:
    out = np.zeros_like(base_lp)
    for tr, te in GroupKFold(n_splits=5).split(X_feat, train_models, groups):
        m = FeatureResidual(LABELS, C=C, strength=strength).fit(X_feat[tr], train_models[tr])
        out[te] = m.predict_log_probability(base_lp[te], X_feat[te])
    return out


# ---------------------------------------------------------------------------
# Test 1: [45] P_final Desync & HOUSE_ZERO Impact Replay
# ---------------------------------------------------------------------------
SPACED_ALLOWED = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
SPACED_FORBIDDEN = np.array([m not in SPACED_ALLOWED for m in LABELS])
NO_CURLY = np.array([m.startswith("claude-") or m.startswith("glm-") for m in LABELS])
NO_GEMINI = np.array([m.startswith("gemini-") for m in LABELS])


def apply_typography_veto(P_in: np.ndarray, preds_in: np.ndarray, texts: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    P = P_in.copy()
    preds = preds_in.copy()
    fixed = 0
    for i, t in enumerate(texts):
        has_spaced = " — " in t
        has_curly = any(c in t for c in ("’", "‘", "“", "”"))
        has_em = "—" in t
        cur_lab = LABELS[preds[i]]
        violates = (
            (has_spaced and cur_lab not in SPACED_ALLOWED)
            or (has_curly and (cur_lab.startswith("claude-") or cur_lab.startswith("glm-")))
            or (has_em and cur_lab.startswith("gemini-"))
        )
        if not violates:
            continue
        masked = P[i].copy()
        if has_spaced:
            masked[SPACED_FORBIDDEN] = 0.0
        if has_curly:
            masked[NO_CURLY] = 0.0
        if has_em:
            masked[NO_GEMINI] = 0.0
        if masked.sum() > 0:
            P[i] = masked / masked.sum()
            preds[i] = int(P[i].argmax())
            fixed += 1
        else:
            if has_spaced and cur_lab not in SPACED_ALLOWED:
                P[i, SPACED_FORBIDDEN] = 0.0
            elif has_curly and (cur_lab.startswith("claude-") or cur_lab.startswith("glm-")):
                P[i, NO_CURLY] = 0.0
            elif has_em and cur_lab.startswith("gemini-"):
                P[i, NO_GEMINI] = 0.0
            if P[i].sum() > 0:
                P[i] /= P[i].sum()
                preds[i] = int(P[i].argmax())
                fixed += 1
    return P, preds, fixed


def apply_part3_gate(P_in: np.ndarray, cur_in: np.ndarray, prot: np.ndarray) -> dict:
    P = P_in.copy()
    cur = cur_in.copy()
    r = np.arange(len(P))
    GL = np.isin(np.arange(K), [G53, GF])
    HI = [np.array([L2I[c] for c in h]) for h in HOUSES]
    HOF = np.zeros(K, dtype=int)
    for hi, ix in enumerate(HI):
        HOF[ix] = hi

    # (a) HOUSE_ZERO = 'stack'
    mass = np.stack([P[:, ix].sum(1) for ix in HI], 1)
    hw = mass.argmax(1)
    Pz = np.where(HOF[None, :] == hw[:, None], P, 0.0)
    Pz[:, GL] = 0.0
    best = Pz.argmax(1)
    hz_elig = (~prot) & (~GL[cur]) & (cur == P.argmax(1))
    hch = hz_elig & (HOF[cur] != hw) & (Pz[r, best] > 0)
    cur = np.where(hch, best, cur)
    P = np.where(HOF[None, :] == hw[:, None], P, 0.0) * hch[:, None] + P * (~hch)[:, None]
    P = P / np.clip(P.sum(1, keepdims=True), 1e-300, None)

    # (b) Part 3 sibling-tie eligibility gate (gap < 0.2)
    lp = np.log(np.clip(P, 1e-300, None))
    o = np.argsort(-P, axis=1)
    t1, t2 = o[:, 0], o[:, 1]
    ok_ties = (
        (~prot)
        & (~GL[cur])
        & (cur == t1)
        & (~GL[t2])
        & np.isin(FAMILIES[t1], ["claude", "gpt", "gemini"])
        & (FAMILIES[t1] == FAMILIES[t2])
        & (P[r, t2] > 0)
        & ((lp[r, t1] - lp[r, t2]) < 0.2)
    )
    return {
        "pred": cur,
        "P": P,
        "hz_eligible": hz_elig,
        "hz_changed": hch,
        "tie_eligible": ok_ties,
    }


def run_test1(
    train: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    base_lp: np.ndarray,
    LL_glm: np.ndarray,
    X_pngy: np.ndarray,
) -> dict:
    print("\n" + "=" * 72)
    print("TEST 1: [45] P_final Desync & HOUSE_ZERO Impact Replay")
    print("=" * 72)
    texts = train["text"].tolist()
    model_strs = train["model"].to_numpy()
    refined_lp = cv_residual(base_lp, X_pngy, model_strs, groups, C=0.03, strength=0.10)

    def replay_at_cov(cov: float) -> dict:
        _post, _v1_sel_mask = apply_glm_v1(base_lp, LL_glm, cov=cov)
        _post_lsm = norm_lp(_post)
        current_preds_v1 = _post.argmax(1)
        _v1_glm_mask = np.isin(current_preds_v1, [G53, GF])
        _protect = np.isin(base_lp.argmax(1), [G53, GF]) & (~np.isin(_post.argmax(1), [G53, GF]))
        _v1_glm_full = _v1_glm_mask | _protect

        # Sibling odds (0.744 Cell [44]/[45])
        delta = _post - base_lp
        adjusted = refined_lp.copy()
        for prefix in ("claude-", "gpt-", "gemini-"):
            grp = np.flatnonzero([m.startswith(prefix) for m in LABELS])
            within = delta[:, grp]
            adjusted[:, grp] += 0.55 * np.clip(within - within.mean(axis=1, keepdims=True), -3.0, 3.0)
        win = refined_lp.argmax(1)
        other = adjusted.argmax(1)
        top = np.sort(refined_lp, axis=1)
        keep = (FAMILIES[win] == FAMILIES[other]) & ((top[:, -1] - top[:, -2]) < 0.8)

        sib_preds = win.copy()
        sib_preds[keep] = other[keep]
        preds_pre_typo = np.where(~_v1_glm_full, sib_preds, current_preds_v1)

        # Buggy 0.744 [45]: P_final uses refined_lp (no sibling odds) and overwrites _v1_sel_mask with softmax(_post)
        P_buggy_pre = softmax(refined_lp, axis=1)
        _pp = softmax(_post, axis=1)
        P_buggy_pre[_v1_sel_mask] = _pp[_v1_sel_mask]

        desync_pre_mask = P_buggy_pre.argmax(1) != preds_pre_typo
        desync_sib_only = (~_v1_sel_mask) & (~_v1_glm_full) & (win != other) & keep
        desync_pp_nonglm = _v1_sel_mask & (~_v1_glm_full) & (_pp.argmax(1) != sib_preds)
        desync_glm_unsel = (~_v1_sel_mask) & _v1_glm_full & (win != current_preds_v1)

        P_buggy_post, preds_buggy_post, typo_buggy = apply_typography_veto(P_buggy_pre, preds_pre_typo, texts)
        desync_post_mask = P_buggy_post.argmax(1) != preds_buggy_post

        # Synced [45]: P_final reflects true updated log-probs matching preds_pre_typo
        synced_lp = refined_lp.copy()
        synced_lp[keep] = adjusted[keep]
        synced_lp = norm_lp(synced_lp)
        synced_lp[_v1_glm_full] = _post_lsm[_v1_glm_full]
        assert np.array_equal(synced_lp.argmax(1), preds_pre_typo), "Synced pre-typo desync!"

        P_sync_pre = softmax(synced_lp, axis=1)
        P_sync_post, preds_sync_post, typo_sync = apply_typography_veto(P_sync_pre, preds_pre_typo, texts)
        assert np.array_equal(P_sync_post.argmax(1), preds_sync_post), "Synced post-typo desync!"

        # Part 3 replay under two protection masks:
        # (A) Stock 0.744 [60]: _prot = _v1_glm_full | _v1_sel_mask
        prot_stock = _v1_glm_full | _v1_sel_mask
        p3_buggy_stock = apply_part3_gate(P_buggy_post, preds_buggy_post, prot_stock)
        p3_sync_stock = apply_part3_gate(P_sync_post, preds_sync_post, prot_stock)

        # (B) GLM-only _prot = _v1_glm_full (unblocking non-GLM V1-selected rows where [45] kept refined_preds)
        prot_glm = _v1_glm_full
        p3_buggy_glm = apply_part3_gate(P_buggy_post, preds_buggy_post, prot_glm)
        p3_sync_glm = apply_part3_gate(P_sync_post, preds_sync_post, prot_glm)

        ci_typo = prompt_bootstrap_ci(y, groups, preds_buggy_post, preds_sync_post, n_boot=1000, seed=101)
        ci_p3_stock = prompt_bootstrap_ci(y, groups, p3_buggy_stock["pred"], p3_sync_stock["pred"], n_boot=1000, seed=102)
        ci_p3_unblock = prompt_bootstrap_ci(y, groups, p3_buggy_stock["pred"], p3_sync_glm["pred"], n_boot=1000, seed=103)
        ci_p3_glm_sync = prompt_bootstrap_ci(y, groups, p3_buggy_glm["pred"], p3_sync_glm["pred"], n_boot=1000, seed=104)

        hz_new_stock = int((p3_sync_stock["hz_eligible"] & ~p3_buggy_stock["hz_eligible"]).sum())
        tie_new_stock = int((p3_sync_stock["tie_eligible"] & ~p3_buggy_stock["tie_eligible"]).sum())
        hz_new_unblock = int((p3_sync_glm["hz_eligible"] & ~p3_buggy_stock["hz_eligible"]).sum())
        tie_new_unblock = int((p3_sync_glm["tie_eligible"] & ~p3_buggy_stock["tie_eligible"]).sum())
        hz_new_within_glm = int((p3_sync_glm["hz_eligible"] & ~p3_buggy_glm["hz_eligible"]).sum())
        tie_new_within_glm = int((p3_sync_glm["tie_eligible"] & ~p3_buggy_glm["tie_eligible"]).sum())

        return {
            "cov": float(cov),
            "n_v1_selected": int(_v1_sel_mask.sum()),
            "n_v1_glm_protected": int(_v1_glm_full.sum()),
            "n_fable_return": int(_protect.sum()),
            "n_sib_odds_changed": int((keep & (win != other) & ~_v1_glm_full).sum()),
            "desync_pre_typo": int(desync_pre_mask.sum()),
            "desync_post_typo": int(desync_post_mask.sum()),
            "desync_breakdown_pre": {
                "v1_sel_nonglm_pp_overwrite": int(desync_pp_nonglm.sum()),
                "sib_odds_unselected": int(desync_sib_only.sum()),
                "glm_protected_unselected": int(desync_glm_unsel.sum()),
            },
            "typo_fixed_buggy": int(typo_buggy),
            "typo_fixed_synced": int(typo_sync),
            "ba_base_readers_native": bacc(y, base_lp.argmax(1)),
            "ba_v1_only": bacc(y, current_preds_v1),
            "ba_buggy_45": bacc(y, preds_buggy_post),
            "ba_synced_45": bacc(y, preds_sync_post),
            "ci_45_sync_vs_buggy": ci_typo,
            "stock_prot_part3": {
                "buggy_hz_elig": int(p3_buggy_stock["hz_eligible"].sum()),
                "synced_hz_elig": int(p3_sync_stock["hz_eligible"].sum()),
                "newly_hz_elig": hz_new_stock,
                "buggy_hz_changed": int(p3_buggy_stock["hz_changed"].sum()),
                "synced_hz_changed": int(p3_sync_stock["hz_changed"].sum()),
                "buggy_tie_elig_m02": int(p3_buggy_stock["tie_eligible"].sum()),
                "synced_tie_elig_m02": int(p3_sync_stock["tie_eligible"].sum()),
                "newly_tie_elig_m02": tie_new_stock,
                "ba_buggy_p3": bacc(y, p3_buggy_stock["pred"]),
                "ba_synced_p3": bacc(y, p3_sync_stock["pred"]),
                "ci_sync_vs_buggy": ci_p3_stock,
            },
            "glm_only_prot_part3": {
                "buggy_hz_elig": int(p3_buggy_glm["hz_eligible"].sum()),
                "synced_hz_elig": int(p3_sync_glm["hz_eligible"].sum()),
                "newly_hz_elig_vs_buggy_glm_prot": hz_new_within_glm,
                "newly_hz_elig_vs_buggy_stock_prot": hz_new_unblock,
                "buggy_hz_changed": int(p3_buggy_glm["hz_changed"].sum()),
                "synced_hz_changed": int(p3_sync_glm["hz_changed"].sum()),
                "buggy_tie_elig_m02": int(p3_buggy_glm["tie_eligible"].sum()),
                "synced_tie_elig_m02": int(p3_sync_glm["tie_eligible"].sum()),
                "newly_tie_elig_vs_buggy_glm_prot": tie_new_within_glm,
                "newly_tie_elig_vs_buggy_stock_prot": tie_new_unblock,
                "ba_buggy_p3": bacc(y, p3_buggy_glm["pred"]),
                "ba_synced_p3": bacc(y, p3_sync_glm["pred"]),
                "ci_glm_sync_vs_glm_buggy": ci_p3_glm_sync,
                "ci_glm_sync_vs_stock_buggy": ci_p3_unblock,
            },
        }

    res_32 = replay_at_cov(0.32)
    res_40 = replay_at_cov(0.40)
    for tag, r in (("cov=0.32 (~184k token cap)", res_32), ("cov=0.40 (--max-cover)", res_40)):
        print(f"\n-- {tag} (V1 sel={r['n_v1_selected']}, GLM prot={r['n_v1_glm_protected']}, sib_chg={r['n_sib_odds_changed']})")
        print(
            f"  Desynced rows (OUT != P_final.argmax): pre-typo={r['desync_pre_typo']}, "
            f"post-typo={r['desync_post_typo']} | breakdown={r['desync_breakdown_pre']}"
        )
        print(
            f"  Post-[45] BA: base={r['ba_base_readers_native']:.4f} -> V1={r['ba_v1_only']:.4f} -> "
            f"buggy[45]={r['ba_buggy_45']:.4f} vs synced[45]={r['ba_synced_45']:.4f} "
            f"(delta={fmt_ci(r['ci_45_sync_vs_buggy'])})"
        )
        sp = r["stock_prot_part3"]
        gp = r["glm_only_prot_part3"]
        print(
            f"  Part 3 (stock _prot = glm|v1_sel): HZ_elig {sp['buggy_hz_elig']}->{sp['synced_hz_elig']} "
            f"(new +{sp['newly_hz_elig']}), HZ_chg {sp['buggy_hz_changed']}->{sp['synced_hz_changed']}, "
            f"Tie_elig(<0.2) {sp['buggy_tie_elig_m02']}->{sp['synced_tie_elig_m02']} (new +{sp['newly_tie_elig_m02']}) | "
            f"BA {sp['ba_buggy_p3']:.4f}->{sp['ba_synced_p3']:.4f} ({fmt_ci(sp['ci_sync_vs_buggy'])})"
        )
        print(
            f"  Part 3 (unblocked _prot = glm_only): HZ_elig {gp['buggy_hz_elig']}->{gp['synced_hz_elig']} "
            f"(+{gp['newly_hz_elig_vs_buggy_glm_prot']} vs glm_buggy, +{gp['newly_hz_elig_vs_buggy_stock_prot']} vs stock_buggy), "
            f"HZ_chg {gp['buggy_hz_changed']}->{gp['synced_hz_changed']}, "
            f"Tie_elig(<0.2) {gp['buggy_tie_elig_m02']}->{gp['synced_tie_elig_m02']} "
            f"(+{gp['newly_tie_elig_vs_buggy_glm_prot']} vs glm_buggy, +{gp['newly_tie_elig_vs_buggy_stock_prot']} vs stock_buggy) | "
            f"BA {gp['ba_synced_p3']:.4f} (vs stock_buggy {fmt_ci(gp['ci_glm_sync_vs_stock_buggy'])})"
        )
    return {"cov_032": res_32, "cov_040": res_40}


# ---------------------------------------------------------------------------
# Test 2: Structured 19-param Calibration (S/T + b) & Length-Bucket Temp
# ---------------------------------------------------------------------------
def fit_temp_bias(
    S: np.ndarray,
    y: np.ndarray,
    reg_b: float = 0.01,
    reg_T: float = 0.002,
    fit_b: bool = True,
) -> tuple[float, np.ndarray]:
    n = len(y)
    counts = np.bincount(y, minlength=K)
    w = np.where(counts[y] > 0, 1.0 / np.maximum(counts[y], 1), 0.0)
    w /= max(w.sum(), 1e-12)
    Y1 = np.eye(K, dtype=np.float64)[y]

    if fit_b:
        x0 = np.zeros(1 + K, dtype=np.float64)
        bounds = [(-2.5, 2.5)] + [(-5.0, 5.0)] * K

        def obj(theta):
            log_T = theta[0]
            b = theta[1:]
            inv_T = np.exp(-log_T)
            Z = S * inv_T + b[None, :]
            lse = logsumexp(Z, axis=1, keepdims=True)
            P = np.exp(Z - lse)
            nll = -np.sum(w * (Z[np.arange(n), y] - lse[:, 0]))
            loss = nll + 0.5 * reg_b * np.sum(b * b) + 0.5 * reg_T * (log_T * log_T)
            diff = P - Y1
            g_b = (w[:, None] * diff).sum(0) + reg_b * b
            g_log_T = -inv_T * np.sum(w[:, None] * diff * S) + reg_T * log_T
            return float(loss), np.r_[g_log_T, g_b]
    else:
        x0 = np.zeros(1, dtype=np.float64)
        bounds = [(-2.5, 2.5)]

        def obj(theta):
            log_T = theta[0]
            inv_T = np.exp(-log_T)
            Z = S * inv_T
            lse = logsumexp(Z, axis=1, keepdims=True)
            P = np.exp(Z - lse)
            nll = -np.sum(w * (Z[np.arange(n), y] - lse[:, 0]))
            loss = nll + 0.5 * reg_T * (log_T * log_T)
            diff = P - Y1
            g_log_T = -inv_T * np.sum(w[:, None] * diff * S) + reg_T * log_T
            return float(loss), np.array([g_log_T], dtype=np.float64)

    res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
    T = float(np.exp(res.x[0]))
    b = res.x[1:].copy() if fit_b else np.zeros(K, dtype=np.float64)
    return T, b


def fit_bucket_temp_shared_bias(
    S: np.ndarray,
    y: np.ndarray,
    bk: np.ndarray,
    reg_b: float = 0.01,
    reg_T: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    counts = np.bincount(y, minlength=K)
    w = np.where(counts[y] > 0, 1.0 / np.maximum(counts[y], 1), 0.0)
    w /= max(w.sum(), 1e-12)
    Y1 = np.eye(K, dtype=np.float64)[y]
    x0 = np.zeros(3 + K, dtype=np.float64)
    bounds = [(-2.5, 2.5)] * 3 + [(-5.0, 5.0)] * K

    def obj(theta):
        log_Ts = theta[:3]
        b = theta[3:]
        inv_Ts = np.exp(-log_Ts)[bk]
        Z = S * inv_Ts[:, None] + b[None, :]
        lse = logsumexp(Z, axis=1, keepdims=True)
        P = np.exp(Z - lse)
        nll = -np.sum(w * (Z[np.arange(n), y] - lse[:, 0]))
        loss = nll + 0.5 * reg_b * np.sum(b * b) + 0.5 * reg_T * np.sum(log_Ts * log_Ts)
        diff = P - Y1
        g_b = (w[:, None] * diff).sum(0) + reg_b * b
        row_dot = np.sum(w[:, None] * diff * S, axis=1)
        g_log_T = np.array(
            [-np.exp(-log_Ts[bi]) * row_dot[bk == bi].sum() + reg_T * log_Ts[bi] for bi in range(3)],
            dtype=np.float64,
        )
        return float(loss), np.r_[g_log_T, g_b]

    res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
    return np.exp(res.x[:3]), res.x[3:].copy()


def fit_member_blend(
    S_list: list[np.ndarray],
    y: np.ndarray,
    init_w: np.ndarray | None = None,
    reg_w: float = 0.005,
    reg_b: float = 0.01,
    fit_b: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y)
    m = len(S_list)
    counts = np.bincount(y, minlength=K)
    w_s = np.where(counts[y] > 0, 1.0 / np.maximum(counts[y], 1), 0.0)
    w_s /= max(w_s.sum(), 1e-12)
    Y1 = np.eye(K, dtype=np.float64)[y]
    S_stack = np.stack(S_list, axis=0)  # (m, n, K)
    log_w0 = np.log(np.clip(init_w if init_w is not None else np.ones(m) / m, 1e-3, 10.0))
    x0 = np.r_[log_w0, np.zeros(K)] if fit_b else log_w0
    bounds = [(-6.0, 3.0)] * m + ([(-5.0, 5.0)] * K if fit_b else [])

    def obj(theta):
        alpha = theta[:m]
        wm = np.exp(alpha)
        b = theta[m:] if fit_b else np.zeros(K, dtype=np.float64)
        Z = np.tensordot(wm, S_stack, axes=(0, 0)) + b[None, :]
        lse = logsumexp(Z, axis=1, keepdims=True)
        P = np.exp(Z - lse)
        nll = -np.sum(w_s * (Z[np.arange(n), y] - lse[:, 0]))
        loss = nll + 0.5 * reg_w * np.sum((alpha - log_w0) ** 2) + (0.5 * reg_b * np.sum(b * b) if fit_b else 0.0)
        diff = P - Y1
        wd = w_s[:, None] * diff
        g_alpha = np.array([wm[j] * np.sum(wd * S_stack[j]) for j in range(m)]) + reg_w * (alpha - log_w0)
        if fit_b:
            g_b = wd.sum(0) + reg_b * b
            return float(loss), np.r_[g_alpha, g_b]
        return float(loss), g_alpha

    res = minimize(obj, x0, method="L-BFGS-B", jac=True, bounds=bounds)
    wm = np.exp(res.x[:m])
    b = res.x[m:].copy() if fit_b else np.zeros(K, dtype=np.float64)
    return wm, b


def run_test2(
    train: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    bk: np.ndarray,
    M: dict[str, np.ndarray],
) -> dict:
    print("\n" + "=" * 72)
    print("TEST 2: Structured 19-Param Calibration & Length-Bucket Temperature")
    print("=" * 72)
    gkf = list(GroupKFold(n_splits=5).split(train, y, groups))
    out: dict = {"single_base": {}, "blend": {}}

    for name in ("readers+native", "stack_oof"):
        if name not in M:
            continue
        S = M[name]
        base_pred = S.argmax(1)
        Z_glob = np.zeros_like(S)
        Z_shb = np.zeros_like(S)
        Z_bkb = np.zeros_like(S)
        T_glob_list, T_shb_list, T_bkb_list = [], [], []

        for tr, te in gkf:
            Tg, bg = fit_temp_bias(S[tr], y[tr], reg_b=0.01, reg_T=0.002, fit_b=True)
            Z_glob[te] = norm_lp(S[te] / Tg + bg[None, :])
            T_glob_list.append(Tg)

            Tsh, bsh = fit_bucket_temp_shared_bias(S[tr], y[tr], bk[tr], reg_b=0.01, reg_T=0.002)
            Z_shb[te] = norm_lp(S[te] / Tsh[bk[te], None] + bsh[None, :])
            T_shb_list.append(Tsh.tolist())

            Tb_fold = []
            for bi in range(3):
                m_tr = tr[bk[tr] == bi]
                m_te = te[bk[te] == bi]
                if len(m_tr) == 0 or len(m_te) == 0:
                    Tb_fold.append(1.0)
                    if len(m_te) > 0:
                        Z_bkb[m_te] = S[m_te]
                    continue
                # Scale L2 proportionally to smaller bucket sample count
                scale_reg = 0.01 * (len(tr) / max(len(m_tr), 1))
                Tb, bb = fit_temp_bias(S[m_tr], y[m_tr], reg_b=scale_reg, reg_T=0.002, fit_b=True)
                Z_bkb[m_te] = norm_lp(S[m_te] / Tb + bb[None, :])
                Tb_fold.append(Tb)
            T_bkb_list.append(Tb_fold)

        rows_res = {}
        print(f"\n-- Calibration CV on {name} (base BA={bacc(y, base_pred):.4f}, NLL={nll_score(S, y):.4f})")
        for tag, Z in [
            ("base", S),
            ("global_S/T+b", Z_glob),
            ("bucket_Tb+shared_b", Z_shb),
            ("bucket_(Tb,b_b)", Z_bkb),
        ]:
            pred = Z.argmax(1)
            ci = prompt_bootstrap_ci(y, groups, base_pred, pred, n_boot=1000, seed=200)
            bb = bucket_baccs(y, pred, bk)
            nll = nll_score(Z, y)
            rows_res[tag] = {
                "ba": bacc(y, pred),
                "nll": nll,
                "buckets": bb,
                "ci_vs_base": ci,
            }
            print(
                f"  {tag:20s}: BA={bacc(y, pred):.4f} ({fmt_ci(ci)}) | NLL={nll:.4f} | "
                f"<60w={bb['<60w']:.4f} 60-160w={bb['60-160w']:.4f} >160w={bb['>160w']:.4f}"
            )
        rows_res["mean_global_T"] = float(np.mean(T_glob_list))
        rows_res["mean_bucket_Tb_shared_b"] = np.mean(T_shb_list, axis=0).tolist()
        rows_res["mean_bucket_Tb_per_bucket_b"] = np.mean(T_bkb_list, axis=0).tolist()
        print(
            f"  Mean learned T: global={rows_res['mean_global_T']:.3f} | "
            f"bucket_shared_b={[round(x, 3) for x in rows_res['mean_bucket_Tb_shared_b']]} | "
            f"bucket_per_b={[round(x, 3) for x in rows_res['mean_bucket_Tb_per_bucket_b']]}"
        )
        out["single_base"][name] = rows_res

    # Part (b2): length-bucket T_b scaling before blending readers + native + atlas
    blend_members = [k for k in ("readers", "native", "atlas_lp") if k in M]
    if len(blend_members) >= 2:
        S_list = [M[k] for k in blend_members]
        n_m = len(blend_members)
        Z_rn = M["readers+native"] if "readers+native" in M else norm_lp(0.6 * M["readers"] + 0.4 * M["native"])
        Z_eq = norm_lp(sum(S_list) / n_m)
        Z_glob_w = np.zeros_like(Z_rn)
        Z_btemp_eq = np.zeros_like(Z_rn)
        Z_btemp_gw = np.zeros_like(Z_rn)
        Z_bkw = np.zeros_like(Z_rn)
        Z_bkw_b = np.zeros_like(Z_rn)

        learned_T_mb = []
        learned_w_glob = []
        learned_w_bk = []

        for tr, te in gkf:
            # 1. Global weights w_m
            wg, _ = fit_member_blend([S[tr] for S in S_list], y[tr], fit_b=False)
            Z_glob_w[te] = norm_lp(sum(wg[j] * S_list[j][te] for j in range(n_m)))
            learned_w_glob.append(wg.tolist())

            # 2. Per-bucket scalar temperature T_{m,b} per member, then equal or global-weighted blend
            T_mb = np.ones((n_m, 3), dtype=np.float64)
            S_scaled_tr = [np.zeros_like(S[tr]) for S in S_list]
            S_scaled_te = [np.zeros_like(S[te]) for S in S_list]
            for bi in range(3):
                mtr_loc = np.flatnonzero(bk[tr] == bi)
                mte_loc = np.flatnonzero(bk[te] == bi)
                for j in range(n_m):
                    if len(mtr_loc) > 0:
                        T_j, _ = fit_temp_bias(S_list[j][tr[mtr_loc]], y[tr[mtr_loc]], reg_T=0.002, fit_b=False)
                    else:
                        T_j = 1.0
                    T_mb[j, bi] = T_j
                    S_scaled_tr[j][mtr_loc] = norm_lp(S_list[j][tr[mtr_loc]] / T_j)
                    if len(mte_loc) > 0:
                        S_scaled_te[j][mte_loc] = norm_lp(S_list[j][te[mte_loc]] / T_j)
            learned_T_mb.append(T_mb.tolist())

            Z_btemp_eq[te] = norm_lp(sum(S_scaled_te) / n_m)
            wg_cal, _ = fit_member_blend(S_scaled_tr, y[tr], fit_b=False)
            Z_btemp_gw[te] = norm_lp(sum(wg_cal[j] * S_scaled_te[j] for j in range(n_m)))

            # 3. Direct per-bucket member weights w_{m,b} (and with per-bucket class bias b_b)
            wbk_fold = []
            for bi in range(3):
                m_tr = tr[bk[tr] == bi]
                m_te = te[bk[te] == bi]
                if len(m_tr) == 0 or len(m_te) == 0:
                    wbk_fold.append([1.0 / n_m] * n_m)
                    if len(m_te) > 0:
                        Z_bkw[m_te] = Z_eq[m_te]
                        Z_bkw_b[m_te] = Z_eq[m_te]
                    continue
                wb, _ = fit_member_blend([S[m_tr] for S in S_list], y[m_tr], init_w=wg, reg_w=0.01, fit_b=False)
                Z_bkw[m_te] = norm_lp(sum(wb[j] * S_list[j][m_te] for j in range(n_m)))
                wb2, bb2 = fit_member_blend(
                    [S[m_tr] for S in S_list], y[m_tr], init_w=wg, reg_w=0.01,
                    reg_b=0.01 * (len(tr) / max(len(m_tr), 1)), fit_b=True
                )
                Z_bkw_b[m_te] = norm_lp(sum(wb2[j] * S_list[j][m_te] for j in range(n_m)) + bb2[None, :])
                wbk_fold.append(wb.tolist())
            learned_w_bk.append(wbk_fold)

        print(f"\n-- Length-bucket T_b scaling before blending {blend_members}")
        ref_rn_pred = Z_rn.argmax(1)
        ref_gw_pred = Z_glob_w.argmax(1)
        blend_res = {"members": blend_members}
        for tag, Z in [
            ("readers+native_0.6_0.4", Z_rn),
            ("equal_RNA", Z_eq),
            ("global_weighted_RNA", Z_glob_w),
            ("bucket_Tb_then_equal", Z_btemp_eq),
            ("bucket_Tb_then_global_w", Z_btemp_gw),
            ("bucket_weighted_RNA", Z_bkw),
            ("bucket_weighted_RNA+b", Z_bkw_b),
        ]:
            pred = Z.argmax(1)
            ci_rn = prompt_bootstrap_ci(y, groups, ref_rn_pred, pred, n_boot=1000, seed=210)
            ci_gw = prompt_bootstrap_ci(y, groups, ref_gw_pred, pred, n_boot=1000, seed=211)
            bb = bucket_baccs(y, pred, bk)
            nll = nll_score(Z, y)
            blend_res[tag] = {
                "ba": bacc(y, pred),
                "nll": nll,
                "buckets": bb,
                "ci_vs_rn": ci_rn,
                "ci_vs_global_w": ci_gw,
            }
            print(
                f"  {tag:24s}: BA={bacc(y, pred):.4f} (vs r+n {fmt_ci(ci_rn)} | vs glob_w {fmt_ci(ci_gw)}) "
                f"NLL={nll:.4f} | <60w={bb['<60w']:.4f} 60-160w={bb['60-160w']:.4f} >160w={bb['>160w']:.4f}"
            )
        mean_T_mb = np.mean(learned_T_mb, axis=0)
        mean_w_glob = np.mean(learned_w_glob, axis=0)
        mean_w_bk = np.mean(learned_w_bk, axis=0)
        blend_res["mean_T_member_x_bucket"] = {m: mean_T_mb[j].tolist() for j, m in enumerate(blend_members)}
        blend_res["mean_w_global"] = {m: float(mean_w_glob[j]) for j, m in enumerate(blend_members)}
        blend_res["mean_w_bucket"] = {
            BUCKET_NAMES[bi]: {m: float(mean_w_bk[bi, j]) for j, m in enumerate(blend_members)}
            for bi in range(3)
        }
        print("  Mean T_{member, bucket}:", {k: [round(x, 3) for x in v] for k, v in blend_res["mean_T_member_x_bucket"].items()})
        print("  Mean w_global:", {k: round(v, 3) for k, v in blend_res["mean_w_global"].items()})
        print("  Mean w_bucket:", {bk_n: {m: round(val, 3) for m, val in d.items()} for bk_n, d in blend_res["mean_w_bucket"].items()})
        out["blend"] = blend_res

    return out


# ---------------------------------------------------------------------------
# Test 3A: GPT-Error Reachability Upper Bound
# ---------------------------------------------------------------------------
def run_test3a(y: np.ndarray, bk: np.ndarray, M: dict[str, np.ndarray]) -> dict:
    print("\n" + "=" * 72)
    print("TEST 3A: GPT-Error Reachability Upper Bound (findings-gpt.md s3)")
    print("=" * 72)
    gpt_ids = np.array([L2I[c] for c in GPT_CLASSES])
    gpt4_ids = np.array([L2I[c] for c in GPT_CLASSES if c != "gpt-6-astra"])
    out: dict = {}

    for name in ("stack_oof", "readers+native"):
        if name not in M:
            continue
        S = M[name]
        pred = S.argmax(1)
        base_ba = bacc(y, pred)
        srt = np.sort(S, axis=1)
        margin = srt[:, -1] - srt[:, -2]
        true_lp = S[np.arange(len(y)), y]
        true_rank = (S > true_lp[:, None]).sum(1)  # 0=top1, 1=2nd, >=2=3rd+

        err_gpt = (pred != y) & np.isin(y, gpt_ids)
        pred_is_gpt = np.isin(pred, gpt_ids)

        def slice_stats(mask: np.ndarray) -> dict:
            fixed_pred = np.where(mask, y, pred)
            ceil_ba = bacc(y, fixed_pred)
            return {
                "count": int(mask.sum()),
                "share_of_gpt_err": float(mask.sum() / max(int(err_gpt.sum()), 1)),
                "ba_gain": float(ceil_ba - base_ba),
                "ceiling_ba": float(ceil_ba),
            }

        part3_reach = err_gpt & pred_is_gpt & (margin < 0.2) & (true_rank == 1)
        rem_unreach = err_gpt & ~part3_reach

        grid_slices = {}
        print(f"\n-- Base: {name} (BA={base_ba:.4f}, total GPT errors={int(err_gpt.sum())}, all-GPT ceiling={slice_stats(err_gpt)['ceiling_ba']:.4f}, +{slice_stats(err_gpt)['ba_gain']:.4f})")
        print(f"   Already reachable by 0.744 Part 3 (pred=GPT, gap<0.2, rank=2nd): n={int(part3_reach.sum())}, max gain={slice_stats(part3_reach)['ba_gain']:+.4f}")
        print(f"   Remaining unreachable by 0.744 Part 3:                           n={int(rem_unreach.sum())}, max gain={slice_stats(rem_unreach)['ba_gain']:+.4f}")

        print("   pred_lab | margin | rank | count | share | +ba_gain | ceiling_ba")
        for pl_name, pl_m in [("GPT", pred_is_gpt), ("non-GPT", ~pred_is_gpt)]:
            for mg_name, mg_m in [("<0.2", margin < 0.2), (">=0.2", margin >= 0.2)]:
                for rk_name, rk_m in [("2nd", true_rank == 1), ("3rd+", true_rank >= 2)]:
                    m = err_gpt & pl_m & mg_m & rk_m
                    st = slice_stats(m)
                    key = f"{pl_name}|{mg_name}|{rk_name}"
                    grid_slices[key] = st
                    print(
                        f"   {pl_name:8s} | {mg_name:6s} | {rk_name:4s} | {st['count']:5d} | "
                        f"{st['share_of_gpt_err']:5.1%} | {st['ba_gain']:+8.4f} | {st['ceiling_ba']:.4f}"
                    )

        len_slices = {}
        print("   length   | pred_lab | margin | count | +ba_gain | ceiling_ba")
        for bi, bname in enumerate(BUCKET_NAMES):
            for pl_name, pl_m in [("GPT", pred_is_gpt), ("non-GPT", ~pred_is_gpt)]:
                for mg_name, mg_m in [("<0.2", margin < 0.2), (">=0.2", margin >= 0.2)]:
                    m = err_gpt & (bk == bi) & pl_m & mg_m
                    st = slice_stats(m)
                    len_slices[f"{bname}|{pl_name}|{mg_name}"] = st
                    print(
                        f"   {bname:8s} | {pl_name:8s} | {mg_name:6s} | {st['count']:5d} | "
                        f"{st['ba_gain']:+8.4f} | {st['ceiling_ba']:.4f}"
                    )

        per_cls = {}
        for cls in GPT_CLASSES:
            ci_idx = L2I[cls]
            m_all = err_gpt & (y == ci_idx)
            m_reach = part3_reach & (y == ci_idx)
            m_rem = rem_unreach & (y == ci_idx)
            per_cls[cls] = {
                "errors": int(m_all.sum()),
                "recall": float(np.mean(pred[y == ci_idx] == ci_idx)),
                "part3_reach_count": int(m_reach.sum()),
                "remaining_count": int(m_rem.sum()),
                "remaining_ba_gain": slice_stats(m_rem)["ba_gain"],
            }

        # Also check CLM-style GPT-4 gate vs all-5 GPT
        clm_gpt4_reach = err_gpt & np.isin(pred, gpt4_ids) & np.isin(y, gpt4_ids)
        out[name] = {
            "base_ba": float(base_ba),
            "all_gpt_errors": slice_stats(err_gpt),
            "part3_reachable": slice_stats(part3_reach),
            "part3_remaining_unreachable": slice_stats(rem_unreach),
            "clm_gpt4_pred_and_true": slice_stats(clm_gpt4_reach),
            "slices_pred_margin_rank": grid_slices,
            "slices_length_pred_margin": len_slices,
            "per_gpt_class": per_cls,
        }
    return out


# ---------------------------------------------------------------------------
# Test 3B: Length-Rhythm & Length-Invariant Stylometry Upgrade vs pngy_residual
# ---------------------------------------------------------------------------
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
HYPHEN_COMPOUND_RE = re.compile(r"\b[A-Za-z]+-[A-Za-z]+(?:-[A-Za-z]+)*\b")
OXFORD_RE = re.compile(r",\s+(?:and|or|nor)\b", re.I)
CONTRACT_RE = re.compile(r"\b[A-Za-z]+['’](?:t|s|re|ve|ll|d|m)\b", re.I)
DIGIT_TOK_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
SINGLE_DIGIT_RE = re.compile(r"\b[0-9]\b")

SPELLED_NUMS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty",
    "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion",
}
CONTRAST_WORDS = {
    "however", "although", "though", "whereas", "nevertheless", "nonetheless",
    "yet", "instead", "rather", "despite", "while", "but",
}
HEDGE_WORDS = {
    "perhaps", "might", "may", "could", "likely", "probably", "possibly",
    "somewhat", "generally", "typically", "often", "tend", "appears", "seems",
}
ADDITIVE_WORDS = {"moreover", "furthermore", "additionally", "also", "besides", "indeed"}
CAUSAL_WORDS = {"therefore", "thus", "hence", "consequently", "because", "since"}
FIRST_PERSON = {"i", "we", "my", "our", "me", "us"}
SUMMARY_STARTS = (
    "overall", "in summary", "in conclusion", "ultimately", "finally",
    "thus", "all in all", "altogether", "to summarize", "to conclude",
)


def _mattr(lower_tokens: list[str], win: int) -> float:
    n = len(lower_tokens)
    if n == 0:
        return 0.0
    if n <= win:
        return float(len(set(lower_tokens)) / n)
    cnt: Counter[str] = Counter(lower_tokens[:win])
    distinct = len(cnt)
    total = distinct
    for i in range(win, n):
        out_w = lower_tokens[i - win]
        in_w = lower_tokens[i]
        cnt[out_w] -= 1
        if cnt[out_w] == 0:
            del cnt[out_w]
            distinct -= 1
        if cnt[in_w] == 0:
            distinct += 1
        cnt[in_w] += 1
        total += distinct
    return float(total / ((n - win + 1) * win))


STYLES_45_NAMES = [
    "log1p_words", "log1p_chars", "chars_per_word", "word_len_mean", "word_len_std", "long_word_rate",
    "log1p_sents", "sent_len_mean", "sent_len_std", "sent_len_burstiness", "sent_len_cv",
    "sent_len_q25", "sent_len_q75", "open_vs_final_ratio", "open_vs_mean_ratio", "final_vs_mean_ratio",
    "log1p_lines", "newline_rate", "short_sent_rate",
    "hyphen_compound_rate", "oxford_per_comma", "oxford_per_sent", "comma_per_word",
    "semicolon_per_word", "colon_per_word", "parens_per_word", "contraction_rate",
    "emdash_per_word", "spaced_emdash_rate", "curly_quote_rate", "question_per_sent", "exclam_per_sent",
    "mattr_25", "mattr_50", "raw_ttr", "hapax_tok_rate",
    "digit_tok_rate", "spelled_num_rate", "digit_vs_spelled_ratio", "small_digit_rate",
    "contrast_rate", "hedge_rate", "additive_rate", "causal_rate", "summary_opener_flag", "first_person_rate",
]


def stylometry45_features(texts) -> np.ndarray:
    rows = []
    for raw in texts:
        text = raw if isinstance(raw, str) else str(raw)
        tokens = PNGY_WORDS_RE.findall(text)
        n_words = len(tokens)
        n_w = max(1, n_words)
        n_chars = len(text)
        lower = [t.lower() for t in tokens]
        w_lens = np.array([len(t) for t in tokens], dtype=np.float64) if tokens else np.zeros(1, dtype=np.float64)

        # Sentences
        sents = [s.strip() for s in SENT_SPLIT_RE.split(text.strip()) if s.strip()]
        if not sents:
            sents = [text] if text.strip() else []
        n_sents = max(1, len(sents))
        s_lens = np.array([len(PNGY_WORDS_RE.findall(s)) for s in sents], dtype=np.float64) if sents else np.zeros(1)
        s_mu = float(s_lens.mean())
        s_sd = float(s_lens.std())
        burst = (s_sd - s_mu) / (s_sd + s_mu + 1e-6)
        s_cv = s_sd / (s_mu + 1e-6)
        s_q25, s_q75 = np.percentile(s_lens, [25, 75])
        s_open = float(s_lens[0])
        s_final = float(s_lens[-1])
        open_vs_final = np.log((s_open + 1.0) / (s_final + 1.0))
        open_vs_mean = (s_open + 1.0) / (s_mu + 1.0)
        final_vs_mean = (s_final + 1.0) / (s_mu + 1.0)

        lines = [ln for ln in text.splitlines() if ln.strip()]
        n_commas = text.count(",")
        n_ox = len(OXFORD_RE.findall(text))
        n_dig = len(DIGIT_TOK_RE.findall(text))
        n_spell = sum(1 for w in lower if w in SPELLED_NUMS)

        tok_counts = Counter(lower)
        n_hapax = sum(1 for c in tok_counts.values() if c == 1)

        final_lower = sents[-1].lower().lstrip(" \"'“‘(") if sents else ""
        sum_flag = 1.0 if any(final_lower.startswith(p) for p in SUMMARY_STARTS) else 0.0

        row = [
            np.log1p(n_words),
            np.log1p(n_chars),
            n_chars / n_w,
            float(w_lens.mean()),
            float(w_lens.std()),
            sum(1 for t in tokens if len(t) >= 7) / n_w,
            np.log1p(len(sents)),
            s_mu,
            s_sd,
            burst,
            s_cv,
            float(s_q25),
            float(s_q75),
            float(open_vs_final),
            float(open_vs_mean),
            float(final_vs_mean),
            np.log1p(len(lines)),
            text.count("\n") / n_w,
            float(np.mean(s_lens <= 6)),
            len(HYPHEN_COMPOUND_RE.findall(text)) / n_w,
            n_ox / max(1, n_commas),
            n_ox / n_sents,
            n_commas / n_w,
            text.count(";") / n_w,
            text.count(":") / n_w,
            (text.count("(") + text.count(")")) / n_w,
            len(CONTRACT_RE.findall(text)) / n_w,
            (text.count("—") + text.count("–")) / n_w,
            text.count(" — ") / n_w,
            sum(text.count(c) for c in "’‘“”") / n_w,
            text.count("?") / n_sents,
            text.count("!") / n_sents,
            _mattr(lower, 25),
            _mattr(lower, 50),
            len(tok_counts) / n_w,
            n_hapax / n_w,
            n_dig / n_w,
            n_spell / n_w,
            (n_dig + 0.5) / (n_dig + n_spell + 1.0),
            len(SINGLE_DIGIT_RE.findall(text)) / n_w,
            sum(1 for w in lower if w in CONTRAST_WORDS) / n_w,
            sum(1 for w in lower if w in HEDGE_WORDS) / n_w,
            sum(1 for w in lower if w in ADDITIVE_WORDS) / n_w,
            sum(1 for w in lower if w in CAUSAL_WORDS) / n_w,
            sum_flag,
            sum(1 for w in lower if w in FIRST_PERSON) / n_w,
        ]
        rows.append(row)
    X = np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    assert X.shape[1] == len(STYLES_45_NAMES), (X.shape, len(STYLES_45_NAMES))
    assert np.isfinite(X).all()
    return X


def run_test3b(
    train: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    bk: np.ndarray,
    M: dict[str, np.ndarray],
) -> tuple[dict, np.ndarray]:
    print("\n" + "=" * 72)
    print("TEST 3B: Length-Rhythm & Length-Invariant Stylometry Upgrade vs pngy_residual")
    print("=" * 72)
    texts = train["text"].tolist()
    model_strs = train["model"].to_numpy()
    t0 = time.time()
    X_stock = pngy_features(texts)
    X_stylo = stylometry45_features(texts)
    X_logw = np.log1p(train["text"].str.split().str.len().to_numpy(dtype=np.float64))[:, None]
    X_comb = np.hstack([X_stock, X_stylo])
    print(f"Extracted features in {time.time() - t0:.2f}s: logw={X_logw.shape}, stock={X_stock.shape}, stylo={X_stylo.shape}, comb={X_comb.shape}")

    gkf = list(GroupKFold(n_splits=5).split(X_stylo, y, groups))

    # Standalone 18-class CV accuracy of each feature set
    standalone = {}
    print("\n-- Standalone 18-class LR (C=0.1, balanced) in prompt-grouped 5-fold CV")
    for fname, Xf in [("log1p_words", X_logw), ("stock_pngy52", X_stock), ("stylo46", X_stylo), ("stock+stylo", X_comb)]:
        pred = np.zeros(len(y), dtype=np.int64)
        for tr, te in gkf:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=166),
            )
            clf.fit(Xf[tr], y[tr])
            pred[te] = clf.predict(Xf[te])
        ba = bacc(y, pred)
        standalone[fname] = {"ba": ba, "buckets": bucket_baccs(y, pred, bk)}
        print(f"  {fname:16s}: BA={ba:.4f} | <60w={standalone[fname]['buckets']['<60w']:.4f} 60-160w={standalone[fname]['buckets']['60-160w']:.4f} >160w={standalone[fname]['buckets']['>160w']:.4f}")

    residual_eval = {}
    for bname in ("readers+native", "stack_oof"):
        if bname not in M:
            continue
        base = M[bname]
        base_pred = base.argmax(1)
        configs = [
            ("base", None, 0.0, 0.0),
            ("log1p_words_s10", X_logw, 0.03, 0.10),
            ("stock_pngy_s10", X_stock, 0.03, 0.10),
            ("stylo46_s10", X_stylo, 0.03, 0.10),
            ("stylo46_C05_s20", X_stylo, 0.05, 0.20),
            ("stock+stylo_s10", X_comb, 0.03, 0.10),
            ("stock+stylo_C05_s20", X_comb, 0.05, 0.20),
        ]
        preds_map = {}
        print(f"\n-- Residual CV upgrade on {bname} (base BA={bacc(y, base_pred):.4f})")
        for cname, Xf, C_val, str_val in configs:
            if Xf is None:
                pred = base_pred
            else:
                lp = cv_residual(base, Xf, model_strs, groups, C=C_val, strength=str_val)
                pred = lp.argmax(1)
            preds_map[cname] = pred

        stock_pred = preds_map["stock_pngy_s10"]
        res_b = {}
        for cname, _, _, _ in configs:
            pred = preds_map[cname]
            ci_base = prompt_bootstrap_ci(y, groups, base_pred, pred, n_boot=1000, seed=301)
            ci_stock = prompt_bootstrap_ci(y, groups, stock_pred, pred, n_boot=1000, seed=302)
            bb = bucket_baccs(y, pred, bk)
            fam_rec = {
                f: float(np.mean([np.mean(pred[y == i] == i) for i in np.flatnonzero(FAMILIES == f)]))
                for f in ("claude", "gpt", "gemini", "glm")
            }
            res_b[cname] = {
                "ba": bacc(y, pred),
                "buckets": bb,
                "family_macro_recall": fam_rec,
                "ci_vs_base": ci_base,
                "ci_vs_stock_pngy": ci_stock,
            }
            print(
                f"  {cname:22s}: BA={bacc(y, pred):.4f} (vs base {fmt_ci(ci_base)} | vs stock {fmt_ci(ci_stock)}) | "
                f"<60w={bb['<60w']:.4f} 60-160w={bb['60-160w']:.4f} >160w={bb['>160w']:.4f}"
            )
        residual_eval[bname] = res_b

    return {"feature_count": int(X_stylo.shape[1]), "standalone": standalone, "residual": residual_eval}, X_stock


# ---------------------------------------------------------------------------
# Test 4A: links.py Prompt-Fragment Rejoining
# ---------------------------------------------------------------------------
def capped_agglo(similarity: np.ndarray, cap: int = 18, thr: float = 0.02) -> np.ndarray:
    """Average-link clustering from 0.744 prompt_groups.py."""
    count = len(similarity)
    rows = np.arange(count)
    labels = rows.copy()
    if count <= 1 or cap < 2:
        return labels

    scores = similarity.astype(np.float32, copy=True)
    np.fill_diagonal(scores, -np.inf)
    sizes = np.ones(count, dtype=np.int32)
    active = np.ones(count, dtype=bool)
    best_neighbor = scores.argmax(axis=1)
    best_score = scores[rows, best_neighbor].copy()

    while True:
        left = int(best_score.argmax())
        if not np.isfinite(best_score[left]) or best_score[left] < thr:
            break
        right = int(best_neighbor[left])
        merged_size = sizes[left] + sizes[right]
        scores[left] = (sizes[left] * scores[left] + sizes[right] * scores[right]) / merged_size
        scores[:, left] = scores[left]
        scores[left, left] = -np.inf
        scores[right, :] = -np.inf
        scores[:, right] = -np.inf
        active[right] = False
        best_score[right] = -np.inf
        sizes[left] = merged_size
        labels[labels == right] = left

        needs_search = (best_neighbor == left) | (best_neighbor == right) | (rows == left)
        for row in np.flatnonzero(active & needs_search):
            eligible = np.where(sizes[row] + sizes <= cap, scores[row], -np.inf)
            best_neighbor[row] = eligible.argmax()
            best_score[row] = eligible[best_neighbor[row]]

        candidate = scores[:, left]
        preferred = (candidate > best_score) | ((candidate == best_score) & (left < best_neighbor))
        improves = active & (sizes + merged_size <= cap) & np.isfinite(candidate) & preferred
        best_neighbor[improves] = left
        best_score[improves] = candidate[improves]
    return labels


def links_word_view(texts):
    try:
        return TfidfVectorizer(
            sublinear_tf=True, stop_words="english", min_df=1, max_df=1.0, dtype=np.float32
        ).fit_transform(texts)
    except ValueError:
        return TfidfVectorizer(
            sublinear_tf=True, stop_words=None, min_df=1, max_df=1.0, dtype=np.float32
        ).fit_transform(texts)


def links_support(texts, embedding: np.ndarray, groups: np.ndarray, words=None):
    from scipy.sparse import csr_matrix

    n = len(texts)
    if words is None:
        words = links_word_view(texts)
    labels, g, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    g = g.reshape(-1)
    if sizes.max() > 18 or words.shape[0] != n:
        raise ValueError("Check existing groups and word matrix")
    count = len(labels)
    weights = (1 / sizes[g]).astype(np.float32)
    membership = csr_matrix((weights, (g, np.arange(n))), shape=(count, n))
    lexical = membership @ words
    emb = embedding.astype(np.float32, copy=True)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    semantic = membership @ emb
    lexical_norm = np.asarray(lexical.multiply(lexical).sum(axis=1)).ravel()
    sem_norm = np.einsum("ij,ij->i", semantic, semantic)
    inner = (sizes * lexical_norm - 1) / np.maximum(sizes - 1, 1)
    coherence = (sizes * sem_norm - 1) / np.maximum(sizes - 1, 1)

    best = np.full(count, -1, dtype=int)
    level = np.zeros(count)
    subset = np.flatnonzero(sizes < 18)
    xt = lexical.T.tocsr()
    for start in range(0, len(subset), 96):
        rows = subset[start : start + 96]
        table = (lexical[rows] @ xt).toarray()
        table[sizes[rows, None] + sizes[None, :] > 18] = 0
        table[np.arange(len(rows)), rows] = 0
        nearest = np.argmax(table, axis=1)
        level[rows] = table[np.arange(len(rows)), nearest]
        best[rows] = nearest
    left = np.flatnonzero((level > 1e-6) & (best > np.arange(count)))
    left = left[best[best[left]] == left]
    right = best[left]
    score = np.einsum("ij,ij->i", semantic[left], semantic[right])
    return g, dict(
        left=left,
        right=right,
        n=sizes[left],
        m=sizes[right],
        lex=level[left],
        sem=score,
        lex_ref=np.maximum(inner[left], inner[right]),
        sem_ref=np.maximum(coherence[left], coherence[right]),
    )


def links_combine(g, edges, lexical=0.15, semantic=0.60, fraction=0.50, gap=0.15):
    cross = edges["lex"]
    use = (
        (cross >= lexical)
        & (edges["sem"] >= semantic)
        & (cross >= fraction * edges["lex_ref"])
        & (edges["sem"] >= edges["sem_ref"] - gap)
    )
    left, right = edges["left"][use], edges["right"][use]
    if not len(left):
        return g.copy()
    remap = np.arange(int(g.max()) + 1)
    remap[right] = left
    result = np.unique(remap[g], return_inverse=True)[1].reshape(-1)
    if len(np.unique(result)) != len(np.unique(g)) - len(left) or np.bincount(result).max() > 18:
        raise ValueError("Unexpected merge result")
    return result


def links_restore(texts, embedding, groups, semantic=0.60):
    return links_combine(*links_support(texts, embedding, groups), lexical=0.105, semantic=semantic, fraction=0.40, gap=0.20)


def build_svd_embeddings(texts: list[str], n_comp: int = 256) -> np.ndarray:
    min_df = 2 if len(texts) >= 200 else 1
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=min_df, max_features=30000
        )
        X = vec.fit_transform(texts)
    except ValueError:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=30000)
        X = vec.fit_transform(texts)
    d = max(2, min(n_comp, X.shape[0] - 1, X.shape[1] - 1))
    E = TruncatedSVD(n_components=d, random_state=0).fit_transform(X).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    return E


def cluster_metrics(true_prompts: np.ndarray, pred_labels: np.ndarray) -> dict:
    _, g_inv, sizes = np.unique(pred_labels, return_inverse=True, return_counts=True)
    row_sizes = sizes[g_inv]
    match = contingency_matrix(true_prompts, pred_labels)
    purity = float(match.max(axis=0).sum() / len(pred_labels))

    def _pairs(x):
        return int(np.sum(x * (x - 1) // 2))

    correct_pairs = _pairs(match)
    true_pairs = _pairs(match.sum(axis=1))
    pred_pairs = _pairs(match.sum(axis=0))
    return {
        "n_clusters": int(len(sizes)),
        "purity": purity,
        "pair_recall": float(correct_pairs / max(true_pairs, 1)),
        "pair_precision": float(correct_pairs / max(pred_pairs, 1)),
        "wrong_pairs": int(pred_pairs - correct_pairs),
        "missing_pairs": int(true_pairs - correct_pairs),
        "share_singleton": float(np.mean(row_sizes == 1)),
        "share_2_5": float(np.mean((row_sizes >= 2) & (row_sizes <= 5))),
        "share_6_9": float(np.mean((row_sizes >= 6) & (row_sizes <= 9))),
        "share_10_18": float(np.mean((row_sizes >= 10) & (row_sizes <= 18))),
        "mean_size": float(sizes.mean()),
        "median_size": float(np.median(sizes)),
        "max_size": int(sizes.max()),
    }


def run_test4a(train: pd.DataFrame, groups: np.ndarray, E_svd: np.ndarray) -> dict:
    print("\n" + "=" * 72)
    print("TEST 4A: links.py Prompt-Fragment Rejoining (CPU Proxy E_svd + TF-IDF)")
    print("=" * 72)
    texts = train["text"].to_numpy()
    prompt_rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(744)

    regimes = [
        ("sparse_2_3", [2, 3], 30),
        ("medium_6", [6], 30),
        ("full_train", None, 1),
    ]
    configs = [
        ("thr0.50_restore_sem0.60", 0.50, 0.60),
        ("thr0.50_combine_sem0.35", 0.50, 0.35),
        ("thr0.35_restore_sem0.60", 0.35, 0.60),
    ]

    out: dict = {}
    for rname, k_choices, n_draws in regimes:
        draws_idx = []
        if k_choices is None:
            draws_idx.append(np.arange(len(train)))
        else:
            for _ in range(n_draws):
                sel = [rng.choice(r, size=min(int(rng.choice(k_choices)), len(r)), replace=False) for r in prompt_rows]
                draws_idx.append(np.sort(np.concatenate(sel)))

        r_res = {}
        print(f"\n-- Regime {rname} ({len(draws_idx)} draw(s), ~{len(draws_idx[0])} rows)")
        for cname, thr, sem_thr in configs:
            init_stats, post_stats, joins_list = [], [], []
            for idx in draws_idx:
                emb = E_svd[idx]
                init_g = capped_agglo(emb @ emb.T, cap=18, thr=thr)
                post_g = links_restore(texts[idx].tolist(), emb, init_g, semantic=sem_thr)
                init_stats.append(cluster_metrics(groups[idx], init_g))
                post_stats.append(cluster_metrics(groups[idx], post_g))
                joins_list.append(len(np.unique(init_g)) - len(np.unique(post_g)))

            def _avg(lst):
                return {k: float(np.mean([d[k] for d in lst])) for k in lst[0]}

            ai, ap = _avg(init_stats), _avg(post_stats)
            r_res[cname] = {"initial": ai, "restored": ap, "mean_joins": float(np.mean(joins_list))}
            print(
                f"  {cname:24s}: joins={np.mean(joins_list):5.1f} | "
                f"purity {ai['purity']:.3f}->{ap['purity']:.3f} | "
                f"pair_rec {ai['pair_recall']:.3f}->{ap['pair_recall']:.3f} | "
                f"pair_prec {ai['pair_precision']:.3f}->{ap['pair_precision']:.3f} | "
                f"sizes[1/2-5/6-9/10-18]=[{ap['share_singleton']:.2f}/{ap['share_2_5']:.2f}/{ap['share_6_9']:.2f}/{ap['share_10_18']:.2f}] max={ap['max_size']:.1f}"
            )
        out[rname] = r_res
    return out


# ---------------------------------------------------------------------------
# Test 4B: gauss.py em_marginals / T Bug Replay
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _dp_levels(n_classes: int):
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
def _dp_edges(n_classes: int, k: int):
    levels, bits, slot = _dp_levels(n_classes)
    child = levels[k]
    used = (child[:, None] & bits) != 0
    labels = np.nonzero(used)[1].reshape(-1, k).astype(np.int32)
    parents = slot[child[:, None] ^ bits[labels]]
    return parents, labels


def distinct_marginals(unary: np.ndarray, terminal=None) -> np.ndarray:
    scores = np.asarray(unary, dtype=np.float64)
    n, classes = scores.shape
    log_weight = np.zeros(1)
    trace = []
    for row in range(n):
        parents, labels = _dp_edges(classes, row + 1)
        incoming = log_weight[parents] + scores[row, labels]
        peak = incoming.max(axis=1)
        mass = np.exp(incoming - peak[:, None])
        total = mass.sum(axis=1)
        log_weight = peak + np.log(total)
        trace.append((parents, labels, mass / total[:, None]))
    if terminal is not None:
        log_weight += terminal(labels)
    posterior = np.exp(log_weight - log_weight.max())
    posterior /= posterior.sum()
    result = np.empty_like(scores)
    for row in range(n - 1, -1, -1):
        parents, labels, transition = trace.pop()
        flow = (posterior[:, None] * transition).ravel()
        result[row] = np.bincount(labels.ravel(), weights=flow, minlength=classes)
        posterior = np.bincount(parents.ravel(), weights=flow)
    return result


def gaussian_log_marginals(U: np.ndarray, centers: np.ndarray, lam: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    u = np.asarray(U, dtype=np.float64)
    m = np.asarray(centers, dtype=np.float64)
    gamma = lam / (1.0 + len(u) * lam)
    linear = m @ (gamma * u.sum(axis=0))
    unary = (u @ m.T - 0.5 * (m * m).sum(axis=1) - linear) / temperature
    gram = (m * gamma) @ m.T

    def shared_score(used):
        if len(u) == len(m):
            return 0.0
        bonus = np.zeros(len(used))
        for cls in used.T:
            bonus += gram[cls[:, None], used].sum(axis=1)
        return 0.5 * bonus / temperature

    return np.log(np.maximum(distinct_marginals(unary, shared_score), 1e-300))


def gauss_fit(X: np.ndarray, y: np.ndarray, prompts: np.ndarray, d_max: int = 128) -> dict:
    from sklearn.covariance import ledoit_wolf_shrinkage

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    N, D = X.shape
    pu, pinv = np.unique(np.asarray(prompts), return_inverse=True)
    G = len(pu)
    mx = X.mean(0)
    sx = X.std(0)
    sx = np.where(sx > 1e-8, sx, 1.0)
    Xs = (X - mx) / sx

    Pm = np.zeros((G, D))
    np.add.at(Pm, pinv, Xs)
    Pm /= np.bincount(pinv)[:, None]
    R = Xs - Pm[pinv]
    d = int(max(1, min(d_max, N - G - 1, D)))
    if N < D:
        w, U = np.linalg.eigh(R @ R.T)
        o = np.argsort(w)[::-1][:d]
        w, U = np.clip(w[o], 1e-12, None), U[:, o]
        V = (R.T @ U) / np.sqrt(w)
    else:
        _, _, Vt = np.linalg.svd(R, full_matrices=False)
        V = Vt[:d].T
    Z = Xs @ V
    d = Z.shape[1]

    # Two-way decomposition
    P = np.zeros((G, d))
    cnt_p = np.bincount(pinv, minlength=G).astype(float)
    cls = np.unique(y)
    mu = np.zeros((K, d))
    for _ in range(4):
        R_z = Z - P[pinv]
        for c in cls:
            mu[c] = R_z[y == c].mean(0)
        R_z = Z - mu[y]
        P = np.zeros_like(P)
        np.add.at(P, pinv, R_z)
        P /= cnt_p[:, None]

    E = Z - mu[y] - P[pinv]
    dof = max(N - G - len(cls) + 1, 1)
    Se_raw = E.T @ E / dof
    ae = float(ledoit_wolf_shrinkage(E, assume_centered=True))
    Se = (1 - ae) * Se_raw + ae * (np.trace(Se_raw) / d) * np.eye(d)
    try:
        L_ch = np.linalg.cholesky(Se)
    except np.linalg.LinAlgError:
        L_ch = np.linalg.cholesky(Se + 1e-6 * np.eye(d))

    Pc = P - P.mean(0)
    Sp_raw = Pc.T @ Pc / max(G - 1, 1) - np.mean(1.0 / cnt_p) * Se_raw
    ap = float(ledoit_wolf_shrinkage(Pc, assume_centered=True))
    tr = max(np.trace(Sp_raw), 1e-8 * np.trace(Se))
    Sp = (1 - ap) * Sp_raw + ap * (tr / d) * np.eye(d)
    Li = np.linalg.inv(L_ch)
    M_mat = 0.5 * (Li @ Sp @ Li.T + (Li @ Sp @ Li.T).T)
    lam, Q = np.linalg.eigh(M_mat)
    lam = np.clip(lam, 1e-4, None)
    A = Q.T @ Li
    W = V @ A.T
    return {"mx": mx, "sx": sx, "W": W, "m": mu @ A.T, "lam": lam}


def gauss_transform(X: np.ndarray, prm: dict) -> np.ndarray:
    return ((np.asarray(X, dtype=np.float64) - prm["mx"]) / prm["sx"]) @ prm["W"]


def em_marginals(
    U: np.ndarray,
    m: np.ndarray,
    lam: np.ndarray,
    T: float = 3.0,
    iters: int = 5,
    repel: bool = True,
    scale_repel: bool = False,
) -> np.ndarray:
    n = len(U)
    v = lam / (1.0 + (n - 1) * lam)
    R0 = U[:, None, :] - m[None]
    L = (-0.5 * (R0 ** 2 / (1.0 + lam)).sum(-1)) / T
    q = np.exp(norm_lp(L))
    for _ in range(iters):
        s = U - q @ m
        S = s.sum(0)
        Pm = (S[None] - s) * v
        R = U[:, None, :] - Pm[:, None, :] - m[None]
        L = -0.5 * (R ** 2 / (1.0 + v)).sum(-1) / T
        if repel:
            lo = np.log(np.clip(1.0 - q, 1e-6, None))
            rep_term = lo.sum(0)[None] - lo
            L = L + (rep_term / T if scale_repel else rep_term)
        q = np.exp(norm_lp(L))
    return norm_lp(L)


def gauss_group_scores(
    U: np.ndarray,
    group_ids: np.ndarray,
    prm: dict,
    mode: str,
    T: float = 3.0,
    mix_from: int = 10,
) -> np.ndarray:
    """mode in {'buggy_em', 'fixed_em', 'exact_dp', 'no_repel_em'}."""
    n = len(U)
    out = np.empty((n, K), dtype=np.float64)
    _, inv, sizes = np.unique(group_ids, return_inverse=True, return_counts=True)
    for g in range(len(sizes)):
        ii = np.flatnonzero(inv == g)
        sz = len(ii)
        if sz == 1:
            R0 = U[ii][:, None, :] - prm["m"][None]
            out[ii] = norm_lp(-0.5 * (R0 ** 2 / (1.0 + prm["lam"])).sum(-1) / T)
        elif sz <= 5 or (mode == "exact_dp" and sz <= K):
            out[ii] = gaussian_log_marginals(U[ii], prm["m"], prm["lam"], T)
        else:
            if mode == "buggy_em":
                approx = em_marginals(U[ii], prm["m"], prm["lam"], T=T, iters=5, repel=True, scale_repel=False)
            elif mode == "fixed_em":
                approx = em_marginals(U[ii], prm["m"], prm["lam"], T=T, iters=5, repel=True, scale_repel=True)
            elif mode == "no_repel_em":
                approx = em_marginals(U[ii], prm["m"], prm["lam"], T=T, iters=5, repel=False, scale_repel=True)
            else:
                raise ValueError(mode)
            if mix_from <= sz <= K:
                exact = gaussian_log_marginals(U[ii], prm["m"], prm["lam"], T)
                out[ii] = np.logaddexp(approx, exact) - np.log(2.0)
            else:
                out[ii] = approx
    return out


def run_test4b(
    train: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    M: dict[str, np.ndarray],
    E_svd: np.ndarray,
) -> dict:
    print("\n" + "=" * 72)
    print("TEST 4B: gauss.py em_marginals unscaled repel vs repel / T Replay (T=3.0)")
    print("=" * 72)
    bases = [b for b in ("q38r4", "readers") if b in M]
    assert bases, "Need q38r4 or readers for Test 4B"
    gkf = list(GroupKFold(n_splits=5).split(train, y, groups))
    prompt_rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(745)

    # Pre-build medium (6-9/prompt) subsets and impure clusters (size 6-9 by merging distinct prompt halves)
    med_idx = np.sort(
        np.concatenate([rng.choice(r, size=min(int(rng.integers(6, 10)), len(r)), replace=False) for r in prompt_rows])
    )
    med_groups = groups[med_idx]
    # Impure size 6-9 clusters: pair two distinct prompts inside the SAME held-out CV fold
    imp_idx_list, imp_gid_list = [], []
    gid_counter = 0
    for _, te in gkf:
        te_prompts = np.unique(groups[te])
        for p_i in range(0, len(te_prompts) - 1, 2):
            rows_a = np.flatnonzero(groups == te_prompts[p_i])
            rows_b = np.flatnonzero(groups == te_prompts[p_i + 1])
            r1 = rng.choice(rows_a, size=min(int(rng.integers(3, 5)), len(rows_a)), replace=False)
            r2 = rng.choice(rows_b, size=min(int(rng.integers(3, 5)), len(rows_b)), replace=False)
            both = np.concatenate([r1, r2])
            imp_idx_list.append(both)
            imp_gid_list.append(np.full(len(both), gid_counter, dtype=np.int64))
            gid_counter += 1
    imp_idx = np.concatenate(imp_idx_list)
    imp_groups = np.concatenate(imp_gid_list)

    E_low = E_svd[:, : min(64, E_svd.shape[1])]
    out: dict = {}

    for bname in bases:
        base_lp = M[bname]
        # Prompt-grouped feature matrix combining base reader log-probs + SVD prompt proxy
        X_feat = np.hstack([base_lp, E_low])
        U_oof = np.zeros((len(train), min(128, X_feat.shape[1])), dtype=np.float64)
        prms_by_fold = []
        fold_of = np.zeros(len(train), dtype=np.int64)
        for fi, (tr, te) in enumerate(gkf):
            prm = gauss_fit(X_feat[tr], y[tr], groups[tr], d_max=128)
            U_te = gauss_transform(X_feat[te], prm)
            U_oof[te, : U_te.shape[1]] = U_te
            prms_by_fold.append((te, prm))
            fold_of[te] = fi

        def eval_subset(sub_name: str, idx: np.ndarray, gid: np.ndarray, mix_from: int = 99) -> dict:
            modes = ("unscaled_0744", "repel_div_T", "no_repel_em", "exact_dp")
            mode_map = {
                "unscaled_0744": "buggy_em",
                "repel_div_T": "fixed_em",
                "no_repel_em": "no_repel_em",
                "exact_dp": "exact_dp",
            }
            scores_m = {md: np.zeros((len(idx), K), dtype=np.float64) for md in modes}
            # Evaluate per CV fold (using that fold's held-out prm, grouping within held-out prompts)
            for fi, (te, prm) in enumerate(prms_by_fold):
                loc = np.flatnonzero(fold_of[idx] == fi)
                if len(loc) == 0:
                    continue
                U_loc = U_oof[idx[loc], : prm["m"].shape[1]]
                for md in modes:
                    scores_m[md][loc] = gauss_group_scores(U_loc, gid[loc], prm, mode=mode_map[md], T=3.0, mix_from=mix_from)

            exact_p = np.exp(scores_m["exact_dp"])
            exact_pred = scores_m["exact_dp"].argmax(1)
            y_sub = y[idx]
            g_sub = gid
            base_sub = base_lp[idx]

            def dup_rate(pred_vec):
                dups = 0
                for g in np.unique(g_sub):
                    r = pred_vec[g_sub == g]
                    dups += len(r) - len(np.unique(r))
                return float(dups / len(pred_vec))

            sub_res = {}
            for md in modes:
                sc = scores_m[md]
                P = np.exp(sc)
                kl = float(np.mean(np.sum(exact_p * (scores_m["exact_dp"] - sc), axis=1)))
                l1 = float(np.mean(np.sum(np.abs(exact_p - P), axis=1)))
                ent = float(-(P * sc).sum(1).mean())
                ag_exact = float((sc.argmax(1) == exact_pred).mean())
                blend15 = norm_lp(base_sub + 0.15 * sc)
                blend30 = norm_lp(base_sub + 0.30 * sc)
                sub_res[md] = {
                    "kl_vs_exact": kl,
                    "l1_vs_exact": l1,
                    "argmax_agree_exact": ag_exact,
                    "entropy": ent,
                    "dup_rate": dup_rate(sc.argmax(1)),
                    "gauss_ba": bacc(y_sub, sc.argmax(1)),
                    "blend15_ba": bacc(y_sub, blend15.argmax(1)),
                    "blend30_ba": bacc(y_sub, blend30.argmax(1)),
                    "_blend15_pred": blend15.argmax(1),
                    "_blend30_pred": blend30.argmax(1),
                    "_gauss_pred": sc.argmax(1),
                }

            ci_g = prompt_bootstrap_ci(y_sub, groups[idx], sub_res["unscaled_0744"]["_gauss_pred"], sub_res["repel_div_T"]["_gauss_pred"], n_boot=1000, seed=401)
            ci_15 = prompt_bootstrap_ci(y_sub, groups[idx], sub_res["unscaled_0744"]["_blend15_pred"], sub_res["repel_div_T"]["_blend15_pred"], n_boot=1000, seed=402)
            ci_30 = prompt_bootstrap_ci(y_sub, groups[idx], sub_res["unscaled_0744"]["_blend30_pred"], sub_res["repel_div_T"]["_blend30_pred"], n_boot=1000, seed=403)
            for md in modes:
                for k_tmp in ("_blend15_pred", "_blend30_pred", "_gauss_pred"):
                    del sub_res[md][k_tmp]
            sub_res["ci_repel_div_T_vs_unscaled_gauss"] = ci_g
            sub_res["ci_repel_div_T_vs_unscaled_blend15"] = ci_15
            sub_res["ci_repel_div_T_vs_unscaled_blend30"] = ci_30

            print(f"\n-- {bname} | {sub_name} (n={len(idx)}, base BA={bacc(y_sub, base_sub.argmax(1)):.4f}, mix_from={mix_from})")
            for md in modes:
                d = sub_res[md]
                print(
                    f"  {md:14s}: KL={d['kl_vs_exact']:.4f} L1={d['l1_vs_exact']:.4f} agree={d['argmax_agree_exact']:.3f} "
                    f"ent={d['entropy']:.3f} dup={d['dup_rate']:.3f} | gauss={d['gauss_ba']:.4f} "
                    f"b15={d['blend15_ba']:.4f} b30={d['blend30_ba']:.4f}"
                )
            print(
                f"  (repel/T) - (unscaled_0744) CI: gauss={fmt_ci(ci_g)} | b15={fmt_ci(ci_15)} | b30={fmt_ci(ci_30)}"
            )
            return sub_res

        b_res = {
            "medium_6_9_pure_em": eval_subset("medium_6_9_pure_em", med_idx, med_groups, mix_from=99),
            "medium_6_9_mix6": eval_subset("medium_6_9_mix6 (0.744 MIX_FROM=6)", med_idx, med_groups, mix_from=6),
            "impure_6_8_pure_em": eval_subset("impure_6_8_2prompt_mix", imp_idx, imp_groups, mix_from=99),
            "full_train_pure_em": eval_subset("full_train_pure_em", np.arange(len(train)), groups, mix_from=99),
            "full_train_mix10": eval_subset("full_train_mix10 (0.744 mix_from=10)", np.arange(len(train)), groups, mix_from=10),
        }
        out[bname] = b_res

    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)
    train, y, groups, M, atlas_raw, pb_X, pb_ntok, meta_info = load_all_inputs()
    nw, bk = length_buckets(train["text"])
    meta_info["bucket_counts"] = {BUCKET_NAMES[i]: int((bk == i).sum()) for i in range(3)}
    print("Length bucket counts:", meta_info["bucket_counts"])

    summary: dict = {"meta": meta_info}

    # Test 3B first (computes X_pngy needed by Test 1 as well)
    res_3b, X_pngy = run_test3b(train, y, groups, bk, M)
    summary["test3b_stylometry"] = res_3b

    # Test 1
    if "readers+native" in M and pb_X is not None:
        print("\nFitting pb115 GLM 5-fold grouped OOF...")
        LL_glm = compute_pb115_oof(pb_X, y, groups)
        print(f"GLM pb115 alone OOF BA={bacc(y, LL_glm.argmax(1)):.4f}")
        summary["test1_desync_house_zero"] = run_test1(train, y, groups, M["readers+native"], LL_glm, X_pngy)
    else:
        print("\n[SKIP] Test 1: missing readers+native or pb115")

    # Test 2
    summary["test2_calibration"] = run_test2(train, y, groups, bk, M)

    # Test 3A
    summary["test3a_gpt_reachability"] = run_test3a(y, bk, M)

    # Test 4A & 4B
    E_svd = build_svd_embeddings(train["text"].tolist(), n_comp=256)
    summary["test4a_links"] = run_test4a(train, groups, E_svd)
    summary["test4b_em_marginals"] = run_test4b(train, y, groups, M, E_svd)

    summary["meta"]["elapsed_seconds"] = round(time.time() - t0, 2)
    out_path = os.path.join(OUTDIR, "diag_744_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(f"\nSaved aggregate-only summary to {out_path} in {summary['meta']['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
