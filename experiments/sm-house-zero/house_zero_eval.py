"""Offline evaluation of 0.744's HOUSE_ZERO ('house-first') decision rule (SM — CPU).

Tests whether 0.744's asymmetric 3-house HOUSE_ZERO='stack' rule (4 Gemini, 7 Claude+GLM,
7 GPT+Kimi+Qwen) helps or hurts balanced accuracy on stack_oof (0.797), readers+native,
and readers, and compares against 6-lab partitions, size-normalized house rules, and
nested prompt-grouped CV power/margin-gated variants.

Strict CLAUDE.md compliance:
  - CPU only, offline (no internet), competition data stays on Kaggle.
  - Prints and saves strictly aggregates (zero row IDs, prompt IDs, or text).
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.model_selection import GroupKFold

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
GLM_IDX = np.array([LABELS.index("glm-5.3"), LABELS.index("glm-5.3-flash")])
GLM_MASK = np.isin(np.arange(N_CLASSES), GLM_IDX)

# Exact 0.744 HOUSES (lco-sm-744-edge.py.txt L472-474): 4 / 7 / 7 classes
HOUSES_3 = [
    ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"],
    ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"],
]

# True 6-lab partition: 4 / 5 / 2 / 5 / 1 / 1 classes
HOUSES_6 = [
    ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    ["glm-5.3", "glm-5.3-flash"],
    ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    ["kimi-k3"],
    ["qwen3.8-max"],
]

ROOT = os.environ.get("HZ_INPUT", "/kaggle/input")
OUTDIR = os.environ.get("HZ_OUT", "/kaggle/working")
N_BOOT = int(os.environ.get("HZ_N_BOOT", "1000"))
N_DRAWS = int(os.environ.get("HZ_N_DRAWS", "200"))


def find(pattern, required=False):
    hits = sorted(glob.glob(os.path.join(ROOT, "**", pattern), recursive=True))
    if hits:
        return hits[0]
    if required:
        raise FileNotFoundError(f"Missing required file matching {pattern!r} under {ROOT}")
    return None


def bacc(y_true, y_pred):
    cnt = np.bincount(y_true, minlength=N_CLASSES)
    ok = np.bincount(y_true[y_true == y_pred], minlength=N_CLASSES)
    m = cnt > 0
    return float((ok[m] / cnt[m]).mean())


def per_class_recall(y_true, y_pred):
    out = {}
    for c, name in enumerate(LABELS):
        m = y_true == c
        out[name] = float((y_pred[m] == c).mean()) if m.any() else float("nan")
    return out


def align_mat(mat, target_ids, src_ids, src_labels=None):
    arr = np.asarray(mat, dtype=np.float64)
    if src_labels is not None:
        labs = [str(x) for x in src_labels]
        col_perm = [labs.index(l) for l in LABELS]
        arr = arr[:, col_perm]
    id2i = {str(k): i for i, k in enumerate(src_ids)}
    row_perm = [id2i[k] for k in target_ids]
    return log_softmax(arr[row_perm], axis=1)


def load_bases():
    train_csv = find("name-that-llm/train.csv") or find("train.csv", required=True)
    tr = pd.read_csv(train_csv, usecols=["id", "prompt_id", "model"], dtype={"id": str, "prompt_id": str})
    ids = tr["id"].tolist()
    prompts = tr["prompt_id"].to_numpy()
    y = np.array([LABELS.index(m) for m in tr["model"]], dtype=np.int64)

    bases = {}
    M = {}

    # 1. stack_oof
    p_stk = find("stack_oof.npz")
    if p_stk:
        z = np.load(p_stk, allow_pickle=True)
        bases["stack_oof"] = align_mat(z["lp"], ids, z["ids"], z["labels"] if "labels" in z.files else None)

    # 2. q38r4 + Honest L24 readers (5 slices -> worst-fit held-out prompt fold)
    p_q38 = find("oof__q38r4__oof.npz")
    if p_q38:
        z = np.load(p_q38, allow_pickle=True)
        M["q38r4"] = align_mat(z["lp"], ids, z["ids"], z["labels"])

    for r in ("q14v5", "q8v5", "ll8v5"):
        p_r = find(f"oof_dump_{r}.npz")
        if p_r:
            z = np.load(p_r, allow_pickle=True)
            if z["lp"].ndim == 3:
                lp = np.stack([align_mat(z["lp"][k], ids, z["ids"], z["labels"]) for k in range(z["lp"].shape[0])])
                fit_df = pd.DataFrame({"g": prompts, **{k: lp[k, np.arange(len(y)), y] for k in range(len(lp))}})
                per = fit_df.groupby("g").mean()
                held = per.to_numpy().argmin(1)
                fold = pd.Series(held, index=per.index)[prompts].to_numpy()
                M[f"L24_{r}"] = lp[fold, np.arange(len(y))]
            else:
                M[f"L24_{r}"] = align_mat(z["lp"], ids, z["ids"], z["labels"])

    p_nat = find("native_oof.npz")
    if p_nat:
        z = np.load(p_nat, allow_pickle=True)
        M["native"] = align_mat(z["lp"], ids, z["ids"], z["labels"] if "labels" in z.files else None)

    if all(k in M for k in ("q38r4", "L24_q14v5", "L24_q8v5", "L24_ll8v5")):
        bases["readers"] = log_softmax(
            (3.0 * M["q38r4"] + 3.0 * M["L24_q14v5"] + 2.0 * M["L24_q8v5"] + 1.0 * M["L24_ll8v5"]) / 9.0,
            axis=1,
        )
        if "native" in M:
            bases["readers+native"] = log_softmax(0.6 * bases["readers"] + 0.4 * M["native"], axis=1)

    return y, prompts, bases


def build_house_index(houses):
    hi = [np.array([LABELS.index(c) for c in h], dtype=np.int64) for h in houses]
    assert sorted(np.concatenate(hi).tolist()) == list(range(N_CLASSES))
    hof = np.zeros(N_CLASSES, dtype=np.int64)
    sizes = np.zeros(len(hi), dtype=np.float64)
    for h_idx, ix in enumerate(hi):
        hof[ix] = h_idx
        sizes[h_idx] = float(len(ix))
    return hi, hof, sizes


def apply_house_zero(P, houses, mode="sum", gamma=1.0, protect_glm=True, max_top1=1.0):
    """Apply house-first rule matching 0.744's Part 3 (lco-sm-744-edge.py.txt L10797-10802)."""
    hi, hof, sizes = build_house_index(houses)
    cur = P.argmax(axis=1)
    top1 = P[np.arange(len(P)), cur]

    if mode == "sum":
        mass = np.stack([P[:, ix].sum(axis=1) for ix in hi], axis=1)
    elif mode == "mean":
        mass = np.stack([P[:, ix].mean(axis=1) for ix in hi], axis=1)
    elif mode == "power":
        Pg = np.power(np.clip(P, 1e-300, None), gamma)
        mass = np.stack([Pg[:, ix].sum(axis=1) for ix in hi], axis=1)
    elif mode == "power_mean":
        Pg = np.power(np.clip(P, 1e-300, None), gamma)
        mass = np.stack([Pg[:, ix].mean(axis=1) for ix in hi], axis=1)
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    hw = mass.argmax(axis=1)
    Pz = np.where(hof[None, :] == hw[:, None], P, 0.0)
    if protect_glm:
        Pz[:, GLM_MASK] = 0.0
    best = Pz.argmax(axis=1)
    r = np.arange(len(P))
    chg = (hof[cur] != hw) & (Pz[r, best] > 0.0) & (top1 <= max_top1)
    if protect_glm:
        chg &= ~GLM_MASK[cur]
    return np.where(chg, best, cur)


def paired_prompt_bootstrap(y, pred_base, pred_cand, prompts, n_boot=N_BOOT, seed=42):
    rng = np.random.default_rng(seed)
    uniq_p, inv = np.unique(prompts, return_inverse=True)
    n_p = len(uniq_p)
    # Precompute per-prompt class counts & correct counts for fast vectorized bootstrap
    cnt_p = np.zeros((n_p, N_CLASSES), dtype=np.int32)
    ok_b = np.zeros((n_p, N_CLASSES), dtype=np.int32)
    ok_c = np.zeros((n_p, N_CLASSES), dtype=np.int32)
    np.add.at(cnt_p, (inv, y), 1)
    m_b = pred_base == y
    m_c = pred_cand == y
    np.add.at(ok_b, (inv[m_b], y[m_b]), 1)
    np.add.at(ok_c, (inv[m_c], y[m_c]), 1)

    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        c = cnt_p[idx].sum(axis=0)
        m = c > 0
        ba_b = (ok_b[idx].sum(axis=0)[m] / c[m]).mean()
        ba_c = (ok_c[idx].sum(axis=0)[m] / c[m]).mean()
        deltas[i] = ba_c - ba_b
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi), float((deltas > 0).mean())


def sparse_uneven_eval(y, pred_base, pred_cand, prompts, n_draws=N_DRAWS, seed=123):
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(prompts)
    p_rows = {p: np.where(prompts == p)[0] for p in uniq_p}
    deltas = np.empty(n_draws, dtype=np.float64)
    for d in range(n_draws):
        w = rng.dirichlet(np.full(N_CLASSES, 2.0))
        sel = []
        for p in uniq_p:
            rows = p_rows[p]
            k = int(rng.choice([2, 3]))
            if len(rows) <= k:
                sel.append(rows)
            else:
                pw = w[y[rows]]
                pw = pw / pw.sum()
                sel.append(rng.choice(rows, size=k, replace=False, p=pw))
        idx = np.concatenate(sel)
        deltas[d] = bacc(y[idx], pred_cand[idx]) - bacc(y[idx], pred_base[idx])
    return float(deltas.mean()), float((deltas > 0).mean())


def nested_cv_select(P, y, prompts, candidates):
    """Prompt-grouped 5-fold CV picking the best candidate rule on train folds."""
    gkf = GroupKFold(n_splits=5)
    oof_pred = np.empty(len(y), dtype=np.int64)
    picked = []
    for tr_idx, va_idx in gkf.split(P, y, groups=prompts):
        best_name, best_score = None, -1.0
        for name, fn in candidates:
            sc = bacc(y[tr_idx], fn(P[tr_idx]))
            if sc > best_score:
                best_score = sc
                best_name = name
        picked.append(best_name)
        chosen_fn = dict(candidates)[best_name]
        oof_pred[va_idx] = chosen_fn(P[va_idx])
    return oof_pred, picked


def evaluate_base(name, lp, y, prompts):
    P = np.exp(lp)
    base_pred = P.argmax(axis=1)
    base_ba = bacc(y, base_pred)

    rules = [
        ("744_3house_sum", lambda X: apply_house_zero(X, HOUSES_3, mode="sum", protect_glm=True)),
        ("744_3house_sum_unprot", lambda X: apply_house_zero(X, HOUSES_3, mode="sum", protect_glm=False)),
        ("6lab_sum", lambda X: apply_house_zero(X, HOUSES_6, mode="sum", protect_glm=True)),
        ("3house_mean", lambda X: apply_house_zero(X, HOUSES_3, mode="mean", protect_glm=True)),
        ("6lab_mean", lambda X: apply_house_zero(X, HOUSES_6, mode="mean", protect_glm=True)),
        ("3house_top1<=0.45", lambda X: apply_house_zero(X, HOUSES_3, mode="sum", protect_glm=True, max_top1=0.45)),
        ("3house_top1<=0.55", lambda X: apply_house_zero(X, HOUSES_3, mode="sum", protect_glm=True, max_top1=0.55)),
    ]

    power3_cands = [("off", lambda X: X.argmax(axis=1))] + [
        (f"3h_g{g}", lambda X, g=g: apply_house_zero(X, HOUSES_3, mode="power", gamma=g, protect_glm=True))
        for g in [0.5, 0.75, 1.0, 1.5, 2.0]
    ]
    power6_cands = [("off", lambda X: X.argmax(axis=1))] + [
        (f"6l_g{g}", lambda X, g=g: apply_house_zero(X, HOUSES_6, mode="power", gamma=g, protect_glm=True))
        for g in [0.5, 0.75, 1.0, 1.5, 2.0]
    ]
    gate3_cands = [("off", lambda X: X.argmax(axis=1))] + [
        (f"3h_t{t}", lambda X, t=t: apply_house_zero(X, HOUSES_3, mode="sum", protect_glm=True, max_top1=t))
        for t in [0.35, 0.45, 0.55, 0.65, 1.0]
    ]

    print(f"\n=== BASE: {name} (plain argmax BA = {base_ba:.5f}, n={len(y)}) ===", flush=True)
    print(f"{'rule':<24} {'BA':>8} {'dBA':>8} {'95% boot CI':>19} {'chg':>5} {'fix/hrm':>9} {'sp_dBA':>8} {'sp_win':>7}", flush=True)

    rows_out = {}
    for rname, fn in rules:
        pred = fn(P)
        ba = bacc(y, pred)
        dba = ba - base_ba
        lo, hi, pwin = paired_prompt_bootstrap(y, base_pred, pred, prompts)
        chg = int((pred != base_pred).sum())
        fixes = int(((pred == y) & (base_pred != y)).sum())
        harms = int(((pred != y) & (base_pred == y)).sum())
        sp_d, sp_w = sparse_uneven_eval(y, base_pred, pred, prompts)
        print(
            f"{rname:<24} {ba:8.5f} {dba:+8.5f} [{lo:+7.4f}, {hi:+7.4f}] {chg:5d} {fixes:4d}/{harms:<4d} {sp_d:+8.5f} {sp_w:7.2f}",
            flush=True,
        )
        rows_out[rname] = {
            "ba": ba, "dba": dba, "boot_ci95": [lo, hi], "boot_pwin": pwin,
            "changed": chg, "fixes": fixes, "harms": harms,
            "sparse_dba": sp_d, "sparse_win": sp_w,
        }

    for nname, cands in [
        ("nested_3house_power", power3_cands),
        ("nested_6lab_power", power6_cands),
        ("nested_3house_gate", gate3_cands),
    ]:
        pred, picked = nested_cv_select(P, y, prompts, cands)
        ba = bacc(y, pred)
        dba = ba - base_ba
        lo, hi, pwin = paired_prompt_bootstrap(y, base_pred, pred, prompts)
        chg = int((pred != base_pred).sum())
        fixes = int(((pred == y) & (base_pred != y)).sum())
        harms = int(((pred != y) & (base_pred == y)).sum())
        sp_d, sp_w = sparse_uneven_eval(y, base_pred, pred, prompts)
        print(
            f"{nname:<24} {ba:8.5f} {dba:+8.5f} [{lo:+7.4f}, {hi:+7.4f}] {chg:5d} {fixes:4d}/{harms:<4d} {sp_d:+8.5f} {sp_w:7.2f}  folds={picked}",
            flush=True,
        )
        rows_out[nname] = {
            "ba": ba, "dba": dba, "boot_ci95": [lo, hi], "boot_pwin": pwin,
            "changed": chg, "fixes": fixes, "harms": harms,
            "sparse_dba": sp_d, "sparse_win": sp_w, "picked": picked,
        }

    # Per-class recall delta for exact 0.744 rule
    pred_744 = apply_house_zero(P, HOUSES_3, mode="sum", protect_glm=True)
    r_base = per_class_recall(y, base_pred)
    r_744 = per_class_recall(y, pred_744)
    diffs = {k: round(r_744[k] - r_base[k], 4) for k in LABELS if abs(r_744[k] - r_base[k]) >= 0.0001}
    print(f"  744_3house_sum non-zero class recall deltas: {diffs}", flush=True)
    rows_out["744_class_recall_deltas"] = diffs
    return {"base_ba": base_ba, "rules": rows_out}


def main():
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)
    y, prompts, bases = load_bases()
    print(f"Loaded bases: {list(bases.keys())} (n={len(y)}, prompts={len(np.unique(prompts))})", flush=True)
    summary = {}
    for bname, lp in bases.items():
        summary[bname] = evaluate_base(bname, lp, y, prompts)
    out_path = os.path.join(OUTDIR, "house_zero_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
