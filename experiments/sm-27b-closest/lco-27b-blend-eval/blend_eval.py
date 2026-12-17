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



# ---------------- LCO 27B closest-reader blend eval ----------------
def lsm(a):
    return log_softmax(np.asarray(a, np.float64), axis=1)


def main27():
    y, prompts, bases = load_bases()
    tr_ids = pd.read_csv(find("name-that-llm/train.csv") or find("train.csv", required=True), usecols=["id"], dtype={"id": str})["id"].tolist()
    z = np.load(find("r6c_train_logits.npz", required=True), allow_pickle=True)
    L27 = align_mat(z["logits"], tr_ids, z["ids"], z["labels"])
    per = pd.Series(L27[np.arange(len(y)), y]).groupby(prompts).mean().sort_values()
    print("27B per-prompt mean logp(true), lowest 36:", np.round(per.values[:36], 2).tolist(), flush=True)
    gaps = np.diff(per.values[:40])
    k = int(np.argmax(gaps)) + 1
    print("fold-0 cut at", k, "prompts (largest gap", round(float(gaps.max()), 3), ")", flush=True)
    f0 = np.isin(prompts, per.index[:k])
    pf = np.unique(prompts[f0])
    rng = np.random.default_rng(0)
    boot = [np.concatenate([np.flatnonzero(prompts == g) for g in rng.choice(pf, len(pf))]) for _ in range(500)]
    print(f"fold0 rows {f0.sum()} | 27B fold0 BA {bacc(y[f0], L27[f0].argmax(1)):.4f}", flush=True)
    FAM = [[i for i, l in enumerate(LABELS) if l.startswith(f)] for f in ("claude", "gemini", "glm", "gpt")]

    def fam(B, A, w):
        out = B.copy()
        for c in FAM:
            m = np.logaddexp.reduce(B[:, c], axis=1, keepdims=True)
            mix = (B[:, c] - m) + w * (A[:, c] - np.logaddexp.reduce(A[:, c], axis=1, keepdims=True))
            out[:, c] = m + mix - np.logaddexp.reduce(mix, axis=1, keepdims=True)
        return out

    summ = {}
    for name, B in bases.items():
        b0 = B.argmax(1)
        print(f"\n== {name}: fold0 BA {bacc(y[f0], b0[f0]):.4f} (all {bacc(y, b0):.4f}) | agreement with 27B {np.mean(b0[f0] == L27[f0].argmax(1)):.3f}", flush=True)
        rows = []
        for kind, ws in (("prob", (0.0325, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)), ("log", (0.1, 0.15, 0.2, 0.3, 0.5)), ("fam", (0.15, 0.2, 0.3, 0.5))):
            for w in ws:
                if kind == "prob":
                    M = np.log((1 - w) * np.exp(B) + w * np.exp(L27) + 1e-300)
                elif kind == "log":
                    M = lsm(B + w * L27)
                else:
                    M = fam(B, L27, w)
                pr = M.argmax(1)
                d0 = bacc(y[f0], pr[f0]) - bacc(y[f0], b0[f0])
                d = np.array([bacc(y[i], pr[i]) - bacc(y[i], b0[i]) for i in boot])
                chg = (pr != b0) & f0
                print(f"  {kind:4s} w={w:<6} dBA {d0:+.4f} CI [{np.percentile(d, 2.5):+.4f},{np.percentile(d, 97.5):+.4f}] P(>0) {np.mean(d > 0):.2f} "
                      f"chg {chg.sum():3d} fix/brk {(chg & (pr == y)).sum()}/{(chg & (b0 == y)).sum()}", flush=True)
                summ[f"{name}|{kind}|{w}"] = [round(d0, 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]
        pr = np.log(0.7 * np.exp(B) + 0.3 * np.exp(L27)).argmax(1)
        print("  recall delta prob 0.3:", {LABELS[c]: round(float(np.mean(pr[f0 & (y == c)] == c) - np.mean(b0[f0 & (y == c)] == c)), 3) for c in range(18)}, flush=True)
    json.dump(summ, open(os.path.join(OUTDIR, "r6c_blend_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main27()
