"""18x18 confusion counts of the public full-stack OOF (tbn12321/ntl-stack-oof) on train, for the
presentation (request presentation/requests/001-iris-stack.md). CPU, offline. Prints and saves
aggregates only: counts, totals, BA, fold checks. No ids, prompts, text or per-row predictions."""
import glob
import json
import os

import numpy as np
import pandas as pd

LABELS = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
          "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3",
          "qwen3.8-max"]
K = len(LABELS)
find = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))[0]

z = np.load(find("stack_oof.npz"), allow_pickle=True)
print("stack_oof keys:", z.files)
src_labels = [str(x) for x in z["labels"]]
col = [src_labels.index(l) for l in LABELS]
lp = np.asarray(z["lp"], dtype=np.float64)[:, col]
src_ids = [str(x) for x in z["ids"]]

tr = pd.read_csv(find("train.csv"), usecols=["id", "prompt_id", "model"], dtype={"id": str, "prompt_id": str})
id2i = {k: i for i, k in enumerate(src_ids)}
missing = [k for k in tr["id"] if k not in id2i]
keep = tr[tr["id"].isin(id2i)].reset_index(drop=True)
rows = [id2i[k] for k in keep["id"]]
y = np.array([LABELS.index(m) for m in keep["model"]])
pred = lp[rows].argmax(1)

# label consistency: stack's own y (if present) vs train.csv
y_src_agree = None
if "y" in z.files:
    ys = np.asarray(z["y"])[rows]
    ys = np.array([LABELS.index(src_labels[int(v)]) for v in ys]) if ys.dtype.kind in "iu" else np.array([LABELS.index(str(v)) for v in ys])
    y_src_agree = int((ys == y).sum())

folds_info = None
if "folds" in z.files:
    f = np.asarray(z["folds"])[rows]
    span = keep.assign(f=f).groupby("prompt_id")["f"].nunique()
    folds_info = {"n_folds": int(len(np.unique(f))), "prompts": int(span.size), "prompts_spanning_folds": int((span > 1).sum()),
                  "rows_per_fold": [int(v) for v in np.bincount(f.astype(int))]}

m = np.zeros((K, K), dtype=int)
np.add.at(m, (y, pred), 1)
rec = m.diagonal() / m.sum(1)
out = {
    "labels": LABELS, "m": m.tolist(), "n": int(m.sum()), "ba": round(float(rec.mean()), 6),
    "row_totals": [int(v) for v in m.sum(1)], "per_class_recall": {l: round(float(r), 4) for l, r in zip(LABELS, rec)},
    "train_rows": int(len(tr)), "train_rows_missing_from_stack": len(missing), "stack_rows": len(src_ids),
    "stack_y_agrees_with_train_csv": y_src_agree, "folds": folds_info,
}
print(json.dumps({k: v for k, v in out.items() if k != "m"}, indent=1))
print("confusion (rows true, cols pred):")
for l, r in zip(LABELS, m):
    print(f"{l:24s}", " ".join(f"{v:4d}" for v in r))
json.dump(out, open("/kaggle/working/iris_stack.json", "w"), indent=1)
