"""Synthetic check of the clock probe cell (no competition data)."""
import pathlib, random, tempfile
import pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
random.seed(1)
words = [f"w{i}" for i in range(400)]
labels = [f"model-{i:02d}" for i in range(18)]
def text(k): return " ".join(random.choice(words[k * 20:k * 20 + 60]) for _ in range(80))
d = pathlib.Path(tempfile.mkdtemp())
pd.DataFrame([dict(id=f"tr{i}", prompt_id=i % 150, text=text(i % 18), model=labels[i % 18]) for i in range(2700)]).to_csv(d / "train.csv", index=False)
truth = [i % 18 for i in range(400)]
rows = [dict(id=f"{i:012x}", text=text(k)) for i, k in enumerate(truth)]; rows[5]["text"] = None
pd.DataFrame(rows).to_csv(d / "test.csv", index=False)
g = {}
exec((HERE / "clock_probe_cell.py").read_text(encoding="utf-8"), g)   # /kaggle/input absent here: defines functions only
assert g["cp_find_data"](roots=(str(d),)) == d
got = g["cp_run"](d, str(d / "submission.parquet"))
acc = sum(m == labels[k] for m, k in zip(got.model, truth)) / len(truth)
assert got.id.tolist() == [r["id"] for r in rows] and acc > 0.5, acc
print("SMOKE TEST PASSED, synthetic accuracy", round(acc, 3))
