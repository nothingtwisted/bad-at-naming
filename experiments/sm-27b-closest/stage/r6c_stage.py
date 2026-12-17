# r6c_stage.py (LCO): run r6c_infer.py in a fresh process (both GPUs) and return 18-class probabilities in `labels` order.
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def _find(root, owner, slug):
    for p in (Path(root) / "datasets" / owner / slug, Path(root) / slug):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"{owner}/{slug} not attached")


def run(wheel_dir, ids, texts, work, labels, log=print, deadline=0.0, root="/kaggle/input"):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    adapter = _find(root, "tarunnn123", "ntl-run6a-closest-fold0")
    if not (adapter / "adapter_config.json").is_file():
        adapter = adapter / "adapter"
    reference = _find(root, "takasuh168", "qwen38-27b-nf4-name-that-llm") / "base"
    shards = [_find(root, "nischaydnk", f"ntl-27b-nf4-shard{i}") / f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
    for p in [adapter / "adapter_config.json", adapter / "adapter_model.safetensors", reference / "config.json", *shards]:
        assert p.is_file(), p
    wheels = sorted(Path(wheel_dir).glob("*.whl"))
    assert len(wheels) >= 6, wheels
    target = work / "python"
    if not (target / "transformers").is_dir():
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check",
                        "--target", str(target)] + [str(w) for w in wheels], check=True, capture_output=True)
    query = work / "query.parquet"
    pd.DataFrame({"id": list(ids), "text": list(texts)}).to_parquet(query, index=False)
    output = work / "r6c.npz"
    if output.exists():
        output.unlink()
    started = time.monotonic()
    env = dict(os.environ, PYTHONPATH=str(target), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    cmd = [sys.executable, "-u", str(Path(__file__).resolve().parent / "r6c_infer.py"), "--input", str(query), "--output", str(output),
           "--adapter", str(adapter), "--reference", str(reference), "--shards", ",".join(map(str, shards)),
           "--temp", str(work / "tmp"), "--deadline", str(float(deadline))]
    code = subprocess.Popen(cmd, env=env, start_new_session=True).wait()
    if code != 0:
        raise RuntimeError(f"r6c stage exited with code {code}")
    with np.load(output, allow_pickle=False) as z:
        saved = [str(x) for x in z["labels"].tolist()]
        assert sorted(saved) == sorted(labels) and z["ids"].astype(str).tolist() == [str(i) for i in ids]
        logits = z["logits"][:, [saved.index(l) for l in labels]].astype(np.float64)
        ok = z["scored"].astype(bool)
    assert np.isfinite(logits).all()
    logits -= logits.max(1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(1, keepdims=True)
    probs[~ok] = 1.0 / len(labels)
    np.savez(work / "q27_final.npz", ids=np.array([str(i) for i in ids]), labels=np.array(labels), probs=probs, ok=ok)  # for the end re-rank
    log(f"r6c 27B scored {int(ok.sum())}/{len(ids)} rows in {time.monotonic() - started:.0f} s")
    return probs, ok
