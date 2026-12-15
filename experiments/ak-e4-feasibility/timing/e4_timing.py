"""E4 feasibility (AK): inference cost of a per-label-likelihood generative member on a T4.

Scoring rule: for each passage and each of the 18 labels, log p(text | label-prefix). That is 18
forward passes over the text per row (the label prefix sits in front, so nothing is shared except
a few prefix tokens). A LoRA merged into the base costs the same as the base, so timing the plain
base model gives the inference cost. Uses Qwen3-0.6B-Base (official Kaggle model); a 135M model
would be roughly 3-4x cheaper.
Reads train.csv text only to get realistic lengths. Prints aggregates only.
"""
import glob, os, time
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

N_ROWS, N_LABELS, TEST_ROWS = 192, 18, 4000
train = pd.read_csv(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True)[0])
texts = train.text.fillna("").sample(N_ROWS, random_state=0).tolist()
cfg = [p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if "0.6b" in p.lower()]
assert cfg, glob.glob("/kaggle/input/**/config.json", recursive=True)
path = os.path.dirname(sorted(cfg, key=len)[0])
print("model", path, "| gpus", torch.cuda.device_count(), torch.cuda.get_device_name(0))
tok = AutoTokenizer.from_pretrained(path)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).cuda().eval()
prefixes = [f"<model {i}>\n" for i in range(N_LABELS)]  # stand-in label tokens


@torch.no_grad()
def score(batch_texts, prefix, max_len):
    enc = tok([prefix + t for t in batch_texts], return_tensors="pt", truncation=True,
              max_length=max_len, padding=True).to("cuda")
    logits = model(**enc).logits[:, :-1].float()
    tgt = enc.input_ids[:, 1:]
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[..., None]).squeeze(-1)
    m = enc.attention_mask[:, 1:].float()
    return (lp * m).sum(1) / m.sum(1)


lens = [len(x) for x in tok(texts)["input_ids"]]
print("tokens/row: mean", int(np.mean(lens)), "p50", int(np.median(lens)), "p90", int(np.percentile(lens, 90)),
      "max", max(lens))
order = np.argsort(lens)
texts = [texts[i] for i in order]  # length-sorted batches, as a real run would do
for max_len in [256, 512]:
    for bs in [16, 32]:
        try:
            score(texts[:bs], prefixes[0], max_len)  # warm-up
            torch.cuda.synchronize()
            t0 = time.time()
            for p in prefixes:
                for i in range(0, N_ROWS, bs):
                    score(texts[i:i + bs], p, max_len)
            torch.cuda.synchronize()
            dt = time.time() - t0
            per_row = dt / N_ROWS
            print(f"max_len {max_len} bs {bs}: {per_row * 1000:.1f} ms/row for 18 labels -> "
                  f"{TEST_ROWS} test rows ~ {per_row * TEST_ROWS / 60:.1f} min on 1 T4 "
                  f"({per_row * TEST_ROWS / 120:.1f} min split over 2); peak mem "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        except torch.cuda.OutOfMemoryError:
            print(f"max_len {max_len} bs {bs}: OOM")
        torch.cuda.empty_cache()
