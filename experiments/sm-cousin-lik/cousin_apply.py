"""Cousin likelihood stage for the 0.738 stack (written into the fork with %%writefile).

Runs in a subprocess near the end of the scored run. For each configured cousin (gptoss -> GPT lab,
gemma4 -> Gemini lab) it scores only the rows whose current label is in that lab and untouched by
later stages (current label == argmax of refined_lp), turns token-likelihood features into 18-class
log-probs with the head trained on train (cousin_heads.json), and re-ranks the siblings inside the
lab: refined_within + alpha * cousin_within. Writes a candidate parquet and a JSON report; the caller
validates and swaps it in. Any failure leaves the submission untouched.
Feature code must match experiments/sm-cousin-lik/cousin_lik.py exactly.
"""
import argparse, gc, glob, json, os, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--test", required=True)
ap.add_argument("--current", required=True)
ap.add_argument("--refined", required=True)
ap.add_argument("--heads", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--candidate", required=True)
ap.add_argument("--report", required=True)
ap.add_argument("--deadline", required=True, type=float)
ap.add_argument("--root", default="/kaggle/input")
a = ap.parse_args()
report = {"status": "started", "tags": {}}


def save_report():
    json.dump(report, open(a.report, "w"), default=str)


def model_dir(pattern: str) -> str:
    hits = sorted({os.path.dirname(p) for p in glob.glob(f"{a.root}/**/config.json", recursive=True) if pattern in p})
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def features(model, tok, texts, tag, max_tok, user_msg, batch, deadline):
    import torch
    msgs = [{"role": "user", "content": user_msg}]
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if tag == "gptoss" and "<|channel|>" not in prefix[-40:]:
        prefix += "<|channel|>final<|message|>"
    pre_ids = tok(prefix, add_special_tokens=False).input_ids
    dev = model.get_input_embeddings().weight.device
    rows = []
    for s in range(0, len(texts), batch):
        if time.time() > deadline:
            break
        seqs = [pre_ids + tok(t, add_special_tokens=False).input_ids[:max_tok] for t in texts[s:s + batch]]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q)
            att[i, :len(q)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
        for i, q in enumerate(seqs):
            p0, p1 = len(pre_ids), len(q)
            lg = logits[i, p0 - 1:p1 - 1].float()
            tgt = torch.tensor(q[p0:p1], device=lg.device)
            lsm = torch.log_softmax(lg, -1)
            lp = lsm.gather(1, tgt[:, None])[:, 0]
            ent = -(lsm.exp() * lsm).sum(-1)
            rank = (lg > lg.gather(1, tgt[:, None])).sum(-1).float()
            lp, ent, rank = lp.cpu().numpy(), ent.cpu().numpy(), rank.cpu().numpy()
            z = lp + ent
            n = len(lp)
            h = max(1, n // 2)
            rows.append({
                f"{tag}:n_tok": n, f"{tag}:lp_mean": lp.mean(), f"{tag}:lp_std": lp.std(),
                **{f"{tag}:lp_q{q:02d}": np.percentile(lp, q) for q in (5, 10, 25, 50, 75, 90)},
                f"{tag}:lp_min": lp.min(), f"{tag}:ent_mean": ent.mean(), f"{tag}:ent_std": ent.std(),
                f"{tag}:z_mean": z.mean(), f"{tag}:z_q10": np.percentile(z, 10), f"{tag}:z_q50": np.percentile(z, 50),
                f"{tag}:top1": (rank == 0).mean(), f"{tag}:top5": (rank < 5).mean(), f"{tag}:top20": (rank < 20).mean(),
                f"{tag}:rank_ge100": (rank >= 100).mean(), f"{tag}:logrank_mean": np.log1p(rank).mean(),
                f"{tag}:lp_first": lp[:h].mean(), f"{tag}:lp_second": lp[h:].mean() if n > 1 else lp.mean(),
            })
        del logits
    return pd.DataFrame(rows)


def head_logprobs(F: pd.DataFrame, words: np.ndarray, head: dict, labels: list) -> np.ndarray:
    X = np.column_stack([F[[c for c in head["features"] if c != "log1p_words"]].values, np.log1p(words)])
    Z = (X - np.asarray(head["mean"])) / np.asarray(head["scale"])
    S = Z @ np.asarray(head["coef"]).T + np.asarray(head["intercept"])
    S = S - np.logaddexp.reduce(S, axis=1, keepdims=True)
    out = np.full((len(F), len(labels)), -1e9)
    for j, c in enumerate(head["classes"]):
        out[:, labels.index(c)] = S[:, j]
    return out


try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = json.load(open(a.config))
    heads = json.load(open(a.heads))
    test = pd.read_csv(a.test, dtype={"id": str})
    test["text"] = test.text.fillna("").astype(str)
    cur = pd.read_parquet(a.current)
    assert cur.id.tolist() == test.id.tolist(), "order"
    z = np.load(a.refined, allow_pickle=False)
    labels = [str(x) for x in z["labels"]]
    refined = z["logits"].astype(np.float64)
    assert refined.shape == (len(test), len(labels))
    labs = np.array([m.split("-")[0] for m in labels])
    pred = np.array([labels.index(m) for m in cur.model])
    new = pred.copy()
    for tag, spec in cfg["cousins"].items():
        t0 = time.time()
        rep = report["tags"].setdefault(tag, {})
        if spec["alpha"] <= 0 or tag not in heads["heads"]:
            rep["status"] = "off"
            continue
        cols = np.where(labs == spec["lab"])[0]
        rows = np.where(np.isin(pred, cols) & (pred == refined.argmax(1)))[0]
        rep["candidates"] = int(len(rows))
        path = model_dir(spec["model_pattern"])
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        free = {i: f"{max(1, int(torch.cuda.mem_get_info(i)[0] / 2**30) - 1)}GiB" for i in range(torch.cuda.device_count())}
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="auto",
                                                     max_memory={**free, "cpu": "20GiB"}).eval()
        rep["load_s"] = round(time.time() - t0, 1)
        F = features(model, tok, test.text.values[rows].tolist(), tag, heads["max_tok"], heads["user_msg"],
                     spec["batch"], a.deadline)
        rows = rows[:len(F)]
        rep["scored"] = int(len(F))
        if len(F):
            words = test.text.values[rows]
            words = np.array([len(t.split()) for t in words])
            C = head_logprobs(F, words, heads["heads"][tag], labels)
            Rw = refined[rows][:, cols] - np.logaddexp.reduce(refined[rows][:, cols], axis=1, keepdims=True)
            Cw = C[:, cols] - np.logaddexp.reduce(C[:, cols], axis=1, keepdims=True)
            pick = cols[(Rw + spec["alpha"] * Cw).argmax(1)]
            assert np.isfinite(Rw + Cw).all()
            rep["changed"] = int((pick != new[rows]).sum())
            if rep["changed"] > spec["max_change_frac"] * max(1, len(rows)):
                raise ValueError(f"{tag}: too many changes {rep['changed']} of {len(rows)}")
            new[rows] = pick
        rep["seconds"] = round(time.time() - t0, 1)
        rep["status"] = "applied"
        del model
        gc.collect(); torch.cuda.empty_cache()
    out = cur.copy()
    out["model"] = np.asarray(labels)[new]
    out.to_parquet(a.candidate, index=False)
    report.update(status="candidate", changed=int((new != pred).sum()))
except Exception as exc:  # noqa: BLE001
    report.update(status="failed", reason=repr(exc)[:300])
save_report()
print("COUSIN", report, flush=True)
