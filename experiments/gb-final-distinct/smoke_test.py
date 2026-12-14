"""Synthetic smoke test for final_distinct_cell.py. No competition data. Run: python -I smoke_test.py"""
import pathlib
import tempfile

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = (HERE / "final_distinct_cell.py").read_text(encoding="utf-8")
LABELS = sorted(
    "claude-fable-5 claude-opus-4-6 claude-opus-4-8 claude-opus-5 claude-sonnet-5 "
    "gemini-3.1-pro-preview gemini-3.6-flash gemini-3.7-flash gemini-3.8-flash glm-5.3 glm-5.3-flash "
    "gpt-5.5 gpt-5.6-luna gpt-5.6-sol gpt-5.6-terra gpt-6-astra kimi-k3 qwen3.8-max".split()
)
K = len(LABELS)
assert K == 18

# 1. The functions alone (FAST_COMMIT=True skips the notebook part).
ns = {"FAST_COMMIT": True}
exec(SOURCE, ns)
fd_assign = ns["fd_assign"]
rng = np.random.default_rng(0)


def world(n_groups, size, noise):
    """Each group holds `size` passages by different models; scores are noisy one-hots."""
    truth, groups = [], []
    for g in range(n_groups):
        truth += rng.choice(K, size, replace=False).tolist()
        groups += [g] * size
    truth, groups = np.array(truth), np.array(groups)
    logits = rng.normal(0, noise, (len(truth), K))
    logits[np.arange(len(truth)), truth] += 2.0
    P = np.exp(logits)
    P /= P.sum(1, keepdims=True)
    return truth, groups, P


def repeats(pred, groups):
    return sum(len(r) - len(set(pred[r])) for r in (np.flatnonzero(groups == g) for g in np.unique(groups)))


for size, noise in [(3, 1.0), (6, 1.0), (12, 1.0), (18, 1.0)]:
    truth, groups, P = world(200, size, noise)
    cur = P.argmax(1)
    texts = ["plain text"] * len(cur)
    new, rep = fd_assign(np.array(LABELS, dtype=object)[cur].tolist(), LABELS, texts, P, groups, log=lambda *a: None)
    new = np.array([LABELS.index(x) for x in new])
    assert repeats(new, groups) == 0 and rep["repeats_after"] == 0
    assert rep["repeats_before"] == repeats(cur, groups)
    # groups that had no repeat are untouched
    for g in np.unique(groups):
        r = np.flatnonzero(groups == g)
        if len(set(cur[r])) == len(r):
            assert (new[r] == cur[r]).all()
    acc0, acc1 = (cur == truth).mean(), (new == truth).mean()
    # small groups: about neutral (as in run 11); larger groups: a clear gain
    assert acc1 >= acc0 - 0.01 if size <= 3 else acc1 > acc0, (size, acc0, acc1)
    print(f"size {size:2d}: accuracy {acc0:.3f} -> {acc1:.3f}, rows changed {rep['share_changed']:.1%}, repeats {rep['repeats_before']} -> 0")

# 2. No repeats anywhere: nothing changes.
truth, groups, P = world(50, 6, 0.01)
cur = np.array(LABELS, dtype=object)[P.argmax(1)]
new, rep = fd_assign(cur.tolist(), LABELS, ["x"] * len(cur), P, groups)
assert rep["rows_changed"] == 0 and (new == cur).all()

# 3. Typography rules hold: a spaced em dash never gets a label outside the four allowed ones.
truth, groups, P = world(300, 6, 2.0)
texts = ["a \u2014 b" if i % 3 == 0 else "it\u2019s" if i % 3 == 1 else "plain" for i in range(len(truth))]
cur = np.array(LABELS, dtype=object)[P.argmax(1)]
new, rep = fd_assign(cur.tolist(), LABELS, texts, P, groups)
ok_spaced = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
for i, (a, b) in enumerate(zip(cur, new)):
    if a != b and i % 3 == 0:
        assert b in ok_spaced, (i, a, b)
    if a != b and i % 3 == 1:
        assert not b.startswith(("claude-", "glm-")), (i, a, b)
print("typography rules respected on", int((cur != new).sum()), "changed rows")

# 4. A later stage's override is kept unless it collides.
P = np.full((2, K), 0.01)
P[0, 0] = P[1, 1] = 0.8
P /= P.sum(1, keepdims=True)
cur = [LABELS[5], LABELS[1]]  # row 0 was overridden to label 5 by a later stage; no repeat
new, rep = fd_assign(cur, LABELS, ["x", "y"], P, np.array([0, 0]))
assert list(new) == cur
cur = [LABELS[1], LABELS[1]]  # both say label 1; row 1 owns it by score, row 0 falls back to label 0
new, rep = fd_assign(cur, LABELS, ["x", "y"], P, np.array([0, 0]))
assert list(new) == [LABELS[0], LABELS[1]], new

# 5. The notebook part: applies, validates, and leaves the file alone on any failure.
with tempfile.TemporaryDirectory() as tmp:
    out = str(pathlib.Path(tmp) / "submission.parquet")
    truth, groups, P = world(100, 6, 1.5)
    ids = [f"id{i:05d}" for i in range(len(truth))]
    cur = np.array(LABELS, dtype=object)[P.argmax(1)]

    def validate_submission(path):
        frame = pd.read_parquet(path)
        assert frame.columns.tolist() == ["id", "model"] and frame.id.tolist() == ids
        assert frame.model.isin(LABELS).all()
        return frame

    def run(**override):
        pd.DataFrame({"id": ids, "model": cur}).to_parquet(out, index=False)
        import time
        env = dict(FAST_COMMIT=False, OUT=out, NB_T0=time.time() - 3600, labels=LABELS, P_final=P,
                   query_df=pd.DataFrame({"id": ids, "text": ["plain"] * len(ids)}),
                   validate_submission=validate_submission)
        env.update(override)
        src = SOURCE.replace("_fd_g, _fd_source = fd_groups(len(_fd_sub), _fd_texts)", "_fd_g, _fd_source = TEST_GROUPS, 'test'")
        assert src != SOURCE
        env["TEST_GROUPS"] = groups
        exec(src, env)
        return pd.read_parquet(out).model.to_numpy()

    got = run()
    assert repeats(np.array([LABELS.index(x) for x in got]), groups) == 0 and (got != cur).any()
    assert (run(NB_T0=0.0) == cur).all()                       # too late in the run
    assert (run(P_final=P[:, :17]) == cur).all()               # wrong shape
    assert (run(labels=LABELS[:17]) == cur).all()              # bad label list
    # P_final missing entirely
    pd.DataFrame({"id": ids, "model": cur}).to_parquet(out, index=False)
    import time
    exec(SOURCE, dict(FAST_COMMIT=False, OUT=out, NB_T0=time.time(), labels=LABELS,
                      query_df=pd.DataFrame({"id": ids, "text": ["plain"] * len(ids)}),
                      validate_submission=validate_submission))
    assert (pd.read_parquet(out).model.to_numpy() == cur).all()
    assert not list(pathlib.Path(tmp).glob("*.tmp.parquet"))
# 6. fd_groups with the notebook's own capped_agglo (taken from the reference fork), TF-IDF path.
import json
import sys
import types

fork = HERE.parents[1] / "forks" / "0-738-kimi-atlas-adaptive-prompts-v3" / "0-738-kimi-atlas-adaptive-prompts-v3.ipynb"
cells = ["".join(c["source"]) for c in json.loads(fork.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
(code,) = [c for c in cells if c.startswith("%%writefile prompt_groups.py")]
module = types.ModuleType("prompt_groups")
exec(code.split("\n", 1)[1], module.__dict__)
sys.modules["prompt_groups"] = module
ns = {"FAST_COMMIT": True}
exec(SOURCE, ns)
words = [f"w{i}" for i in range(4000)]
texts, true_g = [], []
for g in range(120):
    topic = rng.choice(words, 25, replace=False)
    for _ in range(int(rng.integers(2, 7))):
        texts.append(" ".join(rng.choice(topic, 60)))
        true_g.append(g)
found, source = ns["fd_groups"](len(texts), texts)
true_g = np.array(true_g)
same = sum(len(set(true_g[found == c])) == 1 for c in np.unique(found)) / len(np.unique(found))
assert source == "tf-idf" and len(found) == len(texts) and np.bincount(found).max() <= 18
assert same > 0.95 and len(np.unique(found)) <= 130, (same, len(np.unique(found)))
print(f"fd_groups ({source}): {len(np.unique(found))} clusters for 120 true groups, {same:.0%} pure")
print("ALL SMOKE TESTS PASSED")
