"""Synthetic smoke test: record_gpt_views -> corroborate_gpt, extracted from the built notebook. No competition data."""
import ast, json, os, sys, tempfile, textwrap
import numpy as np

nbp = sys.argv[1] if len(sys.argv) > 1 else "experiments/ak-clm-agree-gate/lco-ak-744-clmgate/lco-ak-744-clmgate.ipynb"
cells = ["".join(c["source"]) for c in json.load(open(nbp, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]

def grab(name):
    for c in cells:
        body = "\n".join(l for l in c.splitlines() if not l.startswith("%%"))
        try:
            tree = ast.parse(textwrap.dedent(body))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(textwrap.dedent(body), node)
    raise KeyError(name)

g = {"np": np, "os": os}
exec(grab("record_gpt_views"), g)
exec(textwrap.dedent(grab("corroborate_gpt")), g)
record, corroborate = g["record_gpt_views"], g["corroborate_gpt"]

G = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
LABELS = ["claude-x"] + G + ["gemini-y"]          # full label order with GPT cols not first
n = 6
ids = np.array([f"r{i}" for i in range(n)])
L = lambda *v: np.log(np.array(v, float))
# rows: 0 keep (all agree on luna), 1 0.40 flips too -> new, 2 blend view disagrees -> new,
#       3 dispute involves 5.5 -> new, 4 native not finite -> new, 5 no change -> stays
prior = np.stack([L(.1,.5,.3,.1), L(.1,.5,.3,.1), L(.1,.5,.3,.1), L(.5,.3,.1,.1), L(.1,.5,.3,.1), L(.1,.5,.3,.1)])
tag   = np.array([[.15,.2,.55,.1],[.01,.04,.9,.05],[.15,.2,.55,.1],[.02,.1,.8,.08],[.15,.2,.55,.1],[.1,.6,.2,.1]])  # 0.60 flips 0-4, 0.40 flips only 1 and 3
full_ = np.array(G)[(prior + 0.60*np.log(tag+1e-9)).argmax(1)]
old   = np.array(["gpt-5.6-luna"]*3 + ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-luna"])
blend4 = np.tile([.1,.6,.2,.1], (n,1)); blend4[2] = [.1,.2,.6,.1]
native4 = np.tile([.1,.6,.2,.1], (n,1)).astype(float)
finite = np.ones(n, bool); finite[4] = False

def widen(x4):  # put the 4 GPT columns into the full label order
    out = np.full((len(x4), len(LABELS)), 0.01); out[:, 1:5] = x4; return out

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "final-logits.npz")
    try:
        corroborate(path, ids, G, np.arange(n), prior, tag, old, full_); raise SystemExit("FAIL: no file should raise")
    except FileNotFoundError:
        print("ok: missing views file raises (CLM falls back to plain 0.60)")
    record(path, ids, LABELS, widen(blend4), np.stack([widen(native4)]*3), finite)
    assert os.path.isfile(path + ".gpt-views.npz") and not os.path.exists(path + ".gpt-views.npz.part.npz")
    res = corroborate(path, ids, G, np.arange(n), prior, tag, old, full_)
    print("full 0.60:", full_.tolist()); print("gated    :", res.tolist())
    expect = ["gpt-5.6-luna", full_[1], full_[2], full_[3], full_[4], full_[5]]
    assert all(full_[i] != old[i] for i in range(5)) and full_[5] == old[5]
    assert res.tolist() == list(expect), "gate logic mismatch"
    assert np.all((res == full_) | (res == old))
    try:
        corroborate(path, ids[::-1], G, np.arange(n), prior, tag, old, full_); raise SystemExit("FAIL")
    except ValueError:
        print("ok: id order mismatch raises")
print("SMOKE TEST PASSED")
