"""Copy a pulled public notebook into a private LCO fork with exact, asserted edits.

usage: python -I tools/make_fork.py SRC_DIR EXPERIMENT/DST_SLUG "TITLE" OLD NEW [OLD NEW ...]
Each OLD must occur exactly once across all code cells.
"""
import json, sys, pathlib

src, slug, title, *pairs = sys.argv[1:]
assert pairs and len(pairs) % 2 == 0
src = pathlib.Path(src)
meta = json.loads((src / "kernel-metadata.json").read_text(encoding="utf-8"))
nb = json.loads((src / meta["code_file"]).read_text(encoding="utf-8"))

for old, new in zip(pairs[::2], pairs[1::2]):
    old, new = old.encode().decode("unicode_escape"), new.encode().decode("unicode_escape")
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in "".join(c["source"])]
    n = sum("".join(c["source"]).count(old) for c in hits)
    assert n == 1, f"{old!r} found {n} times"
    c = hits[0]
    c["source"] = "".join(c["source"]).replace(old, new)
    print(f"edited: {old!r} -> {new!r}")

dst = pathlib.Path("experiments") / slug
dst.mkdir(parents=True, exist_ok=True)
code_file = f"{pathlib.Path(slug).name}.ipynb"
(dst / code_file).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
meta.pop("id_no", None)
meta.update(id=f"nitramnaes/{pathlib.Path(slug).name}", title=title, code_file=code_file,
            is_private=True, enable_internet=False, enable_gpu=True, machine_shape="NvidiaTeslaT4")
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", dst, "sources:", len(meta["dataset_sources"]), len(meta["kernel_sources"]), len(meta["model_sources"]))
