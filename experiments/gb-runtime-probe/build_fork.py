"""Build lco-gb-runtime-probe = SM's lco-sm-744-edge + two inserted cells (runtime probe). Asserted; no other edit."""
import copy, json, pathlib, ast
HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "sm-744-edge" / "lco-sm-744-edge"
DST = HERE / "lco-gb-runtime-probe"
nb = json.loads((SRC / "lco-sm-744-edge.ipynb").read_text(encoding="utf-8"))
cells = nb["cells"]
src = lambda c: "".join(c["source"])
assert len(cells) == 66
assert src(cells[28]).rstrip().endswith('shutil.rmtree("/kaggle/working/deberta_v3_large", ignore_errors=True)')
assert src(cells[30]).startswith("# ---- ours: in a rehearsal the GLM likelihood stage is off ----")
assert src(cells[41]).count('NTL_KIMI="1" if USE_KIMI else "0"') == 1
assert src(cells[43]).count("if V1_ENABLED and not FAST_COMMIT:") == 1
assert src(cells[62]).startswith("# Verify a real predictions file on Kaggle's visible sample.")
assert src(cells[63]).count("result = validate_submission(OUT)") == 1
def cell(path):
    text = (HERE / path).read_text(encoding="utf-8").rstrip("\n")
    ast.parse(text)
    c = copy.deepcopy(cells[30]); c["source"] = text.splitlines(keepends=True); c["outputs"] = []; c["execution_count"] = None
    c.pop("id", None)
    return c
new = cells[:31] + [cell("probe_start_cell.py")] + cells[31:63] + [cell("probe_end_cell.py")] + cells[63:]
assert len(new) == 68
assert [src(c) for c in new[:31] + new[32:64] + new[65:]] == [src(c) for c in cells]
nb["cells"] = new
DST.mkdir(exist_ok=True)
(DST / "lco-gb-runtime-probe.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
meta = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
n = {k: len(v) for k, v in meta.items() if k.endswith("_sources")}
meta.update(id="nitramnaes/lco-gb-runtime-probe", title="lco-gb-runtime-probe", code_file="lco-gb-runtime-probe.ipynb")
assert meta["is_private"] is True and meta["enable_internet"] is False
(DST / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("built", len(new), "cells; sources", n)
