"""Build lco-gb-clock-probe: our own one-cell notebook with the 0.744's inputs attached (metadata copied from SM's fork)."""
import ast, json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "sm-744-edge" / "lco-sm-744-edge"
DST = HERE / "lco-gb-clock-probe"
ref = json.loads((SRC / "lco-sm-744-edge.ipynb").read_text(encoding="utf-8"))
code = (HERE / "clock_probe_cell.py").read_text(encoding="utf-8").rstrip("\n"); ast.parse(code)
md = "**Clock probe (team Bad at Naming, GB). Not a score attempt.** Our own code: a one-minute TF-IDF baseline with the 0.744 pipeline's inputs attached, to time Kaggle's overhead around a scored run."
nb = dict(cells=[dict(cell_type="markdown", metadata={}, source=[md]),
                 dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=code.splitlines(keepends=True))],
          metadata=ref["metadata"], nbformat=ref["nbformat"], nbformat_minor=ref["nbformat_minor"])
(DST / "lco-gb-clock-probe.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
meta = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
meta.update(id="nitramnaes/lco-gb-clock-probe", title="lco-gb-clock-probe", code_file="lco-gb-clock-probe.ipynb")
assert meta["is_private"] is True and meta["enable_internet"] is False
(DST / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("built; sources", {k: len(v) for k, v in meta.items() if k.endswith("_sources")})
