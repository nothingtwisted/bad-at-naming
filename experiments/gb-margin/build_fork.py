"""Build a time-margin fork of the kalidenaiarys 0.738 V3 notebook (GB).

usage: python -I experiments/gb-margin/build_fork.py RESERVE_S [SLUG]
Takes RESERVE_S seconds off the stack's four clock deadlines (GLM V1, Kimi, CLM, ATLAS).
Same four edits as SM's experiments/sm-cousin-lik/build_fork.py, on the other base notebook.
"""
import json, pathlib, sys

reserve = int(sys.argv[1])
slug = sys.argv[2] if len(sys.argv) > 2 else f"lco-fb-margin{reserve // 60}"
here = pathlib.Path(__file__).parent
src = pathlib.Path("forks/0-738-kimi-atlas-adaptive-prompts-v3")
meta = json.loads((src / "kernel-metadata.json").read_text(encoding="utf-8"))
nb = json.loads((src / meta["code_file"]).read_text(encoding="utf-8"))
code = lambda c: "".join(c["source"])

edits = [
    ("        8.8  # all V1 work ends", f"        {8.8 - reserve / 3600:.3f}  # [ours] -{reserve}s margin; all V1 work ends"),
    ("seconds = started + 9 * 3600 - 1800 - time.time()", f"seconds = started + 9 * 3600 - 1800 - {reserve} - time.time()"),
    ("_hard_end = nb_t0 + 9 * 3600 - 300", f"_hard_end = nb_t0 + 9 * 3600 - 300 - {reserve}"),
    ("seconds = started + 9 * 3600 - FINAL_RESERVE - time.time()", f"seconds = started + 9 * 3600 - FINAL_RESERVE - {reserve} - time.time()"),
]
for old, new in edits:
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in code(c)]
    assert sum(code(c).count(old) for c in hits) == 1, old
    hits[0]["source"] = code(hits[0]).replace(old, new)
    print("edited:", old.strip(), "->", new.strip())

dst = here / slug
dst.mkdir(exist_ok=True)
(dst / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
meta.pop("id_no", None)
meta.update(id=f"nitramnaes/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True,
            enable_internet=False, enable_gpu=True, machine_shape="NvidiaTeslaT4")
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", dst)
