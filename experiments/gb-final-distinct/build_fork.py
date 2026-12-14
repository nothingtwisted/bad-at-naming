"""Build our forks: each reference 0.738 notebook plus ONE added code cell (final_distinct_cell.py),
inserted just before its last `validate_submission(OUT)` cell. Nothing else changes.

usage (from the repo root): python -I experiments/gb-final-distinct/build_fork.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
ANCHOR = "result = validate_submission(OUT)"
FORKS = {  # our slug -> reference notebook folder under forks/
    "lco-fa-distinct": "name-that-llm-0-738-explained-readers-glm-kimi",  # banany338, base of the SM Sinkhorn runs
    "lco-fb-distinct": "0-738-kimi-atlas-adaptive-prompts-v3",            # kalidenaiarys V3
}

for SLUG, folder in FORKS.items():
    SRC = ROOT / "forks" / folder
    meta = json.loads((SRC / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((SRC / meta["code_file"]).read_text(encoding="utf-8"))
    cell_code = (HERE / "final_distinct_cell.py").read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in cell_code)
    compile(cell_code, "final_distinct_cell.py", "exec")

    hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and ANCHOR in "".join(c["source"])]
    assert len(hits) == 1, hits
    before = len(nb["cells"])
    nb["cells"].insert(hits[0], {"cell_type": "code", "execution_count": None, "metadata": {},
                                 "outputs": [], "source": cell_code})
    assert len(nb["cells"]) == before + 1 and ANCHOR in "".join(nb["cells"][hits[0] + 1]["source"])

    dst = HERE / SLUG
    dst.mkdir(exist_ok=True)
    (dst / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta.pop("id_no", None)
    meta.update(id=f"nitramnaes/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb",
                is_private=True, enable_internet=False, enable_gpu=True, machine_shape="NvidiaTeslaT4")
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("inserted before code cell", hits[0], "| cells", before, "->", len(nb["cells"]))
    print("sources:", len(meta["dataset_sources"]), len(meta["kernel_sources"]), len(meta["model_sources"]))
