"""Build the edge-guard fork of the public 0.744 (GB).

usage: python -I experiments/gb-edge-guard/build_fork.py [SLUG]
One inserted cell (edge_guard_cell.py) and four asserted edits, one per optional late stage.
"""
import json, pathlib, sys

slug = sys.argv[1] if len(sys.argv) > 1 else "lco-744-edge"
here = pathlib.Path(__file__).parent
src = pathlib.Path("forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl")
meta = json.loads((src / "kernel-metadata.json").read_text(encoding="utf-8"))
nb = json.loads((src / meta["code_file"]).read_text(encoding="utf-8"))
code = lambda c: "".join(c["source"])

def edit(old, new, also_append=None):
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in code(c)]
    assert len(hits) == 1 and code(hits[0]).count(old) == 1, (old, len(hits))
    text = code(hits[0]).replace(old, new)
    if also_append:
        assert text.rstrip().endswith(")"), "cell does not end with the stage call"
        text = text.rstrip() + "\n" + also_append + "\n"
    hits[0]["source"] = text
    return hits[0]

# GLM likelihood stage: raise inside its own try, so its fallback path writes the report and keeps OUT
glm = edit(
    "            subprocess.run(_cmd,env=V1_ENV,check=True)\n",
    "            if not edge_open(\"glm\"):  # [ours]\n"
    "                raise TimeoutError(\"edge guard: GLM stage not started\")\n"
    "            _eg = edge_begin(\"glm\")  # [ours]\n"
    "            try:\n"
    "                subprocess.run(_cmd,env=V1_ENV,check=True)\n"
    "            finally:\n"
    "                edge_end(_eg)\n",
)
# Kimi: the cell's default report stays "disabled" when not started
edit(
    "    if USE_KIMI:\n        from kimi_apply import run as run_kimi\n",
    "    if USE_KIMI and edge_open(\"kimi\"):  # [ours]\n        _eg = edge_begin(\"kimi\")  # [ours]\n        from kimi_apply import run as run_kimi\n",
    also_append="        edge_end(_eg)  # [ours]",
)
# GPT class-LM reader
edit(
    "    _clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)",
    "    if edge_open(\"clm\"):  # [ours]\n"
    "        _eg = edge_begin(\"clm\")\n"
    "        _clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)\n"
    "        edge_end(_eg)\n"
    "    else:\n"
    "        _clm_report = {\"status\": \"skipped\", \"reason\": \"edge guard: not started\"}",
)
# ATLAS duel
edit(
    "    if USE_ATLAS:\n        from duel_apply import run as compare_final_pairs\n",
    "    if USE_ATLAS and edge_open(\"atlas\"):  # [ours]\n        _eg = edge_begin(\"atlas\")  # [ours]\n        from duel_apply import run as compare_final_pairs\n",
    also_append="        edge_end(_eg)  # [ours]",
)
# the helper cell goes right before the GLM stage cell
i = nb["cells"].index(glm)
nb["cells"].insert(i, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": (here / "edge_guard_cell.py").read_text(encoding="utf-8")})

dst = here / slug
dst.mkdir(exist_ok=True)
(dst / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
meta.pop("id_no", None)
meta.update(id=f"nitramnaes/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True,
            enable_internet=False, enable_gpu=True, machine_shape="NvidiaTeslaT4")
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", dst)
