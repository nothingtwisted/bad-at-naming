"""Build lco-sm-744-r60 + public 27B 'closest' reader in place of GSQ (one stage swap, share S).

usage: python -I experiments/sm-27b-closest/build_r6c.py --share 0.3 --slug lco-sm-744-r60-r6c30 [--rehearsal 300] [--deadline-h 5.5]
"""
import argparse, json, pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--share", type=float, required=True)
ap.add_argument("--slug", required=True)
ap.add_argument("--base", default="experiments/sm-744-edge/lco-sm-744-r60")
ap.add_argument("--rehearsal", type=int, default=0)
ap.add_argument("--deadline-h", type=float, default=5.5)
ap.add_argument("--fam-w", type=float, default=0.0)
a = ap.parse_args()

root = pathlib.Path(__file__).resolve().parents[2]
src = root / a.base
meta = json.loads((src / "kernel-metadata.json").read_text(encoding="utf-8"))
nb = json.loads((src / meta["code_file"]).read_text(encoding="utf-8"))
code = lambda c: "".join(c["source"])


def edit(old, new):
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in code(c)]
    assert sum(code(c).count(old) for c in hits) == 1, f"{old[:60]!r} not unique"
    hits[0]["source"] = code(hits[0]).replace(old, new)


edit('''        Q27 = _gs.run(
            a.gsq_dir,
            test["id"].astype(str).tolist(),
            test.text.tolist(),
            Gte,
            a.gsq_work,
            LABELS,
            log,
        )
''', '''        import r6c_stage as _r6  # [ours] public Qwen3.8-27B 'closest' reader (tarunnn123, Apache-2.0) replaces GSQ
        Q27, _r6ok = _r6.run(
            os.path.join(a.gsq_dir, "name-that-llm-artifacts", "qwen38-offline-linux"),
            test["id"].astype(str).tolist(),
            test.text.tolist(),
            "/kaggle/temp/r6c",
            LABELS,
            log,
            deadline=float(os.environ.get("R6C_DEADLINE", "0")),
        )
        Q27[~_r6ok] = P[~_r6ok]  # [ours] rows left unscored at the deadline keep the blend
''')
edit('''        "--gsq_share",
        "0.0325",''', f'''        "--gsq_share",
        "{a.share}",  # [ours] was 0.0325 (GSQ)''')
edit("if not FAST_COMMIT:\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]",
     f"if not FAST_COMMIT:\n    os.environ['R6C_DEADLINE'] = str(NB_T0 + {a.deadline_h} * 3600)  # [ours] r6c stops scoring here\n"
     "    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]")
if a.rehearsal:
    edit("REHEARSAL_N = 0", f"REHEARSAL_N = {a.rehearsal}")

stage_dir = pathlib.Path(__file__).resolve().parent / "stage"
gi = next(i for i, c in enumerate(nb["cells"]) if code(c).startswith("%%writefile gsq_stage.py"))
for k, name in enumerate(("r6c_stage.py", "r6c_infer.py")):
    nb["cells"].insert(gi + 1 + k, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                    "source": f"%%writefile {name}\n" + (stage_dir / name).read_text(encoding="utf-8")})

if a.fam_w > 0:
    pi = [i for i, c in enumerate(nb["cells"]) if code(c).startswith("# ---- ours: part 3")]
    assert len(pi) == 1
    cell = (stage_dir / "fam_rerank_cell.py").read_text(encoding="utf-8").replace("__W__", str(a.fam_w))
    nb["cells"].insert(pi[0] + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell})

dst = root / "experiments" / "sm-27b-closest" / a.slug
dst.mkdir(parents=True, exist_ok=True)
meta.update(id=f"nitramnaes/{a.slug}", title=a.slug, code_file=f"{a.slug}.ipynb", is_private=True, enable_internet=False)
for d in ("tarunnn123/ntl-run6a-closest-fold0", "nischaydnk/ntl-27b-nf4-shard1", "nischaydnk/ntl-27b-nf4-shard2",
          "nischaydnk/ntl-27b-nf4-shard3", "nischaydnk/ntl-27b-nf4-shard4", "takasuh168/qwen38-27b-nf4-name-that-llm"):
    if d not in meta["dataset_sources"]:
        meta["dataset_sources"].append(d)
(dst / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", dst, "| share", a.share, "| rehearsal", a.rehearsal, "| datasets", len(meta["dataset_sources"]))
