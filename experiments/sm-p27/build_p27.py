"""paysis/ntl-743-pub27lp20 (public 0.752) + our edge guard (reserve R min) + optional weight edits.

usage: python -I experiments/sm-p27/build_p27.py --slug lco-sm-p27-r60 [--owner nitramnaes] [--reserve 60]
       [--r27-w 2.0] [--atlas-w 0.44] [--rehearsal 300]
"""
import argparse, json, pathlib, sys

here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "sm-744-edge"))
import build_fork as bf

ap = argparse.ArgumentParser()
ap.add_argument("--slug", required=True)
ap.add_argument("--owner", default="nitramnaes")
ap.add_argument("--reserve", type=float, default=60.0)
ap.add_argument("--r27-w", type=float, default=2.0)
ap.add_argument("--atlas-w", type=float, default=0.44)
ap.add_argument("--rehearsal", type=int, default=0)
a = ap.parse_args()

bf.SOURCES["p27"] = "forks/paysis-ntl-743-pub27lp20"
bf.PROD_SLUGS.add(a.slug) if not a.rehearsal else None
dst = bf.build_fork(base="p27", slug=a.slug, rehearsal=a.rehearsal, out_root=here)

meta = json.loads((dst / "kernel-metadata.json").read_text(encoding="utf-8"))
nbp = dst / meta["code_file"]
nb = json.loads(nbp.read_text(encoding="utf-8"))
code = lambda c: "".join(c["source"])


def edit(old, new):
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in code(c)]
    assert len(hits) == 1 and code(hits[0]).count(old) == 1, f"{old[:70]!r}: {len(hits)} cells"
    hits[0]["source"] = code(hits[0]).replace(old, new)


edit("EDGE_RESERVE_MIN = 20.0", f"EDGE_RESERVE_MIN = {a.reserve}  # [ours] was 20")
if a.r27_w != 2.0:
    edit("R27_WHEEL_ASSETS, \"w\": 2.0,", f"R27_WHEEL_ASSETS, \"w\": {a.r27_w},")
if a.atlas_w != 0.44:
    edit("WEIGHT = 0.44", f"WEIGHT = {a.atlas_w}")

nbp.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
meta.update(id=f"{a.owner}/{a.slug}")
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("final", dst, meta["id"], "reserve", a.reserve, "r27_w", a.r27_w, "atlas_w", a.atlas_w)
import subprocess
subprocess.run([sys.executable, str(here.parents[1] / "tools/nb2py.py"), str(nbp)], check=True)
