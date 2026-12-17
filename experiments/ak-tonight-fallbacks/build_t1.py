"""T1: timeout-safe r6c. SM's build_r6c.py (r60 + public 27B closest reader, share S) plus two runtime edits:
EDGE_RESERVE_MIN 60 -> 90 (and the matching tie-break reserve), 27B scoring deadline NB_T0 + 5.5 h -> 5.0 h.
Kernel id goes to akennedy1947 (team account), private, internet off.

usage: python -I experiments/ak-tonight-fallbacks/build_t1.py --share 0.15 [--rehearsal 300] [--reserve 90] [--deadline-h 5.0]
"""
import argparse, json, pathlib, shutil, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--share", type=float, required=True)
ap.add_argument("--rehearsal", type=int, default=0)
ap.add_argument("--reserve", type=int, default=90)
ap.add_argument("--deadline-h", type=float, default=5.0)
ap.add_argument("--fam-w", type=float, default=0.0)
a = ap.parse_args()

root = pathlib.Path(__file__).resolve().parents[2]
slug = f"lco-ak-r6c{round(a.share * 100)}-r{a.reserve}" + (f"-fam{round(a.fam_w * 100)}" if a.fam_w else "") \
       + ("-rehearsal" if a.rehearsal else "")
tmp = "tmp-" + slug
cmd = [sys.executable, "-I", str(root / "experiments/sm-27b-closest/build_r6c.py"), "--share", str(a.share),
       "--slug", tmp, "--deadline-h", str(a.deadline_h), "--fam-w", str(a.fam_w)]
if a.rehearsal:
    cmd += ["--rehearsal", str(a.rehearsal)]
subprocess.run(cmd, check=True)

src = root / "experiments/sm-27b-closest" / tmp
dst = pathlib.Path(__file__).resolve().parent / slug
if dst.exists():
    shutil.rmtree(dst)
shutil.move(str(src), str(dst))
(dst / f"{tmp}.ipynb").rename(dst / f"{slug}.ipynb")

nb_path = dst / f"{slug}.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))
code = lambda c: "".join(c["source"])


def edit(old, new):
    hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in code(c)]
    assert sum(code(c).count(old) for c in hits) == 1, f"{old[:60]!r} not unique"
    hits[0]["source"] = code(hits[0]).replace(old, new)


edit("EDGE_RESERVE_MIN = 60.0  # [ours r60]", f"EDGE_RESERVE_MIN = {a.reserve:.1f}  # [ours T1, was 60] [ours r60]")
edit("_left_min = (NB_T0 + 9 * 3600 - 60 * 60 - _time.time()) / 60",
     f"_left_min = (NB_T0 + 9 * 3600 - {a.reserve} * 60 - _time.time()) / 60  # [ours T1, was 60 * 60]")
nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

meta_path = dst / "kernel-metadata.json"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
meta.update(id=f"akennedy1947/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True, enable_internet=False)
meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("built", dst)
