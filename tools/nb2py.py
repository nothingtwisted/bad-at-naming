import json, sys, pathlib
for p in sys.argv[1:]:
    nb = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    out = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        out.append(f"# %% [{i}] {c['cell_type']} ({len(src)} chars)\n{src if c['cell_type']=='code' else '# ' + src[:400].replace(chr(10), chr(10)+'# ')}\n")
    pathlib.Path(p).with_suffix(".py.txt").write_text("\n".join(out), encoding="utf-8")
    print(p, len(nb["cells"]), "cells")
