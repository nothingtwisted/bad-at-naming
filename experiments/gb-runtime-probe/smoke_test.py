"""Synthetic check of the two probe cells (no competition data): both modes, every bin."""
import pathlib, random, tempfile, os, time
import pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
LABELS = sorted(f"model-{i:02d}" for i in range(18))
random.seed(0)
ids = [f"{random.getrandbits(48):012x}" for _ in range(4000)]
frame = pd.DataFrame({"id": ids, "model": [random.choice(LABELS[1:]) for _ in ids]})
for fast, hours in [(True, 0), (False, 4.2), (False, 5.2), (False, 6.7), (False, 7.6), (False, 8.4)]:
    d = tempfile.mkdtemp(); out = os.path.join(d, "submission.parquet"); frame.to_parquet(out, index=False)
    g = dict(VALID_LABELS=LABELS, FAST_COMMIT=fast, OUT=out, NB_T0=time.time() - hours * 3600, V1_ENABLED=True, USE_KIMI=True, USE_ATLAS=True)
    exec((HERE / "probe_start_cell.py").read_text(encoding="utf-8"), g)
    exec((HERE / "probe_end_cell.py").read_text(encoding="utf-8"), g)
    got = pd.read_parquet(out)
    assert got.id.tolist() == ids and got.model.isin(LABELS).all()
    share = (got.model == frame.model).mean()
    if fast:
        assert share == 1.0 and g["V1_ENABLED"] and g["USE_KIMI"] and g["USE_ATLAS"]
    else:
        k = g["PROBE_K"]; assert abs(share - k / 8) < 0.03, (k, share)
        assert not g["V1_ENABLED"] and not g["USE_KIMI"] and not g["USE_ATLAS"] and g["report"]["status"] == "probe_off"
    print("ok", "preview" if fast else f"{hours} h -> k={g['PROBE_K']}, kept share {share:.3f}")
print("SMOKE TEST PASSED")
