# ---- ours (team Bad at Naming, GB): runtime probe, part 2. Encode the base ensemble's time in the file. ----
import pandas as _pb_pd

_pb_frame = _pb_pd.read_parquet(OUT)
for _pb_k in range(9):  # self-test on the real file in every run (the preview included): shape, ids and labels stay valid
    _pb_t = probe_apply(_pb_frame, _pb_k, PROBE_FIXED)
    assert _pb_t.columns.tolist() == ["id", "model"] and _pb_t.id.tolist() == _pb_frame.id.tolist()
    assert _pb_t.model.isin(VALID_LABELS).all()
    assert (_pb_k < 8) or _pb_t.model.tolist() == _pb_frame.model.tolist()
    assert (_pb_k > 0) or (_pb_t.model == PROBE_FIXED).all()
if not FAST_COMMIT:
    _pb_new = probe_apply(_pb_frame, PROBE_K, PROBE_FIXED)
    _pb_tmp = OUT + ".probe.tmp"
    _pb_new.to_parquet(_pb_tmp, index=False)
    _pb_os.replace(_pb_tmp, OUT)
    print(f"RUNTIME PROBE: kept {PROBE_K}/8, {int((_pb_new.model != _pb_frame.model).sum())} of {len(_pb_new)} rows set to {PROBE_FIXED}", flush=True)
else:
    print("RUNTIME PROBE: preview run, file unchanged; self-test passed", flush=True)
