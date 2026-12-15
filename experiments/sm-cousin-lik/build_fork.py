"""Build the cousin-likelihood fork of banany338 0.738.

usage: python -I experiments/sm-cousin-lik/build_fork.py RESERVE_S CONFIG_JSON [SLUG]
RESERVE_S: seconds taken from the stack's deadlines (GLM V1, Kimi, CLM, ATLAS) for the cousin stage.
CONFIG_JSON: e.g. '{"gptoss": 0.3}' (alpha per cousin; omitted cousins are off).
"""
import json, sys, pathlib

reserve = int(sys.argv[1])
alphas = json.loads(sys.argv[2])
slug = sys.argv[3] if len(sys.argv) > 3 else "lco-fa-cousin"
here = pathlib.Path(__file__).parent
src = pathlib.Path("forks/name-that-llm-0-738-explained-readers-glm-kimi")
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
    print("edited:", old, "->", new)

lab = {"gptoss": "gpt", "gemma4": "gemini"}
pattern = {"gptoss": "gpt-oss-20b", "gemma4": "gemma-4-12b-it"}
batch = {"gptoss": 2, "gemma4": 2}
cfg = {"cousins": {t: {"alpha": float(al), "lab": lab[t], "model_pattern": pattern[t], "batch": batch[t],
                       "max_change_frac": 0.35} for t, al in alphas.items()}}

writefile = "%%writefile cousin_apply.py\n" + (here / "cousin_apply.py").read_text(encoding="utf-8")
runner = f'''# [ours] Cousin likelihood stage: re-rank siblings inside a lab with an open-weight model from that lab.
if not FAST_COMMIT:
    import glob as _glob, json as _json, subprocess as _sp
    cousin_report = {{"status": "skipped"}}
    try:
        _cfg = {json.dumps(cfg)}
        _heads = sorted(_glob.glob("/kaggle/input/**/cousin_heads.json", recursive=True))
        assert _heads, "cousin_heads.json not attached"
        _deadline = NB_T0 + 9 * 3600 - 420
        if _deadline - time.time() < 600:
            raise TimeoutError(f"only {{_deadline - time.time():.0f}}s left")
        assert len(refined_lp) == len(query_df) and query_df.id.astype(str).tolist() == pd.read_parquet(OUT).id.tolist()
        np.savez("/kaggle/temp/cousin_refined.npz", logits=np.asarray(refined_lp, dtype=np.float64),
                 labels=np.asarray(labels).astype(str))
        Path("/kaggle/temp/cousin_cfg.json").write_text(_json.dumps(_cfg))
        _cand, _rep = "/kaggle/temp/cousin_candidate.parquet", "/kaggle/temp/cousin_report.json"
        _sp.run([sys.executable, "cousin_apply.py", "--test", V1_TEST_CSV, "--current", OUT,
                 "--refined", "/kaggle/temp/cousin_refined.npz", "--heads", _heads[0],
                 "--config", "/kaggle/temp/cousin_cfg.json", "--candidate", _cand, "--report", _rep,
                 "--deadline", repr(_deadline)], timeout=max(60, _deadline + 120 - time.time()))
        cousin_report = _json.loads(Path(_rep).read_text())
        if cousin_report.get("status") == "candidate":
            _new, _old = validate_submission(_cand), validate_submission(OUT)
            assert _new.id.tolist() == _old.id.tolist()
            os.replace(_cand, OUT)
            cousin_report["status"] = "applied"
    except Exception as _e:  # noqa: BLE001  any failure keeps the validated file
        cousin_report = {{"status": "error", "reason": repr(_e)[:300]}}
    print("COUSIN STAGE", cousin_report, flush=True)
'''
i = None if not alphas else next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "compare_final_pairs(" in code(c)
         and "if not FAST_COMMIT" in code(c))
new_cells = [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}
             for s in (writefile, runner)]
if alphas:
    nb["cells"][i + 1:i + 1] = new_cells
    print("inserted 2 cells after cell", i)
else:
    print("no cousin stage: time-margin fork only")

dst = (here if alphas else here.parent / "sm-margin") / slug
dst.mkdir(exist_ok=True)
(dst / f"{slug}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
meta.pop("id_no", None)
meta.update(id=f"nitramnaes/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True,
            enable_internet=False, enable_gpu=True, machine_shape="NvidiaTeslaT4")
models = {"gptoss": "danielhanchen/gpt-oss-20b/transformers/default/1",
          "gemma4": "google/gemma-4/transformers/gemma-4-12b-it/2"}
meta["model_sources"] = meta["model_sources"] + [models[t] for t in alphas]
if alphas:
    meta["kernel_sources"] = meta["kernel_sources"] + ["nitramnaes/lco-cousin-lik"]
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", dst, cfg)
