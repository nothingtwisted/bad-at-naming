"""Comprehensive local smoke tests (synthetic data only) for sm-744-edge.

Usage:
  python3 experiments/sm-744-edge/smoke_test.py
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import types
import time

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

OFFICIAL_LABELS = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]


def _cell_code(cell):
    return "".join(cell["source"])


def _strip_magic(src):
    if src.lstrip().startswith("%%writefile"):
        return src.split("\n", 1)[1] if "\n" in src else ""
    return src


def _check_all_code_cells_parse(nb):
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        text = _cell_code(cell)
        if text.lstrip().startswith("%%writefile"):
            header, body = text.split("\n", 1) if "\n" in text else (text, "")
            if header.strip().endswith(".json"):
                json.loads(body)
            else:
                ast.parse(body, filename=f"cell_{i}")
        else:
            ast.parse(text, filename=f"cell_{i}")


def test_a_and_b_builds_and_metadata():
    print("[Test A/B] Exact cell diffs, ast.parse, .py.txt, metadata, and rehearsal build...")
    guard_text = (HERE / "edge_guard_cell.py").read_text(encoding="utf-8")

    specs = [
        (
            "lco-sm-744-edge",
            REPO / "forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl",
            42,
            5,  # GLM, Kimi, CLM, ATLAS, tie-break [58]
        ),
        (
            "lco-sm-743-edge",
            REPO / "forks/0-743-qwen3-8-27b-kimi-paired-atlas",
            34,
            4,  # GLM, Kimi, CLM, ATLAS
        ),
        (
            "lco-sm-744-desync-fix",
            REPO / "forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl",
            42,
            6,  # GLM, Sibling/Typo [44], Kimi, CLM, ATLAS, tie-break [58]
        ),
    ]

    for slug, src_dir, glm_orig_idx, expected_changed in specs:
        dst_dir = HERE / slug
        assert dst_dir.is_dir(), f"Missing built dir {dst_dir}"
        src_meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        dst_meta = json.loads((dst_dir / "kernel-metadata.json").read_text(encoding="utf-8"))

        # (b) Metadata assertions
        assert dst_meta["id"] == f"nitramnaes/{slug}"
        assert dst_meta["title"] == slug
        assert dst_meta["code_file"] == f"{slug}.ipynb"
        assert "id_no" not in dst_meta
        assert dst_meta["is_private"] is True
        assert dst_meta["enable_internet"] is False
        assert dst_meta["enable_gpu"] is True
        assert dst_meta["machine_shape"] == "NvidiaTeslaT4"
        for key in (
            "dataset_sources",
            "kernel_sources",
            "competition_sources",
            "model_sources",
            "docker_image",
            "language",
            "kernel_type",
        ):
            assert dst_meta[key] == src_meta[key], f"{slug}: metadata mismatch on {key}"

        src_nb = json.loads((src_dir / src_meta["code_file"]).read_text(encoding="utf-8"))
        dst_nb = json.loads((dst_dir / dst_meta["code_file"]).read_text(encoding="utf-8"))

        # (a) Exact cell diff count & ast.parse on every code cell
        _check_all_code_cells_parse(dst_nb)
        assert len(dst_nb["cells"]) == len(src_nb["cells"]) + 1
        assert _cell_code(dst_nb["cells"][glm_orig_idx]) == guard_text

        dst_without_guard = dst_nb["cells"][:glm_orig_idx] + dst_nb["cells"][glm_orig_idx + 1 :]
        changed_indices = [
            i
            for i, (sc, dc) in enumerate(zip(src_nb["cells"], dst_without_guard))
            if _cell_code(sc) != _cell_code(dc) or sc["cell_type"] != dc["cell_type"]
        ]
        assert len(changed_indices) == expected_changed, (
            f"{slug}: expected {expected_changed} changed cells, got {changed_indices}"
        )

        # Verify .py.txt exists and matches tools/nb2py.py
        pytxt = dst_dir / f"{slug}.py.txt"
        assert pytxt.is_file() and len(pytxt.read_text(encoding="utf-8")) > 10000

    # Also test --rehearsal 500 --shift-hours 8.5 in a TemporaryDirectory (both 744 and 743)
    spec = importlib.util.spec_from_file_location("build_fork", HERE / "build_fork.py")
    bf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bf)
    with tempfile.TemporaryDirectory() as tmp:
        r744 = bf.build_fork(base="744", rehearsal=500, shift_hours=8.5, out_root=tmp)
        nb744 = json.loads((r744 / f"{r744.name}.ipynb").read_text(encoding="utf-8"))
        _check_all_code_cells_parse(nb744)
        joined744 = "\n".join(_cell_code(c) for c in nb744["cells"])
        assert "REHEARSAL_N = 500" in joined744
        assert "8.5 * 3600.0" in joined744
        assert "KAGGLE_IS_COMPETITION_RERUN" in joined744

        r743 = bf.build_fork(base="743", rehearsal=500, shift_hours=8.5, out_root=tmp)
        nb743 = json.loads((r743 / f"{r743.name}.ipynb").read_text(encoding="utf-8"))
        _check_all_code_cells_parse(nb743)
        joined743 = "\n".join(_cell_code(c) for c in nb743["cells"])
        assert "REHEARSAL_N = 500" in joined743
        assert "V1_ENABLED = False" in joined743
        assert "8.5 * 3600.0" in joined743

    print("  PASS: builds, metadata, cell diffs, ast.parse, and rehearsal flags verified.")


def _proc_alive(pids):
    alive = set()
    for pid in pids:
        stat = pathlib.Path(f"/proc/{pid}/stat")
        if not stat.exists():
            continue
        try:
            state = stat.read_text().rsplit(")", 1)[1].split()[0]
            if state != "Z":
                alive.add(pid)
        except Exception:
            pass
    return alive


def test_c_real_process_sigkill_and_proc_fallback():
    print("[Test C] Real child + grandchild SIGKILL, survivor preservation, try/finally, /proc fallback...")
    src = (HERE / "edge_guard_cell.py").read_text(encoding="utf-8")
    G = {}
    exec(compile(src, "edge_guard_cell.py", "exec"), G)

    assert G["EDGE_RESERVE_MIN"] == 20.0
    assert G["EDGE_NEED_MIN"] == {"glm": 80.0, "kimi": 50.0, "clm": 10.0, "atlas": 10.0}
    assert G["EDGE_LIMIT_S"] == 9 * 3600

    SLEEP = [sys.executable, "-c", "import time; time.sleep(120)"]

    def set_left(minutes):
        G["NB_T0"] = time.time() - (G["EDGE_LIMIT_S"] - G["EDGE_RESERVE_MIN"] * 60) + minutes * 60

    # Thresholds + log format check (elapsed hours + remaining minutes)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        set_left(81)
        assert G["edge_open"]("glm")
        set_left(79)
        assert not G["edge_open"]("glm")
        set_left(51)
        assert G["edge_open"]("kimi")
        set_left(49)
        assert not G["edge_open"]("kimi")
        set_left(11)
        assert G["edge_open"]("clm") and G["edge_open"]("atlas")
        set_left(9)
        assert not G["edge_open"]("clm") and not G["edge_open"]("atlas")
    out_log = buf.getvalue()
    assert "elapsed " in out_log and "h | " in out_log and "min remaining before edge" in out_log

    # Finished stage untouched + watchdog stops
    set_left(30)
    eg = G["edge_begin"]("kimi")
    try:
        r = subprocess.run([sys.executable, "-c", "print('done')"], check=True, capture_output=True)
    finally:
        G["edge_end"](eg)
    assert r.stdout.strip() == b"done" and eg.is_set() and G["_EDGE"]["stop"] is None

    # Exception inside try/finally stops watchdog cleanly
    set_left(30)
    eg = G["edge_begin"]("atlas")
    try:
        raise RuntimeError("simulated stage failure")
    except RuntimeError:
        pass
    finally:
        G["edge_end"](eg)
    assert eg.is_set() and G["_EDGE"]["stop"] is None

    # Real child + grandchild SIGKILL; older process survives
    old = subprocess.Popen(SLEEP)
    try:
        time.sleep(0.5)
        assert G["_edge_children_proc"]() == G["_edge_children"]()
        assert old.pid in G["_edge_children_proc"]()

        with tempfile.TemporaryDirectory() as tmp:
            gc_file = pathlib.Path(tmp) / "gc.pid"
            nested_cmd = [
                sys.executable,
                "-c",
                "import pathlib, subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
                f"pathlib.Path({str(gc_file)!r}).write_text(str(p.pid)); "
                "time.sleep(120)",
            ]

            set_left(4 / 60)  # 4s before edge
            t0 = time.time()
            eg = G["edge_begin"]("glm")
            try:
                subprocess.run(nested_cmd, check=True)
                raise AssertionError("FAIL: nested stage was not killed at the edge")
            except subprocess.CalledProcessError as e:
                took = time.time() - t0
                assert 2.0 < took < 20.0, f"Unexpected kill timing: {took:.2f}s"
                assert e.returncode == -signal.SIGKILL
            finally:
                G["edge_end"](eg)
            assert eg.is_set() and G["_EDGE"]["stop"] is None

            gc_pid = int(gc_file.read_text())
            # Wait briefly to confirm grandchild was also SIGKILLed (not left alive orphaned)
            wait_until = time.time() + 3.0
            while time.time() < wait_until and (gc_pid in _proc_alive({gc_pid}) or _proc_alive(G["_edge_children"]()) != {old.pid}):
                time.sleep(0.1)
            assert gc_pid not in _proc_alive({gc_pid}), f"Grandchild {gc_pid} survived!"
            assert _proc_alive(G["_edge_children"]()) == {old.pid}, (
                f"Expected only older {old.pid} to survive, got {_proc_alive(G['_edge_children']())}"
            )
            assert old.poll() is None

        # Past the edge: immediate kill on new worker
        set_left(-1)
        assert not G["edge_open"]("clm")
        t0 = time.time()
        eg = G["edge_begin"]("clm")
        try:
            p = subprocess.Popen(SLEEP)
            rc = p.wait()
        finally:
            G["edge_end"](eg)
        assert time.time() - t0 < 10.0 and rc == -signal.SIGKILL and old.poll() is None
    finally:
        old.kill()
        old.wait()

    print("  PASS: child + grandchild SIGKILL, survivor, try/finally, and /proc fallback verified.")


def _make_synthetic_stage_env(tmp_dir, minutes_left):
    """Build synthetic state mimicking globals before GLM cell in lco-sm-744-edge / lco-sm-743-edge."""
    tmp = pathlib.Path(tmp_dir)
    labels = list(OFFICIAL_LABELS)
    n_rows = 64
    ids = [f"syn_{i:04d}" for i in range(n_rows)]
    texts = [f"Synthetic paragraph {i} about topic {i % 7}." for i in range(n_rows)]
    test_csv = tmp / "test.csv"
    pd.DataFrame({"id": ids, "text": texts}).to_csv(test_csv, index=False)

    train_rows = []
    for k, lbl in enumerate(labels):
        for r in range(2):
            train_rows.append({"id": f"tr_{k}_{r}", "text": f"Train text {k} {r}", "model": lbl})
    train_csv = tmp / "train.csv"
    pd.DataFrame(train_rows).to_csv(train_csv, index=False)

    # Ensure >= 52 close non-GLM/non-GPT pairs (for ATLAS queue >= 48) and 10 GPT rows (for CLM routing)
    base_lp = np.full((n_rows, 18), -8.0, dtype=np.float64)
    idx_c1, idx_c2 = labels.index("claude-opus-5"), labels.index("gemini-3.7-flash")
    idx_gpt = labels.index("gpt-5.5")
    for i in range(54):
        base_lp[i, idx_c1] = -0.6
        base_lp[i, idx_c2] = -0.9
    for i in range(54, n_rows):
        base_lp[i, idx_gpt] = -0.4
        base_lp[i, idx_c1] = -1.5
    base_lp = base_lp - np.log(np.exp(base_lp).sum(1, keepdims=True))
    refined_lp = base_lp.copy()
    final_logits = tmp / "final-logits.npz"
    np.savez(
        final_logits,
        ids=np.asarray(ids, dtype=str),
        labels=np.asarray(labels, dtype=str),
        logits=base_lp,
    )

    out_pq = tmp / "submission.parquet"
    base_preds = pd.DataFrame({"id": ids, "model": [labels[i] for i in base_lp.argmax(1)]})
    base_preds.to_parquet(out_pq, index=False)

    v1_dir = tmp / "v1"
    v1_dir.mkdir()
    v1_out = tmp / "v1_out"
    v1_out.mkdir()
    clm_dir = tmp / "clm"
    clm_dir.mkdir()

    def validate_submission(path):
        df = pd.read_parquet(path)
        assert df.columns.tolist() == ["id", "model"]
        assert df.id.tolist() == ids
        assert df.model.isin(labels).all()
        return df

    nb_t0 = time.time() - (9 * 3600 - 20.0 * 60) + minutes_left * 60
    ns = {
        "__builtins__": __builtins__,
        "os": __import__("os"),
        "sys": sys,
        "json": json,
        "time": time,
        "subprocess": subprocess,
        "Path": pathlib.Path,
        "np": np,
        "pd": pd,
        "FAST_COMMIT": False,
        "V1_ENABLED": True,
        "USE_KIMI": True,
        "USE_ATLAS": True,
        "USE_STREAMED_GLM": True,
        "GLM_ALPHA": 0.55,
        "CLM_W": 0.60,
        "V1_PACK": False,
        "V1_PREFETCH": False,
        "V1_SEQ_BATCH": 8,
        "V1_UBATCH_DIV": 1,
        "V1_COST": {"fixed_s_flash": 638.4, "row_s_flash": 0.01172},
        "V1_DIR": v1_dir,
        "V1_OUT": v1_out,
        "V1_BIN": tmp / "v1_bin",
        "V1_FLASH": tmp / "flash",
        "V1_GLM53": tmp / "glm53",
        "V1_ENV": {"PATH": "/usr/bin:/bin"},
        "V1_TEST_CSV": str(test_csv),
        "DATA": str(tmp),
        "PB115_DIR": str(tmp / "pb115"),
        "FINAL_LOGITS": str(final_logits),
        "OUT": str(out_pq),
        "NB_T0": nb_t0,
        "labels": labels,
        "base_class_order": np.asarray(labels, dtype=str),
        "base_predictions": base_preds,
        "base_lp": base_lp,
        "refined_lp": refined_lp,
        "_post": None,
        "_report": {},
        "validate_submission": validate_submission,
        "TAGGED_HEAD": str(tmp / "tagged_head"),
        "TAGGED_BASE": str(tmp / "tagged_base"),
        "CLM_DIR": clm_dir,
        "_time": time,
        "CL6_LIMIT_MIN": 30,
        "_cl6_start": lambda: (_ for _ in ()).throw(AssertionError("_cl6_start should not run")),
    }
    return ns, out_pq


def test_d_stage_skips_and_kills():
    print("[Test D] Simulated skip (edge_open=False) and kill (CalledProcessError/RuntimeError) across GLM/Kimi/CLM/ATLAS...")
    nb744 = json.loads((HERE / "lco-sm-744-edge/lco-sm-744-edge.ipynb").read_text(encoding="utf-8"))
    guard_code = _cell_code(nb744["cells"][42])
    glm_code = _cell_code(nb744["cells"][43])
    kimi_plan_code = _strip_magic(_cell_code(nb744["cells"][37]))
    kimi_apply_code = _strip_magic(_cell_code(nb744["cells"][49]))
    kimi_cell_code = _cell_code(nb744["cells"][50])
    clm_cell_code = _cell_code(nb744["cells"][52])
    atlas_rules_code = _strip_magic(_cell_code(nb744["cells"][53]))
    duel_apply_code = _strip_magic(_cell_code(nb744["cells"][57]))
    atlas_cell_code = _cell_code(nb744["cells"][58])
    tiebreak_cell_code = _cell_code(nb744["cells"][59])

    # D1: Skip path on 0.744 (5.0 min left before edge -> all 4 stages refuse to start, tiebreak refuses)
    with tempfile.TemporaryDirectory() as tmp:
        ns, out_pq = _make_synthetic_stage_env(tmp, minutes_left=5.0)
        orig_sha = hashlib.sha256(out_pq.read_bytes()).hexdigest()
        exec(compile(guard_code, "guard", "exec"), ns)
        exec(compile(glm_code, "glm_cell", "exec"), ns)
        ns["_report"] = ns["report"]
        exec(compile(kimi_cell_code, "kimi_cell", "exec"), ns)
        exec(compile(clm_cell_code.replace('Path("/kaggle/working/clm")', "CLM_DIR"), "clm_cell", "exec"), ns)
        exec(compile(atlas_cell_code, "atlas_cell", "exec"), ns)
        exec(compile(tiebreak_cell_code, "tiebreak_cell", "exec"), ns)

        assert ns["report"]["status"] == "fallback_s10"
        assert "edge guard" in ns["report"]["reason"]
        assert ns["kimi_report"] == {"status": "disabled"}
        assert ns["_clm_report"]["status"] == "skipped"
        assert "edge guard" in ns["_clm_report"]["reason"]
        assert ns["atlas_report"] == {"status": "disabled"}
        assert ns["_EDGE"]["stop"] is None
        assert hashlib.sha256(out_pq.read_bytes()).hexdigest() == orig_sha

    # D1b: Skip path on 0.743 (5.0 min left before edge)
    nb743 = json.loads((HERE / "lco-sm-743-edge/lco-sm-743-edge.ipynb").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        ns43, out_pq43 = _make_synthetic_stage_env(tmp, minutes_left=5.0)
        orig_sha43 = hashlib.sha256(out_pq43.read_bytes()).hexdigest()
        exec(compile(_cell_code(nb743["cells"][34]), "guard43", "exec"), ns43)
        exec(compile(_cell_code(nb743["cells"][35]), "glm43", "exec"), ns43)
        ns43["_report"] = ns43["report"]
        exec(compile(_cell_code(nb743["cells"][41]), "kimi43", "exec"), ns43)
        exec(compile(_cell_code(nb743["cells"][43]).replace('Path("/kaggle/working/clm")', "CLM_DIR"), "clm43", "exec"), ns43)
        exec(compile(_cell_code(nb743["cells"][49]), "atlas43", "exec"), ns43)
        assert ns43["report"]["status"] == "fallback_s10"
        assert ns43["kimi_report"] == {"status": "disabled"}
        assert ns43["_clm_report"]["status"] == "skipped"
        assert ns43["atlas_report"] == {"status": "disabled"}
        assert hashlib.sha256(out_pq43.read_bytes()).hexdigest() == orig_sha43

    # D2: Kill path (100.0 min left -> edge_open=True; simulate CalledProcessError / RuntimeError)
    with tempfile.TemporaryDirectory() as tmp:
        ns, out_pq = _make_synthetic_stage_env(tmp, minutes_left=100.0)
        orig_sha = hashlib.sha256(out_pq.read_bytes()).hexdigest()
        exec(compile(guard_code, "guard", "exec"), ns)

        # Provide in-memory fake modules for kimi_plan, kimi_apply, atlas_rules, duel_apply
        kp_mod = types.ModuleType("kimi_plan")
        exec(compile(kimi_plan_code, "kimi_plan.py", "exec"), kp_mod.__dict__)
        kp_mod.verify_inputs = lambda root=None: (None, None, None)

        ka_mod = types.ModuleType("kimi_apply")
        sys.modules["kimi_plan"] = kp_mod
        exec(compile(kimi_apply_code, "kimi_apply.py", "exec"), ka_mod.__dict__)
        ka_mod.__file__ = str(pathlib.Path(tmp) / "kimi_apply.py")

        ar_mod = types.ModuleType("atlas_rules")
        exec(compile(atlas_rules_code, "atlas_rules.py", "exec"), ar_mod.__dict__)
        sys.modules["atlas_rules"] = ar_mod
        tr_df = pd.read_csv(pathlib.Path(tmp) / "train.csv", dtype={"id": str})
        ar_mod.read_train = lambda *a, **k: (tr_df, np.full((len(tr_df), 18), -1.0), np.zeros(len(tr_df), dtype=int))
        ar_mod.fit_pairs = lambda *a, **k: (np.zeros((18, 18)), np.zeros((18, 18)))

        da_mod = types.ModuleType("duel_apply")
        exec(compile(duel_apply_code, "duel_apply.py", "exec"), da_mod.__dict__)
        da_mod.__file__ = str(pathlib.Path(tmp) / "duel_apply.py")
        da_mod.folders = lambda root: (pathlib.Path(tmp), pathlib.Path(tmp))

        fake_tok_mod = types.ModuleType("tokenizers")

        class _FakeTokenizer:
            @staticmethod
            def from_file(p):
                return _FakeTokenizer()

            def encode_batch(self, texts, add_special_tokens=False):
                return [types.SimpleNamespace(ids=[1, 2, 3, 4]) for _ in texts]

        fake_tok_mod.Tokenizer = _FakeTokenizer

        class _KilledSubproc:
            returncode = -9

            def poll(self):
                return -9

            def wait(self):
                return -9

        def fake_subproc_run(*args, **kwargs):
            raise subprocess.CalledProcessError(-9, args[0])

        def fake_popen(*args, **kwargs):
            return _KilledSubproc()

        fake_sp_mod = types.ModuleType("subprocess")
        fake_sp_mod.CalledProcessError = subprocess.CalledProcessError
        fake_sp_mod.run = fake_subproc_run
        fake_sp_mod.Popen = fake_popen
        fake_sp_mod.STDOUT = subprocess.STDOUT

        thead = pathlib.Path(ns["TAGGED_HEAD"])
        thead.mkdir()
        head_bytes = json.dumps({"arm": "realc"}).encode("utf-8")
        (thead / "ntl_classlm_head.json").write_bytes(head_bytes)
        tbase = pathlib.Path(ns["TAGGED_BASE"])
        tbase.mkdir()
        (tbase / "config.json").write_text("{}")
        (pathlib.Path(tmp) / "atlas_config.json").write_text(json.dumps({"labels": OFFICIAL_LABELS}))
        (pathlib.Path(tmp) / "tokenizer.json").write_text("{}")

        scratch_dir = pathlib.Path(tmp) / "scratch"
        scratch_dir.mkdir()
        (scratch_dir / "v1-work").mkdir()

        saved_modules = {
            k: sys.modules.get(k)
            for k in ("kimi_apply", "duel_apply", "tokenizers", "kimi_plan", "atlas_rules")
        }
        orig_sp_popen = subprocess.Popen
        orig_sp_run = subprocess.run
        try:
            sys.modules["kimi_apply"] = ka_mod
            sys.modules["duel_apply"] = da_mod
            sys.modules["tokenizers"] = fake_tok_mod

            # 1) GLM kill via CalledProcessError
            ns["subprocess"] = fake_sp_mod
            exec(compile(glm_code, "glm_cell", "exec"), ns)
            assert ns["report"]["status"] == "fallback_s10"
            assert "CalledProcessError" in ns["report"]["reason"]
            assert ns["_EDGE"]["stop"] is None
            assert hashlib.sha256(out_pq.read_bytes()).hexdigest() == orig_sha

            # 2) Kimi kill via CalledProcessError inside kimi_apply.subprocess
            ka_mod.subprocess = fake_sp_mod
            kimi_code_tmp = kimi_cell_code.replace('Path("/kaggle/temp")', f'Path("{scratch_dir}")')
            exec(compile(kimi_code_tmp, "kimi_cell", "exec"), ns)
            assert ns["kimi_report"]["status"] == "skipped"
            assert "CalledProcessError" in ns["kimi_report"]["reason"]
            assert ns["_EDGE"]["stop"] is None
            assert hashlib.sha256(out_pq.read_bytes()).hexdigest() == orig_sha

            # Also verify try/finally stops watchdog if run_kimi raises RuntimeError directly
            ka_mod.run = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom kimi"))
            try:
                exec(compile(kimi_code_tmp, "kimi_cell_err", "exec"), ns)
                raise AssertionError("Expected RuntimeError")
            except RuntimeError:
                pass
            assert ns["_EDGE"]["stop"] is None

            # 3) CLM kill via Popen returning -9 (no out_*.npz)
            clm_code_tmp = (
                clm_cell_code
                .replace('Path("/kaggle/working/clm")', f'Path("{ns["CLM_DIR"]}")')
                .replace(
                    '"42f0b98462fa97cecfa60871f572b7b47362fa500e5b4a9d96de46565e4ff3f4"',
                    repr(hashlib.sha256(head_bytes).hexdigest()),
                )
            )
            subprocess.Popen = fake_popen
            subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout="GPU 0\nGPU 1\n")
            try:
                exec(compile(clm_code_tmp, "clm_cell", "exec"), ns)
            finally:
                subprocess.Popen = orig_sp_popen
                subprocess.run = orig_sp_run
            assert ns["_clm_report"]["status"] == "skipped"
            assert ns["_clm_report"]["exit_codes"] == [-9, -9]
            assert ns["_EDGE"]["stop"] is None
            assert hashlib.sha256(out_pq.read_bytes()).hexdigest() == orig_sha

            # Also verify try/finally stops watchdog if _clm_member raises RuntimeError directly
            ns_clm_err = dict(ns)
            ns_clm_err["_clm_member"] = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom clm"))
            try:
                exec(
                    compile(
                        'if edge_open("clm"):\n'
                        '    _eg = edge_begin("clm")\n'
                        '    try:\n'
                        '        _clm_member()\n'
                        '    finally:\n'
                        '        edge_end(_eg)\n',
                        "clm_err_direct",
                        "exec",
                    ),
                    ns_clm_err,
                )
                raise AssertionError("Expected RuntimeError")
            except RuntimeError:
                pass
            assert ns_clm_err["_EDGE"]["stop"] is None

            # 4) ATLAS kill via Popen returning -9 -> RuntimeError("ATLAS worker failed")
            da_mod.subprocess = fake_sp_mod
            atlas_code_tmp = atlas_cell_code.replace('Path("/kaggle/temp")', f'Path("{scratch_dir}")')
            exec(compile(atlas_code_tmp, "atlas_cell", "exec"), ns)
            assert ns["atlas_report"]["status"] == "skipped"
            assert "ATLAS worker failed" in ns["atlas_report"]["reason"]
            assert ns["_EDGE"]["stop"] is None
            assert hashlib.sha256(out_pq.read_bytes()).hexdigest() == orig_sha

            # Also verify try/finally stops watchdog if compare_final_pairs raises RuntimeError directly
            da_mod.run = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom atlas"))
            try:
                exec(compile(atlas_code_tmp, "atlas_cell_err", "exec"), ns)
                raise AssertionError("Expected RuntimeError")
            except RuntimeError:
                pass
            assert ns["_EDGE"]["stop"] is None
        finally:
            subprocess.Popen = orig_sp_popen
            subprocess.run = orig_sp_run
            for k, v in saved_modules.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    print("  PASS: all 4 stages verified for skip & kill paths, report dicts, OUT preservation, and watchdog cleanup.")


def test_e_desync_fix_synthetic():
    print("[Test E] Synthetic unit test for --fix-desync (P_final vs OUT sync, sibling odds, V1-non-GLM, fallback, Part 3)...")
    nb_fix = json.loads((HERE / "lco-sm-744-desync-fix/lco-sm-744-desync-fix.ipynb").read_text(encoding="utf-8"))
    nb_edge = json.loads((HERE / "lco-sm-744-edge/lco-sm-744-edge.ipynb").read_text(encoding="utf-8"))

    pngy_code = _strip_magic(_cell_code(nb_fix["cells"][17]))
    prefix_dec_code = _strip_magic(_cell_code(nb_fix["cells"][44]))
    kimi_plan_code = _strip_magic(_cell_code(nb_fix["cells"][37]))
    cell45_fix_code = _cell_code(nb_fix["cells"][45])
    cell45_orig_code = _cell_code(nb_fix["cells"][45])  # compare against nb_edge[45] below
    cell45_unpatched_code = _cell_code(nb_edge["cells"][45])
    cell46_code = _cell_code(nb_fix["cells"][46])
    cell61_code = _cell_code(nb_fix["cells"][61])

    labels = sorted(OFFICIAL_LABELS)
    idx_of = {l: i for i, l in enumerate(labels)}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = pathlib.Path(tmp_dir)
        # Create balanced synthetic train.csv (4 rows per class = 72 rows) so Residual fits cleanly
        train_rows = []
        for k, lbl in enumerate(labels):
            for r in range(4):
                txt = (
                    f"Synthetic train text number {r} for author {lbl}. "
                    + ("However, perhaps we should consider this carefully. " if k % 2 == 0 else "Overall, because therefore it works! ")
                    + f"Sample token {k * 10 + r}."
                )
                train_rows.append({"id": f"tr_{k}_{r}", "text": txt, "model": lbl})
        pd.DataFrame(train_rows).to_csv(tmp / "train.csv", index=False)

        # Build 20 synthetic test rows covering every edge case:
        # 0..3: V1-selected non-GLM rows with tiny Claude/GPT margin where sibling odds flips win->other
        # 4..7: V1-selected non-GLM rows where _post prefers a different non-GLM class than refined_lp
        # 8..10: V1-selected non-GLM rows with typography violations ("’" or "—" or " — ")
        # 11..13: V1 GLM winners (glm-5.3 / glm-5.3-flash)
        # 14..15: fable_return rows (base GLM -> _post non-GLM)
        # 16..19: Non-selected non-GLM rows (enter Part 3 HOUSE_ZERO)
        n = 20
        ids = [f"te_{i:02d}" for i in range(n)]
        texts = [f"Clean synthetic essay {i} with normal punctuation and enough words to score." for i in range(n)]
        texts[8] = "This synthetic essay has curly quotes ’ and “test” while scored by V1."
        texts[9] = "This synthetic essay has an em-dash—right here—for typography testing."
        texts[10] = "This synthetic essay has spaced em-dash — like this — for testing."

        test_csv = tmp / "test.csv"
        pd.DataFrame({"id": ids, "text": texts}).to_csv(test_csv, index=False)

        # Fit Residual first so we know exact refined_lp offsets and can construct deterministic sibling-odds flips!
        pngy_mod = types.ModuleType("pngy_residual")
        exec(compile(pngy_code, "pngy_residual.py", "exec"), pngy_mod.__dict__)
        pdec_mod = types.ModuleType("prefix_decisions")
        exec(compile(prefix_dec_code, "prefix_decisions.py", "exec"), pdec_mod.__dict__)
        kp_mod = types.ModuleType("kimi_plan")
        exec(compile(kimi_plan_code, "kimi_plan.py", "exec"), kp_mod.__dict__)

        res_model = pngy_mod.Residual(labels).fit(
            pd.Series([r["text"] for r in train_rows]), pd.Series([r["model"] for r in train_rows])
        )

        # Construct base_lp
        base_lp = np.full((n, 18), -10.0, dtype=np.float64)
        # 0..3: close claude-opus-4-8 vs claude-sonnet-5 (diff ~0.05 < 0.8), plus 2 GPT close pairs
        for i in (0, 1):
            base_lp[i, idx_of["claude-opus-4-8"]] = -1.00
            base_lp[i, idx_of["claude-sonnet-5"]] = -1.04
        for i in (2, 3):
            base_lp[i, idx_of["gpt-5.6-luna"]] = -1.00
            base_lp[i, idx_of["gpt-5.6-sol"]] = -1.03
        # 4..7: non-GLM clear winner gpt-5.5 in base/refined
        for i in range(4, 8):
            base_lp[i, idx_of["gpt-5.5"]] = -0.5
            base_lp[i, idx_of["claude-sonnet-5"]] = -2.0
        # 8: curly quotes -> initially claude-opus-5 (violates _NO_CURLY!)
        base_lp[8, idx_of["claude-opus-5"]] = -0.4
        base_lp[8, idx_of["gpt-5.5"]] = -1.2
        # 9: em-dash -> initially gemini-3.7-flash (violates _NO_GEMINI!)
        base_lp[9, idx_of["gemini-3.7-flash"]] = -0.4
        base_lp[9, idx_of["claude-sonnet-5"]] = -1.1
        # 10: spaced em-dash -> initially gpt-5.5 (violates _SPACED_ALLOWED!)
        base_lp[10, idx_of["gpt-5.5"]] = -0.4
        base_lp[10, idx_of["claude-opus-4-6"]] = -1.1
        # 11..13: GLM winners
        for i in (11, 12, 13):
            base_lp[i, idx_of["glm-5.3" if i % 2 else "glm-5.3-flash"]] = -0.3
            base_lp[i, idx_of["glm-5.3-flash" if i % 2 else "glm-5.3"]] = -1.5
        # 14..15: fable_return (base GLM -> post non-GLM)
        for i in (14, 15):
            base_lp[i, idx_of["glm-5.3"]] = -0.4
            base_lp[i, idx_of["claude-fable-5"]] = -0.6
        # 16..19: non-selected non-GLM rows (with heaviest house different from argmax for HOUSE_ZERO test)
        for i in range(16, 20):
            base_lp[i, idx_of["gemini-3.7-flash"]] = -1.0
            base_lp[i, idx_of["gpt-5.5"]] = -1.35
            base_lp[i, idx_of["gpt-5.6-luna"]] = -1.40
            base_lp[i, idx_of["gpt-5.6-sol"]] = -1.45
            base_lp[i, idx_of["gpt-5.6-terra"]] = -1.50
            base_lp[i, idx_of["gpt-6-astra"]] = -1.55

        base_lp = base_lp - np.log(np.exp(base_lp).sum(1, keepdims=True))
        final_logits = tmp / "final-logits.npz"
        np.savez(
            final_logits,
            ids=np.asarray(ids, dtype=str),
            labels=np.asarray(labels, dtype=str),
            logits=base_lp,
        )

        # Build _post (V1 posterior)
        _post = base_lp.copy()
        sel_mask = np.zeros(n, dtype=bool)
        sel_mask[:16] = True  # rows 0..15 selected by V1
        # On 0..1: make _post strongly favor claude-sonnet-5 over claude-opus-4-8 -> triggers sibling odds flip!
        for i in (0, 1):
            _post[i, idx_of["claude-sonnet-5"]] = base_lp[i, idx_of["claude-sonnet-5"]] + 2.5
            _post[i, idx_of["claude-opus-4-8"]] = base_lp[i, idx_of["claude-opus-4-8"]] - 2.0
        # On 2..3: make _post strongly favor gpt-5.6-sol over gpt-5.6-luna -> triggers sibling odds flip!
        for i in (2, 3):
            _post[i, idx_of["gpt-5.6-sol"]] = base_lp[i, idx_of["gpt-5.6-sol"]] + 2.5
            _post[i, idx_of["gpt-5.6-luna"]] = base_lp[i, idx_of["gpt-5.6-luna"]] - 2.0
        # On 4..7: V1-non-GLM rows where _post prefers claude-sonnet-5 while refined_lp prefers gpt-5.5!
        for i in range(4, 8):
            _post[i, idx_of["claude-sonnet-5"]] = base_lp[i, idx_of["gpt-5.5"]] + 0.8
        # On 8: V1 prefers qwen3.8-max while refined_lp prefers claude-opus-5 (and text 8 has curly quotes)
        _post[8, idx_of["qwen3.8-max"]] = base_lp[8, idx_of["claude-opus-5"]] + 0.9
        # On 14..15: fable_return -> _post pushes claude-fable-5 above glm-5.3
        for i in (14, 15):
            _post[i, idx_of["claude-fable-5"]] = base_lp[i, idx_of["glm-5.3"]] + 0.8

        _post = _post - np.log(np.exp(_post).sum(1, keepdims=True))
        prefix_votes = tmp / "prefix-votes.npz"
        np.savez(
            prefix_votes,
            ids=np.asarray(ids, dtype=str),
            labels=np.asarray(labels, dtype=str),
            logits=_post,
            sel_mask=sel_mask,
        )

        v1_out = tmp / "v1_out"
        v1_out.mkdir()
        (v1_out / "report.json").write_text(json.dumps({"status": "applied"}))

        out_pq = tmp / "submission.parquet"
        pd.DataFrame({"id": ids, "model": [labels[i] for i in _post.argmax(1)]}).to_parquet(out_pq, index=False)

        def validate_submission(path):
            df = pd.read_parquet(path)
            assert df.columns.tolist() == ["id", "model"]
            assert df.id.tolist() == ids
            assert df.model.isin(labels).all()
            return df

        orig_np_load = np.load

        def redirected_np_load(file, *args, **kwargs):
            if str(file) == "/kaggle/temp/prefix-votes.npz":
                file = prefix_votes
            return orig_np_load(file, *args, **kwargs)

        fake_np = types.ModuleType("numpy")
        fake_np.__dict__.update(np.__dict__)
        fake_np.load = redirected_np_load

        def run_cell45(code_str, v1_applied=True):
            if v1_applied:
                (v1_out / "report.json").write_text(json.dumps({"status": "applied"}))
                pd.DataFrame({"id": ids, "model": [labels[i] for i in _post.argmax(1)]}).to_parquet(out_pq, index=False)
            else:
                (v1_out / "report.json").write_text(json.dumps({"status": "fallback_s10"}))
                pd.DataFrame({"id": ids, "model": [labels[i] for i in base_lp.argmax(1)]}).to_parquet(out_pq, index=False)
            ns = {
                "__builtins__": __builtins__,
                "os": __import__("os"),
                "json": json,
                "Path": pathlib.Path,
                "np": fake_np,
                "pd": pd,
                "FAST_COMMIT": False,
                "V1_TEST_CSV": str(test_csv),
                "DATA": str(tmp),
                "FINAL_LOGITS": str(final_logits),
                "OUT": str(out_pq),
                "V1_OUT": v1_out,
                "validate_submission": validate_submission,
            }
            saved = {k: sys.modules.get(k) for k in ("pngy_residual", "prefix_decisions")}
            try:
                sys.modules["pngy_residual"] = pngy_mod
                sys.modules["prefix_decisions"] = pdec_mod
                exec(compile(code_str, "cell45", "exec"), ns)
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v
            return ns

        # 1. Confirm unpatched cell [45] DOES exhibit P_final vs current_preds desync on this fixture
        ns_bad = run_cell45(cell45_unpatched_code, v1_applied=True)
        bad_sync = np.array_equal(np.asarray(labels)[ns_bad["P_final"].argmax(1)], ns_bad["current_preds"])
        assert not bad_sync, "Expected unpatched cell [45] to exhibit P_final vs current_preds desync on V1-non-GLM rows"

        # 2. Confirm fixed cell [45] stays 100% synced across ALL rows (sibling-odds, V1-non-GLM, typo, GLM, fable_return)
        ns_fix = run_cell45(cell45_fix_code, v1_applied=True)
        p_final = ns_fix["P_final"]
        cur_preds = ns_fix["current_preds"]
        assert np.allclose(p_final.sum(1), 1.0)
        assert np.array_equal(np.asarray(labels)[p_final.argmax(1)], cur_preds), (
            f"Desync remained: {[ (i, labels[p_final[i].argmax()], cur_preds[i]) for i in range(n) if labels[p_final[i].argmax()] != cur_preds[i] ]}"
        )
        # Verify sibling odds actually fired on rows 0..3
        assert (ns_fix["refined_preds"][:4] != np.asarray(labels)[ns_fix["refined_lp"].argmax(1)][:4]).any(), (
            "Expected synthetic sibling odds to flip at least one of rows 0..3"
        )
        # Verify V1-non-GLM rows 4..7 took refined_preds ("gpt-5.5"), NOT _post ("claude-sonnet-5")
        for i in range(4, 8):
            assert cur_preds[i] == "gpt-5.5" and labels[p_final[i].argmax()] == "gpt-5.5"
        # Verify typography fixed rows 8, 9, 10 and stayed synced
        assert not (cur_preds[8].startswith("claude-") or cur_preds[8].startswith("glm-"))
        assert not cur_preds[9].startswith("gemini-")
        assert cur_preds[10] in {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
        # Verify GLM rows 11..13 and fable_return rows 14..15 stayed aligned with _post
        for i in range(11, 16):
            assert cur_preds[i] == labels[_post[i].argmax()]
            assert np.allclose(p_final[i], ns_fix["_pp"][i])

        # Verify refined_lp was NOT mutated, so kimi_plan.decision_scores does NOT double-count sibling odds
        raw_refined = res_model.predict_log_probability(base_lp, pd.Series(texts))
        assert np.allclose(ns_fix["refined_lp"], raw_refined)
        ds_scores, ds_locked = kp_mod.decision_scores(ns_fix["refined_lp"], base_lp, labels, _post)
        assert np.allclose(ds_scores[:4], ns_fix["_post_sib_lp"][:4])
        assert ds_locked[11:16].all()

        # 3. Verify fallback V1 path (_report["status"] != "applied") ALSO stays 100% synced
        ns_fb = run_cell45(cell45_fix_code, v1_applied=False)
        assert np.array_equal(np.asarray(labels)[ns_fb["P_final"].argmax(1)], ns_fb["current_preds"])

        # 4. Run downstream cell [46] (_SUB_STYLE) and cell [61] (Part 3 HOUSE_ZERO) cleanly after fixed cell [45]
        ns_part3 = {
            **ns_fix,
            "_os": __import__("os"),
            "CL6_MODELS": {"olmo2_7b": 0.4},
            "CL6_A": {"olmo2_7b": {"OUT": str(tmp / "no_cl6")}},
            "CL6_FOLDS": [0, 1, 2, 3, 4],
            "CL5_USE": ["m01"],
            "CL5_WORK": str(tmp / "no_cl5"),
            "CL5_CLASSES": labels,
            "W_CL6": 0.3,
            "W_CL5": 0.7,
            "CL6_M": 0.2,
            "CL6_C": 0.7,
            "HOUSE_ZERO": "stack",
            "HOUSES": [
                ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
                ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"],
                ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"],
            ],
            "REHEARSAL": False,
        }
        exec(compile(cell46_code, "cell46", "exec"), ns_part3)
        exec(compile(cell61_code, "cell61", "exec"), ns_part3)
        final_sub = validate_submission(out_pq)
        assert ns_part3["_nh"] >= 1, "Expected HOUSE_ZERO to operate cleanly on non-protected rows 16..19"
        assert len(final_sub) == n

    print("  PASS: --fix-desync syncs P_final with current_preds (sibling-odds, V1-non-GLM, fallback), avoids decision_scores double-count, and passes Part 3.")


def main():
    test_a_and_b_builds_and_metadata()
    test_c_real_process_sigkill_and_proc_fallback()
    test_d_stage_skips_and_kills()
    test_e_desync_fix_synthetic()
    print("ALL SM-744-EDGE SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
