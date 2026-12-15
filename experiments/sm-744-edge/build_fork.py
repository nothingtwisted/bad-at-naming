"""Build hardened edge-guard forks of public 0.744 or 0.743 notebooks.

Usage:
  python3 experiments/sm-744-edge/build_fork.py --base 744
  python3 experiments/sm-744-edge/build_fork.py --base 743
  python3 experiments/sm-744-edge/build_fork.py --base 744 --fix-desync
  python3 experiments/sm-744-edge/build_fork.py --base 744 --rehearsal 500 --shift-hours 8.5
"""
import argparse
import ast
import copy
import json
import pathlib
import subprocess
import sys

SOURCES = {
    "744": "forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl",
    "743": "forks/0-743-qwen3-8-27b-kimi-paired-atlas",
}

PROD_SLUGS = {
    "lco-sm-744-edge",
    "lco-sm-743-edge",
    "lco-sm-744-desync-fix",
}

REHEARSAL_CELL_TEMPLATE = """# ---- ours: rehearsal (optional). REHEARSAL_N > 0: the saved version runs the scoring path on N train passages as the test ----
# GLM likelihood, Kimi and ATLAS are switched off in a rehearsal (hours otherwise); the scoring rerun never rehearses.
REHEARSAL_N = {rehearsal}
REHEARSAL = REHEARSAL_N > 0 and os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is None
if REHEARSAL:
    import glob as _glob_r
    _fake = "/kaggle/temp/ntl-rehearsal-data"
    os.makedirs(_fake, exist_ok=True)
    for _f in _glob_r.glob(os.path.join(DATA, "*")):
        _d = os.path.join(_fake, os.path.basename(_f))
        if os.path.basename(_f) != "test.csv" and not os.path.lexists(_d):
            os.symlink(_f, _d)
    _tr_r = pd.read_csv(os.path.join(DATA, "train.csv"), dtype={{"id": str}})
    _tr_r.sample(n=min(REHEARSAL_N, len(_tr_r)), random_state=0)[["id", "text"]].to_csv(os.path.join(_fake, "test.csv"), index=False)
    DATA = _fake
    TEST_CSV = Path(DATA) / "test.csv"
    V1_TEST_CSV = str(TEST_CSV)
    EXPECTED_IDS = pd.read_csv(TEST_CSV, usecols=["id"], dtype={{"id": str}}).id.tolist()
    FAST_COMMIT = False
    USE_KIMI = False
    USE_ATLAS = False
    print("REHEARSAL:", len(EXPECTED_IDS), "train passages as the test, full scoring path (GLM / Kimi / ATLAS off)", flush=True)
"""

REHEARSAL_V1_OFF = (
    "\n# ---- ours: in a rehearsal the GLM likelihood stage is off ----\n"
    'if not FAST_COMMIT and globals().get("REHEARSAL", False):\n'
    "    V1_ENABLED = False\n"
    '    report = {"status": "rehearsal_off"}\n'
    '    print("REHEARSAL: GLM likelihood stage off", flush=True)\n'
)


def _cell_code(cell):
    return "".join(cell["source"])


def _validate_code_cell(cell, idx):
    text = _cell_code(cell)
    stripped = text.lstrip()
    if stripped.startswith("%%writefile"):
        header, body = text.split("\n", 1) if "\n" in text else (text, "")
        if header.strip().endswith(".json"):
            json.loads(body)
        else:
            ast.parse(body)
    else:
        ast.parse(text)


def default_slug(base, fix_desync=False, rehearsal=0, shift_hours=0.0):
    if rehearsal > 0 or shift_hours != 0.0:
        tag = "desync-fix-" if fix_desync else "edge-"
        return f"lco-sm-{base}-{tag}rehearsal"
    if fix_desync:
        return f"lco-sm-{base}-desync-fix"
    return f"lco-sm-{base}-edge"


def build_fork(
    base="744",
    slug=None,
    rehearsal=0,
    shift_hours=0.0,
    fix_desync=False,
    out_root=None,
):
    base = str(base)
    if base not in SOURCES:
        raise ValueError(f"Unsupported --base {base!r}; expected one of {sorted(SOURCES)}")
    if fix_desync and base != "744":
        raise ValueError("--fix-desync is only supported for --base 744")
    if rehearsal < 0:
        raise ValueError("--rehearsal must be >= 0")

    here = pathlib.Path(__file__).resolve().parent
    repo_root = here.parents[1]
    src = repo_root / SOURCES[base]
    meta = copy.deepcopy(json.loads((src / "kernel-metadata.json").read_text(encoding="utf-8")))
    nb = copy.deepcopy(json.loads((src / meta["code_file"]).read_text(encoding="utf-8")))

    slug = slug or default_slug(base, fix_desync=fix_desync, rehearsal=rehearsal, shift_hours=shift_hours)
    if (rehearsal > 0 or shift_hours != 0.0) and slug in PROD_SLUGS and out_root is None:
        raise ValueError(f"Rehearsal/shifted build refuses to overwrite production slug {slug!r}")

    edited_cells = []

    def edit(old, new):
        hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in _cell_code(c)]
        total = sum(_cell_code(c).count(old) for c in hits)
        assert len(hits) == 1 and total == 1, (
            f"Expected exact 1 match for {old[:80]!r}, found {len(hits)} cells / {total} matches"
        )
        c = hits[0]
        updated = _cell_code(c).replace(old, new)
        c["source"] = updated
        ast.parse(updated)
        if c not in edited_cells:
            edited_cells.append(c)
        return c

    # 1. Guard GLM stage (with try...finally: edge_end(_eg))
    glm_cell = edit(
        "            subprocess.run(_cmd,env=V1_ENV,check=True)\n",
        '            if not edge_open("glm"):  # [ours]\n'
        '                raise TimeoutError("edge guard: GLM stage not started")\n'
        '            _eg = edge_begin("glm")  # [ours]\n'
        "            try:\n"
        "                subprocess.run(_cmd,env=V1_ENV,check=True)\n"
        "            finally:\n"
        "                edge_end(_eg)  # [ours]\n",
    )

    # 2. Guard Kimi stage (with try...finally: edge_end(_eg))
    edit(
        "    if USE_KIMI:\n"
        "        from kimi_apply import run as run_kimi\n\n"
        "        kimi_report = run_kimi(\n"
        "            V1_TEST_CSV,\n"
        "            OUT,\n"
        "            labels,\n"
        "            base_lp,\n"
        "            refined_lp,\n"
        '            _post if _report.get("status") == "applied" else None,\n'
        "            NB_T0,\n"
        "            validate_submission,\n"
        '            root=Path("/kaggle/input"),\n'
        '            scratch=Path("/kaggle/temp"),\n'
        "        )",
        '    if USE_KIMI and edge_open("kimi"):  # [ours]\n'
        '        _eg = edge_begin("kimi")  # [ours]\n'
        "        try:\n"
        "            from kimi_apply import run as run_kimi\n\n"
        "            kimi_report = run_kimi(\n"
        "                V1_TEST_CSV,\n"
        "                OUT,\n"
        "                labels,\n"
        "                base_lp,\n"
        "                refined_lp,\n"
        '                _post if _report.get("status") == "applied" else None,\n'
        "                NB_T0,\n"
        "                validate_submission,\n"
        '                root=Path("/kaggle/input"),\n'
        '                scratch=Path("/kaggle/temp"),\n'
        "            )\n"
        "        finally:\n"
        "            edge_end(_eg)  # [ours]",
    )

    # 3. Guard CLM stage (with try...finally: edge_end(_eg))
    edit(
        "    _clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)",
        '    if edge_open("clm"):  # [ours]\n'
        '        _eg = edge_begin("clm")  # [ours]\n'
        "        try:\n"
        "            _clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)\n"
        "        finally:\n"
        "            edge_end(_eg)  # [ours]\n"
        "    else:\n"
        '        _clm_report = {"status": "skipped", "reason": "edge guard: not started"}',
    )

    # 4. Guard ATLAS stage (with try...finally: edge_end(_eg))
    edit(
        "    if USE_ATLAS:\n"
        "        from duel_apply import run as compare_final_pairs\n\n"
        "        atlas_report = compare_final_pairs(\n"
        "            V1_TEST_CSV,\n"
        "            OUT,\n"
        "            labels,\n"
        "            base_lp,\n"
        "            refined_lp,\n"
        '            _post if _report.get("status") == "applied" else None,\n'
        '            kimi_report.get("status") == "applied",\n'
        "            NB_T0,\n"
        "            validate_submission,\n"
        '            root=Path("/kaggle/input"),\n'
        '            scratch=Path("/kaggle/temp"),\n'
        "        )",
        '    if USE_ATLAS and edge_open("atlas"):  # [ours]\n'
        '        _eg = edge_begin("atlas")  # [ours]\n'
        "        try:\n"
        "            from duel_apply import run as compare_final_pairs\n\n"
        "            atlas_report = compare_final_pairs(\n"
        "                V1_TEST_CSV,\n"
        "                OUT,\n"
        "                labels,\n"
        "                base_lp,\n"
        "                refined_lp,\n"
        '                _post if _report.get("status") == "applied" else None,\n'
        '                kimi_report.get("status") == "applied",\n'
        "                NB_T0,\n"
        "                validate_submission,\n"
        '                root=Path("/kaggle/input"),\n'
        '                scratch=Path("/kaggle/temp"),\n'
        "            )\n"
        "        finally:\n"
        "            edge_end(_eg)  # [ours]",
    )

    # 5. Align 0.744 tie-break reserve (cell [58]) from 15 min to 20 min (matching EDGE_RESERVE_MIN = 20.0)
    if base == "744":
        edit(
            "# Both GPUs are idle now. Limit = min(CL6_LIMIT_MIN, minutes left before 9 h minus 15 min for part 3 and the audit).\n"
            "if not FAST_COMMIT:\n"
            "    try:\n"
            "        _left_min = (NB_T0 + 9 * 3600 - 15 * 60 - _time.time()) / 60\n"
            "        CL6_LIMIT_MIN = min(CL6_LIMIT_MIN, _left_min)\n"
            "        print('tie-break: %.1f min left before 9 h - 15 min, limit %.1f min' % (_left_min, CL6_LIMIT_MIN), flush=True)\n",
            "# Both GPUs are idle now. Limit = min(CL6_LIMIT_MIN, minutes left before 9 h minus 20 min for part 3 and the audit).\n"
            "if not FAST_COMMIT:\n"
            "    try:\n"
            "        _left_min = (NB_T0 + 9 * 3600 - 20 * 60 - _time.time()) / 60  # [ours] aligned with EDGE_RESERVE_MIN=20\n"
            "        CL6_LIMIT_MIN = min(CL6_LIMIT_MIN, _left_min)\n"
            "        print('tie-break: %.1f min left before 9 h - 20 min, limit %.1f min' % (_left_min, CL6_LIMIT_MIN), flush=True)\n",
        )

    # 6. Optional P_final vs OUT desync fix in 0.744 cell [44]
    if fix_desync:
        edit(
            "    refined_preds = np.asarray(labels)[refined_lp.argmax(1)]\n",
            "    refined_preds = np.asarray(labels)[refined_lp.argmax(1)]\n"
            "    _post_sib_lp = refined_lp.copy()  # [ours] keep refined_lp untouched for kimi_plan.decision_scores\n",
        )
        edit(
            "            keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < 0.8)\n"
            "            refined_preds[keep] = np.asarray(labels)[other[keep]]\n"
            "            print(\n"
            '                "sibling odds: answers changed",\n'
            "                int((refined_preds != _before_sib).sum()),\n"
            "                flush=True,\n"
            "            )\n"
            "        except Exception as _e_sib:\n"
            "            refined_preds = _before_sib\n",
            "            keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < 0.8)\n"
            "            refined_preds[keep] = np.asarray(labels)[other[keep]]\n"
            "            _post_sib_lp[keep] = adjusted[keep]  # [ours] sync P_final with sibling odds without mutating refined_lp\n"
            "            print(\n"
            '                "sibling odds: answers changed",\n'
            "                int((refined_preds != _before_sib).sum()),\n"
            "                flush=True,\n"
            "            )\n"
            "        except Exception as _e_sib:\n"
            "            refined_preds = _before_sib\n"
            "            _post_sib_lp = refined_lp.copy()  # [ours]\n",
        )
        edit(
            "    # Probabilities for typographic invariant filtering\n"
            "    P_final = np.exp(refined_lp - refined_lp.max(1, keepdims=True))\n"
            "    P_final /= P_final.sum(1, keepdims=True)\n"
            '    if _report.get("status") == "applied":\n'
            "        _pp = np.exp(_post - _post.max(1, keepdims=True))\n"
            "        _pp /= _pp.sum(1, keepdims=True)\n"
            '        with np.load("/kaggle/temp/prefix-votes.npz", allow_pickle=False) as _v_p:\n'
            "            _v1_sel_mask = (\n"
            '                _v_p["sel_mask"]\n'
            '                if "sel_mask" in _v_p\n'
            "                else ~np.isclose(_post, base_lp, atol=1e-5).all(axis=1)\n"
            "            )\n"
            "        if _v1_sel_mask.any():\n"
            "            P_final[_v1_sel_mask] = _pp[_v1_sel_mask]\n"
            "            print(\n"
            '                f"Aligned typographic filter probabilities with V1 posterior on {_v1_sel_mask.sum()} texts",\n'
            "                flush=True,\n"
            "            )\n",
            "    # Probabilities for typographic invariant filtering\n"
            "    P_final = np.exp(_post_sib_lp - _post_sib_lp.max(1, keepdims=True))  # [ours] synced with sibling odds\n"
            "    P_final /= P_final.sum(1, keepdims=True)\n"
            '    if _report.get("status") == "applied":\n'
            "        _pp = np.exp(_post - _post.max(1, keepdims=True))\n"
            "        _pp /= _pp.sum(1, keepdims=True)\n"
            '        with np.load("/kaggle/temp/prefix-votes.npz", allow_pickle=False) as _v_p:\n'
            "            _v1_sel_mask = (\n"
            '                _v_p["sel_mask"]\n'
            '                if "sel_mask" in _v_p\n'
            "                else ~np.isclose(_post, base_lp, atol=1e-5).all(axis=1)\n"
            "            )\n"
            "        if _v1_glm_mask.any():  # [ours] keep non-GLM P_final synced with _post_sib_lp; only GLM/protected rows take V1 posterior\n"
            "            P_final[_v1_glm_mask] = _pp[_v1_glm_mask]\n"
            "            print(\n"
            '                f"Aligned typographic filter probabilities with V1 posterior on {_v1_glm_mask.sum()} GLM/protected texts (selected={int(_v1_sel_mask.sum())})",\n'
            "                flush=True,\n"
            "            )\n"
            "    elif _v1_glm_mask.any():  # [ours] keep fallback GLM P_final synced with base_lp\n"
            "        _bp = np.exp(base_lp - base_lp.max(1, keepdims=True))\n"
            "        _bp /= _bp.sum(1, keepdims=True)\n"
            "        P_final[_v1_glm_mask] = _bp[_v1_glm_mask]\n",
        )

    # 7. Optional rehearsal + NB_T0 shift (never touching production slugs unless overridden)
    if rehearsal > 0:
        if base == "744":
            edit("REHEARSAL_N = 0\n", f"REHEARSAL_N = {rehearsal}  # [ours] rehearsal\n")
        else:
            val_hits = [
                c
                for c in nb["cells"]
                if c["cell_type"] == "code" and "def validate_submission(path):" in _cell_code(c)
            ]
            assert len(val_hits) == 1
            rehearsal_src = REHEARSAL_CELL_TEMPLATE.format(rehearsal=rehearsal)
            ast.parse(rehearsal_src)
            nb["cells"].insert(
                nb["cells"].index(val_hits[0]) + 1,
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": rehearsal_src,
                },
            )
            edit(
                '    V1_TEST_CSV = os.path.join(DATA, "test.csv")\n',
                '    V1_TEST_CSV = os.path.join(DATA, "test.csv")\n' + REHEARSAL_V1_OFF,
            )

    if shift_hours != 0.0:
        edit(
            "    NB_T0 = time.time() - (time.monotonic() - NOTEBOOK_STARTED)\n",
            f"    NB_T0 = time.time() - (time.monotonic() - NOTEBOOK_STARTED) - ("
            f'0.0 if os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None else {float(shift_hours)!r} * 3600.0'
            f")  # [ours] shift {shift_hours}h for rehearsal\n",
        )

    # 8. Insert edge_guard_cell.py right before the GLM stage cell
    guard_src = (here / "edge_guard_cell.py").read_text(encoding="utf-8")
    ast.parse(guard_src)
    glm_idx = nb["cells"].index(glm_cell)
    nb["cells"].insert(
        glm_idx,
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": guard_src,
        },
    )

    # 9. Validate every code cell across the entire built notebook
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            _validate_code_cell(cell, idx)

    dst = (pathlib.Path(out_root) if out_root is not None else here) / slug
    dst.mkdir(parents=True, exist_ok=True)
    ipynb_path = dst / f"{slug}.ipynb"
    ipynb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    meta.pop("id_no", None)
    meta.update(
        id=f"nitramnaes/{slug}",
        title=slug,
        code_file=f"{slug}.ipynb",
        is_private=True,
        enable_internet=False,
        enable_gpu=True,
        machine_shape="NvidiaTeslaT4",
    )
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Generate .py.txt using tools/nb2py.py
    subprocess.run(
        [sys.executable, str(repo_root / "tools/nb2py.py"), str(ipynb_path)],
        check=True,
    )
    print(
        f"built {dst} (base={base}, fix_desync={fix_desync}, rehearsal={rehearsal}, shift_hours={shift_hours}, "
        f"cells={len(nb['cells'])}, edited={len(edited_cells)}, "
        f"sources={len(meta['dataset_sources'])}+{len(meta['kernel_sources'])}+{len(meta['competition_sources'])}+{len(meta['model_sources'])})"
    )
    return dst


def main():
    ap = argparse.ArgumentParser(description="Build hardened SM edge-guard forks.")
    ap.add_argument("--base", choices=["744", "743"], default="744")
    ap.add_argument("--slug", default=None)
    ap.add_argument("--rehearsal", type=int, default=0)
    ap.add_argument("--shift-hours", type=float, default=0.0)
    ap.add_argument("--fix-desync", action="store_true")
    args = ap.parse_args()
    build_fork(
        base=args.base,
        slug=args.slug,
        rehearsal=args.rehearsal,
        shift_hours=args.shift_hours,
        fix_desync=args.fix_desync,
    )


if __name__ == "__main__":
    main()
