"""Port kirilltym's GPT-5.6 class-LM agreement gate onto our guarded 0.744 fork.

Source of the gate: kirilltym/glm-kimi-atlas-which-vote-changed-the-score V47/V48
(reference copy in forks/kirilltym-glm-kimi-atlas-which-vote/). Code is copied verbatim;
only the anchors are ours. Two edits, both additive:
  A. infer.py cell: record_gpt_views() saves the six-member blend (before GSQ 27B) and the
     mean native-fold scores for the four GPT labels to FINAL_LOGITS + ".gpt-views.npz".
  B. CLM cell: corroborate_gpt() -- when CLM_W 0.60 overturns a GPT-5.6 answer, keep the
     incumbent only if CLM at 0.40, both saved views (unique winner) and the prior all put it first.
If the views file is missing or malformed the CLM stage falls back to today's behaviour
(`view_fallback` in the CLM report).

usage:
  python -I experiments/ak-clm-agree-gate/build_fork.py                 # base lco-sm-744-edge
  python -I experiments/ak-clm-agree-gate/build_fork.py --base r60      # base lco-sm-744-r60
  python -I experiments/ak-clm-agree-gate/build_fork.py --base r60-nokimi  # base lco-sm-744-r60-nokimi (SM slot 3, Dec 16)
  python -I experiments/ak-clm-agree-gate/build_fork.py --rehearsal 500 # 500 train rows as test (commit only)
  add --owner akennedy1947 to push from AK's own Kaggle account
"""
import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASES = {
    "edge": ROOT / "experiments/sm-744-edge/lco-sm-744-edge",
    "r60": ROOT / "experiments/sm-744-edge/lco-sm-744-r60",
    "r60-nokimi": ROOT / "experiments/sm-744-edge/lco-sm-744-r60-nokimi",
}

# ---- A. infer.py ------------------------------------------------------------------------------
A1_OLD = "\nP = blend(LP)\n"
A1_NEW = '''
# [ours: AK clm-gate] kirilltym V47 record_gpt_views, verbatim
def record_gpt_views(path, ids, labels, blend, per_fold, finite):
    """Keep the two original rankings before native predictions enter the blend."""
    if not path:
        return
    four = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
    order = [labels.index(name) for name in four]
    first = np.asarray(blend, dtype=float)[:, order]
    second = np.asarray(per_fold, dtype=float).mean(axis=0)[:, order]
    valid = np.asarray(finite, dtype=bool)
    if first.shape != second.shape or first.shape != (len(ids), 4) or valid.shape != (len(ids),):
        raise ValueError("Unexpected reader dimensions")
    valid = valid & np.isfinite(first).all(1) & np.isfinite(second).all(1)
    target = str(path) + ".gpt-views.npz"
    temp = target + ".part.npz"
    np.savez(temp, ids=np.asarray(ids, dtype=str), names=np.asarray(four),
             blend=first, native=second, valid=valid)
    os.replace(temp, target)


P = blend(LP)
early_blend = P.copy()  # [ours: AK clm-gate]
if a.save_final_logits:
    previous = a.save_final_logits + ".gpt-views.npz"
    if os.path.isfile(previous):
        os.unlink(previous)
'''

A2_OLD = "    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1)\n    return probs\n"
A2_NEW = '''    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1)
    try:  # [ours: AK clm-gate]
        record_gpt_views(
            a.save_final_logits, test.id.astype(str).to_numpy(),
            LABELS, early_blend, lp, z["finite"],
        )
    except Exception as exc:
        log("Using the original tagged vote", repr(exc))
    return probs
'''

# ---- B. CLM cell ------------------------------------------------------------------------------
B1_OLD = "    def _clm_member(out, test_csv, v1_out, final_logits, nb_t0, d, max_changed=CLM_MAX_CHANGED):\n"
B1_NEW = '''    # [ours: AK clm-gate] kirilltym V47 corroborate_gpt, verbatim
    def corroborate_gpt(path, ids, names, rows, prior, tag, old, full):
        """Trust a weaker tag only if two upstream views back the incumbent."""
        with np.load(str(path) + ".gpt-views.npz", allow_pickle=False) as data:
            if data["ids"].tolist() != list(ids) or data["names"].tolist() != list(names):
                raise ValueError("Reader order differs from the current file")
            if data["valid"].shape != (len(ids),) or data["valid"].dtype != bool:
                raise ValueError("Invalid availability flag")
            ok = data["valid"][rows].copy()
            top = prior.argmax(1)
            for key in ("blend", "native"):
                if data[key].shape != (len(ids), len(names)):
                    raise ValueError("Unexpected reader shape")
                view = data[key][rows]
                # Require a unique first choice from each view.
                best = view[np.arange(len(rows)), top]
                ok &= np.isfinite(view).all(1)
                ok &= (view >= best[:, None]).sum(1) == 1

        alternate = (prior + 0.40 * np.log(tag + 1e-9)).argmax(1)
        incumbent = np.asarray(names)[top]
        keep = ok & (top == alternate) & (incumbent == old) & (old != full)
        # Only settle disputes within GPT-5.6. Keep 5.5 comparisons unchanged.
        keep &= np.isin(old, names[1:]) & np.isin(full, names[1:])
        # This can only drop an existing tag reversal, so it cannot increase its count.
        return np.where(keep, old, full)

''' + B1_OLD

B2_OLD = "            _clm_rep.update(\n                read=int(len(_ix)),\n"
B2_NEW = '''            # [ours: AK clm-gate] kirilltym V47 gate call, verbatim
            # Respect the original veto even if the new check would reduce the count.
            if CLM_W == 0.60 and np.mean(_old != _new) <= max_changed:
                try:
                    candidate = corroborate_gpt(
                        final_logits, _q.id, CLM_GPT4, _ix, _L[_ix], _pp, _old, _new,
                    )
                    assert np.all((candidate == _new) | (candidate == _old))
                    _clm_rep["confirmed_incumbents"] = int((candidate != _new).sum())
                    _new = candidate
                except Exception as exc:
                    _clm_rep["view_fallback"] = repr(exc)[:160]
''' + B2_OLD

REHEARSAL_DIAG = '''                    if globals().get("REHEARSAL", False):  # [ours: AK rehearsal-only diagnostic]
                        try:
                            _y = (pd.read_csv(os.path.join(DATA, "train.csv"), usecols=["id", "model"], dtype={"id": str})
                                  .set_index("id").model.reindex(_q.id.to_numpy()[_ix]).to_numpy())
                            _c, _g = _new != _old, candidate != _new
                            _clm_rep["rehearsal_gate"] = dict(
                                clm_changed=int(_c.sum()),
                                clm_changed_old_right=int((_old[_c] == _y[_c]).sum()),
                                clm_changed_new_right=int((_new[_c] == _y[_c]).sum()),
                                gate_reverted=int(_g.sum()),
                                gate_reverted_full_right=int((_new[_g] == _y[_g]).sum()),
                                gate_reverted_gated_right=int((candidate[_g] == _y[_g]).sum()),
                            )
                            print("REHEARSAL clm gate:", _clm_rep["rehearsal_gate"], flush=True)
                        except Exception as _e_rd:
                            print("REHEARSAL clm gate diagnostic failed:", repr(_e_rd)[:160], flush=True)
'''

EDITS = [
    ("%%writefile infer.py", A1_OLD, A1_NEW),
    ("%%writefile infer.py", A2_OLD, A2_NEW),
    ("def _clm_member", B1_OLD, B1_NEW),
    ("def _clm_member", B2_OLD, B2_NEW),
]


def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=sorted(BASES), default="edge")
    ap.add_argument("--rehearsal", type=int, default=0)
    ap.add_argument("--owner", default=None, help="Kaggle account for the kernel id (default: same as base)")
    args = ap.parse_args()

    base = BASES[args.base]
    meta = json.loads((base / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb = json.loads((base / meta["code_file"]).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]

    for key, old, new in EDITS:
        hits = [c for c in code if key in src(c)]
        assert len(hits) == 1, f"cell {key!r}: {len(hits)} hits"
        s = src(hits[0])
        assert s.count(old) == 1, f"anchor {old[:50]!r} found {s.count(old)} times in {key!r}"
        hits[0]["source"] = s.replace(old, new)
        print(f"edited {key!r}: {old.strip()[:60]!r}")

    if args.rehearsal:
        old = "REHEARSAL_N = 0\n"
        hits = [c for c in code if old in src(c)]
        assert len(hits) == 1 and src(hits[0]).count(old) == 1, "REHEARSAL_N = 0 anchor"
        hits[0]["source"] = src(hits[0]).replace(old, f"REHEARSAL_N = {args.rehearsal}\n")
        print(f"edited REHEARSAL_N -> {args.rehearsal}")
        # rehearsal-only diagnostic: aggregate counts of right answers, plain CLM vs gate (no per-row output)
        old = "                    _new = candidate\n"
        hits = [c for c in code if old in src(c)]
        assert len(hits) == 1 and src(hits[0]).count(old) == 1, "_new = candidate anchor"
        hits[0]["source"] = src(hits[0]).replace(old, REHEARSAL_DIAG + old)
        print("inserted rehearsal gate diagnostic")

    slug = "lco-ak-744-clmgate" + ("" if args.base == "edge" else f"-{args.base}")
    if args.rehearsal:
        slug += "-rehearsal"
    dst = ROOT / "experiments/ak-clm-agree-gate" / slug
    dst.mkdir(parents=True, exist_ok=True)
    code_file = f"{slug}.ipynb"
    (dst / code_file).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta.pop("id_no", None)
    owner = args.owner or meta["id"].split("/")[0]
    meta.update(id=f"{owner}/{slug}", title=slug, code_file=code_file,
                is_private=True, enable_internet=False, enable_gpu=True, machine_shape="NvidiaTeslaT4")
    (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", dst.relative_to(ROOT), "| sources:", len(meta["dataset_sources"]),
          len(meta["kernel_sources"]), len(meta["model_sources"]))


if __name__ == "__main__":
    main()
