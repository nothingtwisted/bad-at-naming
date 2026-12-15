"""Local end-to-end smoke test for glm_queue.py using strictly synthetic data.

Generates synthetic train.csv, pb_train_int4_d9.parquet (matching ref/pb115/spec.json
115 columns), spec.json, and synthetic OOF .npz files inside tempfile.TemporaryDirectory,
runs glm_queue.py end-to-end, verifies exact numerical & structural invariants, and cleans up.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
SPEC_SRC = REPO_ROOT / "ref" / "pb115" / "spec.json"
SCRIPT = HERE / "glm_queue.py"

# Import helpers for direct mathematical unit checks
sys.path.insert(0, str(HERE))
import glm_queue as gq  # noqa: E402


def verify_prompt_bootstrap_exact():
    """Verify PromptBootstrap matrix formula matches explicit sklearn balanced_accuracy_score."""
    rng = np.random.default_rng(99)
    n_prompts = 25
    y = np.tile(np.arange(18), n_prompts)
    groups = np.repeat([f"p{i}" for i in range(n_prompts)], 18)
    pred_a = y.copy()
    pred_b = y.copy()
    flip_a = rng.random(len(y)) < 0.25
    flip_b = rng.random(len(y)) < 0.30
    pred_a[flip_a] = rng.integers(0, 18, size=flip_a.sum())
    pred_b[flip_b] = rng.integers(0, 18, size=flip_b.sum())

    pb = gq.PromptBootstrap(y, groups, n_boot=30, seed=7)
    da_fast = pb.bacc_draws(pred_a)
    db_fast = pb.bacc_draws(pred_b)

    # Replicate exact RNG draw sequence manually with sklearn
    rng2 = np.random.default_rng(7)
    up = np.unique(groups)
    gi = [np.flatnonzero(groups == g) for g in up]
    draws = rng2.integers(0, len(up), size=(30, len(up)))
    for b in range(30):
        idx = np.concatenate([gi[p] for p in draws[b]])
        ref_a = balanced_accuracy_score(y[idx], pred_a[idx])
        ref_b = balanced_accuracy_score(y[idx], pred_b[idx])
        assert abs(da_fast[b] - ref_a) < 1e-12, f"Bootstrap mismatch A: {da_fast[b]} vs {ref_a}"
        assert abs(db_fast[b] - ref_b) < 1e-12, f"Bootstrap mismatch B: {db_fast[b]} vs {ref_b}"
    print("[PASS] PromptBootstrap matches sklearn balanced_accuracy_score to <1e-12")


def build_synthetic_dataset(root: Path):
    """Create synthetic Kaggle-layout inputs under `root` (zero competition data)."""
    rng = np.random.default_rng(2026)
    labels = gq.LABELS
    n_cls = len(labels)
    g53, gf, fab = gq.G53, gq.GF, gq.FAB

    n_prompts = 40
    n_rows = n_prompts * n_cls  # 720 synthetic rows, 18 balanced classes per prompt
    ids = np.array([f"syn_row_{i:05d}" for i in range(n_rows)])
    prompt_ids = np.repeat([f"syn_prompt_{p:03d}" for p in range(n_prompts)], n_cls)
    y = np.tile(np.arange(n_cls), n_prompts)
    models = np.array([labels[c] for c in y])

    # Variable lengths spanning 30..650 tokens so min(ntok, 512) clipping is exercised
    raw_ntok = rng.integers(30, 650, size=n_rows)
    ntok_capped = np.minimum(raw_ntok, 512)
    # Synthetic text with ~4 chars/token (plus noise) so cheap_len_proxy correlates realistically
    char_lens = np.maximum(20, (raw_ntok * rng.uniform(3.4, 4.6, size=n_rows)).astype(int))
    texts = ["x" * int(L) for L in char_lens]

    # 1. name-that-llm/train.csv
    comp_dir = root / "competitions" / "name-that-llm"
    comp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "prompt_id": prompt_ids, "text": texts, "model": models}).to_csv(
        comp_dir / "train.csv", index=False
    )

    # 2. ntl-prefixb-full-115/spec.json (copied schema from ref/pb115/spec.json)
    pb_spec_dir = root / "datasets" / "lumibee" / "ntl-prefixb-full-115"
    pb_spec_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SPEC_SRC, pb_spec_dir / "spec.json")
    with open(SPEC_SRC) as f:
        spec = json.load(f)
    cols = spec["features_54"] + spec["features_61"]
    assert len(cols) == 115

    # 3. name-that-llm-pipeline-code/pb_train_int4_d9.parquet (115 features + id)
    # Give strong signal for glm-5.3 / glm-5.3-flash and mild noisy signal for claude-fable-5
    pipe_dir = root / "datasets" / "siddhantrajhans" / "name-that-llm-pipeline-code"
    pipe_dir.mkdir(parents=True, exist_ok=True)
    X = rng.normal(0.0, 1.0, size=(n_rows, len(cols)))
    X[y == g53, 1:10] += 1.6
    X[y == gf, 10:19] += 1.6
    X[y == fab, 19:24] += 0.5
    # Slight overlap between Fable and GLM features to induce realistic flips
    X[y == fab, 1:4] += 0.35
    pb_df = pd.DataFrame(X, columns=cols)
    pb_df["glm53:n_tok"] = ntok_capped.astype(np.int64)
    pb_df["flash:n_tok"] = ntok_capped.astype(np.int64)
    pb_df["glm53:top5"] = 1.0
    pb_df.insert(0, "id", ids)
    # Shuffle parquet row order to test .loc[train.id] alignment
    pb_df = pb_df.sample(frac=1.0, random_state=11).reset_index(drop=True)
    pb_df.to_parquet(pipe_dir / "pb_train_int4_d9.parquet", index=False)

    # Helper to create realistic pre-GLM log-probs with GLM/Fable confusion
    def make_logits(acc_strength, noise_sd=1.1):
        z = rng.normal(0.0, noise_sd, size=(n_rows, n_cls))
        z[np.arange(n_rows), y] += acc_strength
        # Inject GLM <-> Fable confusion so GLM stage has real work and Fable risk
        m_g = np.isin(y, [g53, gf])
        z[m_g, fab] += rng.uniform(0.5, 2.2, size=m_g.sum())
        z[m_g, g53] -= 0.4
        z[m_g, gf] -= 0.4
        m_f = y == fab
        z[m_f, g53] += rng.uniform(0.3, 1.8, size=m_f.sum())
        z[m_f, gf] += rng.uniform(0.2, 1.5, size=m_f.sum())
        return log_softmax(z, axis=1)

    # 4. OOF .npz files (with shuffled row/label order to verify align_oof!)
    l24_dir = root / "datasets" / "kaushikkaushik" / "ntl-honest-oof-l24-readers"
    l24_dir.mkdir(parents=True, exist_ok=True)
    perm_rows = rng.permutation(n_rows)
    perm_labs = rng.permutation(n_cls)
    shuf_labs = np.array(labels)[perm_labs]

    lp_q38 = make_logits(2.4)
    np.savez(
        l24_dir / "oof__q38r4__oof.npz",
        lp=lp_q38[perm_rows][:, perm_labs],
        ids=ids[perm_rows],
        labels=shuf_labs,
    )

    prompt_to_fold = {f"syn_prompt_{p:03d}": p % 5 for p in range(n_prompts)}
    row_fold = np.array([prompt_to_fold[p] for p in prompt_ids])
    for r, strength in (("q14v5", 2.3), ("q8v5", 2.1), ("ll8v5", 1.9)):
        lp_5 = np.stack([make_logits(strength + 0.6, noise_sd=0.9) for _ in range(5)], axis=0)
        # Make held-out fold strictly worse per prompt so argmin recovers it
        for k in range(5):
            mk = row_fold == k
            lp_5[k, mk] = make_logits(strength - 0.5, noise_sd=1.2)[mk]
        np.savez(
            l24_dir / f"oof_dump_{r}.npz",
            lp=lp_5[:, perm_rows, :][:, :, perm_labs],
            ids=ids[perm_rows],
            labels=shuf_labs,
        )

    nat_dir = root / "datasets" / "darren2049" / "ntl-native-expert-oof"
    nat_dir.mkdir(parents=True, exist_ok=True)
    lp_nat = make_logits(2.2)
    np.savez(
        nat_dir / "native_oof.npz",
        lp=lp_nat[perm_rows],  # test labels=None branch (canonical order)
        ids=ids[perm_rows],
    )


def main():
    verify_prompt_bootstrap_exact()

    with tempfile.TemporaryDirectory(prefix="sm_glm_queue_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        inp = tmp / "input"
        out = tmp / "working"
        inp.mkdir()
        out.mkdir()

        build_synthetic_dataset(inp)

        env = os.environ.copy()
        env["GLM_INPUT"] = str(inp)
        env["GLM_OUT"] = str(out)

        proc = subprocess.run(
            [sys.executable, str(SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print("=== STDOUT ===\n" + proc.stdout)
            print("=== STDERR ===\n" + proc.stderr)
            raise AssertionError(f"glm_queue.py exited with code {proc.returncode}")

        summary_path = out / "glm_queue_summary.json"
        assert summary_path.is_file(), "Missing glm_queue_summary.json"
        raw_json = summary_path.read_text()
        summary = json.loads(raw_json)

        # Privacy / CLAUDE.md check: zero synthetic row/prompt IDs leaked anywhere
        for forbidden in ("syn_row_", "syn_prompt_", "xxxxxxxxxx"):
            assert forbidden not in raw_json, f"Leaked per-row token {forbidden!r} into JSON!"
            assert forbidden not in proc.stdout, f"Leaked per-row token {forbidden!r} into stdout!"

        # Structural checks
        bases = list(summary["meta"]["bases"].keys())
        assert bases == ["q38r4", "readers", "readers+native"], f"Unexpected bases: {bases}"

        s1 = summary["section1_queue_policies"]
        expected_s1 = 3 * len(gq.COST_MODELS) * len(gq.BUDGET_COVS) * len(gq.POLICIES)
        assert len(s1) == expected_s1, f"Expected {expected_s1} Section 1 rows, got {len(s1)}"

        # Equal-budget invariant & shared_priority <=15% exact match
        by_key = {(r["base"], r["cost_model"], r["budget_cov"], r["policy"]): r for r in s1}
        for r in s1:
            used = r["tok1_raw"] if r["cost_model"] == "tok1" else r["tok29_raw"]
            assert used <= r["budget_raw"], f"Budget exceeded: {r}"
            assert np.isfinite(r["bal_acc"]) and 0.0 <= r["bal_acc"] <= 1.0
            assert np.isfinite(r["dir_diff_vs_baseline_mass_ci95"])
            assert r["boot_ci95_lo"] <= r["boot_ci95_hi"] + 1e-12
            if r["policy"] == "shared_priority_744" and r["budget_cov"] <= 0.15:
                bm = by_key[(r["base"], r["cost_model"], r["budget_cov"], "baseline_mass")]
                assert r["n_sel"] == bm["n_sel"] and r["tok1_raw"] == bm["tok1_raw"]
                assert abs(r["bal_acc"] - bm["bal_acc"]) < 1e-12

        assert len(summary["section1_go_nogo"]) == 3 * len(gq.COST_MODELS)
        assert len(summary["section1_ramp_mode_check"]) == 6

        # Section 2 checks
        assert set(summary["section2_flips"].keys()) == set(bases)
        for b in bases:
            assert "0.10->0.23" in summary["section2_flips"][b]
            assert "0.00->0.10" in summary["section2_flips"][b]
        assert len(summary["section2_1d_slices"]) == len(gq.SWEEP_COVS) * (
            len(gq.ALPHA_GRID) + len(gq.W_GRID) + len(gq.MARG_W_GRID) + len(gq.FABLE_GUARDS)
        )
        assert len(summary["section2_nested_cv"]) == 3 * len(gq.SWEEP_COVS) * 4
        assert len(summary["section2_dirichlet_fable_check"]) == 2 * (1 + (len(gq.FABLE_GUARDS) - 1) + 1)

        # Verify kernel-metadata.json validity & required settings
        meta_path = HERE / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text())
        assert meta["id"] == "nitramnaes/lco-glm-queue"
        assert meta["code_file"] == "glm_queue.py"
        assert meta["is_private"] is True
        assert meta["enable_gpu"] is False
        assert meta["enable_internet"] is False
        assert meta["competition_sources"] == ["name-that-llm"]
        assert meta["model_sources"] == []

        print(
            f"[PASS] End-to-end synthetic run exited 0 in {summary['meta']['total_elapsed_s']:.1f}s "
            f"(JSON size={len(raw_json)} bytes, 168 S1 rows, 36 S2 nested-CV rows, 0 row leaks)."
        )
        # Print tail of glm_queue.py output for visibility
        tail_lines = proc.stdout.strip().splitlines()[-15:]
        print("--- glm_queue.py stdout tail ---")
        for line in tail_lines:
            print("  " + line)

    assert not Path(tmpdir).exists(), "Temporary directory was not cleaned up!"
    print("[PASS] Temporary synthetic directory cleaned up. ALL SMOKE TESTS PASSED (100%).")


if __name__ == "__main__":
    main()
