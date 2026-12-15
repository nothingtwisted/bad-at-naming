"""Local synthetic smoke test for cousin_eval_v2.py (CPU, zero competition data).

Run from repo root or script directory:
    python3 experiments/sm-cousin-v2/smoke_test.py
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
EVAL_SCRIPT = HERE / "cousin_eval_v2.py"

LABELS = [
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

COUSIN_SUFFIXES = [
    "n_tok",
    "lp_mean",
    "lp_std",
    "lp_q05",
    "lp_q10",
    "lp_q25",
    "lp_q50",
    "lp_q75",
    "lp_q90",
    "lp_min",
    "ent_mean",
    "ent_std",
    "z_mean",
    "z_q10",
    "z_q50",
    "top1",
    "top5",
    "top20",
    "rank_ge100",
    "logrank_mean",
    "lp_first",
    "lp_second",
]


def load_eval_module():
    spec = importlib.util.spec_from_file_location("cousin_eval_v2", EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def assert_all_finite(obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj}"


def make_synthetic_cousin_df(
    ids: list[str],
    y: np.ndarray,
    tag: str,
    target_indices: list[int],
    rng: np.random.Generator,
) -> pd.DataFrame:
    n = len(ids)
    # Build realistic correlated features with clear synthetic within-lab signal
    signal_dim = rng.normal(0.0, 1.0, size=(n, 3))
    class_centers = {
        idx: np.array(
            [
                1.8 * math.cos(2.0 * math.pi * j / len(target_indices)),
                1.8 * math.sin(2.0 * math.pi * j / len(target_indices)),
                0.9 * (1 if j % 2 == 0 else -1),
            ]
        )
        for j, idx in enumerate(target_indices)
    }
    for i in range(n):
        if int(y[i]) in class_centers:
            signal_dim[i] += class_centers[int(y[i])]

    n_tok = rng.integers(30, 260, size=n).astype(np.float64)
    lp_mean = -3.5 + 0.4 * signal_dim[:, 0] + rng.normal(0, 0.25, n)
    lp_std = np.clip(3.2 + 0.3 * signal_dim[:, 1] + rng.normal(0, 0.2, n), 0.5, 8.0)
    lp_first = lp_mean - 0.2 + 0.35 * signal_dim[:, 2] + rng.normal(0, 0.15, n)
    lp_second = lp_mean + 0.2 - 0.35 * signal_dim[:, 2] + rng.normal(0, 0.15, n)
    ent_mean = np.clip(1.6 + 0.2 * signal_dim[:, 1] + rng.normal(0, 0.15, n), 0.2, 5.0)
    z_mean = lp_mean + ent_mean

    data = {
        f"{tag}:n_tok": n_tok,
        f"{tag}:lp_mean": lp_mean,
        f"{tag}:lp_std": lp_std,
        f"{tag}:lp_q05": lp_mean - 2.2 * lp_std + rng.normal(0, 0.2, n),
        f"{tag}:lp_q10": lp_mean - 1.7 * lp_std + 0.3 * signal_dim[:, 0] + rng.normal(0, 0.2, n),
        f"{tag}:lp_q25": lp_mean - 0.8 * lp_std + rng.normal(0, 0.15, n),
        f"{tag}:lp_q50": lp_mean + 0.3 * lp_std + rng.normal(0, 0.15, n),
        f"{tag}:lp_q75": lp_mean + 0.8 * lp_std + rng.normal(0, 0.15, n),
        f"{tag}:lp_q90": lp_mean + 1.0 * lp_std + 0.35 * signal_dim[:, 1] + rng.normal(0, 0.1, n),
        f"{tag}:lp_min": lp_mean - 4.0 * lp_std + rng.normal(0, 0.4, n),
        f"{tag}:ent_mean": ent_mean,
        f"{tag}:ent_std": np.clip(0.9 + 0.1 * rng.normal(0, 1, n), 0.1, 3.0),
        f"{tag}:z_mean": z_mean,
        f"{tag}:z_q10": z_mean - 2.0 + 0.3 * signal_dim[:, 0] + rng.normal(0, 0.2, n),
        f"{tag}:z_q50": z_mean + 0.8 + 0.3 * signal_dim[:, 2] + rng.normal(0, 0.2, n),
        f"{tag}:top1": np.clip(0.40 + 0.05 * signal_dim[:, 0] + rng.normal(0, 0.03, n), 0.01, 0.99),
        f"{tag}:top5": np.clip(0.65 + 0.05 * signal_dim[:, 1] + rng.normal(0, 0.03, n), 0.05, 0.99),
        f"{tag}:top20": np.clip(0.79 + 0.04 * signal_dim[:, 2] + rng.normal(0, 0.03, n), 0.10, 0.99),
        f"{tag}:rank_ge100": np.clip(0.10 - 0.02 * signal_dim[:, 0] + rng.normal(0, 0.02, n), 0.0, 0.8),
        f"{tag}:logrank_mean": np.clip(1.6 - 0.15 * signal_dim[:, 1] + rng.normal(0, 0.1, n), 0.1, 5.0),
        f"{tag}:lp_first": lp_first,
        f"{tag}:lp_second": lp_second,
    }
    assert list(data.keys()) == [f"{tag}:{s}" for s in COUSIN_SUFFIXES]
    return pd.DataFrame(data, index=pd.Index(ids, name="id"))


def make_synthetic_oof_logits(
    y: np.ndarray,
    strength: float,
    rng: np.random.Generator,
    confuse_gemini_flash: bool = True,
) -> np.ndarray:
    n = len(y)
    logits = rng.normal(0.0, 0.65, size=(n, 18))
    logits[np.arange(n), y] += strength
    if confuse_gemini_flash:
        flash_idx = [LABELS.index(m) for m in ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")]
        gpt4_idx = [LABELS.index(m) for m in ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra")]
        for i in range(n):
            if y[i] in flash_idx:
                logits[i, y[i]] -= 0.75 * strength
                for f in flash_idx:
                    logits[i, f] += 0.55 * strength
            elif y[i] in gpt4_idx:
                logits[i, y[i]] -= 0.70 * strength
                for g in gpt4_idx:
                    logits[i, g] += 0.50 * strength
    return logits - logsumexp(logits, axis=1, keepdims=True)


def save_shuffled_oof(
    path: Path,
    lp: np.ndarray,
    ids: list[str],
    rng: np.random.Generator,
    y: np.ndarray | None = None,
    folds: np.ndarray | None = None,
) -> None:
    row_perm = rng.permutation(len(ids))
    lab_perm = rng.permutation(len(LABELS))
    ids_arr = np.asarray(ids)[row_perm]
    labs_arr = np.asarray(LABELS)[lab_perm]
    if lp.ndim == 2:
        lp_out = lp[row_perm][:, lab_perm]
    elif lp.ndim == 3:
        lp_out = lp[:, row_perm, :][:, :, lab_perm]
    else:
        raise ValueError(lp.ndim)
    kw = {"lp": lp_out, "ids": ids_arr, "labels": labs_arr}
    if y is not None:
        kw["y"] = y[row_perm]
    if folds is not None:
        kw["folds"] = folds[row_perm]
    np.savez(path, **kw)


def test_blend_unit(mod) -> None:
    rng = np.random.default_rng(7)
    Rlp = rng.normal(0, 1.5, size=(60, 18))
    Rlp -= logsumexp(Rlp, axis=1, keepdims=True)
    C = rng.normal(0, 2.0, size=(60, 18))
    cols = np.array([LABELS.index(m) for m in mod.GEMINI_4_LABELS], dtype=np.int64)

    before_mass = logsumexp(Rlp[:, cols], axis=1)
    old_out = mod.blend_old_leaking(Rlp, C, 1.0, cols)
    fix_out = mod.blend_preserve_mass(Rlp, C, 1.0, cols)
    after_mass_old = logsumexp(old_out[:, cols], axis=1)
    after_mass_fix = logsumexp(fix_out[:, cols], axis=1)

    assert np.allclose(after_mass_fix, before_mass, atol=1e-12), "Fixed blend failed mass preservation"
    assert np.allclose(np.exp(fix_out).sum(axis=1), 1.0, atol=1e-12), "Fixed blend probs do not sum to 1"
    other_cols = np.setdiff1d(np.arange(18), cols)
    assert np.allclose(fix_out[:, other_cols], Rlp[:, other_cols], atol=1e-12), "Non-target cols altered"
    shift_old = float((after_mass_old - before_mass).mean())
    assert shift_old < -0.5, f"Expected large negative shift from old blend, got {shift_old}"
    print(f"[UNIT PASS] blend_preserve_mass exact (old shift={shift_old:+.4f} nats)")


def test_full_synthetic_pipeline() -> None:
    rng = np.random.default_rng(123)
    n_prompts = 25
    rows = []
    for p in range(n_prompts):
        for k, model_name in enumerate(LABELS):
            n_words = int(rng.integers(25, 220))
            txt = " ".join(f"synw{(i + p + k) % 97}" for i in range(n_words))
            rows.append(
                {
                    "id": f"syn_{p:03d}_{k:02d}",
                    "prompt_id": f"prompt_{p:03d}",
                    "model": model_name,
                    "text": txt,
                }
            )
    train_df = pd.DataFrame(rows)
    y = train_df["model"].map({m: i for i, m in enumerate(LABELS)}).to_numpy(dtype=np.int64)
    ids = train_df["id"].tolist()

    gem_idx = [LABELS.index(m) for m in ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")]
    gpt_idx = [LABELS.index(m) for m in ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra")]

    df_gemma = make_synthetic_cousin_df(ids, y, "gemma4", gem_idx, rng)
    df_gpt = make_synthetic_cousin_df(ids, y, "gptoss", gpt_idx, rng)

    with tempfile.TemporaryDirectory() as tmp_in, tempfile.TemporaryDirectory() as tmp_out:
        in_dir = Path(tmp_in)
        out_dir = Path(tmp_out)

        comp_dir = in_dir / "competitions" / "name-that-llm"
        comp_dir.mkdir(parents=True)
        train_df.to_csv(comp_dir / "train.csv", index=False)

        cousin_dir = in_dir / "notebooks" / "nitramnaes" / "lco-cousin-lik"
        cousin_dir.mkdir(parents=True)
        df_gemma.to_parquet(cousin_dir / "feat_gemma4.parquet")
        df_gpt.to_parquet(cousin_dir / "feat_gptoss.parquet")

        sidd_dir = in_dir / "datasets" / "siddhantrajhans" / "name-that-llm-pipeline-code"
        sidd_dir.mkdir(parents=True)
        lp_q38 = make_synthetic_oof_logits(y, strength=2.2, rng=rng, confuse_gemini_flash=True)
        save_shuffled_oof(sidd_dir / "oof__q38r4__oof.npz", lp_q38, ids, rng)

        l24_dir = in_dir / "datasets" / "kaushikkaushik" / "ntl-honest-oof-l24-readers"
        l24_dir.mkdir(parents=True)
        prompt_nums = np.array([int(p.split("_")[1]) for p in train_df["prompt_id"]])
        for reader, strength in [("q14v5", 2.0), ("q8v5", 1.8), ("ll8v5", 1.6)]:
            base_lp = make_synthetic_oof_logits(y, strength=strength, rng=rng, confuse_gemini_flash=True)
            lp5 = np.stack([base_lp.copy() for _ in range(5)], axis=0)
            for k in range(5):
                # In-fold prompts get boosted fit; held-out prompt (p % 5 == k) stays lower
                in_fold = (prompt_nums % 5) != k
                lp5[k, in_fold, y[in_fold]] += 1.4
                lp5[k] = lp5[k] - logsumexp(lp5[k], axis=1, keepdims=True)
            save_shuffled_oof(l24_dir / f"oof_dump_{reader}.npz", lp5, ids, rng)

        nat_dir = in_dir / "datasets" / "darren2049" / "ntl-native-expert-oof"
        nat_dir.mkdir(parents=True)
        lp_nat = make_synthetic_oof_logits(y, strength=2.3, rng=rng, confuse_gemini_flash=True)
        save_shuffled_oof(nat_dir / "native_oof.npz", lp_nat, ids, rng, y=y)

        # Deliberately create non-prompt-grouped StratifiedKFold folds on stack_oof.npz to test audit
        stk_dir = in_dir / "datasets" / "tbn12321" / "ntl-stack-oof"
        stk_dir.mkdir(parents=True)
        skf_folds = np.zeros(len(y), dtype=np.int64)
        for f_id, (_, va) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=9).split(y, y)):
            skf_folds[va] = f_id
        lp_stk = make_synthetic_oof_logits(y, strength=2.9, rng=rng, confuse_gemini_flash=True)
        save_shuffled_oof(stk_dir / "stack_oof.npz", lp_stk, ids, rng, y=y, folds=skf_folds)

        env = os.environ.copy()
        env["COUSIN_INPUT"] = str(in_dir)
        env["COUSIN_OUT"] = str(out_dir)

        proc = subprocess.run(
            [sys.executable, str(EVAL_SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise AssertionError(f"cousin_eval_v2.py failed with exit code {proc.returncode}")

        # Ensure aggregates-only logging (no synthetic text tokens or row IDs leaked to stdout)
        assert "synw" not in proc.stdout, "Row text leaked into stdout!"
        assert "syn_000_00" not in proc.stdout, "Row ID leaked into stdout!"
        for sec_hdr in ("SECTION 1:", "SECTION 2:", "SECTION 3:", "SECTION 4:"):
            assert sec_hdr in proc.stdout, f"Missing {sec_hdr} in stdout"

        summary_path = out_dir / "cousin_v2_summary.json"
        assert summary_path.is_file(), "cousin_v2_summary.json was not written"
        summary_text = summary_path.read_text(encoding="utf-8")
        assert "synw" not in summary_text and "syn_000_00" not in summary_text
        summary = json.loads(summary_text)
        assert_all_finite(summary)

        # Verify Section 1 audit catches multi-fold prompts in stack_oof
        sec1 = summary["section1_stack_audit"]
        assert sec1["status"] == "ok"
        assert sec1["y_matches_train"] is True
        assert sec1["n_prompts_spanning_gt1_fold"] > 0
        assert set(sec1["model_comparison"].keys()) >= {"stack_oof", "readers", "readers+native"}

        # Verify Section 2 bug verification invariants
        sec2 = summary["section2_bug_verification"]
        for tag in ("gemma4", "gptoss"):
            rows_t = sec2["tags"][tag]["rows"]
            row_a1 = [r for r in rows_t if abs(r["alpha"] - 1.0) < 1e-9][0]
            assert row_a1["old_mean_lse_shift"] < -0.5
            assert row_a1["fixed_max_abs_lse_err"] < 1e-11
            assert abs(row_a1["fixed_mean_total_prob"] - 1.0) < 1e-11

        # Verify Section 3 specialists learned synthetic signal cleanly
        sec3 = summary["section3_specialists"]
        for k in ("gemma4:gemini_4", "gemma4:gemini_flash_3", "gptoss:gpt_5", "gptoss:gpt_4"):
            assert k in sec3, f"Missing specialist {k}"
            assert sec3[k]["best_solo_within_bacc"] > 0.50, f"Weak synthetic specialist {k}: {sec3[k]}"
        assert sec3["gemma4:gemini_flash_3"]["models"]["ENS_0.5LR_0.5LGBM"]["auc_37_vs_38"] > 0.70

        # Verify Section 4 fusion, 1000-boot, 200-sparse draws, per-class recall
        sec4 = summary["section4_fusion"]
        bases_seen = {r["base"] for r in sec4["results"]}
        assert {"readers", "readers+native", "stack_oof"}.issubset(bases_seen)
        for r in sec4["results"]:
            assert r["prompt_bootstrap_1000"]["n_boot"] == 1000
            assert r["sparse_draws_200"]["n_draws"] == 200
            assert r["sparse_draws_200"]["se_of_mean"] >= 0.0
            if r["tag"] != "combined":
                assert "per_class_recall" in r and "_target_rows_acc" in r["per_class_recall"]

        print(
            f"[FULL SMOKE PASS] elapsed={summary['elapsed_seconds']:.2f}s | "
            f"stack audit caught {sec1['n_prompts_spanning_gt1_fold']}/{n_prompts} multi-fold prompts | "
            f"gemma4 flash3 ENS within_bacc={sec3['gemma4:gemini_flash_3']['models']['ENS_0.5LR_0.5LGBM']['within_bacc']:.3f} "
            f"(3.7v3.8 AUC={sec3['gemma4:gemini_flash_3']['models']['ENS_0.5LR_0.5LGBM']['auc_37_vs_38']:.3f})"
        )


def test_graceful_missing_optional_oofs() -> None:
    rng = np.random.default_rng(456)
    rows = []
    for p in range(15):
        for k, m in enumerate(LABELS):
            rows.append(
                {
                    "id": f"min_{p:03d}_{k:02d}",
                    "prompt_id": f"mp_{p:03d}",
                    "model": m,
                    "text": " ".join(f"w{i % 20}" for i in range(40)),
                }
            )
    train_df = pd.DataFrame(rows)
    y = train_df["model"].map({m: i for i, m in enumerate(LABELS)}).to_numpy(dtype=np.int64)
    gem_idx = [LABELS.index(m) for m in ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")]
    df_gemma = make_synthetic_cousin_df(train_df["id"].tolist(), y, "gemma4", gem_idx, rng)

    with tempfile.TemporaryDirectory() as tmp_in, tempfile.TemporaryDirectory() as tmp_out:
        (Path(tmp_in) / "name-that-llm").mkdir(parents=True)
        train_df.to_csv(Path(tmp_in) / "name-that-llm" / "train.csv", index=False)
        df_gemma.to_parquet(Path(tmp_in) / "feat_gemma4.parquet")

        env = os.environ.copy()
        env["COUSIN_INPUT"] = tmp_in
        env["COUSIN_OUT"] = tmp_out
        proc = subprocess.run(
            [sys.executable, str(EVAL_SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Minimal fallback failed: {proc.stderr}"
        summary = json.loads((Path(tmp_out) / "cousin_v2_summary.json").read_text(encoding="utf-8"))
        assert_all_finite(summary)
        assert summary["section1_stack_audit"]["status"] == "missing"
        print("[MINIMAL FALLBACK PASS] gracefully handled missing optional OOF files")


def main() -> None:
    mod = load_eval_module()
    test_blend_unit(mod)
    test_full_synthetic_pipeline()
    test_graceful_missing_optional_oofs()

    leftovers = list(HERE.glob("*.csv")) + list(HERE.glob("*.parquet"))
    assert not leftovers, f"Unexpected data files in {HERE}: {leftovers}"
    print("ALL SM-COUSIN-V2 SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
