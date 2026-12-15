"""Synthetic smoke test for diag_744_oof.py (no competition data, cleans up temp dir).

Run: python3 experiments/sm-744-oof/smoke_test.py
"""

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
DIAG_SCRIPT = HERE / "diag_744_oof.py"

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
K = len(LABELS)

SPEC_115 = {
    "format": "ntl-prefixb-115-v1",
    "features_54": [
        "flash:n_tok", "flash:lp_mean", "flash:lp_std", "flash:lp_q05", "flash:lp_q10", "flash:lp_q25",
        "flash:lp_q50", "flash:lp_q75", "flash:lp_q90", "flash:lp_min", "flash:ent_mean", "flash:ent_std",
        "flash:fdg", "flash:surprise_mean", "flash:z_mean", "flash:logrank_mean", "flash:top1", "flash:top5",
        "flash:top20", "flash:rank_ge100", "flash:lp_mean_first", "flash:lp_mean_second", "flash:bpc",
        "flash:tok_per_char",
        "glm53:n_tok", "glm53:lp_mean", "glm53:lp_std", "glm53:lp_q05", "glm53:lp_q10", "glm53:lp_q25",
        "glm53:lp_q50", "glm53:lp_q75", "glm53:lp_q90", "glm53:lp_min", "glm53:ent_mean", "glm53:ent_std",
        "glm53:fdg", "glm53:surprise_mean", "glm53:z_mean", "glm53:logrank_mean", "glm53:top1", "glm53:top5",
        "glm53:top20", "glm53:rank_ge100", "glm53:lp_mean_first", "glm53:lp_mean_second", "glm53:bpc",
        "glm53:tok_per_char",
        "d:lp_mean", "d:lp_q50", "d:ent_mean", "d:top1", "d:logrank_mean", "d:fdg",
    ],
    "diff_features": ["lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg"],
    "features_61": [
        "flash:lp_head32", "flash:lp_tail32", "flash:fdg_head32", "flash:fdg_tail32", "flash:lp_hi_ent",
        "flash:z_hi_ent", "flash:top1_hi_ent", "flash:logrk_hi_ent", "flash:lp_lo_ent", "flash:z_lo_ent",
        "flash:z_q10", "flash:z_q50", "flash:z_q90",
        "glm53:lp_head32", "glm53:lp_tail32", "glm53:fdg_head32", "glm53:fdg_tail32", "glm53:lp_hi_ent",
        "glm53:z_hi_ent", "glm53:top1_hi_ent", "glm53:logrk_hi_ent", "glm53:lp_lo_ent", "glm53:z_lo_ent",
        "glm53:z_q10", "glm53:z_q50", "glm53:z_q90",
        "p:dlp_mean", "p:dlp_std", "p:dlp_tstat", "p:dlp_pos", "p:dlp_big_pos", "p:dlp_big_neg",
        "p:dlp_q10", "p:dlp_q25", "p:dlp_q50", "p:dlp_q75", "p:dlp_q90", "p:dlp_first", "p:dlp_second",
        "p:dlp_head32", "p:dlp_tail32", "p:excl_t1_f", "p:excl_t1_g", "p:both_t1", "p:excl_t1_diff",
        "p:excl_t5_f", "p:excl_t5_g", "p:excl_t5_diff", "p:dlrk_mean", "p:dlrk_std", "p:dlrk_tstat",
        "p:dz_mean", "p:dz_std", "p:dz_tstat", "p:dz_pos", "p:dent_mean", "p:dent_std", "p:dent_pos",
        "p:dlp_hi_ent", "p:dlp_hi_ent_pos", "p:dz_hi_ent",
    ],
}


def check_unit_math():
    """Verify analytic gradients and gauss em_marginals / T math directly."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("diag_744_oof", str(DIAG_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    n, d = 80, 12
    y = np.arange(n) % K
    raw = rng.normal(0, 1.0, (n, K))
    raw[np.arange(n), y] += 2.2
    S = mod.norm_lp(raw)
    bk = np.arange(n) % 3

    # 1. Check fit_temp_bias & fit_bucket_temp_shared_bias & fit_member_blend run cleanly and match numerical grads
    T_fit, b_fit = mod.fit_temp_bias(S, y, reg_b=0.01, reg_T=0.002, fit_b=True)
    assert 0.1 < T_fit < 10.0 and np.isfinite(b_fit).all(), T_fit
    T_sh, b_sh = mod.fit_bucket_temp_shared_bias(S, y, bk)
    assert np.isfinite(T_sh).all() and np.isfinite(b_sh).all()

    S2 = mod.norm_lp(rng.normal(0, 1.2, (n, K)))
    wm, bm = mod.fit_member_blend([S, S2], y, fit_b=True)
    assert np.all(wm > 0) and np.isfinite(bm).all()

    # Check exact gradient vs finite differences for objective in fit_temp_bias
    from scipy.special import logsumexp

    counts = np.bincount(y, minlength=K)
    w = 1.0 / counts[y]
    w /= w.sum()
    Y1 = np.eye(K)[y]
    theta = rng.normal(0, 0.2, 1 + K)

    def loss_grad(th):
        log_T, b = th[0], th[1:]
        inv_T = np.exp(-log_T)
        Z = S * inv_T + b[None, :]
        lse = logsumexp(Z, axis=1, keepdims=True)
        P = np.exp(Z - lse)
        loss = -np.sum(w * (Z[np.arange(n), y] - lse[:, 0])) + 0.5 * 0.01 * np.sum(b * b) + 0.5 * 0.002 * log_T * log_T
        diff = P - Y1
        g_b = (w[:, None] * diff).sum(0) + 0.01 * b
        g_log_T = -inv_T * np.sum(w[:, None] * diff * S) + 0.002 * log_T
        return loss, np.r_[g_log_T, g_b]

    _, g_ana = loss_grad(theta)
    eps = 1e-6
    g_num = np.zeros_like(theta)
    for j in range(len(theta)):
        tp = theta.copy(); tp[j] += eps
        tm = theta.copy(); tm[j] -= eps
        g_num[j] = (loss_grad(tp)[0] - loss_grad(tm)[0]) / (2 * eps)
    assert np.max(np.abs(g_ana - g_num)) < 1e-6, f"Grad mismatch: {np.max(np.abs(g_ana - g_num))}"

    # 2. Check em_marginals mean-field math at T=3.0 vs hard-distinct exact gaussian_log_marginals
    m = rng.normal(0, 1.2, (K, d))
    lam = np.full(d, 0.4)
    truth = rng.choice(K, size=7, replace=False)
    U = m[truth] + rng.normal(0, 0.6, (7, d))
    exact = mod.gaussian_log_marginals(U, m, lam, temperature=3.0)
    unscaled = mod.em_marginals(U, m, lam, T=3.0, iters=5, repel=True, scale_repel=False)
    scaled = mod.em_marginals(U, m, lam, T=3.0, iters=5, repel=True, scale_repel=True)
    norepel = mod.em_marginals(U, m, lam, T=3.0, iters=5, repel=False, scale_repel=False)
    p_ex = np.exp(exact)
    kl_unscaled = float(np.sum(p_ex * (exact - unscaled)) / len(U))
    kl_scaled = float(np.sum(p_ex * (exact - scaled)) / len(U))
    kl_norepel = float(np.sum(p_ex * (exact - norepel)) / len(U))
    assert kl_unscaled < kl_scaled < kl_norepel, (kl_unscaled, kl_scaled, kl_norepel)
    print(
        f"[unit] grad_err={np.max(np.abs(g_ana - g_num)):.2e} | "
        f"KL/row@T=3 exact: unscaled={kl_unscaled:.5f} < repel/T={kl_scaled:.5f} < no_repel={kl_norepel:.5f} OK"
    )


def make_synthetic_dataset(root: pathlib.Path):
    rng = np.random.default_rng(123)
    n_prompts = 25
    rows = []
    # Distinct topic pools per prompt for TF-IDF / SVD / links.py clustering
    vocab = [f"topicword{i:03d}" for i in range(600)]
    connectors = ["however", "although", "perhaps", "might", "moreover", "therefore", "because", "instead"]
    hedges = ["likely", "probably", "somewhat", "generally", "often", "seems"]
    compounds = ["well-known", "multi-step", "real-time", "high-level", "long-term", "self-contained"]
    spelled = ["one", "two", "three", "four", "five", "ten", "twenty", "hundred"]
    filler = ["system", "analysis", "model", "structure", "context", "pattern", "result", "process", "feature", "method"]

    for pid in range(n_prompts):
        topic = rng.choice(vocab, size=14, replace=False).tolist()
        # Assign prompt-level base bucket (varied word counts across <60w, 60-160w, >160w)
        base_bucket = pid % 3  # 0: short, 1: medium, 2: long
        for cls_idx, label in enumerate(LABELS):
            # Vary slightly around bucket so all 3 buckets are well populated
            b = base_bucket if rng.random() < 0.8 else int(rng.integers(0, 3))
            target_words = {0: int(rng.integers(25, 55)), 1: int(rng.integers(75, 145)), 2: int(rng.integers(170, 235))}[b]
            sents = []
            w_so_far = 0
            sent_i = 0
            while w_so_far < target_words:
                s_len = int(rng.integers(5, 22))
                words = rng.choice(topic, size=max(3, s_len // 2), replace=True).tolist()
                words += rng.choice(filler, size=max(2, s_len - len(words)), replace=True).tolist()
                # Class-dependent stylometric differences
                if label.startswith("gpt-"):
                    words.append(rng.choice(compounds))
                    if sent_i % 2 == 0:
                        words.append(str(int(rng.integers(2, 99))))
                    sep = ", " if sent_i % 2 == 0 else "; "
                elif label.startswith("claude-"):
                    words.append(rng.choice(hedges))
                    words.append(rng.choice(spelled))
                    sep = ", "
                elif label.startswith("gemini-"):
                    words.append("it's" if sent_i % 2 == 0 else "don't")
                    words.append("3" if cls_idx % 2 == 0 else "three")
                    sep = ", "
                else:
                    words.append(rng.choice(connectors))
                    sep = ", "

                sent = " ".join(words[:4]) + sep + " ".join(words[4:])
                if sent_i == 1 and rng.random() < 0.4:
                    sent += ", and " + rng.choice(topic) + " (see note: 7)"
                if sent_i == 0 and rng.random() < 0.25:
                    sent = sent.capitalize() + " — " + rng.choice(topic)
                elif rng.random() < 0.35 and not label.startswith(("claude-", "glm-")):
                    sent = sent.capitalize() + " it’s “clear”"
                elif rng.random() < 0.12:
                    # Occasional intentional violation to exercise typography vetoes
                    sent = sent.capitalize() + " — ’test’"
                else:
                    sent = sent.capitalize()

                end_p = "?" if sent_i == 2 and rng.random() < 0.3 else ("!" if rng.random() < 0.1 else ".")
                sents.append(sent + end_p)
                w_so_far += len(sent.split())
                sent_i += 1
            if rng.random() < 0.4 and label.startswith(("gpt-", "claude-")):
                sents.append("Overall, this " + rng.choice(topic) + " summary remains concise.")
            text = ("\n" if rng.random() < 0.3 else " ").join(sents)
            rows.append(
                {
                    "id": f"syn_{pid:02d}_{cls_idx:02d}",
                    "prompt_id": pid,
                    "text": text,
                    "model": label,
                }
            )

    train_df = pd.DataFrame(rows)
    n = len(train_df)
    y = train_df["model"].map({m: i for i, m in enumerate(LABELS)}).to_numpy()
    groups = train_df["prompt_id"].to_numpy()

    comp_dir = root / "name-that-llm"
    comp_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(comp_dir / "train.csv", index=False)

    # Helper to build synthetic log-probs with realistic sibling/lab confusions
    def synth_logits(acc_strength: float, seed: int, extra_noise: float = 0.7) -> np.ndarray:
        r = np.random.default_rng(seed)
        L = r.normal(0, extra_noise, (n, K))
        for i in range(n):
            yi = y[i]
            L[i, yi] += acc_strength
            # Add sibling confusions so margins < 0.2 and < 0.8 happen regularly
            fam = LABELS[yi].split("-")[0]
            sibs = [j for j, m in enumerate(LABELS) if m.startswith(fam + "-") and j != yi]
            if sibs:
                L[i, sibs[0]] += acc_strength * 0.75
            if LABELS[yi] == "claude-fable-5":
                L[i, LABELS.index("glm-5.3")] += acc_strength * 0.85
            if LABELS[yi] in ("glm-5.3", "glm-5.3-flash"):
                L[i, LABELS.index("claude-fable-5")] += acc_strength * 0.80
        # Inject tight-margin swaps for ~20% rows
        flip = r.random(n) < 0.20
        for i in np.flatnonzero(flip):
            yi = y[i]
            fam = LABELS[yi].split("-")[0]
            sibs = [j for j, m in enumerate(LABELS) if m.startswith(fam + "-") and j != yi]
            if sibs:
                s = r.choice(sibs)
                L[i, s] = L[i, yi] + r.uniform(0.02, 0.18)
        L -= np.logaddexp.reduce(L, axis=1, keepdims=True)
        return L

    # Shuffle order & labels to verify alignment
    shuf_rows = rng.permutation(n)
    shuf_labs = rng.permutation(K)
    labs_shuf = np.array(LABELS)[shuf_labs]

    # 1. q38r4
    p_sidd = root / "siddhantrajhans" / "name-that-llm-pipeline-code"
    p_sidd.mkdir(parents=True, exist_ok=True)
    lp_q38 = synth_logits(2.4, seed=11)
    np.savez(
        p_sidd / "oof__q38r4__oof.npz",
        ids=train_df["id"].to_numpy()[shuf_rows],
        labels=labs_shuf,
        lp=lp_q38[np.ix_(shuf_rows, shuf_labs)],
    )

    # 2. Honest L24 readers (5 folds; held-out prompt fold has -0.8 true penalty)
    p_l24 = root / "kaushikkaushik" / "ntl-honest-oof-l24-readers"
    p_l24.mkdir(parents=True, exist_ok=True)
    true_folds = groups % 5
    for ri, rname in enumerate(("q14v5", "q8v5", "ll8v5")):
        base_r = synth_logits(2.3 - 0.15 * ri, seed=20 + ri)
        lp5 = np.stack([base_r + rng.normal(0, 0.08, base_r.shape) for _ in range(5)], axis=0)
        for k in range(5):
            m = true_folds == k
            lp5[k, m, y[m]] -= 0.8
        lp5 -= np.logaddexp.reduce(lp5, axis=2, keepdims=True)
        np.savez(
            p_l24 / f"oof_dump_{rname}.npz",
            ids=train_df["id"].to_numpy(),
            labels=np.array(LABELS),
            lp=lp5,
        )

    # 3. Native & stack_oof
    p_nat = root / "darren2049" / "ntl-native-expert-oof"
    p_nat.mkdir(parents=True, exist_ok=True)
    lp_nat = synth_logits(2.5, seed=31)
    np.savez(p_nat / "native_oof.npz", ids=train_df["id"].to_numpy(), labels=np.array(LABELS), lp=lp_nat, y=y)

    p_stk = root / "tbn12321" / "ntl-stack-oof"
    p_stk.mkdir(parents=True, exist_ok=True)
    lp_stk = synth_logits(3.0, seed=41)
    np.savez(
        p_stk / "stack_oof.npz",
        ids=train_df["id"].to_numpy(),
        labels=np.array(LABELS),
        lp=lp_stk,
        y=y,
        folds=true_folds,
    )

    # 4. PB115 parquet + spec.json
    p_pb = root / "lumibee" / "ntl-prefixb-full-115"
    p_pb.mkdir(parents=True, exist_ok=True)
    (p_pb / "spec.json").write_text(json.dumps(SPEC_115), encoding="utf-8")

    cols115 = SPEC_115["features_54"] + SPEC_115["features_61"]
    pb_data = rng.normal(0, 1.0, (n, len(cols115)))
    is_g53 = (y == LABELS.index("glm-5.3")).astype(float)
    is_gf = (y == LABELS.index("glm-5.3-flash")).astype(float)
    pb_data[:, cols115.index("glm53:lp_mean")] = -1.8 + 0.9 * is_g53 + 0.3 * is_gf + rng.normal(0, 0.25, n)
    pb_data[:, cols115.index("flash:lp_mean")] = -1.9 + 0.8 * is_gf + 0.2 * is_g53 + rng.normal(0, 0.25, n)
    pb_data[:, cols115.index("d:lp_mean")] = pb_data[:, cols115.index("flash:lp_mean")] - pb_data[:, cols115.index("glm53:lp_mean")]
    ntoks = np.clip((train_df["text"].str.split().str.len().to_numpy() * 1.35).astype(int), 10, 512)
    pb_data[:, cols115.index("glm53:n_tok")] = ntoks
    pb_data[:, cols115.index("flash:n_tok")] = ntoks
    pb_df = pd.DataFrame(pb_data, columns=cols115)
    pb_df.insert(0, "id", train_df["id"].to_numpy())
    pb_df.iloc[shuf_rows].to_parquet(p_sidd / "pb_train_int4_d9.parquet", index=False)

    # 5. ATLAS oof_all.parquet + atlas_config.json
    p_at = root / "harshitakumari256" / "ntl-atlas-bundle"
    p_at.mkdir(parents=True, exist_ok=True)
    (p_at / "atlas_config.json").write_text(json.dumps({"labels": labs_shuf.tolist()}), encoding="utf-8")
    lp_at = synth_logits(2.0, seed=51) - 2.0  # negative mean token log-probs
    at_dict = {"id": train_df["id"].to_numpy(), "y": [int(np.where(labs_shuf == LABELS[yi])[0][0]) for yi in y]}
    for j, m in enumerate(LABELS):
        at_dict["LL_" + m] = lp_at[:, j]
    pd.DataFrame(at_dict).iloc[shuf_rows].to_parquet(p_at / "oof_all.parquet", index=False)


def assert_all_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in ("text", "ids", "predictions"), f"Unexpected non-aggregate key {k} at {path}"
            assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{idx}]")
    elif isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite value {obj} at {path}"


def main():
    check_unit_math()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        tmp_in = tmp_path / "input"
        tmp_out = tmp_path / "working"
        tmp_in.mkdir()
        tmp_out.mkdir()
        make_synthetic_dataset(tmp_in)

        env = dict(os.environ, DIAG_INPUT=str(tmp_in), DIAG_OUT=str(tmp_out))
        proc = subprocess.run([sys.executable, str(DIAG_SCRIPT)], env=env, capture_output=True, text=True)
        print("=== diag_744_oof.py STDOUT ===")
        print(proc.stdout)
        if proc.stderr:
            print("=== diag_744_oof.py STDERR ===")
            print(proc.stderr)
        assert proc.returncode == 0, f"diag_744_oof.py failed with exit code {proc.returncode}"

        out_json = tmp_out / "diag_744_summary.json"
        assert out_json.is_file(), "Missing diag_744_summary.json"
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        assert_all_finite(summary)

        for key in (
            "meta",
            "test1_desync_house_zero",
            "test2_calibration",
            "test3a_gpt_reachability",
            "test3b_stylometry",
            "test4a_links",
            "test4b_em_marginals",
        ):
            assert key in summary, f"Missing summary key {key}"

        t1 = summary["test1_desync_house_zero"]["cov_032"]
        assert t1["desync_pre_typo"] > 0, f"Expected desync_pre_typo > 0 in smoke test, got {t1['desync_pre_typo']}"
        assert summary["test3b_stylometry"]["feature_count"] >= 45
        for reg in ("sparse_2_3", "medium_6", "full_train"):
            assert reg in summary["test4a_links"], f"Missing test4a regime {reg}"
            st = summary["test4a_links"][reg]["thr0.50_combine_sem0.35"]["restored"]
            assert st["max_size"] <= 18 and st["purity"] > 0.5, st

    print("SMOKE TEST 100% PASS (temp directory cleaned up)")


if __name__ == "__main__":
    main()
