"""Local synthetic smoke test for experiments/sm-house-zero/house_zero_eval.py."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import house_zero_eval as hz  # noqa: E402


def test_unit_house_zero():
    # Construct a row where qwen3.8-max has highest single prob (0.26)
    # but 3 GPT classes sum to 0.60 -> 3-house sum should flip to best GPT class.
    P = np.full((2, hz.N_CLASSES), 0.005, dtype=np.float64)
    qwen = hz.LABELS.index("qwen3.8-max")
    luna = hz.LABELS.index("gpt-5.6-luna")
    sol = hz.LABELS.index("gpt-5.6-sol")
    terra = hz.LABELS.index("gpt-5.6-terra")
    gem37 = hz.LABELS.index("gemini-3.7-flash")
    glm53 = hz.LABELS.index("glm-5.3")

    # Row 0: Gemini single-class peak (0.30) vs 3 GPT classes (0.21, 0.20, 0.19 -> house 2 = 0.60)
    P[0, :] = 0.005
    P[0, gem37] = 0.30
    P[0, luna] = 0.21
    P[0, sol] = 0.20
    P[0, terra] = 0.19
    P[0] /= P[0].sum()

    # Row 1: GLM is current argmax -> must be protected when protect_glm=True
    P[1, :] = 0.005
    P[1, glm53] = 0.30
    P[1, luna] = 0.22
    P[1, sol] = 0.21
    P[1, terra] = 0.20
    P[1] /= P[1].sum()

    pred_prot = hz.apply_house_zero(P, hz.HOUSES_3, mode="sum", protect_glm=True)
    assert pred_prot[0] == luna, f"Expected luna ({luna}), got {pred_prot[0]}"
    assert pred_prot[1] == glm53, f"Expected protected glm53 ({glm53}), got {pred_prot[1]}"

    pred_unprot = hz.apply_house_zero(P, hz.HOUSES_3, mode="sum", protect_glm=False)
    assert pred_unprot[1] == luna, f"Expected unprot flip to luna ({luna}), got {pred_unprot[1]}"

    # Row 0 with max_top1=0.25 should NOT flip (top1=0.30 > 0.25)
    pred_gated = hz.apply_house_zero(P, hz.HOUSES_3, mode="sum", protect_glm=True, max_top1=0.25)
    assert pred_gated[0] == gem37, f"Expected gated keep gem37 ({gem37}), got {pred_gated[0]}"

    # Verify qwen (house 2) vs GPT (house 2) does NOT flip in 3-house, DOES flip in 6-lab
    P2 = np.full((1, hz.N_CLASSES), 0.005, dtype=np.float64)
    P2[0, qwen] = 0.30
    P2[0, luna] = 0.22
    P2[0, sol] = 0.21
    P2[0, terra] = 0.20
    P2 /= P2.sum()
    assert hz.apply_house_zero(P2, hz.HOUSES_3, mode="sum")[0] == qwen
    assert hz.apply_house_zero(P2, hz.HOUSES_6, mode="sum")[0] == luna
    print("[PASS] unit tests for 3-house, 6-lab, GLM protection, and top1 gate")


def test_end_to_end():
    rng = np.random.default_rng(7)
    n_prompts = 30
    rows_per_p = 18
    n = n_prompts * rows_per_p
    ids = [f"row_{i}" for i in range(n)]
    prompts = [f"p_{i // rows_per_p}" for i in range(n)]
    y = np.tile(np.arange(hz.N_CLASSES), n_prompts)
    models = [hz.LABELS[c] for c in y]

    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "in"
        out = Path(tmp) / "out"
        inp.mkdir()
        out.mkdir()

        pd.DataFrame({"id": ids, "prompt_id": prompts, "model": models}).to_csv(inp / "train.csv", index=False)

        def make_lp(sig):
            logits = rng.normal(0.0, 1.0, size=(n, hz.N_CLASSES))
            logits[np.arange(n), y] += sig
            return log_softmax(logits, axis=1)

        np.savez(inp / "stack_oof.npz", ids=np.array(ids), lp=make_lp(2.2))
        np.savez(inp / "oof__q38r4__oof.npz", ids=np.array(ids), lp=make_lp(1.6), labels=np.array(hz.LABELS))
        for r, sig in (("q14v5", 1.5), ("q8v5", 1.4), ("ll8v5", 1.3)):
            lps5 = np.stack([make_lp(sig + (0.0 if k == 0 else 0.8)) for k in range(5)], axis=0)
            np.savez(inp / f"oof_dump_{r}.npz", ids=np.array(ids), lp=lps5, labels=np.array(hz.LABELS))
        np.savez(inp / "native_oof.npz", ids=np.array(ids), lp=make_lp(1.7))

        env = os.environ.copy()
        env["HZ_INPUT"] = str(inp)
        env["HZ_OUT"] = str(out)
        env["HZ_N_BOOT"] = "100"
        env["HZ_N_DRAWS"] = "30"
        res = subprocess.run([sys.executable, str(HERE / "house_zero_eval.py")], env=env, capture_output=True, text=True, check=True)
        assert "BASE: stack_oof" in res.stdout
        assert "BASE: readers+native" in res.stdout
        assert "BASE: readers" in res.stdout
        summary = json.loads((out / "house_zero_summary.json").read_text())
        assert set(summary.keys()) == {"stack_oof", "readers", "readers+native"}
        print("[PASS] end-to-end synthetic run produced valid aggregate summary")


if __name__ == "__main__":
    test_unit_house_zero()
    test_end_to_end()
    print("ALL SM-HOUSE-ZERO SMOKE TESTS PASSED")
