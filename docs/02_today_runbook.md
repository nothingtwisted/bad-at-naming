# Today's runbook (Mon Dec 14): use the 5 slots before the daily reset

Daily limit is believed to reset at 00:00 UTC = 6:00 PM CST. Confirm on the competition's
Submissions page, which shows the remaining count and reset time. Work back from 5:30 PM CST.

## Step 0: access check (5 min)
```
kaggle --version
kaggle competitions list -s name-that-llm
kaggle competitions submissions name-that-llm
```
If these fail, stop and tell the user. Replace `KAGGLE_USERNAME` in `experiments/sm-baseline-svc/kernel-metadata.json`.

## Slot 1: our own baseline (target: submitted within 30 min)
`experiments/sm-baseline-svc/lco_baseline.py` is a CPU script (TF-IDF + typography, LinearSVC, prompt-grouped CV). It
passed a synthetic smoke test only. Push, wait for the commit, read the log for the CV score and
confusion matrix (save both to `docs/findings.md`), then submit. Expected public score 0.33-0.37.
This proves the whole push -> commit -> submit -> score loop.

## Slots 2-4: forks of the public stack (target: all submitted by 4:30 PM CST)
For each: `kernels pull -m`, keep every source, re-id as ours, private, make ONE deliberate change,
push, check the commit log, submit. Scored runs take up to 9 h, so they land overnight.
- **Slot 2, Fork A:** the current top public notebook (0.737 lineage). Change: turn the Sinkhorn
  balancing step off (or weight 0). Hypothesis in `03_experiment_plan.md`, E2.
- **Slot 3, Fork B:** a different lineage ("GLM Review and Sibling Odds", 0.735). Same single change.
  Two lineages protect us if one has a dead dataset.
- **Slot 4, Fork A2:** Fork A with Sinkhorn left on, and a different single change: lower the GLM
  coverage cap one notch (e.g. 0.60 -> 0.50) to buy time margin. This is our reference point for
  Fork A, so we can read slot 2's effect.

Before each submit: confirm in the commit log that all input assertions passed, and read the
notebook to find where our change sits relative to the fast path, so it runs in the scored rerun.

## Slot 5: spare
If a fork errors early (missing dataset), fix and resubmit with this slot. If nothing has failed by
5:15 PM CST, submit Fork B with Sinkhorn on and the coverage change, as Fork B's reference.

## Then (no slots needed)
1. Start `docs/ledger.md`: one row per submission (kernel, version, change, expected, score, runtime).
2. Start the "already tried" list from the sources in `01_brief.md`.
3. Begin E0 in the experiment plan (cached out-of-fold harness).
