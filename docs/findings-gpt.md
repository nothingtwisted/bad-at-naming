# Name That LLM — independent review, Dec 15

Codex review with two independent subagents, refreshed through [1796a4d](https://github.com/nothingtwisted/bad-at-naming/commit/1796a4de084f2009b2f1f01c01f2168a08cca22e). Source and team logs only. We ran no Kaggle experiments or submissions. The proposals below are untested. Check [claims](claims.md) and the [ledger](ledger.md) for current ownership, slots and results. This note claims none.

**First, rehearse the guarded 0.744. In parallel, test whether reordering the GLM queue saves time at equal accuracy.** Both reviewers independently suggested the queue experiment. The team already has a 0.738 result. The public 0.743 and 0.744 scores are targets, not team results.

## 1. Exercise the failure paths before spending a slot

AK's [stage map](../experiments/ak-rebase-744/stage_map.md) and GB's [watchdog](../experiments/gb-edge-guard/edge_guard_cell.py) landed during review. The guard already handles both refusing a late start and interrupting child processes. GB's local smoke test covered process cleanup. The next question is whether the notebook still produces a valid answer after an interruption.

- Run the [Linux check](../experiments/gb-edge-guard/kaggle_check_cell.py) on Kaggle. Then use the documented 500-row rehearsal on Kaggle with a shifted clock or shortened test deadlines. Restore production settings before submitting. A fast commit on the tiny test file doesn't exercise this path.
- Force a skip before a stage and a timeout during a stage. Check exact ID coverage, order, label validity, all report variables and the final write. For a skipped or discarded stage, compare output hashes immediately before and after. Check that the next stage's workers survive.
- Interrupt CLM after one worker finishes. For the first scored version I'd discard partial CLM results unless the implementation verifies every retained row's ID and preserves all unprocessed predictions. A valid parquet alone can't establish that.
- **Residual risk:** base cell 28 has no cap and produces the first validated output. The watchdog can't rescue a timeout there. Record base elapsed time separately from optional stages. A 500-row rehearsal checks control flow but cannot establish full-run timing.

The 0.744 fork adds a late tie-break **and** changes ATLAS weight from 0.40 to 0.44. The public +0.001 difference cannot be assigned to either change and is within reported run variation. If hedging, try a guarded 0.743 or a different time cap before duplicating identical runs. Shared dependencies and fixed workloads can correlate failures, so three failures needn't have probability p³. Keep one change per comparison when measuring an effect.

## 2. GLM queue — maximize corrections per token

The [coverage replay](../experiments/ak-time-budget/glm_cov.py) varies the length of a queue sorted by total GLM probability. On readers + native, balanced accuracy went from 0.701 to 0.737 at 15% of rows, 0.741 at 23%, and 0.744 at 32%. Those are proxy results. The new readers may shift the point of diminishing returns.

A long passage that's already 99% GLM can outrank a short 51% Fable / 47% GLM decision. The second may be cheaper to correct. Keep close GLM vs GLM Flash calls in scope too.

**First replay.** Compare the existing order, uncertainty weighting alone, and uncertainty per estimated cost. With normalized pre-GLM log probabilities and aligned token counts, try

```python
p = np.exp(zl)
p2, p1 = np.sort(p, axis=1)[:, -2:].T
mass = p[:, [G53, GF]].sum(axis=1)
value = mass * (1 - (p1 - p2))
cost = np.minimum(ntok, 512) + 29
order = np.argsort(-(value / cost), kind="stable")
sel = order[np.cumsum(cost[order]) <= budget]
```

- Set budgets from the original queue's cumulative costs at 10%, 15%, 23% and 32% coverage. Recompute inside each draw. Use identical rows and budgets across policies. Pass the same selection into both `apply_glm` and `stage_seconds`. Preserve fixed load times, position limits and the blend ramp. Report actual tokens used and estimated seconds.
- The +29 term is the existing Flash cost approximation. Confirm token counts are available **before** scheduling in the scored path. Otherwise replay with a cheap length estimate for ranking and actual tokens for accounting.
- Report fixes, newly broken predictions, balanced accuracy, Fable and both GLM recalls. Use paired prompt bootstrap intervals and the same two-to-three-answer draws as AK. Check q38r4 separately because the L24 fold reconstruction uses the worst fit to true labels per prompt.
- If promising, estimate fixes minus harms in coarse bins of GLM mass, Fable mass, margin and length on other prompts only. Rank by estimated benefit per cost. Avoid fitting a flexible model to a handful of flips.

**Go criterion:** match the old 23% result within 0.001 at the old 15% cost, or show a repeatable improvement at equal cost. Confirm it survives downstream decisions and actually frees enough time for a useful stage before spending a slot. A proxy gain alone is insufficient.

## 3. Two cheap questions if time remains

**Can the GPT specialist reach the errors?** In the [0.738 notebook](../experiments/sm-margin/lco-fa-margin30/lco-fa-margin30.ipynb), CLM routes current GPT-5.5 and GPT-5.6 winners only. ATLAS excludes GPT candidates. Check these gates again on the new base. Count wrong predictions with a correct GPT runner-up, split by current winner, length and margin. Compute the maximum possible balanced-accuracy gain from fixing all eligible misses. If even that optimistic bound is below +0.005, stop. The four-way CLM alone cannot decide GPT membership or identify Astra. A broader gate needs independent evidence for that decision.

**Does word-count behavior identify siblings?** Use training prompt medians to look for systematic over/undershoot, rounding, hyphen counting and final-sentence padding. Medians are proxies for the requested length. For inference use only single-passage features or explicitly replay inferred groups. Compare against simple log length on held-out prompts. Also check whether short passages merit different relative specialist weights. Scaling all final logits by the same positive temperature cannot change argmax. ATLAS already uses a square-root length adjustment.

## 4. Evaluation cautions and stop decisions

- **Gemini remains closed for this deadline.** [Run 15 and the member results](findings.md) show that more pool data helped the standalone Flash classifier mostly on 3.6 and 3.8. The best host-augmented result was +0.0022 with a prompt bootstrap interval of −0.002 to +0.007. More standalone accuracy doesn't establish incremental value over the stack.
- **Fix before reusing the validation code.** The [host-augmented path](../experiments/sm-gem37/member/gem37_member.py#L145-L150) builds predictions once. When [nested](../experiments/sm-gem37/member/gem37_member.py#L106-L115) tunes the weight, some tuning predictions come from models trained with the outer holdout labels. Generate inner predictions entirely within each outer training split, then refit for the holdout, or freeze the weight independently. Apply the pool-only host-hash exclusion to the augmented base too. Actual overlap is unknown. This issue doesn't invalidate the pool-only fits.
- **Keep two views of performance.** Use full-stack out-of-fold predictions for screening and stress-test with sparse prompt groups, unequal class frequencies, short passages and missing stages. The 0.797 offline stack and 0.738 public run differ in data and pipeline. Their gap alone doesn't diagnose leakage.
- **Avoid a causal claim about 0.712.** The distinct-label run and margin30 differed in both the final rule and runtime conditions. Sparse-group replay already gives little reason to repeat hard assignment. The observed 0.026 gap cannot isolate the rule's cost.
- Defer more generic classifiers, global blend tuning, higher GLM coverage and more Sinkhorn variants while the current sweep is pending. Resolve the separate-account question in [claims](claims.md) before relying on that entry.

## Friday recap

If the 0.01 vote window matters, show one plot of distinct-label benefit versus answers per prompt and another of accuracy versus GLM tokens. Label proxy results and public scores separately. The first explains why a convincing training result can disappear on sparse groups. The second shows how much expensive inference was useful. If reordering fails, the coverage curve is still a finding.

[Team findings](findings.md) · [Competition brief](01_brief.md) · [Working rules](../CLAUDE.md)
