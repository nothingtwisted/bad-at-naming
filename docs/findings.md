# Findings

## Mon Dec 14: reading the public stack (no scores yet)

1. **The public 0.735-0.738 notebooks are one lineage.** banany338 0.738, kalidenaiarys V3 0.738 and
   dennis6886 "GLM Review and Sibling Odds" attach the identical 13 datasets, 1 kernel and 20 model
   sources. banany338 vs dennis6886 differs only in knobs (`MIX_FROM` 6 vs 8, `n_exact` 7 vs 5,
   `CLM_W` 0.60 vs 0.70, deadlines 9.0 h vs 8.8 h). kalidenaiarys V3 adds real logic
   (`posterior_blend`: JS-divergence-weighted approx/exact prompt posterior; `fuse_pair`).
   Implication: a second fork does not protect us against a dead dataset, and the 0.003 spread on the
   board is mostly knob tuning on the public 40%, i.e. near noise.
2. **The Sinkhorn step is milder than the plan assumes.** `decide_scores` in `infer.py`: target =
   0.65 x current predicted marginal + 0.35 x train prior (~uniform); output =
   0.7 log P + 0.3 log Q. So it nudges the predicted class mix about 10% of the way to uniform,
   it does not force equal counts. It runs in the base ensemble before the GLM, Kimi, sibling and
   typography stages; its logits are saved to `final-logits.npz` and do flow downstream.
   Expectation for slots 2/4: |delta| < 0.005. The theoretical case (balanced accuracy -> argmax
   class-conditional likelihood, independent of the test mix) is still right, but the size of the
   effect is small here.
3. **The commit run validates nothing.** `is_public_preview()` hash-matches the 3 public test rows
   and writes a constant prediction (`claude-fable-5`). Every model stage is skipped. Our edits only
   execute in the hidden scored run, so an edit bug costs a slot and up to 9 h. Mitigation: one-line,
   asserted edits only (`tools/make_fork.py` asserts each target string occurs exactly once).
4. **Hard 2-GPU requirement.** The Kimi plan and pair reader raise if `device_count() != 2`.
   `machine_shape: NvidiaTeslaT4` = T4 x2 (per CLI help).
5. **Dataset version drift risk.** The source notebooks pin dataset *versions* (notebook metadata
   `dataSources`); `kernels pull -m` gives unversioned slugs, so our pushes get the latest
   versions. The CLI accepts `owner/slug/N`; pinning is possible if we resolve the version numbers.

## Hardest pairs (from brief, secondhand; replace with our own confusion matrix)
- see `01_brief.md`, "Where the remaining error is".

## Baseline v1 (ours, TF-IDF + typography, LinearSVC, 5-fold prompt-grouped CV)
- Grouped-CV balanced accuracy **0.3626** (full matrix: `baseline_v1_confusion.txt`). Not submitted yet.
- Lab accuracy 0.685; about half of all errors are within-lab.
- Recall: gemini-3.1-pro 0.77, astra 0.65, opus-5 0.60, opus-4-6 0.57, qwen 0.56 ... fable 0.10,
  sol 0.10, glm-5.3 0.13, glm-flash 0.17, opus-4-8 0.19, terra 0.20.
- **GLM and Claude look alike on the surface:** about half of the true glm-5.3 rows (73/150) are
  predicted as a Claude model, and fable is predicted as GLM 42 times. The confusion goes both ways,
  so the fable<->GLM problem in the public stack is visible even with n-grams. Plausible story for
  the recap: GLM-5.3 was distilled on Claude-style outputs. This is why the GLM-likelihood stage
  (open weights) is the only lever that separates them.
- GPT-5.x luna/sol/terra/5.5: near-uniform mixing within the lab. Surface style carries almost no
  signal for them.

## E3 (sampling-tail features): dropped
PB115 `spec.json` (lumibee/ntl-prefixb-full-115) already has `lp_min`, `lp_q05/q10`, `rank_ge100`,
`z_q10`, top-1/5/20 hit rates, and high-/low-entropy splits, for both GLM-5.3 and Flash plus paired
differences. The tail idea is already in the stack's GLM stage.

## E0 (out-of-fold harness): status
- Fold adapters exist for the three main LoRA readers (`dhruvtibarewal/nlm-l24-adapters-v5`:
  `q8v5_f0-4`, `q14v5_f0-4`, `ll8v5_f0-4`). The stack uses them at test time as a 6-way ensemble.
  **The fold->prompt assignment is not shipped** (no meta.json). If we guess the folds wrong, the
  "out-of-fold" predictions leak.
- Ready-made OOF: `harshitakumari256/ntl-atlas-bundle/oof_all.parquet` (ATLAS member only);
  `teddybrown414/glm53-user-prefix-likelihood-ntl-train` (GLM prefix scores on train);
  `lumibee/ntl-prefixb-full-115` (PB115 features on train). That covers the GLM stage and ATLAS, not
  the readers.
- Next: find the training repo/notebook for nlm-l24-adapters-v5 to recover the fold split (seed +
  splitter), or train-time logs that list the held-out prompt_ids.

## Cross-check with Giacomo's run 1 (LR, word1-2 + char3-5, grouped 5-fold: 0.3145)
- Our LinearSVC + typography gets 0.3626. Both runs see the same structure. Lab-macro recall: ours
  0.583, his 0.529. (The 0.685 above is micro lab accuracy, so it is not comparable.)
- fable: ours 46% to Claude siblings and 28% to GLM; his 45% and 21%. **Correction to the
  finding above:** fable is lost first to its Claude siblings, then to GLM.
- Label over-use is real in both, but on different labels (his opus-5 253 and luna 220; ours
  gemini-3.1-pro 236 and astra 228). fable and sol are the least predicted in both. So the skew
  depends on the model, not the task. That is why the stack's mild Sinkhorn is a tuning knob, not
  a principled fix.
- Train is a full 150 x 18 grid minus one fable row (his finding).

## E0 lead
`siddhantrajhans/name-that-llm-pipeline-code` is titled "pipeline code, configs, OOF". Check it for
reader OOF files and the fold split before building anything.
