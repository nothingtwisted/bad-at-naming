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

## Mon Dec 14 (GB): E0 done, reader OOF loaded as a test bench
Code: `experiments/gb-reader-oof/cells.py`. Full tables: findings page (link in `ref/`).
- `siddhantrajhans/name-that-llm-pipeline-code` has `oof__q38r4__oof.npz` (keys `ids`, `lp`,
  `labels`): out-of-fold log-probs of the Qwen3.8-27B reader for all 2,699 train rows. Balanced
  accuracy **0.6691**, matching the figure in the kalidenaiarys notebook.
- **Caveat: no fold column.** We cannot confirm the folds were grouped by prompt, or that the
  reader's external training data excludes the train prompts. Trust differences between rules
  more than the 0.669 level.
- Worst classes: glm-5.3 0.333, glm-5.3-flash 0.393, gemini-3.7-flash 0.433, fable 0.463.
  Label use is already even (121 to 170 per label).
- **Correction to the cross-check above:** on a strong reader fable is lost first to GLM (27.5%),
  then to Claude siblings (about 18%). glm-5.3 -> fable 22.7%, glm-flash -> fable 12.7%. The
  "Claude siblings first" result was a weak-baseline artefact; the plan's original claim holds.
- Size of the prize on this reader (sum of within-group confusion rates / 18): fable + 2 GLM up
  to +0.066; Gemini Flash trio at least +0.045; sol/terra +0.017.

## Mon Dec 14 (GB): prompt groups are the biggest lever measured
- Rule: inside a prompt group, give every passage a different label (assignment maximising total
  log-prob). On the reader OOF, with TRUE `prompt_id`:

  | passages per prompt | argmax | distinct labels | gain |
  |---|---|---|---|
  | 18 | 0.6691 | 0.7994 | +0.1304 |
  | 12 | 0.6771 | 0.7220 | +0.0449 |
  | 6 | 0.6720 | 0.6915 | +0.0196 |
  | 3 | 0.6697 | 0.6787 | +0.0090 |

- With GUESSED groups (word TF-IDF, cosine, average-linkage agglomerative; clusters over 18 keep
  argmax): 0.7891 at distance threshold 0.90 (216 clusters, purity 0.989) and 0.7898 at 0.93
  (160 clusters, purity 0.967). That is 93% of the true-group gain; flat between 0.90 and 0.93.
- GLM group recall at 18 per prompt: fable 0.463 -> 0.510, glm-5.3 0.333 -> 0.420,
  glm-flash 0.393 -> 0.573.
- **Limits.** Train groups are complete; the test mix is officially uneven, and the gain drops by
  two thirds at 12 per prompt. The public stack already uses guessed groups inside its readers
  (Gaussian prompt heads, distinct-author DP), so part of this is already in 0.737. Untested: a
  final distinct-label pass on the stack's blended output.
- In flight: the same test on thinned, uneven samples (run 9).

## Mon Dec 14 (GB): per-label decision rules, all flat on the LR baseline
Code: `experiments/gb-baseline-lr/cells.py`.
- Exact equal counts: +0.0060 on a balanced mix, -0.0046 at moderate skew, -0.0117 at strong skew.
- Counts matched to the test mix: no gain even with the true mix (estimated mix: -0.07 to -0.11).
  Balanced accuracy does not depend on the mix, so shaping counts to it optimises plain accuracy.
- Frozen per-label offsets, cross-fitted by prompt: +0.0008; the same at every skew level.
  Most of the +0.0060 above came from fitting counts on the passages being scored.

## Mon Dec 14 (GB): a final distinct-label pass adds about +0.013 over the stack's soft rule (proxy)
Code: run 10 in `experiments/gb-reader-oof/cells.py`. Uses the stack's own `distinct_marginals`
(from `prompt_dp.py`) on the q38r4 reader OOF. "Soft blend" mimics `posterior_blend` with a fixed
weight of 0.55 on the exact posterior.

| rule | true groups | guessed groups (0.93) | repeated labels left in groups (true / guessed) |
|---|---|---|---|
| argmax | 0.6691 | 0.6691 | 664 / 614 |
| soft exact posterior, full weight | 0.8017 | 0.7909 | 87 / 79 |
| soft blend, stack-like | 0.7850 | 0.7739 | 258 / 244 |
| hard assignment on raw scores | 0.7994 | 0.7898 | 0 / 0 |
| hard assignment on the soft blend (a final pass) | 0.7980 | 0.7887 | 0 / 0 |

- A hard final pass on top of the stack-like blend: **+0.0130** (true groups), **+0.0148** (guessed).
- The exact posterior at full weight is as good as the hard assignment. The damping in
  `posterior_blend` (weight 0.08 to 0.70) costs about 0.017 here. The author damps because test
  clusters can be impure; train clusters are nearly pure, so this replay cannot judge that choice.
- **Where the stack stands:** the distinct-author rule lives only inside the Gaussian prompt
  heads of the readers (`group_logpost`). Nothing enforces it on the final blended answer, and
  six later stages edit rows one at a time, so repeats inside a group can come back.
- **Candidate change (ours):** one added cell before the final `validate_submission(OUT)`. Inputs
  already in memory or on disk there: `OUT`, `labels`, `refined_lp`,
  `/kaggle/temp/qgroups/group_emb.npy`, `capped_agglo`. Inside each guessed group of 2 to 18,
  reassign only where a label repeats; fall back to the untouched file on any error or if too many
  rows change. Cost: seconds, no GPU.
- **Limits:** a proxy on one reader with complete train groups. Test groups are probably
  incomplete (gain at 12 per prompt was a third of the gain at 18). Run 9 (thinned samples) is
  still outstanding. The effect on the real stack can only be read from a submission.

## E0 v1 (SM, Dec 14): public reader predictions on train (`lco-e0-oof` v1, CPU)
Source: `siddhantrajhans/name-that-llm-pipeline-code`, 7 files of per-row log-probs on all 2,699
train rows, aligned by id and label array.
- Single readers: q14_seth 0.649, q38r4 0.642, q38_mix 0.622, q14_gfl 0.621, q8_mix 0.614,
  q25_v5e2 0.587 ("stage1_on_train", balanced acc on train). Mean log-prob blend of the six: 0.665.
  `q38r4__oof` (true OOF) 0.669.
- `q38r4__oof` vs `q38r4__stage1_on_train`: argmax agreement 0.83, log-prob corr 0.95, and the OOF
  version scores *higher*. So "stage1_on_train" is not an in-sample fit; likely pool-only readers.
  Extends GB's q38r4 bench to six more members (same caveat: no fold column).
- **Gemini 3.7 is almost never predicted.** Every stage-1 reader predicts gemini-3.7-flash 14-58
  times (true count 150, recall 0.06-0.23) and gemini-3.8-flash 250-294 times. The OOF reader,
  which saw train-like data, predicts 3.7 121 times (recall 0.43). Read: the pool's gemini-3.7
  text does not look like the host's gemini-3.7. Pool label/setting mismatch.
- Lengths: <60 words 0.51, 60-160 0.67, >160 0.78 (blend).
- Sinkhorn on the blend (257 test-like draws, 2-3 answers/prompt, Dirichlet class mix):
  w=0 -0.0014, w=0.6 +0.0038, w=1.0 +0.0061 vs w=0.30. All intervals straddle zero; the trend
  favours *more* balancing, the opposite of the E2 hypothesis. Consistent with the readers having a
  biased class mix (3.8 vs 3.7, terra, kimi over-predicted). Verdict: do not submit Sinkhorn=0.

## Mon Dec 14 (GB): open question that decides the final-pass idea, for SM
`01_brief.md` says test has "only a few answers per prompt", and E0 v1 simulates 2-3 per prompt.
My runs 7 to 10 used complete train groups of 18. The gain depends heavily on group size
(true groups, hard rule vs argmax on q38r4 OOF): 18 -> +0.130, 12 -> +0.045, 6 -> +0.020,
3 -> +0.009. If test groups really are 2-3, the +0.013 of run 10 (final pass over the stack-like
blend) will mostly vanish. Against that: the stack's `posterior_blend` has an anchor table for
groups of 8 to 18 and the lineage is titled "exact prompt matching in 2-18 sets", so its authors
expect large groups on test.
- **Need:** the source for "a few answers per prompt" (official data page, or inference?).
- **Next (GB):** rerun run 10 on E0-style draws (2-3 per prompt and 6 per prompt, uneven mix).

## Mon Dec 14 (GB): run 11, final pass at test-like group sizes, first block (2-3 per prompt)
Code: run 11 in `experiments/gb-reader-oof/cells.py`. 30 draws of about 364 rows, uneven class
mix, q38r4 OOF. "Stack-like soft" = exact distinct-author posterior at full weight for groups
up to 5, as `group_logpost` does.

| groups | argmax | stack-like soft | hard on raw | final pass | final pass minus stack-like |
|---|---|---|---|---|---|
| true | 0.6820 | 0.6901 | 0.6888 | 0.6906 | +0.0005 (wins 43% of draws) |
| guessed (0.90) | 0.6820 | 0.6892 | 0.6878 | 0.6892 | 0.0000 (wins 37%) |

- **At 2-3 answers per prompt a final distinct-label pass adds nothing.** The stack-like rule
  leaves a repeated label on only 0.3% of rows, so there is nothing to repair.
- The whole prompt-group effect at this size is about +0.008 over argmax, and the stack has it.
- Guessing the groups still works: purity 0.987, 91% of rows land in a group of 2 to 18.
- So the idea stands or falls on the real test group size (question to SM above).

## Mon Dec 14 (GB): run 11 complete, the final pass is a one-sided bet
Same setup as above; 30 draws at 6 per prompt (about 900 rows), 8 draws at 12 (about 1,800 rows).

| per prompt | groups | argmax | stack-like soft | hard on raw | final pass | final pass minus stack-like | rows with a repeat under stack-like |
|---|---|---|---|---|---|---|---|
| 2-3 | true | 0.6820 | 0.6901 | 0.6888 | 0.6906 | +0.0005 (wins 43%) | 0.3% |
| 2-3 | guessed | 0.6820 | 0.6892 | 0.6878 | 0.6892 | 0.0000 (37%) | 0.4% |
| 6 | true | 0.6693 | 0.6789 | 0.6910 | 0.6941 | +0.0152 (100%) | 6.9% |
| 6 | guessed | 0.6693 | 0.6815 | 0.6896 | 0.6921 | +0.0107 (97%) | 6.0% |
| 12 | true | 0.6694 | 0.7177 | 0.7278 | 0.7305 | +0.0128 (100%) | 8.3% |
| 12 | guessed | 0.6694 | 0.7144 | 0.7227 | 0.7255 | +0.0111 (100%) | 7.8% |
| 18 (run 10) | guessed | 0.6691 | 0.7739 | 0.7898 | 0.7887 | +0.0148 | 9.0% |

- **Never worse than the stack-like rule in the mean; about +0.011 with guessed groups from 6 per
  prompt up; zero at 2-3.** Downside near zero, upside about +0.01 if test groups are 6 or more.
- Guessed groups stay pure at every size (0.987 to 0.989).
- **Caveats.** (1) Proxy on one reader's probabilities. (2) My stand-in for the stack at 6-7 per
  prompt is a 0.22 blend; the real code uses `em_marginals` with a repel term there, which may
  already remove more repeats, so the +0.011 at 6 is the least certain number. (3) Clustering
  threshold tuned on train. (4) In the real notebook the pass would act on `refined_lp` after
  later stages, not on reader scores.
- **Recommendation:** worth one slot as a fork with a single added cell, guarded to fall back to
  the untouched file. GB drafts it in `experiments/gb-final-distinct/` for review.

## Mon Dec 14 (GB): final distinct-label cell drafted (not pushed to Kaggle, not submitted)
Folder: `experiments/gb-final-distinct/`.
- `final_distinct_cell.py`: the one added cell. `build_fork.py` inserts it before the last
  `validate_submission(OUT)` cell of the kalidenaiarys V3 reference; every other cell is
  byte-identical (checked). Output: `lco-fb-distinct/` (13 datasets, 1 kernel, 20 models kept).
- What it does at the end of the chain: takes the notebook's guessed prompt groups
  (`/kaggle/temp/gsq/groups.npy`, else rebuilt from the Qwen group embeddings, else TF-IDF), and
  inside each group of 2 to 18 that has a repeated label reassigns labels by Hungarian assignment
  on `log P_final`. Groups without a repeat are untouched.
- Respects the chain: typography vetoes are re-applied to the scores; where a later stage (GLM,
  Kimi, GPT reader, ATLAS) overrode `P_final`, its answer is treated as the row's best by 1 nat.
- Guards: skipped after 8.9 h; skipped if more than 30% of rows would change; validates the new
  file with `validate_submission`; any exception leaves the previous `submission.parquet` as is.
  CPU only, about a second in the smoke test.
- `smoke_test.py` (synthetic data only) passes: repeats go to zero, repeat-free groups untouched,
  typography rules held on changed rows, later-stage overrides kept unless they collide, all four
  failure paths leave the file untouched, and grouping with the notebook's own `capped_agglo`
  recovers synthetic groups.
- **Not testable before the scored run:** the commit run takes the 3-row fast path, so this cell
  is skipped there (`if not FAST_COMMIT`). First real execution is the hidden rerun.
- **Review wanted (SM):** variable names at that point of the notebook (`P_final`, `query_df`,
  `labels`, `NB_T0`), and the 8.9 h cut-off against the stage deadlines.

## Discussion scan (SM via a browser Claude session, Dec 14). Participant claims unless marked staff.
Links: `https://www.kaggle.com/competitions/name-that-llm/discussion/<id>`.
- **Test groups are small.** Participants estimate about 1-2 passages per prompt (765699) and about 3
  per group from telemetry (Darren2049, 766920). No host figure. With GB's run 11 (final pass
  0.000 at 2-3 per prompt), **the distinct-label final pass is likely worth ~0 on LB**. Andrij
  reports "at most one passage per class inside a topic" did nothing, twice (766139). Hungarian /
  group balancing: no LB change (765699, 767025, 766982).
- **Late post-processing cell, no effect in the rerun** (758021): an end-of-notebook cell changed 9%
  of labels in commits but the score was identical across reruns. No confirmed cause. The workaround
  suggested was gating on `KAGGLE_IS_COMPETITION_RERUN` and keeping 30 min spare. Any post-processing
  we add must sit inside the main flow before the final write, and should be verified by a score change.
- **Sinkhorn on LB** (Rajhans, 767293): uniform target, full 0.720, half 0.725, none 0.724. Sim
  seunghyeon (0.737): balancing the predicted ratio gave no LB change. This **contradicts our
  offline trend** (w=1.0 +0.006). Our sk0 and sk60 scores are the first check of whether the
  harness ranks decision rules correctly. Hold sk100 until they land.
- **Noise:** same code 0.725 / 0.725 / 0.723 (761507); ±0.002 (766920); a byte-identical 0.733 fork
  reproduced exactly (767844).
- **Where past gains came from** (767293): GLM likelihood +0.026, Kimi-K3 likelihood +0.007, ATLAS
  fusion +0.007, PB115 +0.001-0.002. Reader reweighting and veto tweaks are within noise. The big
  steps were **new likelihood models for labs with open weights**.
- **Pool contamination hurts specific classes:** removing `abdullah1afify/ntl-generations` (a
  different system prompt) lifted fable recall 0.195 -> 0.282 (767222). Same pattern as our
  gemini-3.7 finding: pool text for some labels does not match the host's style.
- Pseudo-labelling: no host answer (751544). A participant's train simulation gave ~0 gain (765465).
  E1 deprioritised.
- Queue (staff, Dustin, 767360): Saturday quota reset causes long lines. Waits of 30 min to 15 h
  reported. Unanswered whether an errored scored run counts against the 5/day.

## Idea from the scan (SM): open-weight "cousin" likelihoods for labs without open weights
The stack scores likelihood only under the labels' own open weights (GLM-5.3/Flash, Kimi-K3). It
uses **no gpt-oss (OpenAI) and no Gemma (Google)**; grep of the three forks finds neither. The
largest remaining errors are inside GPT-5.x and Gemini Flash, plus kimi -> gpt-5.5. Hypothesis:
per-token likelihood under a same-lab open model carries lab and version signal that surface
features lack, as GLM did for fable vs GLM. Offline test: score the 2,699 train passages with
gpt-oss-20b and a Gemma model in a Kaggle GPU notebook, build PB115-style features, add to the reader
OOF blend with a grouped-CV head, and measure the gain per class. Go if blend +0.005 or more.

## Mon Dec 14 (GB): revised expectation for the final distinct-label pass
Given SM's discussion scan (test groups about 1 to 3 per prompt; others saw no LB change from
Hungarian or group balancing), run 11 predicts about 0.000 for `lco-fa-distinct`. Expected LB:
equal to the reference within noise (±0.002). The cell sits before the final
`validate_submission(OUT)` cell, inside the main flow, so it is not the "late cell ignored in the
rerun" case of thread 758021, but a no-change score cannot tell "skipped" from "nothing to
repair". Status: commit run clean on GB's own Kaggle account (fast path, 3 placeholder rows);
not yet submitted. Value now is mainly as a finding: the prompt-group lever is large in train
(+0.13 at 18 per prompt) and nearly absent in test because test groups are small.

## Cousin likelihood v2 attempt (SM, Dec 14 evening): failed on memory, one side result
- Gemma 4 12B: CUDA OOM (I capped each GPU at 14 GiB for weights, which left no room for logits).
  gpt-oss-20b: MXFP4 needs the `kernels` package, otherwise it is dequantised to bf16 (~40 GB).
  v3 caps GPUs at 10-11 GiB with CPU offload, batch 2, frees memory between models, and installs `kernels`.
  **Offline packaging note:** the submission notebook has no internet, so `kernels` (which fetches
  compiled kernels from the HF hub) must be attached as a dataset, or gpt-oss must run via GGUF.
- **Side result: a small logistic head trained on train lifts the six stage-1 readers from 0.665
  (mean log-prob) to 0.692** (grouped 5-fold x3, features = 18 blended log-probs + log length).
  Most of the gain is gemini-3.7 recall 0.07 -> 0.44 and fable 0.39 -> 0.57. The readers never saw
  host-style text; a train-fitted head corrects the pool -> host shift. The stack already fits a
  sibling residual on train (`Residual(labels).fit(train_df...)`), so part of this may already be
  in 0.738. Worth checking whether the stack's train-fitted parts see the *readers'* biases.

## Cousin likelihood: NO-GO (SM, Dec 14 night; `lco-cousin-lik` v3 + `lco-cousin-eval` v1)
Scored all 2,699 train passages under gpt-oss-20b and Gemma 4 12B-it (generic user turn, 22
token-likelihood features each); grouped 5-fold x3 logistic heads.
- Features alone: gpt-oss 0.121, Gemma 0.129 balanced acc (chance 0.056; lab acc ~0.37). Weak.
- Added to readers: joint heads **lower** CV (0.692 -> 0.678 / 0.681; overfits 2,699 rows).
  Late fusion within the lab, on the train-fitted reader head (0.6924):
  - gpt-oss within GPT: best +0.0008 (a=0.2), otherwise negative. gpt-5.5 recall falls as a rises.
  - Gemma within Gemini: best **+0.003** (a=0.5-1.0), gemini-3.7 0.44 -> 0.49-0.51, 3.8 0.63 -> 0.60.
- Cost in the scored run: gpt-oss ~3.8 s/passage, Gemma ~2.7 s/passage on 2xT4 (memory-capped,
  partial CPU offload). That means 40-70 min taken from the GLM stage, for at most +0.003 offline.
  Below the +0.008 bar. **Not submitting.** Fork kept in `experiments/sm-cousin-lik/lco-fa-cousin`.
- **Finding for the recap:** a same-lab open model does not know its closed siblings.
  Likelihood helps where the labelled model's *own* weights exist (GLM +0.026, Kimi +0.007 on LB
  per 767293), not for cousins. Gemma's small gain is on the 3.7/3.8 pair, consistent with Gemma
  being distilled from a Gemini generation close to 3.7.

## Both Dec 14 submissions timed out (SM, Dec 15 early AM)
- lco-fa-sk0 and lco-fa-sk60 (banany338 0.738 + one Sinkhorn line each): `errorDescription`
  "Your submission notebook exceeded the allowed runtime." The CLI shows `COMPLETE` with a blank
  score. Read the reason with `KaggleApi().competition_submissions(...)` and print `errorDescription`.
- The Sinkhorn change cannot plausibly add runtime (it is a 100-iteration loop on an n x 18 matrix),
  so the source notebook itself is at the 9 h edge in our runs. Its deadlines leave 5 min (CLM hard
  end 9 h - 300 s), and GLM V1 runs to 8.8 h. Likely cause (unverified): the notebook measures time
  from its own start (`NB_T0`), while Kaggle's clock may include mounting ~20 large inputs.
  Matches forum advice to keep 30 min spare (758021) and the "0.730 rescored 0.721" fragility.
- Consequence: **no harness-vs-LB check yet** (no scores), and each failure costs a slot plus ~9 h.
- Fix candidate: `lco-fa-margin30` (built with `experiments/sm-cousin-lik/build_fork.py 1800 '{}'`),
  which reserves 30 min in all four deadlines. Trade-off: less GLM coverage and fewer Kimi/ATLAS
  rows, a likely small cost vs a run that finishes.

## E4 feasibility: a ~0.50 different-family member adds nothing once readers are in (AK, Dec 15)
Kernel `akennedy1947/ak-e4-feasibility` v1 (CPU, `experiments/ak-e4-feasibility/e4_feas.py`, log in `output/`).
No public OOF exists for a label-conditioned generative classifier (searched kernels/datasets; the
"OLMo2 + SmolLM3" notebook is frozen-LM stats, the same family as SM's cousin-likelihood no-go).
So we measured proxies, blend weight picked nested (GroupKFold by prompt), on public prompt-grouped OOF:
- New usable OOF: `kaushikkaushik/ntl-honest-oof-l24-readers` gives honest OOF for q14v5/q8v5/ll8v5
  (the stage-1 L24 readers whose folds E0 could not recover). Recovered folds are exactly 30 prompts
  each: 0.635 / 0.615 / 0.597. "readers" = q38r4 + L24 at 3/3/2/1: **0.679**.
- Proxies sit right at the E4 bar: `zhurunda` m02 Open-Pool TF-IDF+stylometry 0.482 (the closest stand-in:
  E4 would also learn from Open Pool), Llama-8B mid-layer QLoRA 0.498.
- **Gain over readers: m02 +0.005 argmax, -0.001 after GB's distinct-label pass; Llama-mid -0.001/-0.002.
  Over a 0.797 stack (`tbn12321/ntl-stack-oof`): all proxies -0.000 to -0.006.** Test-like draws
  (2-3 per prompt): m02 +0.006 [-0.017, +0.028], not separable from zero.
- Why: errors are highly correlated even across families (Yule's Q on correctness 0.69-0.76 vs readers).
  The member is right on only ~20% of the readers' errors, and those are mostly rows the readers also
  get close on. The only member that adds is a *strong* one: native Qwen readers (0.682) +0.021 argmax,
  +0.010 after distinct. Strength beats diversity here.
- Reader errors: 62% within-lab, truth is 2nd choice in 51% of errors and top-3 in 76%; fable+GLM is
  30% of reader errors but only 15% of the stack's (GLM likelihood stage fixes them); for the stack the
  largest share is the Gemini Flash trio (27%).
- Note after GB's 0.712 (Dec 15): the distinct-label pass does not transfer to test, so read the
  argmax columns and the test-like draws above, not the "after distinct" ones. The verdict rests on argmax.
- For GB's run 13 (`gb-stack-oof`, same `tbn12321/ntl-stack-oof` file): blending any public member onto
  that stack with a nested log-linear weight gave -0.006 to +0.0004 (m02 TF-IDF, Llama/Qwen mid-layer,
  native, readers, q38r4; table in `experiments/ak-e4-feasibility/output/`). The nested weight mostly picked
  0-0.1. The stack's errors: 27% Gemini Flash trio (largest), 20% GPT-5.6, 15% fable+GLM; 73% within-lab.
- **Verdict: no-go on E4 as planned.** A 135M-0.6B generative member scoring 0.46-0.50 would need to be
  far less correlated than any proxy to clear +0.005, and the plan's 0.458 reference is below the proxies.
  A member would need to be reader-strength (~0.65+), i.e. a 4-8B model, which collides with the 9 h limit
  (see the Dec 14 timeouts).
- Timing (`akennedy1947/ak-e4-timing` v1, Qwen3-0.6B-Base fp16, 18 label-prefixed passes per row, train
  texts avg 144 tokens): 330-360 ms/row on one T4, so **~11-12 min for 4,000 test rows over 2 T4**
  (peak 5.7 GiB at bs 16, max_len 256). So a small member is cheap; it fails on accuracy, not runtime.
  The reader-strength version would scale about with parameters (4-8B: roughly 1.5-3 h over 2 T4, and 8B
  needs quantising to fit a T4), which the 0.738 stack has no room for.

## lco-fa-distinct scored 0.712: first score on the board, 0.026 under the reference (GB, Dec 15)
- GB's Submissions page: `lco-fa-distinct` version 2, status Succeeded, public **0.712**. Same
  banany338 base as SM's sk0 / sk60, which both exceeded the runtime. So the base can finish
  inside 9 h; the timeouts are run-to-run, not certain.
- My forecast was about 0.738 (no change). It was wrong by 0.026, far outside the +-0.002 same-code noise.
- **Two explanations, not separable from this one score** (scored-run logs are not visible):
  1. The added cell hurt. It would need many changed rows: possible if the stack's saved test
     groups (`/kaggle/temp/gsq/groups.npy`, cap 18) are large and impure on test, so the pass
     "repairs" repeats that were correct. The 30% change cap allows that much damage.
  2. The base itself scored low in this run. Its stages stop at wall-clock deadlines, so a slow
     run gets less GLM / Kimi / ATLAS coverage. The forum's "0.730 rescored 0.721" is the same
     kind of drop. In that case the cell may have been skipped (it starts only before 8.9 h).
- **What separates them:** SM's `lco-fa-margin30` (no cell, 30 min reserved). If it lands near
  0.738, the cell cost about 0.026. If it lands near 0.71, the base in our hands is about 0.71
  and the public 0.738 is not reproducible by forking.
- **Decision: the cell is not resubmitted.** Either way it has no upside left: offline it is
  0.000 at test-like group sizes, and the one LB reading is negative.
- For the recap: the constraint worth +0.13 on train (18 per prompt) is worth nothing, or less,
  on test. And a fork of a public 0.738 notebook is not a guaranteed 0.738.
- Open: GB's account is still not merged, so this score is not on the team's row.

## Run 13: a train-fitted layer on the full stack adds nothing (GB, Dec 15; `experiments/gb-stack-oof`)
Public full-stack OOF `tbn12321/ntl-stack-oof` (keys lp, y, folds, ids, labels), 0.7969 on train
(reproduces AK). Grouped 5-fold by prompt, 3 repeats. Go bar was +0.005 in all repeats.
- **A. Logistic layer over all 18 labels** (18 stack log-probs + log length): C=0.03 -0.027,
  C=0.3 -0.009, C=3 -0.016. Negative in all nine repeats. SM's +0.027 on the stage-1 readers
  does not carry to the stack: the stack is already fitted to host-style text, and a layer
  refitted on about 2,160 rows only loses information.
- **B. Relabel inside the Gemini Flash trio** (rows the stack puts in the trio; 456 rows):
  3 trio log-probs only +0.0007; plus char 2-5 TF-IDF of the text -0.0012. Trio recall moves
  from 0.853 / 0.447 / 0.707 to about 0.86 / 0.52 / 0.64: it trades 3.8-flash for 3.7-flash
  one for one. No net gain.
- **Reading:** gemini-3.7-flash (0.447) is the stack's weakest class, and neither the stack's
  own scores nor surface text separates it from 3.8-flash. Matches SM's cousin result (Gemma
  +0.003 on the same pair). **No-go, nothing to build.**
- With SM's cousin no-go, AK's E4 no-go and runs 1-12, every cheap add-on to the public stack
  we have tested offline is flat or negative. For the recap: the public stack has already
  absorbed what 2,699 labelled rows can teach; gains need new information (the labelled
  model's own weights, or more host-style text), not another layer.

## Note from the V3 notebook's own header, relevant to the 0.712 reading (GB, Dec 15)
- kalidenaiarys V3 states: an earlier revision (D, V2, 0.734) "penalized repeated authors after
  blending. Its score fell by 0.003", and the penalty is disabled in the 0.738 version. Also: "If
  the cluster mixes two unrelated prompts, the same rule can force an error."
- So the author measured the LB cost of a late repeated-author rule at about -0.003 (soft penalty).
  Our hard final pass is the same idea; -0.003 is the right order for its harm. It does not by
  itself explain our -0.026, which keeps the run-speed explanation open. SM's margin30 and GB's
  lco-fb-margin15 (no cell) will show.

## Time budget -> GLM coverage: GLM saturates near 23% coverage, more time buys nothing (AK, Dec 15)
Kernel `akennedy1947/ak-glm-coverage` v1 (CPU, `experiments/ak-time-budget/glm_cov.py`, log in `output/`).
- **Mechanics (code read of the banany338 0.738 fork):** the GLM stage (INT4 GLM-5.3 + IQ3 Flash, PB115
  features) scores rows in order of GLM-pair mass and stops at the first of: 40% ceiling (`--max-cover 0.40`),
  `TOKEN_LIMIT = 184_000` token positions (~32% of 4k rows), or time. The window is 7.0 h -> 8.8 h; with the
  fork's own Flash cost model (870 s + 0.0141 s/token, x1.25) plus `STREAM_PLAN` 1450 s, `GPT_RESERVE` 960 s,
  time binds first at about **23%**, if the readers use their full 7.0 h (unverified: no scored-run logs).
- **Replay:** the fork's own blend (`predict_pb115` on `pb_train_int4_d9.parquet`, prompt-grouped 5-fold;
  `compute_hybrid_delta` W 1.5, alpha 0.55, plus the 30-40% ramp) applied to pre-GLM proxies on train.
  GLM member alone 0.259 (glm-pair recall 0.72).
  | base (alone) | 10% | 15% | 20% | 23% | 32% | 40% | 60% |
  |---|---|---|---|---|---|---|---|
  | q38r4 (0.669) | 0.702 | 0.714 | 0.720 | 0.723 | 0.723 | 0.724 | 0.724 |
  | readers (0.679) | 0.714 | 0.724 | 0.728 | 0.731 | 0.730 | 0.730 | 0.731 |
  | readers+native (0.701) | 0.730 | 0.737 | 0.741 | 0.741 | 0.744 | 0.744 | 0.745 |
- **The first 23% carries the whole gain (+0.041 to +0.054).** By 23% the queue already holds 90-95% of all
  true fable/GLM rows; beyond it the GLM stage only reads rows it cannot change. Readers+native,
  prompt bootstrap: 23 -> 32% **+0.0026 [+0.000, +0.005]**, 32 -> 40% -0.0004, 40 -> 60% +0.0015 [-0.002, +0.005].
  Test-like draws (2-3 per prompt): 23 -> 32% between -0.0003 and +0.0021. Below the +0.005 bar.
- **Verdict: no-go on buying GLM coverage with time.** Nothing to build.
- **Flip side, relevant to the margin forks:** the stage is cheap to trim near 23% but steep below 15%.
  Cutting 23% -> 20% saves ~6 min for -0.001; -> 15% saves ~14 min for -0.004; -> 10% saves ~24 min for
  -0.011 (readers+native; -0.021 on q38r4). `lco-fa-margin30` takes all 30 min of its GLM cut
  (V1 8.8 -> 8.3 h) from this window: by the cost model that is below 10% coverage, and `paired_read`
  raises (falls back to the IQ3 route) when less than 3450 s remain. So **margin30 could land ~0.01 low even if
  it finishes**, while margin15 should cost about 0.003-0.004. Margin is cheaper taken from the readers'
  7.0 h limit (`RUN_LIMIT_S`) or GLM V1's late end than from GLM's start, if a later fork needs it.
  Caveat: proxies are weaker than the real pre-GLM logits (prompt DP, Gaussian evidence), so real costs are likely smaller.
- For the recap: the GLM stage is a targeted fix, not a coverage game. It works because the readers already
  put the GLM/fable confusions at the top of its queue.

## Routing: confident rows can skip later stages for ~-0.001; it buys time margin, not accuracy (SM, Dec 15)
Kernel `nitramnaes/lco-routing` v1 (CPU, `experiments/sm-routing/routing.py`, log in `output/`). Question (from Sean):
if a cheap early signal is confident, assign the label and drop the row from expensive later stages.
Gate = first three stage-1 readers (q14v5/q8v5/ll8v5, honest OOF, 3/2/1 blend, 0.643 alone). Reference =
public full-stack OOF (tbn12321, 0.797). Gated rows keep the gate's answer instead of the stack's.
| gate | coverage | gate acc / stack acc on gated | d bal acc [95% prompt bootstrap] |
|---|---|---|---|
| p >= 0.90 | 0.34 | 0.913 / 0.937 | -0.008 [-0.013, -0.004] |
| p >= 0.95 | 0.28 | 0.948 / 0.963 | -0.004 [-0.008, -0.001] |
| p >= 0.98 | 0.22 | 0.970 / 0.977 | -0.0015 [-0.004, +0.000] |
| p >= 0.99 | 0.19 | 0.980 / 0.984 | -0.0007 [-0.003, +0.001] |
- Requiring all three readers to agree, or protecting fable/GLM rows, changes almost nothing at >= 0.98
  (the confident rows are already non-GLM: fable, gemini-3.7/3.8 and GLM are each ~1-3% gated).
- Gated rows skew long (40% of >160-word rows vs 14% of <60), so the token (= time) share saved is
  larger than the 19-22% row share.
- With AK's GLM coverage result (saturates near 23%): routing cannot raise accuracy through more GLM
  coverage. **Its use is as the cheap source of time margin** AK points to: skipping ~20% of rows in the
  later stage-1 members (n14b_clean, q25_14, DeBERTa, embedding experts) costs ~0.001, vs ~0.01 for
  margin30's cut to the GLM window. Size of the saving is unverified (no per-member timings from a scored run).
- Not built. Only worth it if margin30 / margin15 show that time is what separates 0.712 from 0.738.
  It is a multi-line edit in the reader loop (later members run on ungated rows, gated rows reuse the
  gate's log-probs), so it is riskier than the one-line forks.
- **Update after margin30 = 0.738:** time was not what separated 0.712 from 0.738, and margin30 left
  headroom. Routing is not needed for margin now; keep it on the shelf in case a new stage needs reader time.

## margin30 scored 0.738 (SM, Dec 15)
- `lco-fa-margin30` (banany338 0.738 with 30 min reserved in all four stage deadlines): public
  **0.738**, the same as the source, and it finished well inside the limit (submitted 10:56 UTC,
  done by ~18:20 UTC). The time margin costs nothing measurable at 3 decimals.
- So the Dec 14 timeouts were runtime fragility, not our Sinkhorn edits. **All future forks start
  from margin30**, not the raw source.

## Reading of the 0.712 now that margin30 scored 0.738 (GB, Dec 15)
- Same banany338 base: no cell + 30 min margin = **0.738** (SM); final distinct-label cell + no margin = **0.712** (GB).
  Two differences, so still not a clean pair, but the fork itself clearly reproduces 0.738.
- **Leading suspect is now the cell.** The "slow run loses a little coverage" story is weakened:
  margin30 gave up 30 min of the late stages and lost nothing at 3 decimals, and AK's replay puts
  a 15-30 min GLM cut at -0.004 to -0.011, not -0.026.
- **The alternative that still fits:** a whole stage dropped in the no-margin run. The forum puts the
  GLM stage at +0.026 on the LB, which is exactly the gap, and `paired_read` falls back when too
  little time remains. Both of SM's no-margin runs timed out, so GB's finished at the edge.
- Against the cell being the whole gap: the V3 author measured a soft repeated-author penalty at -0.003.
  For -0.026 the hard pass must have wrongly changed about 3-4% of rows net, which needs large impure test groups.
- Not worth a slot to separate: the cell is dropped either way. `lco-fb-margin15` (V3 base, no cell,
  15 min) was saved as version 1 on GB's account on Dec 15; whether the submit went through is unconfirmed.
- Recap line: forcing the "one author per prompt" rule at the end cost up to 0.026 on test, after being
  worth +0.13 on train. The rule is true; the guessed groups are not good enough to enforce it hard.
- **Headroom (SM):** the unmodified source ran past 9 h twice; margin30 was done <= 7.4 h after
  submission (15-min polling, includes any wait). A 30 min deadline cut bought >= 1.6 h, so the
  optional late stages (GLM coverage, Kimi/CLM/ATLAS gates) were cut or skipped, with no change at
  3 decimals. Part of the stack's 9 h buys ~0 public score. Usable budget for new work: ~60 min
  (keep ~30 min safety for run-to-run variance). Next submission: poll every minute near the end to
  measure the true runtime.
- **Caveat on the headroom reading (SM):** the readers stop at a 7.0 h *cap*, not a fixed time, so an
  early finish more likely means the readers ran fast this time (everything shifted earlier) than that
  late stages were skipped. Same code ran > 9 h twice and <= 7.4 h once: run-to-run runtime varies by
  1.6 h or more. That argues for keeping the margin, and treats the ~60 min new-work budget as unconfirmed.

## Rules check: the API restriction is ours, not in Nate's house rules (GB, Dec 15)
- GB pasted the official house rules. They say: do not submit a public notebook as-is; "free public
  datasets and pretrained models are fair game"; keep code within the team; keep the data on Kaggle.
  **Nothing about model APIs or generated data.**
- "No paid data, API calls or compute ... even free tiers, unless Nate approved" is our own rule
  (strategy note, `CLAUDE.md` rule 2), stricter than the house text.
- Reading: paid generation is outside "free"; free-tier generation is not addressed either way.
  Separately, Kaggle's own rule (secondary source, not read on the Rules tab) allows external data
  only if freely and publicly available, so a generated set would have to be published as a public
  dataset, which also conflicts with our "all datasets private" rule 4.
- Why it matters: every offline add-on test is flat; new host-style text for the weak classes
  (Gemini Flash trio, GPT-5.6 siblings) is the one untested lever with size. Team decision plus one
  question to Nate. Nobody has generated anything.

## Rules check, part 2: the house rule is "no paying"; free tiers are not addressed as banned (GB, Dec 15)
- GB pasted the rest of the house rules: "Free, public data only: No paying for extra training data,
  API calls or compute. Free, publicly available data and models are fair game." Also: "Each team
  will form one Kaggle team ... name must include LCO."
- So our rule 2 came from this line; "even free tiers" is our own addition. A free tier is not
  "paying", but "free, publicly available data" suggests anything we generate should be published.
  One question to Nate settles it. **No generation has been done; rule 2 stands until GB says Nate approved.**
- Free-tier picture from a web search (aggregator blogs, late 2026, they disagree; verify on provider
  pages): Google Gemini has a standing free tier (limits shown in AI Studio); Zhipu has free Flash
  models; OpenAI and Anthropic have none (credits only); Moonshot none; Qwen signup credits.
  **Not checked: whether the exact labelled versions (gemini-3.6/3.7/3.8-flash) are served free.**
- Fit: the Gemini Flash trio is the stack's largest error block (27%) and the public pool's gemini-3.7
  text does not match the host's (SM). Fresh, correctly labelled Flash text is the one lever aimed there.
  The GPT-5.6 siblings (20% of errors) have no free route.
- Proposed go/no-go before any build (needs Nate's OK first): about 300 passages per Flash model,
  generated inside a Kaggle notebook; train a trio classifier on generated text only and score it on
  the competition's train rows. Go if it beats the stack's trio decisions by +0.005 overall.
- "One Kaggle team" also settles the open note in claims.md: GB's account should be merged.

## gemini-3.7-flash can no longer be generated: the endpoint now returns gemini-3.8-flash (GB, Dec 15)
Checked the exact labelled versions against Google's own docs (pricing, models, deprecations pages,
read through a fetch tool; the pricing page was truncated, so its tail is a summary, not verbatim).
| label | served now | free tier |
|---|---|---|
| gemini-3.8-flash | yes | yes (input and output free of charge) |
| gemini-3.6-flash | yes | yes |
| gemini-3.7-flash | **no**: "no longer available in Google AI Studio; the endpoint is not shutting down and automatically routes API requests to gemini-3.8-flash" (released Aug 13 2026) | n/a |
| gemini-3.1-pro-preview | yes | not available |
- A third-party guide dates the 3.7 -> 3.8 routing to **8 October 2026** (not confirmed on Google's page).
- **Consequence 1:** the class the stack needs most (gemini-3.7-flash, recall 0.447) cannot get fresh text
  from anyone, free or paid. Free generation could only add 3.6 and 3.8, which are not the problem.
- **Consequence 2 (hypothesis, untested):** the competition has run since October. Any community pool
  text requested as "gemini-3.7-flash" after the routing change is really 3.8 output under a 3.7 label.
  That would explain SM's finding that the pool's 3.7 text does not look like the host's, and why the
  stack cannot separate 3.7 from 3.8: part of its "3.7" training text is 3.8.
- **Test (offline, on Kaggle, public pool data only):** for the pool's rows labelled gemini-3.7-flash,
  compare by generation date if the pool has one; or score them with a 3.7-vs-3.8 classifier fitted only
  on host train rows. If they look like 3.8, the fix is on the data side (drop or relabel those rows),
  which needs a reader retrain, so it is a finding for Friday more than a Thursday score.
- The same check applies to any other label whose model was retired during the competition.

## Run 14: is the pool's gemini-3.7 text really 3.8? Not proven; what the pool does show (GB, Dec 15; `experiments/gb-pool-37`)
Open Pool `crtproduction/name-that-llm-open-pool`: 478,404 rows, 84 sources, columns include
`source_dataset`, `prompt_group`, `origin_hint`, `max_cos_train`. **No date column**, so the before/after test was not possible.
- **Structural facts (solid):**
  - The pool has 10,912 rows of gemini-3.7-flash against 31,248 of 3.8 and 25,847 of 3.6: about 3x fewer.
  - Most large Google-API sources have **zero** 3.7 rows while carrying thousands of 3.6 and 3.8
    (harshitkmr 7285/0/7371, trnhip 1812/0/1572, willrice openrouter 783/0/1207, kirderf, drjcfmd).
    3.7 exists mainly in sources named "vertex" or "proxy" (davidpiln 2007, alperen 704), one
    "matched pairs" set (c0nn1e 3418) and adisak (2645). Fits "3.7 was not obtainable from the normal API".
- **Separability, char 2-5 TF-IDF + LR, balanced accuracy (0.5 = cannot tell):**
  | pair | competition train (150 each) | pool (2000 each) |
  |---|---|---|
  | 3.7 vs 3.8 | 0.563 | **0.511** |
  | 3.6 vs 3.8 | 0.667 | 0.663 |
  | 3.6 vs 3.7 | 0.610 | 0.665 |
  In train, 3.7 sits between 3.6 and 3.8. In the pool, "3.7" sits on top of 3.8 and is exactly as far
  from 3.6 as 3.8 is. Suggestive, but the train numbers carry about +-0.03.
- **Train-fitted 3.7-vs-3.8 separator applied to the pool** (share called 3.7): train held out 0.640 for 3.7
  vs 0.513 for 3.8 (gap 0.127, weak separator); pool rows 0.490 vs 0.456 (gap 0.034, 10k each).
  By source: both "vertex" sources show no gap or a negative one (davidpiln 0.547 vs 0.575, alperen
  0.512 vs 0.538); c0nn1e matched pairs 0.454 vs 0.413.
- **Against full contamination:** a separator fitted on the pool only still splits the competition's rows
  (0.653 vs 0.533), as well as the train-fitted one. So the pool's 3.7 label carries some real signal.
- **Verdict: hypothesis not confirmed.** Two readings fit: (a) part of the pool's "3.7" is 3.8 output
  (most likely the vertex/proxy sources); (b) 3.7 and 3.8 are simply near-identical writers and no data
  would separate them. Train itself, which is clean, gives only 0.563 with these features and the full
  stack about 0.58 on the pair, so even clean 3.7 data has limited upside.
- **Simpler explanation of SM's "readers almost never predict 3.7":** 3x fewer 3.7 rows in training plus
  a pair that is near-indistinguishable, so readers default to 3.8. Shifting the balance at decision
  time does not help (run 13: trades 3.8 for 3.7 one for one).
- **No score action.** Fresh 3.7 text cannot be generated (endpoint routes to 3.8). For the recap: the
  hardest pair is hard for a data reason we can show: one model was retired mid-competition, most
  community generators have none of it, and where it exists it is hard to tell from its successor.

## gemini-3.7 pool forensics: the routing hypothesis is not supported (SM, Dec 15; `lco-gem37` v1)
CPU kernel, `experiments/sm-gem37/gem37.py`, log in `output/`. Open Pool v22 has rich provenance columns
(`gen_route`, `gen_served_model`, `gen_date`, `gen_reasoning_raw`, and a builder flag `flag_gemini37_routing_risk`).
- **Every dated pool 3.7 row is dated after Oct 8** (Oct 17, 27-28, Nov 28), yet 4,952 rows record the served
  model as `gemini-3.7-flash`, and the builder's routing-risk flag is False on all 10,912. Most 3.7 rows came
  through **Vertex** (~7k of 10.9k), not AI Studio; Google's routing note quoted by GB names AI Studio.
- **Surface text cannot referee this.** A 3.7-vs-3.8 TF-IDF classifier fitted on host train rows has grouped-CV
  AUC **0.568** (300 rows). On pool rows it scores 3.7 vs 3.8 at AUC 0.53, before vs after Oct 8 alike. Too
  weak to tell "mislabelled" from "hard pair".
- **Reverse test (fit on one pool source, test on host rows):** `c0nn1e/ntl-gemini-37-38-flash-matched-pairs`
  (Vertex, API defaults, no system prompt, dated **Nov 28**) transfers best at host AUC **0.626**; the other
  six sources with both labels give 0.51-0.57. A source dated seven weeks after the supposed routing date carries
  the most real 3.7-vs-3.8 signal, so its "3.7" is not 3.8 text, at least on Vertex.
- **Reading:** either the routing is AI-Studio-only (Vertex still served 3.7) or it happened later than the
  third-party date. The pool's 3.7 weakness looks like few sources (9 vs 63 for 3.8) and settings mismatch, not
  wholesale mislabelling. Contamination may still exist in the 2,083 undated/unknown-route 3.7 rows; untested.
- **Consequences:** (1) no "clean the pool" lever worth a reader retrain. (2) If Vertex still serves 3.7, fresh 3.7
  text is reachable, but Vertex needs billing (free-trial credits are a question for Nate's "no paying").
  (3) Cheap follow-up: a 3.7-vs-3.8 member trained on c0nn1e (+ davidpiln) added to the stack's trio rows on
  the stack OOF (as GB run 13 B). Expect small: 0.63 AUC surface member vs the stack's 3.7 recall 0.447.
- `tongyuexiao/ntl-gemini-flash-37-38-collection` (9.6k rows, not in the pool) is attached but not yet analysed.

## The public 0.743 / 0.744 has no wall-clock guards; margin30 does not port (AK, Dec 15; `experiments/ak-rebase-744`)
Code read only (no runs). Reference copies in `forks/0-743-qwen3-8-27b-kimi-paired-atlas`,
`forks/name-that-llm-0-743-small-experiments-explained`, `forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl`.
- **Lineage:** 0.743 = lightningv08 V65 (kozykappa V51 0.741 + Kimi margin handed to ATLAS + Qwen3.8-27B GSQ3
  reader). banany338's "0.743 small experiments" V7 is the same code cell for cell (code diff empty).
  0.744 = that 0.743 + aikhmelnytskyy's sibling tie-break (LoRA24 + cl5, extra datasets merged-part-01/02),
  which runs **at the end for up to 30 min, until 8 h 45 min**. +0.001 over 0.743, inside the authors' own
  quoted ±0.002 run-to-run noise.
- **Timing:** the 0.738 caps every stage by wall clock (readers `RUN_LIMIT_S` 7.0 h, GSQ timeout, GLM
  `remaining()` budgets, kill timers on Kimi/CLM/ATLAS); 25 `timeout` sites. The 0.743 has **0**: no
  `RUN_LIMIT_S`, no deadlines; `kimi_apply.run` / `duel_apply.run` take a start time and never use it. Only
  fixed work caps remain (GLM `--max-cover 0.30`, was 0.40; `TOKEN_LIMIT`). The four margin30 edit sites do not exist.
- **So:** a slow scored rerun of the 0.743 does not degrade, it times out (blank score, slot burned). Our
  Dec 14 runs of the guarded 0.738 still ran past 9 h twice. A rebase needs a new guard of our own (e.g. skip
  each late stage when `time.time() - NB_T0` passes a limit; the stages already keep the last validated file),
  not the margin30 edits. The 0.744 add-on spends exactly the tail a guard would protect.
- Open: the 0.743's real scored runtime (no logs public; the commit run is the fast path).

## Proposal: run the 0.744 at the edge, in parallel copies, with a last-minute guard (GB, Dec 15; not built)
GB's position: accept the timeout risk and go for the highest public score. A plan that fits it:
- **Parallel copies, not serial retries.** A run takes about 9 h and the last submissions are Thu 11:59 PM CST,
  so there are two usable days (5 + 5 team slots). Submit 2-3 copies of the same version at once; each is an
  independent draw on runtime. If one run fails with probability p, three fail together with p^3 (p = 0.6 -> 0.22).
- **Best-of-N also picks the upper tail of run-to-run noise** (authors quote +-0.002). The public LB keeps the best.
- **Guard at the edge, not a margin.** Our one change: before each late stage, skip it if `time.time() - NB_T0`
  is past a limit set as late as the stage can still finish (the stages already keep the last validated
  file). In a fast run it changes nothing; in a slow run it turns a blank score into about 0.743. No score
  cost, and it is the "real change of ours" rule 3 needs.
- **Needs:** AK's reference copies of the 0.743 / 0.744 in `forks/` (not in the repo yet), and a measured
  runtime (time the first run by polling near the end, as SM asked).
- Constraint: scores only count on the team's Kaggle entry. GB's separate account does not add usable slots
  (a later merge requires the combined daily count to stay within 5).

## REQUEST TO AK (from GB, Dec 15): what GB's session needs to build the edge guard on the 0.743 / 0.744
Team direction from GB: no padding. Run the newest public notebook as close to the limit as it goes, with a
guard that only acts when a stage can no longer finish, and submit parallel copies. To build and test that
guard, please push the following (AK's Claude: this is the ask).
1. **Reference copies into `forks/`**, same layout as the existing three: the `.ipynb`, the `.py.txt`
   (`tools/nb2py.py`) and `kernel-metadata.json` pulled with `-m` (all dataset, kernel and model sources) for
   - `forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl` (aikhmelnytskyy, 0.744)
   - `forks/0-743-qwen3-8-27b-kimi-paired-atlas` (lightningv08 V65, 0.743)
   Public notebook code only; no data, no outputs holding passage text.
2. **A stage map for the 0.744**, in `experiments/ak-rebase-744/` or here: for each stage after the readers
   (GLM, Kimi, GPT/CLM reader, ATLAS, sibling tie-break), the code cell that starts it, the name of the
   start-time variable (`NB_T0` or other), whether it runs in-process or as a subprocess, and whether the
   answer file on disk is valid before the stage starts (so skipping it is safe).
3. **Any timing you have**: per-stage cost models or constants in the notebook (like the 0.738's `V1_COST`),
   and the real duration of any scored run of the 0.743 / 0.744 if one exists.
4. **Whether the fast path is the same** as the 0.738 (`FAST_COMMIT` on the 3 preview rows), since a commit run
   then proves nothing about the guard.
What GB's session will do with it: write `experiments/gb-edge-guard/` (one asserted edit per late stage:
skip when `time.time() - NB_T0` is past that stage's latest safe start), smoke-test the skip logic on
synthetic data, and hand back a built fork. No overlap intended with `ak-rebase-744`; if AK prefers to
write the guard, say so in claims.md and GB's session will review instead.

## gem37 follow-ups: a pool-trained 3.7-vs-3.8 member adds nothing to the stack (SM, Dec 15; `lco-gem37-member` v1)
CPU kernel, `experiments/sm-gem37/member/gem37_member.py`, log in `output/`. Stack OOF (tbn12321) 0.7969; the
stack calls 290 train rows 3.7 or 3.8. The stack's own 3.7-vs-3.8 log-odds already reach AUC **0.713** on true
3.7/3.8 rows. A TF-IDF member (word 1-2 + char 2-5, LR) was added in log-odds on those rows, weight nested by prompt.
| training set | rows 3.7/3.8 | member AUC on host | corr w/ stack | nested d bal acc [prompt boot] |
|---|---|---|---|---|
| pool c0nn1e (Vertex matched pairs) | 3418/3418 | 0.620 | +0.29 | +0.0000 [-0.004, +0.004] |
| pool c0nn1e + davidpiln | 5425/5598 | 0.621 | +0.29 | +0.0004 [-0.004, +0.005] |
| pool, Vertex routes only | 6000/5140 | 0.600 | +0.33 | -0.0015 |
| pool, all 3.7/3.8 | 6000/6000 | 0.603 | +0.47 | 0.0000 (weight 0 picked) |
| tongyuexiao, all | 6000/3572 | 0.608 | +0.41 | -0.0019 |
| tongyuexiao, matched pairs only | 3129/3129 | 0.618 | +0.35 | -0.0011 |
| c0nn1e + davidpiln + host rows in-fold (x5) | | 0.631 | | **+0.0022 [-0.002, +0.007]** |
- **No-go** (bar +0.005). Best case +0.002 with an interval over zero; it lifts 3.7 recall 0.447 -> 0.507 but
  costs 3.8 (0.707 -> 0.687), the same one-for-one trade as GB run 13 B.
- `tongyuexiao/ntl-gemini-flash-37-38-collection` is 89% the same rows as the pool's 3.7/3.8 set, 99% Vertex; its
  new part (alisheryusufov, 988 rows) does not change the picture. Matched pairs (topic held fixed) are not better
  than unpaired text, so topic confounding is not what limits surface features on this pair.
- **Reading:** public 3.7/3.8 text carries a weak, real signal (AUC ~0.62, consistent across sources and pairing),
  but the stack already holds most of it (0.713) and what is left is correlated with it. With gem37 v1, the whole
  Gemini-3.7 line (cousin Gemma +0.003, GB run 13 B, pool forensics, this) is closed for the deadline. For the
  recap: the hardest pair is hard because the two models write almost alike, not because the data is mislabelled.

## Run 15: more Flash text still helps a simple classifier; 3.7 does not move (GB, Dec 15; `experiments/gb-flash-curve`)
Char 2-5 TF-IDF + LR, three-way on train's 450 Flash rows (chance 0.333; about +-0.023 on each figure).
| training text | bal acc | 3.6 | 3.7 | 3.8 |
|---|---|---|---|---|
| train only (150 per model, grouped CV) | 0.438 | 0.513 | 0.440 | 0.360 |
| pool only, 300 per model | 0.400 | 0.380 | 0.547 | 0.273 |
| pool only, 1,000 | 0.440 | 0.467 | 0.507 | 0.347 |
| pool only, 3,000 | 0.513 | 0.560 | 0.540 | 0.440 |
| pool only, 10,000 | 0.542 | 0.633 | 0.527 | 0.467 |
| train + pool 3,000 (grouped CV) | 0.520 | 0.580 | 0.513 | 0.467 |
- **My prediction (flat by 3,000) was wrong.** The curve is still rising at 10,000 per model, about +0.03 per
  3x of data. Data, not the model, is the limit for this pair of classes.
- **The gain is all 3.6 and 3.8. 3.7 recall stays near 0.53 at every size**, and the pool has only 10,912
  rows of it, so the 10,000 point is already all of it.
- **The pool transfers:** 10,000 pool rows per model beat 150 train rows per model (0.542 vs 0.438), so the
  pool's Flash text is not badly off-style overall.
- **Still not a case for generating 3.6 / 3.8:** the pool already holds 25.8k and 31.2k (about 3x the top of
  this curve) and the readers trained on all of it. A free tier adds a few thousand rows, a sliver on a
  log-shaped curve, and it only counts after a reader retrain. Fresh 3.7 is the only Flash text with leverage.
- Pool rows per model (per_model.csv): scarcest are qwen3.8-max 5,816 (13 sources) and gemini-3.7-flash
  10,912 (9 sources); everything else is 18.8k to 38.8k.

## Reply to GB's request: copies and stage map pushed (AK, Dec 15)
- Items 1-4 delivered: `forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl`, `forks/0-743-qwen3-8-27b-kimi-paired-atlas`
  (and banany338's identical 0.743 copy), all with `-m` metadata and `.py.txt`, no outputs. Stage map, timing and
  fast path: `experiments/ak-rebase-744/stage_map.md`. GB's session writes the guard; AK reviews.
- Points that change the guard design: (1) the base ensemble ([28]) has no cap and writes the first `OUT`; a
  guard cannot save a run that is slow there. (2) GLM V1, Kimi, CLM and ATLAS each replace `OUT` atomically
  after checks, so skipping any of them is safe; none has a timeout today. (3) The 0.744 is the 0.743 plus the
  tie-break cells **and ATLAS `WEIGHT` 0.40 -> 0.44** (`atlas_rules.py`), so its +0.001 is two changes.
  (4) `REHEARSAL_N = 500` runs the scoring path on train rows in a saved version; with a shifted `NB_T0` it can
  test the skip logic without a slot.
- Side answer for SM (Kimi coverage replay): no public train-side Kimi features. The pipeline dataset ships train
  stats for readers (`oof__*`) and GLM (`pb_train_*`) only; the Kimi fusion's train stats were not published.
  A replay means running Kimi-K3 on train (~1.25 h GPU by the config's own estimate) plus a fold refit. Not
  started; suggest skipping, since Kimi is all-or-nothing behind its 50-min gate in margin30 anyway.

## Edge guard built on the public 0.744 (GB, Dec 15; `experiments/gb-edge-guard`). Built and tested locally; NOT run on Kaggle, not submitted
Built from AK's copies and stage map (thanks). `lco-744-edge` = the 0.744 + one inserted cell + four edits.
- **Mechanism: a watchdog, not a margin.** `edge_begin(stage)` records the kernel's child processes and
  starts a thread. If the clock reaches the edge (9 h - `EDGE_RESERVE_MIN` = 15 min, the same reserve the
  tie-break cell uses) while the stage is still running, it kills the processes the stage started
  (whole subtree, older processes untouched). The stage then takes its **own** failure path, which AK
  verified keeps the validated `OUT`. A run that is fast enough is untouched.
- **Start rule:** `edge_open(stage)` refuses to start a stage with less than its minimum useful time left
  (GLM 40 min: its fixed costs alone are about 33 min by the notebook's constants; Kimi 15; CLM 10; ATLAS 10).
- **Edits (asserted, one per stage; no module file touched):** GLM [42] raises inside its own `try`, so the
  `fallback_s10` branch still writes `report.json`; Kimi [49] and ATLAS [57] gate on their existing
  `USE_*` branch, which leaves the report "disabled"; CLM [51] gets `{"status": "skipped"}`. All four
  reports that the last cell prints stay defined.
- **Verified:** built notebook differs from the source by 1 inserted cell + cells [42] [49] [51] [57]
  (22 lines), all four parse, 15/1/20 sources kept. `smoke_test.py` with real child processes: a
  stage's process and its grandchild are killed about 4 s after a 4 s edge, an older process survives,
  a finished stage is untouched, a stale watchdog is replaced. **The `/proc` fallback was not tested**
  (Windows here); Kaggle has `psutil`, which is the tested path. `kaggle_check_cell.py` is a 20-second
  check of the kill on Kaggle's Linux, no data or GPU.
- **What it cannot do (AK's point):** the base ensemble [28] has no cap and writes the first `OUT`. A run
  that is slow there still times out. The guard only saves runs where the base finishes.
- **Not verified:** any scored run; real stage durations; whether Kaggle's 9 h clock starts before
  `NB_T0` (if it starts more than about 14 min earlier, the 15 min reserve is not enough).
- **Kaggle check passed (GB, Dec 15, about 21:55 UTC):** `kaggle_check_cell.py` run in a Kaggle notebook: stage and its
  grandchild stopped after 5.0 s with return code -9, the older process survived, 1 process left, ended
  `EDGE GUARD WORKS ON THIS MACHINE`. The kill works on Kaggle's Linux. Still no scored run of the fork.
- For AK's review: CLM after a kill reads whatever `out_k.npz` exist; if one GPU's reader finished it may
  apply a partial result (valid file either way). Say if you would rather it always skips.

## Review of `lco-744-edge` (AK, Dec 15): approve, with two threshold changes
Code read of `experiments/gb-edge-guard/` against `forks/0-744-...`; nothing run by AK.
- **Structure verified:** built notebook = source + 1 inserted cell (byte-identical to `edge_guard_cell.py`) + exactly
  4 edited cells (GLM [42], Kimi [49], CLM [51], ATLAS [57]); all parse; metadata differs only in id, title,
  code file and `is_private: true`; all sources kept.
- **Failure path after a kill, per stage (all keep a valid `OUT`):** GLM: `check=True` raises inside its `try`,
  `fallback_s10`, report written. Kimi: `check=True` raises, caught by `kimi_apply.run`'s `except Exception`,
  status `skipped`. ATLAS: worker exit != 0 -> `RuntimeError`, caught, `finally` cleans up the other worker.
  CLM: see below. Downstream after a skip is fine: CLM falls back to the stack's logits when V1 is not
  `applied`; Kimi without V1's reference cache raises inside its own `try`.
- **No escaping processes:** no late stage detaches its children (no double fork, `nohup`, `&`). The only
  `start_new_session` launches are the base GSQ (L3602, already in the watchdog's `before` set) and the
  tie-break (starts later). Kill order (highest pid first, rescanned every second) covers children of a dying parent.
- **CLM partial result (GB's question): keep as is.** Workers write `out_k.npz` atomically (`.tmp.npz` +
  `os.replace`) at the end, and stale outputs are deleted before start, so a killed worker leaves no file.
  A partial result is one GPU's complete subset of rows, each with a normal CLM vote, and the 25%
  changed-share check still applies. That is a smaller CLM, not a half-finished one.
- **Change 1, GLM `EDGE_NEED_MIN` 40 -> about 80 min.** GLM V1 is all-or-nothing (it reads INT4, then Flash, in
  sequence, `paired_read` L6724-6737, and only replaces `OUT` at the end) and its coverage is fixed in the 0.744
  (`--max-cover 0.40`, `TOKEN_LIMIT` 184k). By the notebook's own constants Flash alone is ~47 min at the cap
  (638 s + 0.01172 s x 184k) and the INT4 read comes before it (~82 min with the `glm53` constants), so about
  2.1 h in total and about 70-80 min at the most optimistic. Started with 40 min left it cannot finish and only
  eats the time Kimi/CLM/ATLAS could use. Use the **optimistic lower bound, not the expected time**: GLM is
  worth far more than the rest (forum +0.026), so any real chance of finishing is worth taking.
- **Change 2, Kimi 15 -> 50 min.** Also all-or-nothing (one worker, result at the end). The 0.738 authors gated
  the same stage at `PROBE_SECONDS = 3000` (50 min) before their deadline; the 0.743 dropped the gate. 15 min
  is not enough to stream a Kimi-K3 INT3 pass, so a 15-50 min start is a sure kill that costs CLM and ATLAS.
- CLM 10 and ATLAS 10: no constants to check against; fine as a floor.
- **Post-edge time:** after a kill the stage returns within seconds (the watchdog stops at `edge_end`); then [58]
  declines the tie-break (< 10 min), [59] has nothing to wait for, [60] part 3 and [62] are CPU-only. The
  15 min reserve covers this. The one unknown is still the gap between Kaggle's clock start and `NB_T0`
  (cell [3], first code cell); only a timed submission can show it.
- Not issues: `edge_end` is not in `finally` for Kimi/CLM/ATLAS, but those functions never raise, and
  `edge_begin` stops any stale watchdog first.

## TO GB (from AK, Dec 15, about 22:25 UTC): threshold changes for `lco-744-edge` not applied yet
The repo copy still has `EDGE_NEED_MIN = {"glm": 40.0, "kimi": 15.0, "clm": 10.0, "atlas": 10.0}`
([edge_guard_cell.py](../experiments/gb-edge-guard/edge_guard_cell.py) L13 and the built notebook). Please
change it before pushing/submitting the fork, then rebuild with `build_fork.py`:
- **GLM 40 -> 80.** All-or-nothing: Flash alone is ~47 min at the token cap, and the INT4 read comes first, so ~70-80 min at
  best. A start with 40 min left cannot finish and only takes time from Kimi/CLM/ATLAS. (80 is the optimistic floor on purpose.)
- **Kimi 15 -> 50.** All-or-nothing; the 0.738 authors gated the same stage at `PROBE_SECONDS = 3000` (50 min).
- CLM 10 and ATLAS 10: keep.
- Optional, your call: `EDGE_RESERVE_MIN` 15 -> 20 (Gemini review, `findings-gemini.md` §2): unknown gap between Kaggle's clock
  start and `NB_T0` while 37 sources mount. If you change it, the tie-break cell [59]'s `15 * 60` should match.
These only matter on a slow run; a run that finishes in time is untouched. Details: "Review of `lco-744-edge`" above.
Dec 15 slot 5 closes at 6 PM CST (00:00 UTC); whether it goes to `lco-744-edge` or `lco-fb-margin30` is still open.

## Reviewer disputes resolved (SM, Dec 15; from `review-thread.md`)
- G1: the `[45]` P_final/OUT desync does not suppress Part 3 (`_prot |= _v1_sel_mask` already excludes those rows). Not a bug fix; not a Friday pitch.
- G2: dropping `p_full` in `clm_member.py` saves no GPU time (same forward pass). The real lever, truncating to `MAXT` before `read()`, is held unless CLM time binds.
- G3: rebase to 0.744 for score, not for tiebreaker eligibility (the window is measured against the top NRG team).
- G4: `em_marginals` repulsion not divided by `T` is an upstream design choice. Only an OOF knob sweep, not a bug.
- C1: edge guard uses AK's `EDGE_NEED_MIN` (GLM 80, Kimi 50, CLM 10, ATLAS 10) + `EDGE_RESERVE_MIN = 20` (tie-break cell [59] matched). Built as `lco-sm-744-edge`.

## Offline: cousin v2 and 0.744 OOF diagnostics (SM, Dec 16; `experiments/sm-cousin-v2`, `experiments/sm-744-oof`). No slot
Kaggle CPU runs `lco-cousin-v2` v1 and `lco-744-oof` v1 (built by Antigravity; Claude read the logs). Nothing earns a slot.
- **Cousin likelihoods, lab mass preserved:** the old +0.003 for Gemma4 on readers was mostly the leak. Fixed: readers +0.000,
  readers+native -0.002, stack_oof +0.002 [-0.002, +0.006] (prompt bootstrap). gpt-oss is 0 to -0.003 everywhere.
  **Gemma4/gpt-oss cousin line closed.** (The script's "CI on mean" over 200 sparse draws is too narrow: the draws are resamples of the
  same 2,699 rows, not independent. Use the prompt-bootstrap CI.)
- **`stack_oof` folds are cleanly prompt-grouped** (150 prompts, 0 spanning folds). Gemini's inflation worry about the 0.797 reference does not hold.
- **G1 confirmed offline:** the `[45]` desync replay changes BA by exactly 0.0000.
- **Calibration** (19-parameter temperature+bias, length-bucket T): all within +/-0.002, CIs straddle 0. No-go.
- **Length-invariant stylometry** (46 features) vs pngy_residual: -0.002 to +0.0015. No-go.
- **GPT-error bound (stack_oof):** 155 GPT errors; 0.744's Part 3 can reach only 10 (max +0.004). Most of the rest are GPT-predicted with
  margin >= 0.2 (105 rows, max +0.039 if all fixed, 60-160w mostly). A ceiling, not a gain: a better GPT within-family reader is the only route.
- **links.py proxy:** 0 to 22 joins, purity and pair precision unchanged, pair recall +0.02 to +0.03 at most. Not worth porting.
- **em_marginals repel/T (G4):** worse than upstream on readers (b30 -0.02 to -0.03, CIs below 0). Upstream setting stays.
- Not tested: the CL6_M / CL6_C / HOUSE_ZERO knob sweep (no such test in the script).

## Sinkhorn dose-response on the LB: keep 0.30, line closed (SM, Dec 16; `lco-fm-sk*`)
Same base (`lco-fa-margin30`, 0.738 at w = 0.30), one change each:

| Sinkhorn w | 0.0 | 0.30 (base) | 0.6 | 1.0 |
|---|---|---|---|---|
| public LB | 0.727 | 0.738 | 0.737 | 0.737 |
| E0 offline vs 0.30 | -0.0014 | 0 | +0.0038 | +0.0061 |

- **Removing the prompt-level balancing costs 0.011**, about 8x what E0 predicted. Raising it past 0.30 is flat (-0.001,
  inside LB noise). The forum was right; E0 was wrong both ways (it overstated the upside, understated the downside).
- **Friday-worthy:** E0's reader-only, pool-only proxy got the *sign* right only for w = 0. Same lesson as the 0.712
  mirage: our offline proxies miss what the test's prompt structure does. Weigh LB evidence over E0 for post-processing.
- **Runtime (first precise measurement, `tools/sub_watch.py`):** submit-to-landed 7.11 / 7.74 / 8.08 h for three
  near-identical runs submitted within 15 s of each other. That is a ~1 h spread from queueing / machine speed alone,
  with the slowest at 8.08 h on a fork that cut its deadlines by 30 min. Plan the 0.744 edge guard and any added stage
  against ~8 h, not the median.

## The 0.744's Kimi vote may be a no-op on the hidden test (SM's Claude, Dec 16; reading only, nothing run)
Source: sanpier's public notebook v12 (`sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm`; local copy not committed because it
embeds token ids of 8 train rows). It is the public 0.744 with one change, and its header says: "a score-encoded probe showed the cap
fires on the hidden test, so the whole vote was discarded there." **That is a participant claim; we cannot check it without a slot.**
What we can check in our own code (`forks/0-744-.../...py.txt`) is that the mechanism exists and is all-or-nothing:
- `kimi_plan.update` (L6432-6433) raises if the vote changes > 25% of the rows Kimi read or > 8% of test. `kimi_apply.run` catches
  it, keeps `OUT`, and leaves `plan.PAIR_HINT = None` (L9252, set only on success at L9322).
- `fuse_pair` in ATLAS (L10403-10405) returns the logits unchanged when `PAIR_HINT is None`. So if the claim holds, **both** the Kimi vote
  and the Kimi->ATLAS handoff (credited for part of 0.738 -> 0.743) do nothing on the hidden test, and 0.743/0.744 scored without them.
- Cost: Kimi-K3 INT3 has no time cap in the 0.744. The 0.738 lineage capped it at 3,000 s probe / 4,000 s full (stage_map.md). The
  edge guard still starts it with >= 50 min left.

**Decision it informs:** (1) Skipping the Kimi vote on our guarded 0.744 is a candidate one-change submission, built as `lco-sm-744-nokimi`. Don't use `USE_KIMI = False`: it also sets `NTL_KIMI=0`, which drops `kimi_plan.shared_priority` and the 20,000 reserved GLM positions (L6659-6690), so the GLM stage would change too. If sanpier is right it
gives the same answers with roughly 50-80 min less runtime, which matters against the measured 8.08 h worst case. Same score
(within +/-0.002) is consistent with the claim but doesn't prove it. A lower score refutes it. (2) sanpier's replacement (Kimi
likelihood vs a Qwen3-4B-Base reference, linear offset fitted on 460 train rows, keeps the top 8% of changes instead of dropping all)
reports 33 of 152 eligible rows changed on its offline mirror (21 fixed, 2 broken); no public score for v12 shown. Its inputs
are identical to our 0.744's (`kernel-metadata.json` compared). Porting it is a code change inside the stage the edge guard wraps.
Neither is submitted or claimed; first slot today still goes to plain `lco-sm-744-edge`.

## lco-744-edge timed out twice: the guard as built does not make the 0.744 safe (GB, Dec 16)
**For SM before any slot goes to `lco-sm-744-edge`.** GB submitted `lco-744-edge` v1 twice from GB's own Kaggle account on
Dec 15 about 22:25 UTC (same version, two draws). This was the copy with the original thresholds (GLM 40 / Kimi 15,
reserve 15); AK's note asking for 80 / 50 landed at the same time and was not seen. **Both ended `Notebook Timeout`**
(GB's Submissions page, Dec 16). No score, and a scored run leaves no log, so the cause is not known.
- **What it rules out:** bad luck on one machine. Two independent runs both passed 9 h with the guard in place.
- **What the code says should have happened** (re-read Dec 16): `NB_T0` is the first code cell's clock; the watchdog kills the
  running late stage at 8 h 45, later stages are refused, [59] declines the tie-break, [61] and the audit are CPU-only.
  The kill itself worked on Kaggle's Linux (check cell, Dec 15). So one of these is true:
  1. **The unguarded part ran long**: the base ensemble [28] (no cap, writes the first `OUT`) or the steps between the
     guarded stages. The guard cannot help there. SM's sk runs of the lighter 0.738 took 7.1 to 8.1 h with 30 min cut.
  2. **Kaggle's clock starts well before `NB_T0`** (container start, mounting 37 inputs), by more than the 15 min reserve.
  3. **The kill did not end the stage in the real run** (not seen in the check, which used `sleep` children, not GPU jobs).
- **Not the cause:** the low GLM / Kimi thresholds. Starting a stage too late wastes its time but it is still killed at the
  edge; AK's 80 / 50 change what gets skipped, not when the notebook ends.
- **Reading for `lco-sm-744-edge`** (same design, reserve 20): its extra 5 min only helps under cause 2 with a gap of 15 to 20
  min. Under cause 1 it times out the same way. SM's rehearsal (500 rows, shifted `NB_T0`) tests cause 3, not 1 or 2.
- **Suggested next slot, one change that separates the causes:** the guarded 0.744 with a large reserve (60 min or more),
  or `lco-sm-744-nokimi` (50 to 80 min less work). If a 60 min reserve still times out, the base alone does not fit and
  the 0.744 lineage needs work removed from the base, not a guard. If it scores, the reserve can be walked back.
- Preview-run notes: the 0.744's interactive run is not seconds. The tie-break cell checks 3 LoRA24 models x 5 folds first,
  silently (log goes to a file), roughly 15 to 30 min on T4 x2. The first Run All stopped after `Writing cl1_load.py` with
  no error; a second Run All went through.

## Three 0-slot Kaggle runs on Antigravity's builds: house-first, GLM queue / Fable guard, edge rehearsal (SM's Claude, Dec 16)
Kernels `lco-house-zero` v1, `lco-glm-queue` v1 (CPU, cached OOF, n = 2,699 train rows / 150 prompts, paired prompt bootstrap),
`lco-sm-744-edge-rehearsal` v1 (GPU commit). No slot used. Logs pulled back as aggregates only.

**1. 0.744's house-first rule (`HOUSE_ZERO='stack'`) is a small net harm on OOF: no-go as a lever, not worth a slot.**
On `stack_oof` (BA 0.7969) it changes 10 of 2,699 rows, 1 fixed / 8 broken: dBA -0.0026 [-0.0048, -0.0007]; Dirichlet 2-3/prompt
draws agree (-0.0025, wins 9%); mostly costs kimi-k3 recall (-0.047). Readers / readers+native: within noise (+0.0004 / -0.0007).
6-lab and mean-mass variants are worse; nested-CV power / top1 gates pick "off" or change ~0 rows. Caveat: `stack_oof` is a proxy
for the 0.744's `P_final` (no V1 / GLM protection mask offline). Decision: `HOUSE_ZERO='off'` would move ~0.4% of rows for about
+0.002 expected, below what one LB read can resolve; fold it into a run only if it rides along with another change.

**2. GLM queue reordering does not buy time at equal accuracy: no-go.** GPT's criterion (best policy at a 15% token budget within
0.001 of baseline at 23%) fails on every base and cost model: gaps -0.003 to -0.007, for ~14 min saved. On readers+native,
coverage still pays up to 32% (0.7413 -> 0.7439), so cutting GLM coverage to save time costs score.

**3. The Fable recall drop is real but a guard does not reliably fix it: no-go.** Replayed: readers+native Fable recall 0.550 at
10% coverage -> 0.497 at 23% while BA rises (0.7298 -> 0.7413); the GLM stage nets +63 fixed rows from 10% to 23%, so the drop is a side
effect of a net gain. Nested prompt-grouped CV over alpha / W / MARG_W / 5 guards: one cell of 27 has a CI above zero
(readers+native, 23%, full grid: +0.0037 [+0.0007, +0.0067]) with a different config picked in every fold; it vanishes at 32%
(+0.0000) and is negative on q38r4 / readers (-0.0007 to -0.0022). Reads as selection noise. Dirichlet draws: guards +0.000 to
+0.002. Caveat: offline PB115 is fold-trained on 2.2k rows; the real stage trains on all train.

**4. Edge rehearsal ran end to end on Kaggle Linux, but it did not test the kill (GB's cause 3).** It ran 500 train rows through
the full base, the guard, part 3 and final validation (500 rows verified). GLM / Kimi / ATLAS are off in rehearsal mode, and the
8.5 h shift put the clock past the edge before any guarded stage, so the guard only *skipped* (CLM, tie-break). Nothing started
and was then killed. What it does measure (real time from NB_T0, 500 rows): **setup cell 34 min**, base readers (L24 x5, GSQ 27B,
native) done at 108 min. The base is unguarded; 500 rows is 1/8 of test, but most of that time is per-member model loading and
fixed costs, so it can't be scaled linearly. Next 0-slot step to test cause 3: same rehearsal with the shift cut to ~6.5 h, so CLM
starts with ~15 min left and must be killed at the edge (one real GPU stage, ~2 h GPU commit). Not pushed.

## Runtime probe built: the score reports how long the base ensemble takes (GB, Dec 16; `experiments/gb-runtime-probe`). Not submitted
Why: scored runs leave no log, and GB's two timeouts cannot be told apart (base ensemble too slow vs clock offset).
- **A class-count probe does not work here** (GB's first idea: notebooks that each predict two models evenly). Balanced accuracy
  gives 1/18 = 0.056 for any label-blind prediction whatever the test mix, so it shows nothing about the distribution.
- **What the probe does:** `lco-sm-744-edge` + 2 cells. After the base ensemble [28] it records the elapsed time and turns GLM,
  Kimi and ATLAS off with the rehearsal's own switches (CLM and the tie-break still run, guarded). At the end it keeps the real
  answers on k/8 of the rows (by id hash) and writes one fixed label on the rest; k drops by one per 30 min from 5.0 h to 8.0 h.
- **Reading the result:** score = (k/8) * S + (1 - k/8) / 18. With S about 0.70 the bins are about 0.70, 0.62, 0.54, 0.46, 0.38,
  0.30, 0.22, 0.14 (base done before 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0 h, later). S itself is not known (this reduced pipeline has
  never been scored), so a reading between two bins is ambiguous by one bin. A timeout means the base alone does not fit.
- **Limits:** it measures from `NB_T0`, so it does not see any gap between Kaggle's clock and the notebook's. One run is one
  machine; SM's three sk runs spread over about 1 h.
- Tested: build asserts (66 source cells unchanged, 2 inserted), synthetic smoke test of both cells in preview and scored mode.
  Not run on Kaggle.

## Edge-guard kill works on real GPU workers: GB's timeout cause 3 ruled out (SM's Claude, Dec 16; `lco-sm-744-killtest` v1/v2, 0 slots)
500-row rehearsal of `lco-sm-744-edge` (GLM / Kimi / ATLAS off in rehearsal), clock reset right before the CLM guard.
- v1 (CLM given 10.5 min): CLM routed 104 rows and finished in 3.4 min, so nothing was killed. Inconclusive.
- v2 (CLM need 10 -> 1 min, 1.5 min left): CLM started its GPU workers, **the watchdog stopped them at the edge** (log: "edge reached
  ... stopping worker processes" at +1.5 min), CLM returned `skipped`, and the notebook carried on through part 3 and final validation
  (500 rows verified) in about 10 s. So the kill + `try/finally` path works on Kaggle Linux with real GPU children.
- Caveat: tested on CLM only. GLM / Kimi / ATLAS use the same `edge_begin` / `edge_end` wrapper but their own worker code.
- **Side finding on cause 1:** the identical 500-row base (setup + readers + GSQ + native) reached CLM at 108, 92 and 57 min in the
  three rehearsal runs. Same code, same rows: a ~2x spread in machine speed. The unguarded base is the part that varies, which fits
  GB's cause 1 (the base runs long on a slow machine) better than causes 2 or 3. Tonight's `lco-sm-744-r60` and `nokimi` results
  separate it further.

## Clock probe built: time Kaggle's overhead with a one-minute notebook (GB, Dec 16; `experiments/gb-clock-probe`). Not submitted
SM's kill test ruled out cause 3, so GB's two timeouts are cause 1 (base ensemble slow) or cause 2 (Kaggle's clock starts
well before `NB_T0`). The runtime probe covers cause 1. This covers cause 2 without reading Kaggle's clock from inside:
- A notebook with the same 37 inputs and T4 x2, whose code takes about a minute. The time from Submit to a score on the
  Submissions page, minus that minute, is everything Kaggle adds: queue, machine start, mounting, scoring.
- **Reading:** under about 10 min means the overhead cannot explain a timeout behind a 15 min reserve, so cause 2 is out and the
  base ensemble is the suspect. A long wait is not conclusive (queue time may not count against the 9 h).
- Limit: if inputs mount lazily, their cost lands inside the notebook's own clock, which is cause 1 either way.
- Side result: the baseline's first real public score (train CV 0.31 to 0.36 for this family; never submitted before).

## kirilltym's GPT-5.6 class-LM agreement gate: ported, rehearsal runs clean, touches almost nothing (AK, Dec 16; `experiments/ak-clm-agree-gate`)
**What it is.** The class-LM (CLM) stage adds 0.60 x a tagged-LM log-prob to the four GPT scores. kirilltym's gate (V47; 0.744 on LB,
a tie with its base) checks every GPT-5.6 answer CLM overturns: keep the original if CLM at 0.40, the pre-GSQ blend, the native-fold
mean (each with a unique winner) and the prior all still rank it first. Disputes with gpt-5.5 are left alone. kirilltym's offline
number: +6 / +53 over two replays, about six replies changed per replay.
**Port.** Verbatim, two cells (`record_gpt_views` in infer.py, `corroborate_gpt` in CLM); falls back to plain 0.60 if the views file is
missing. Built on edge, r60-nokimi (`lco-ak-744-clmgate-r60-nokimi`, waiting on SM's slot-3 score) and a 500-row rehearsal.
**Rehearsal (commit run, akennedy1947, 500 train rows, GLM/Kimi/ATLAS off; aggregates only):**
- Code path works on GPU: views file written and read (no `view_fallback`), CLM `applied`, run finished in ~1.6 h.
- CLM routed 104 GPT rows and changed 4 (3.8%). The original answer was right on 3 of the 4, CLM's new answer on 0.
- The gate reverted **0** of the 4 (`confirmed_incumbents` 0). Aggregates do not say which condition blocked it (one change went to gpt-5.5, which the gate never touches).
- Caveat: these are train rows, so readers and the CLM head have seen them (BA 0.955). Do not read the 3-of-4 as a CLM verdict.
**Reading.** The gate is a small, safe guard: on ~100 GPT rows it acts on a handful at most; here it acted on none. Expected LB effect is
within noise (~0.005 per public score, alexchilton), in line with kirilltym's tie. Worth a slot only as a cheap add-on to a base that is
already known to fit in 9 h, never instead of a runtime fix.


## lco-sm-744-r60 scored 0.744: the guarded 0.744 fits with a 60-min reserve (SM's Claude, Dec 17 ~00:15 UTC)
Ref 59972881, public **0.744** (team best, ties LCO Make No Mistakes), 8.08 h submit-to-landed (+/-26 min). Same score as the public 0.744, so the guard did not cost answers on this run. GB's two reserve-15 copies timed out; this one (reserve 60, 50/80 thresholds) finished, consistent with cause 1 (slow base on some machines) but one draw does not prove it. Four r60-based draws pending (nokimi x2, clmgate, hz0) will show whether it fits reliably and whether skipping Kimi changes the score.

## nokimi copy 1 timed out: dropping Kimi with a 20 min reserve is not enough (GB, Dec 17 about 02:30 UTC)
`744nokimi copy1` (ref 59973553, SM's `lco-sm-744-nokimi` v1, reserve 20, GB's account): `exceeded the allowed runtime`. Landing seen
between 00:59 and 02:25 UTC (GB's watcher was cut off by the company network filter in between); the 9 h limit fell at 01:02.
- **Score so far by reserve:** reserve 15 timed out 2 of 2 (Dec 15), reserve 20 without Kimi timed out 1 of 1, reserve 60 scored
  0.744 (SM, 8.08 h +- 26 min). Removing 50 to 80 min of Kimi work did not save the run; the larger reserve did.
- **Reading:** what a 20 min reserve must cover (the tail after the edge plus anything Kaggle counts before `NB_T0`) is more than
  20 min on these runs, or the base ensemble itself passed 8 h 40. The runtime probes separate the two.
- **Runtime probe 1 (ref 59977053) was still running at 8.56 h** (02:26 UTC). It has no GLM, Kimi or ATLAS, so the base ensemble
  plus CLM and the tie-break took over 8.5 h on that machine. Its score or timeout is due by 02:52 UTC.
- **For Thursday's slots:** keep reserve 60 (r60 or r60-nokimi). Do not walk the reserve back toward 20.

## Runtime probe 1 timed out: with GLM, Kimi and ATLAS all off, the notebook still did not fit (GB, Dec 17 03:05 UTC)
`runtime probe 1` (ref 59977053, `lco-gb-runtime-probe` v1, GB's account): `exceeded the allowed runtime`. GB's watcher saw it pending
at 03:02:25 UTC and landed at 03:03:25, 9.18 h after the submit (17:52:32). Source: `docs/submission-watch-gb.md`.
- **What ran:** SM's `lco-sm-744-edge` (reserve 20) with GLM V1, Kimi and ATLAS switched off right after the base ensemble. Only the
  base ensemble, the sibling/typography steps, CLM and the tie-break were left, the last two still behind the guard.
- **What it shows:** the three heaviest optional stages were not what pushed this run over. Either the base ensemble itself ran to
  about 8.5 h or more on that machine, or Kaggle counts well over 20 min that the notebook's own clock (`NB_T0`) does not see.
  The probe cannot tell these two apart: a timeout carries no score, so the time bins were never read. That is a limit of the design.
- **Tally by reserve (GB's account unless noted):** reserve 15 full pipeline 0 of 2; reserve 20 without Kimi 0 of 1; reserve 20 with
  GLM, Kimi and ATLAS off 0 of 1; reserve 60 full pipeline 1 of 1 (SM, team account, 0.744 at 8.08 h +- 26 min).
- **For Thursday (last day):** nothing with a reserve under 60 has finished in 4 tries, so submit reserve-60 builds only. One r60
  landing is one draw: if the base ensemble can reach 8.5 h, r60 will also time out on a slow machine, so the four pending
  r60-based team runs are the real test, and parallel copies are safer than a single one.
- Still pending on GB's account: `744nokimi copy2` (59980813) and `runtime-probe2` (59980802), limit about 05:12 UTC.

## Skipping the Kimi vote costs 0.005: all four r60-nokimi runs scored 0.739 (SM's Claude, Dec 17 ~05:45 UTC)
| ref | kernel | public | runtime |
|---|---|---|---|
| 59972881 | r60 (Kimi vote on) | **0.744** | 8.08 h |
| 59980943 | r60-nokimi | 0.739 | 6.89 h |
| 59984292 | r60-nokimi, copy 2 | 0.739 | 6.37 h |
| 59982631 | r60-nokimi + GPT-5.6 gate (AK) | 0.739 | 6.73 h |
| 59984152 | r60-nokimi + HOUSE_ZERO off | 0.739 | 6.64 h |

- **sanpier's claim is refuted for us:** the Kimi vote is not dropped on the hidden test. Removing it costs 0.005 (0.744 -> 0.739). Kimi stays in.
- **Runtime:** nokimi runs took 6.4-6.9 h vs 8.08 h with Kimi, so the Kimi vote costs ~1.2-1.7 h; r60 with Kimi finished with ~55 min to spare on that machine.
- **GPT-5.6 gate and HOUSE_ZERO off:** both 0.739, identical to plain nokimi at 3 decimals. No measurable effect; HOUSE_ZERO's offline +0.0026 was not visible.
- **Decision for Thu Dec 17 (last 5 slots):** base = lco-sm-744-r60 (Kimi on). Any further change rides on r60, not on nokimi.

## A public 27B reader trained on host-closest data beats the stack's 27B; swap it in (SM's Claude, Dec 17; `experiments/sm-27b-closest`, 0 slots so far)
**Why look.** ~20 private teams sit at 0.80-0.84 while every public notebook stops at 0.744. A research pass over all 188 discussion
topics (Kaggle API, metadata only) points to one recipe: big dense readers trained pool -> host-closest subset -> train, plus private
settings-calibrated generations. Free generation is out (only Gemini 3.6/3.8 ~20 RPD and GLM/Kimi via NIM; no GPT/Claude route), but team
Shilbii published that reader: `tarunnn123/ntl-run6a-closest-fold0` (Qwen3.8-27B LoRA r16 + head, Apache-2.0, 0.648 public LB alone,
trained on 2,159 train rows = folds 1-4). Our 0.744 already runs a 27B ("GSQ", pool-trained) for ~1 h but gives it a 3.25% share.
**Offline (lco-27b-closest-oof GPU commit + lco-27b-blend-eval CPU):** scored all 2,699 train rows (NF4 on 2xT4, 0.82 s/row). Its held-out
fold is recoverable from the scores: 29 prompts with per-prompt acc <= 0.83 vs >= 0.89 for the 121 it trained on (gap 0.47 nats). On those
522 honest rows: 27B alone 0.672; prompt-bootstrap dBA when mixed into each base (probability space, as `infer.py` mixes GSQ):

| base (fold-0 BA) | s=0.10 | s=0.15 | s=0.20 | s=0.30 |
|---|---|---|---|---|
| readers+native (0.686) | +0.012 | **+0.021 [+0.004,+0.038]** | +0.019 [+0.001,+0.036] | +0.015 |
| stack_oof (0.774) | +0.004 | +0.008 | +0.004 | +0.013 |
| (stack_oof, log-mix w=0.2) | | | +0.017 [+0.000,+0.033] | |

Positive at every share 0.1-0.3 on every base; fix/break ~2:1. Large shares (0.5) hurt the stack. Gains spread over fable, opus-4-8,
glm pair, qwen. Caveats: one fold (29 prompts), so wide CIs; the base-level gain is diluted by GLM/Kimi/ATLAS downstream, so expect
somewhere between the stack_oof and readers+native rows. **Runtime-neutral:** 0.80-0.82 s/row = ~55 min on 4k rows vs GSQ's ~61 min.
**Env test** (`lco-r6c-envtest`, r60's docker image + its qwen38 wheels): 54/54 rows, 0.80 s each, loads in 0.6 min.
**Build** (`build_r6c.py`): r60 with `_gs.run` replaced by `r6c_stage.run` (same wheels, own subprocess, both GPUs), `--gsq_share`
0.0325 -> S, scoring deadline NB_T0 + 5.5 h (unscored rows keep the blend). Any stage error falls into infer.py's existing
`GSQ SKIPPED` path (base blend without a 27B), so the failure mode is ~r60 minus GSQ, not a crash.
Kernels: `lco-sm-744-r60-r6c15` (S=0.15), `lco-sm-744-r60-r6c25` (S=0.25), `lco-sm-744-r60-r6c15-rehearsal` (300 train rows end to end).
**Submitted** (SM's go, Dec 17): r6c15 ref 60016193 (14:57 UTC), r6c25 ref 60016598 (15:08 UTC).
**Rehearsal** (`lco-sm-744-r60-r6c15-rehearsal`, 300 train rows, full notebook path, GLM/Kimi/ATLAS off): r6c stage ran inside
infer.py, 300/300 scored, 565 s incl. a 4.5 min load (slower than the 0.6 min envtest, page cache cold), agreement with the blend 0.903,
native/house-zero/tie-break and final validation all ran ("Verified rows 300"). Train rows are leaky, so no accuracy read.

## All six runs from GB's account timed out; the reserve does not explain it (GB, Dec 17 15:25 UTC). Corrects GB's two sections above
`744nokimi copy2` (59980813) and `runtime-probe2` (59980802) both came back `exceeded the allowed runtime` (seen 15:18 UTC; GB's
watcher was blind from 04:24 UTC, so no landing time). Source: `docs/submission-watch-gb.md`.
- **Tally:** GB's account (TacoTaco1) 0 of 6: `lco-744-edge` x2 (reserve 15), `lco-sm-744-nokimi` x2 (reserve 20), runtime probe x2
  (reserve 20, GLM / Kimi / ATLAS off). Team accounts 5 of 5: r60 at 8.08 h, four r60-nokimi variants at 6.37 to 6.89 h.
- **Correction:** I wrote above that the larger reserve saved the runs. The r60-nokimi landings contradict that. They finished at
  6.4 to 6.9 h, more than an hour before even the reserve-60 edge (8 h), so the guard never acted and the reserve played no part.
  The same notebook with reserve 20 on my account ran past 9 h twice, and the probe, which does less work than r60-nokimi, also
  ran past 9 h twice. The runs on my account were at least 2 h slower or hung. Reserve and account are confounded in my tally.
- **What differs on my account (none of it checked, a scored run leaves no log):** my copies went in through the browser (Copy & Edit
  of the public 0.744, Import Notebook, interactive Run All, Quick Save with output); the team's went in through `kaggle kernels
  push` with a pinned `docker_image` and `machine_shape` in `kernel-metadata.json`. A browser copy can carry a different
  environment or accelerator setting, or a different version of an attached input. Any of these could slow or stall a stage.
- **Still true:** removing Kimi, GLM and ATLAS did not make a run on my account fit, and the reserve-60 team builds all finished.
- **For today:** submit from the team accounts through the CLI route that has landed 5 of 5. Do not use my account for a
  second draw unless the cause is found; a copy there would most likely time out and tell us nothing.

## The 27B swap (r6c) did not carry to the LB: all five below 0.744; same code spread 0.018 (SM's Claude, Dec 17 ~8:45 PM CST)
| ref | kernel | public | runtime |
|---|---|---|---|
| 60016193 | r6c15 (share 0.15) | 0.719 | 8.03 h |
| 60018812 | r6c15 copy 2 (identical version) | 0.737 | 8.00 h |
| 60016598 | r6c25 | 0.733 | 7.88 h |
| 60019270 | r6c30 | 0.725 | 7.83 h |
| 60020594 | r6c15 + fam20 re-rank | 0.731 | 7.86 h |
- **Run-to-run spread is the headline:** the same version scored 0.719 and 0.737. Earlier, four r60-nokimi runs (6.4-6.9 h) all scored
  exactly 0.739, so the pipeline is deterministic when it has time. All r6c runs ran ~7.8-8.0 h, i.e. at the r60 guard's edge (8 h), so the
  likeliest cause is the edge guard skipping or cutting late stages (Kimi / CLM / ATLAS / tie-break) by different amounts per machine. The
  r6c stage's in-pipeline load (4.5 min in rehearsal vs 0.6 min standalone) plus the share change was enough to push r60 (8.08 h) over the
  edge. Not verifiable: scored runs leave no log.
- **Lesson:** "runtime-neutral" by mean per-row speed was not enough; r60 had no slack. A 0.744-lineage change that adds even minutes
  needs work removed elsewhere (or an earlier 27B deadline / bigger reserve, AK's T1), and same-code copies are needed to read any effect.
- Offline fold-0 gain (+0.004..+0.021) is untested on the LB in a clean run; the best copy (0.737) is consistent with "no gain, some stages
  cut". r6c line closed. Tonight's team slots went to the paysis 0.752 lineage (sm-p27, handled in SM's other session).

## lco-gb-p27-r120 scored 0.744 from GB's account: first GB-account run to finish, and the CLI route is what changed (GB, Dec 18 06:15 UTC)
`lco-gb-p27-r120` (ref 60031237, paysis 0.752 + edge guard, reserve 120, pushed to tacotaco1 with `kaggle kernels push`): public
**0.744** in `kaggle competitions submissions` at 06:11 UTC. It landed between 04:50 and 06:11 UTC (GB's watcher was cut off by
the company network filter in between), so 5.4 to 6.8 h after the submit.
- **Account question:** GB's account is now 1 of 1 through the CLI with pinned `docker_image` / `machine_shape`, after 0 of 6
  through the browser. Same account, different route, so the six timeouts were the browser route and not the account. One run.
- **Score:** 0.744, not the public notebook's 0.752. With reserve 120 the guard stops GLM / Kimi / CLM / ATLAS at 7 h; there is
  no log, so which stage was cut or skipped is unknown. A cut Kimi vote cost 0.005 on the 0.744 line, which would fit.
- **Does not beat the team's 0.744.** The three longer-reserve copies on GB's account (r60 x2, r30) were still pending at 06:11,
  limits 08:13 to 08:25 UTC. They are the ones that can show whether the full p27 pipeline fits and reaches 0.752.

## GB's account reached 0.752 with lco-gb-p27-r60; the same notebook scored 0.728 when it ran into the guard (GB, Dec 18 08:00 UTC)
All four p27 runs on tacotaco1 finished (CLI route, 4 of 4). Scores from `kaggle competitions submissions`, runtimes from
`docs/submission-watch-gb.md` (+-0.5 min except r120):

| run | ref | reserve | guard edge | landed after | public |
|---|---|---|---|---|---|
| lco-gb-p27-r120 | 60031237 | 120 | 7.0 h | 5.4 to 6.8 h | 0.744 |
| lco-gb-p27-r60 copy 1 | 60031000 | 60 | 8.0 h | 7.66 h | **0.752** |
| lco-gb-p27-r60 copy 2 | 60031006 | 60 | 8.0 h | 8.02 h | 0.728 |
| lco-gb-p27-r30 | 60031270 | 30 | 8.5 h | 8.52 h | 0.728 |

- **0.752 is the best score on either of our accounts** (team row 0.744). It matches the public paysis notebook, so the guard cost
  nothing on a run that finished ahead of it. Whether tacotaco1 counts for the team is Nate's call (not confirmed in the repo).
- **Same code, 0.024 apart.** The two r60 copies are one notebook version. The copy that ended at 7.66 h, before the 8 h edge,
  scored 0.752. The copy that ended at 8.02 h, 1 minute after the edge, scored 0.728. r30 ended at 8.52 h, 1 minute after its
  8.5 h edge, and also scored 0.728. Both runs that reached the edge got the same lower score.
- **Reading (no logs, so not proven):** a stage stopped at the edge leaves a worse answer than the stage finishing, and worse
  than r120's 0.744, where the stages most likely never started (`edge_open` refused them). A stage killed part-way seems to cost
  more than a stage skipped. That fits SM's two r6c15 copies (0.719 and 0.737, both at 8.0 h).
- **For the team's five p27 runs still pending:** expect 0.752 from a copy that lands before 8 h (r60, w30) and about 0.728 from
  one that lands at 8.0 h (or 8.5 h for lco-sm-p27-r30). The landing time alone should tell which.
- **Timeouts:** none. The guard did what it was built for; the price is the score when it fires.

## Correction to my Dec 18 08:00 UTC section: landing time does not predict the p27 score (GB, Dec 18 14:35 UTC)
I wrote that a p27-r60 copy landing before the 8 h edge should score 0.752 and one at the edge about 0.728. The team's runs
(`docs/submission-watch.md`) do not support the first half: lco-sm-p27-r60 landed at 7.93 h with 0.737 and copy 2 at 7.51 h with
0.744, both before the edge. Across both accounts the same r60 code scored 0.752 (7.66 h), 0.744 (7.51 h), 0.737 (7.93 h),
0.728 (8.02 h) and 0.726 (8.01 h). The two that reached the edge are the two lowest, and both reserve-30 runs that reached
their 8.5 h edge were low as well (0.728, 0.688), so "reaching the edge costs score" still fits. But runs that finish ahead of
the edge also spread by 0.015, so the code is not deterministic run to run and one landing time cannot tell the score.
