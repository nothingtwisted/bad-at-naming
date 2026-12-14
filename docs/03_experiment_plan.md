# Experiment plan (ranked)

All ideas are hypotheses. None is tested. Rule for adoption: gain of at least +0.005 on the
test-like offline harness (E0) with a prompt-level bootstrap interval above zero, then one
submission to confirm. Because only the public leaderboard counts for us, a confirmed public gain
is enough; we do not need to protect a private score.

## E0. Offline harness (do first; everything else depends on it)
- Get per-member out-of-fold predictions for the 2,699 train rows from the fork: either public
  out-of-fold files (check the Rajhans write-up and the fold adapters `*_f0-4` in the fork inputs)
  or one Kaggle GPU run of the fork's readers over train with the matching folds. Save as a private
  Kaggle dataset. The harness itself runs as a Kaggle CPU notebook (data stays on Kaggle).
- Folds: whole prompts held out. "Test-like" scoring: cut each held-out prompt to 2-3 random
  answers with unequal class counts, repeat over many draws.
- Report: balanced accuracy, 18x18 confusion, lab accuracy, within-lab accuracy, recall by length
  bucket (<60, 60-160, >160 words).
- Go/no-go: harness reproduces the fork's blend within about 0.03-0.045 of its public score (the
  gap others report). If we cannot get out-of-fold predictions by Tuesday noon, fall back to
  one-knob submissions.

## E1. Test-time adaptation (pseudo-label head)
- Idea: the pool data differs from the host's generation settings; the hidden test rows are the
  only host-style text on new prompts. After the first pass, take high-confidence predictions as
  pseudo-labels, fit a light head (logistic regression) on embeddings the stack already computed for
  test rows plus train rows, blend back in log-odds.
- First check discussion 751544 for the host's answer on using test predictions.
- Offline: simulate with held-out prompts as "test". Sweep confidence threshold and blend weight.
- Cost: minutes of runtime. Risk: confirmation of existing errors on sibling pairs; measure
  per-class recall, not just the mean.

## E2. Decision rule and calibration
- Claim: for balanced accuracy the best prediction is the class with the highest calibrated
  class-conditional likelihood, independent of the test class mix. Sinkhorn toward equal predicted
  counts is wrong if the test mix is uneven (the host says it is).
- Offline: per-member temperature scaling, per-length-bucket temperature, Sinkhorn off vs on vs
  targeted at the mix estimated by EM (Saerens) on the blend.
- Slot 2 and 3 today are the first live read on this.

## E3. Sampling-tail features for the GLM stage (fable vs GLM)
- Idea: text a model sampled itself rarely contains tokens from its own low-probability tail.
  Text from another model that GLM merely finds plausible should show occasional tail tokens.
- First read the PB115 `spec.json` (dataset `lumibee/ntl-prefixb-full-115`) to see whether minimum
  token probability, count of tokens below a probability or rank threshold, and rank histograms are
  already there. If they are, drop this.
- Needs per-token log-probs from the GLM stage on train rows. Caveat: the GGUF is heavily quantised
  (IQ3_XXS), so tails are noisy.
- Target: fable recall up from about 0.49 without lowering GLM recall.

## E4. Generative classifier member
- One small causal LM (e.g. SmolLM2 or Qwen3 small) fine-tuned on deduplicated, cleaned Open Pool
  with a label token prefix; classify by per-label likelihood. One team's 135M per-label LoRA
  version scored 0.458 alone in grouped CV, above all their surface features.
- Value is error diversity against the discriminative readers. Train on Kaggle GPU (budget 4-6 h).
- Go/no-go: member alone at least 0.50 offline and blend gain at least +0.005.

## E5. Use every slot
- Fill unused slots with near-equivalent variants of the best notebook; the leaderboard keeps the
  best score and run-to-run noise is 0.001-0.003 or more. Each variant must still carry a logged change.

## Open problem
Gemini 3.7 vs 3.8 and GPT-5.6 luna/sol/terra are the largest loss and have no open weights. No
strong idea yet. If time allows: within-prompt-group relative features (length, specificity) for
same-lab rows.

## For the Friday recap (collect as we go, in `docs/findings.md`)
- Our own confusion matrix and which pairs are hardest, with a reason for each.
- Each experiment: hypothesis, offline result, leaderboard result, including the failures.
- What we would try next.
