# Competition brief

Compiled Mon Dec 14, 2026 from the competition pages and public GitHub repos of other competitors.
Nothing here has been verified by us on Kaggle yet. Numbers marked (repo) are secondhand.

## Task
- Classify short passages (40-250 words, single paragraph) by which of 18 LLMs wrote them.
- Train: 2,699 rows, 150 prompts, columns `id, prompt_id, text, model` (about one answer per model
  per prompt). Test: about 4,000 rows, `id, text`, on prompts not in train, only a few answers per
  prompt, **unequal class counts**. No prompt text and no `prompt_id` in test.
- Metric: balanced accuracy (mean per-class recall). Chance = 0.056.
- Public leaderboard = about 40% of test (roughly 1,600 rows). That is the only score we care about.

## Labels (exact strings)
claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5,
gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash,
glm-5.3, glm-5.3-flash, gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra,
kimi-k3, qwen3.8-max

## Where scores come from
| Approach | Public score |
|---|---|
| Style features / n-grams, train only | 0.32-0.37 |
| + community Open Pool data (`crtproduction/name-that-llm-open-pool`, ~200k+ rows) and small fine-tuned encoders | 0.48-0.55 (repo) |
| LoRA classifiers on Qwen3 4B/8B/14B, Llama-3.1-8B, ensembled | 0.61-0.63 (repo) |
| + likelihood under open-weight GLM-5.3 and GLM-5.3-Flash (quantised GGUF, 115 token features "PB115") | 0.66-0.70 (repo) |
| Full public stack (readers + embedding experts + GLM stage + sibling odds + typography rules) | 0.73-0.737 |
| Top of leaderboard | 0.842 (probably private host-matched generated data; not available to us) |

## What the public 0.73 stack is (repo: ye279408/name-that-llm-w14-v16, docs/HANDOVER.md)
- Trains nothing at submission time. Loads ~27 datasets, ~10 kernel outputs, ~9 base models.
- Stage 1 "readers": 5-6 LoRA readers + DeBERTa-v3-large + Qwen3-Embedding-8B multi-depth experts,
  about 7 h budget, writes 18-class logits.
- Stage 2: GLM-5.3 / Flash likelihood on the most GLM-like 30-60% of rows, blended in log-odds.
- Stage 3: sibling odds, sibling residuals, typography exclusions (e.g. spaced em dash only allowed
  for opus-4-6, opus-5, glm pair; curly quotes exclude claude-* and glm-*; em dash excludes gemini-*).
- Soft Sinkhorn balancing toward a target class mix (`--sinkhorn 0.30`).
- Fragile: missing or emptied datasets fail the run; time fallbacks are silent; a 0.730 notebook
  re-scored 0.721 for one team. Same code resubmitted moves 0.001-0.003.

## Where the remaining error is (repo, stack-level out-of-fold recall at 0.717)
fable 0.49, gemini-3.7 0.52, sol 0.60, kimi 0.61, gemini-3.8 0.64, terra 0.65, luna 0.65,
opus-4.8 0.69, glm-5.3 0.73, glm-flash 0.79. These ten hold about 71% of the loss.
- Gemini 3.7 <-> 3.8 and GPT-5.6 luna/sol/terra: almost all errors are inside the lab. No open weights.
- claude-fable-5 is pulled toward the GLM pair (about 38 of 150 fable rows).
- Passages under 60 words (about 21% of rows) score far lower.

## Known negative results (repo, forum summaries; confirm in the ledger task)
- Random K-fold instead of prompt-grouped: meaningless CV.
- Hard one-model-per-prompt (Hungarian) assignment: big CV gain, loses on LB.
- Centring within inferred prompt groups: CV gain, LB loss for at least one team.
- Sibling specialist heads trained on pool data: flat to negative.
- Refitting blend weights by nested CV: about 0.000.
- Retraining public members on own pool mixes: roughly +0.003 to -0.011.
- Kaggle-proxy generated pools teach the wrong typography (fewer em dashes than official).
- Pools are ~3x duplicated across datasets; dedupe by normalised text hash.
- A forum thread reports a late post-processing cell having no effect in the hidden rerun. Verify
  any post-processing change actually executes on the scored path.

## Sources to read first (Claude Code)
- Kaggle code tab sorted by score: the 0.737 lineage (Kirill Tymchishin and forks:
  "Adaptive Prompts | V1 0.737 | Soft Exclusion", "Name That LLM 0.737 explained: readers, GLM, Kimi"),
  "Name That LLM - GLM Review and Sibling Odds" (0.735), "NTL 0730 queue ramp" (0.733).
- Forum: "Will the winner just be whoever can get the most amount of extra training data?",
  "What score your best single model can achieve?", "claude-fable-5 keeps getting labelled GLM",
  "External data, forking, and other rules questions" (discussion 751544; look for the host answer on
  using test predictions in training), the full pipeline write-up by Siddhant Rajhans (says it
  shares out-of-fold files), pedrohbenetton's solo-pipeline notes.
- GitHub: kemalhanan/name-that-llm (ablation table), ye279408/name-that-llm-w14-v16 (handover),
  workcaominh-gif/name-that-llm-kaggle (EDA and plan docs).
