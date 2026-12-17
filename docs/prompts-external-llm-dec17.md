# Prompts for Gemini and GPT (SM, Dec 17)

Paste one per tool. Each is self-contained. Ask each to cite sources and separate fact from inference.

## 1. Gemini (Deep Research, Google Search, long context): what do the 0.80+ teams do?

```
You are helping a team in the Kaggle code competition "Name That LLM" (kaggle.com/competitions/name-that-llm).
Today is Thu Dec 17 2026; last submissions close 11:59 PM CST tonight, so only answers usable today matter.

Task: 18-class attribution of 40-250-word single-paragraph passages to the LLM that wrote them
(claude-fable-5, claude-opus-4-6/4-8/5, claude-sonnet-5, gemini-3.1-pro-preview, gemini-3.6/3.7/3.8-flash,
glm-5.3, glm-5.3-flash, gpt-5.5, gpt-5.6-luna/sol/terra, gpt-6-astra, kimi-k3, qwen3.8-max). Train 2,699 rows,
150 prompts, about one answer per model per prompt. Test about 4k rows on unseen prompts, 1-3 answers per prompt,
unequal class mix. Metric balanced accuracy. Scoring notebook: internet off, 9 h, 2x T4.

Every public notebook tops out at 0.744. It is a big stack: LoRA classifier readers (Qwen3 4/8/14B, Llama 8B) trained on a
community "Open Pool" of ~200k generations, a Gaussian class+prompt two-way head on their hidden layers fitted on train,
DeBERTa-v3-large, Qwen3-Embedding-8B experts, a Qwen3.8-27B reader, GLM-5.3 and Kimi-K3 likelihood stages, a class-tagged LM for
GPT siblings, sibling odds, typography rules, an exact distinct-author posterior inside inferred prompt groups, Sinkhorn balancing.
Yet about 20 teams score 0.80-0.842 on the public LB (UC Berkeley, NguyenThanhNhan, "My Name Is... Gemini 3.7?", 刘子小分队, YK,
SherLLM Holmes, Xiaoh, Ngo Dinh Luan, minhtu.mt.mt, Ser Nicshant, Harveen Singh Chadha, da-ob, Marisyn, Team Green Button,
Santos x Cantone, Takoi, Artalmaz31, David Austin).

1. Search everything public (Kaggle discussions and comments, those users' Kaggle profiles, datasets, models and notebooks
   including old versions; GitHub; X, LinkedIn, Zhihu, Viblo, Bilibili, Medium) for what those teams do differently. Quote exactly
   and link. Look for: training-data generation (which models, which system prompt, which length instruction, how many rows),
   base models and fine-tuning recipes, single-model scores, test-time tricks, prompt-group use, host statements on how the
   data was generated.
2. List public Kaggle datasets uploaded Dec 10-17 with labelled generations for these model names (owner, rows, which labels).
3. Your read: given that public stacks are stuck at 0.744 and many private teams are at 0.80+, what single missing ingredient
   explains most of the gap? Rank 3 hypotheses with the evidence for each.
Separate facts you read from your inferences. Say plainly what you could not open.
```

## 2. GPT (reasoning + code review): fastest credible +0.01 in 14 hours

```
I need a sharp second opinion, not a survey. Kaggle "Name That LLM": 18-class LLM attribution of 40-250-word passages
(5 Claude, 4 Gemini, GLM-5.3 + Flash, 5 GPT, Kimi-K3, Qwen3.8-max). Train 2,699 host-generated rows on 150 prompts (18 answers per
prompt). Test ~4k rows on unseen prompts, 1-3 answers per prompt, unequal mix; metric balanced accuracy; public LB ~1,600 rows.
Scoring notebook: internet off, 9 h limit, 2x T4. Today is the last day: ~14 hours of engineering, then ~10 submissions,
each taking ~8 h to score.

Our best is 0.744: the top public stack, which already uses ~8 of the 9 hours. Readers are LoRA classifiers trained on ~200k
community generations whose style differs from the host's. On top: a Gaussian two-way (class + prompt) head over reader hidden
layers fitted on train (train prompts have 18 answers, so the prompt effect is removed exactly; test prompts have 1-3, so it is
not); GLM/Kimi likelihood stages; sibling rules; Sinkhorn. Offline, the stack scores 0.797 out-of-fold on train vs 0.744 on LB.
~20 private teams score 0.80-0.84.

Already tried, no gain: Sinkhorn weight changes; hard distinct-label assignment in prompt groups; cousin-model likelihoods
(Gemma for Gemini, gpt-oss for GPT); train-fitted stacking on the full stack; temperature/bias calibration; stylometry; small
~0.5-accuracy different-family members; pool-trained Gemini 3.7/3.8 specialists; more GLM coverage; dropping the Kimi vote (-0.005).

Questions:
1. The train-vs-test prompt-group mismatch (18 vs 1-3 answers per prompt) looks like the main reason offline 0.797 becomes 0.744.
   Propose concrete ways to estimate and remove the prompt/content component for a single test passage without siblings (e.g.
   learn content directions from a content-only encoder, regress the prompt mean from pool prompts with many answers, project
   out top topic directions). Give the math and how to validate it with prompt-grouped CV where held-out prompts keep 1-3 answers.
2. Transductive options over the 4k unlabelled test rows that respect balanced accuracy (label propagation on reader
   embeddings, EM on class-conditional Gaussians with test data, self-training with per-class quotas). Which would you trust,
   and what offline simulation would convince you before spending one of the last 10 submissions?
3. If you could add one new component that runs in under 15 minutes on 2x T4, what would it be and why?
4. What is the best use of ~10 final submissions when same-code reruns vary by about +/-0.002-0.005?
Be concrete: equations, pseudo-code, expected effect size and the main way each idea fails.
```

## 3. Gemini, long-context code audit (attach `forks/0-744-.../*.py.txt`, ~11k lines)

```
Attached is the full source of the best public notebook (0.744) for Kaggle "Name That LLM". Train prompts have 18 answers each;
test prompts have only 1-3. Find every place where the code's behaviour depends on prompt-group size or on inferred test groups
(two-way Gaussian prompt effect, group centring "twin", exact distinct-author posterior n_exact, Sinkhorn target mix,
em_marginals, group_sim). For each, say what it does on a test group of size 1, 2 and 3, whether the train-time fit assumed
size 18, and the smallest code change that would make train fitting match the test regime (e.g. fit the head on train subsampled
to 1-3 answers per prompt). Rank by expected effect on balanced accuracy and cite line numbers.
```
