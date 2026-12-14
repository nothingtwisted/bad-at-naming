# Name That LLM findings log

Last updated 14 December 2026 · Run 1: starter baseline · Aggregated results only, no competition text

**0.3145** Baseline balanced accuracy, grouped 5-fold CV (±0.015 across folds)

**0.056** Chance level with 18 equal classes

**0.529** Same predictions scored at lab level (6 labs)

**8 of 10** Top confusions that stay inside one lab

## What the baseline tells us

1. **The baseline gets the lab right about half the time, and the version wrong often even then.** Scored on six labs instead of 18 models, the same predictions reach 0.529. So both problems are real: picking the lab, and picking the version within it. Eight of the ten largest single confusions are between siblings; `gemini-3.8-flash` is called one of its two Flash siblings 55% of the time and is right only 27% of the time. The lab score weights the single-model labs (Moonshot AI and Qwen, both at 0.267) as heavily as the five-model labs, which pulls it down.
2. **`claude-fable-5` is the hardest class, at 9.4% recall. It is lost first to other Claude models, then to GLM.** 45% of its passages go to its four Anthropic siblings and 21% to the two GLM models. GLM is its largest destination outside its own lab, which supports the idea in our plan, but separating it from Claude siblings is the bigger half of the problem. The link runs both ways: 23% of `glm-5.3` passages are labelled `claude-opus-5`.
3. **The baseline uses the labels very unevenly.** Every model is the true answer about 150 times, but `claude-opus-5` is predicted 253 times and `gpt-5.6-luna` 220 times, while `claude-fable-5` is predicted only 82 times. The 60% recall of `claude-opus-5` comes with 36% precision: it is over-predicted more than it is easy. This bears directly on our planned experiment of switching off the step that forces equal predicted counts.
4. **The training set is a complete grid.** 150 prompts times 18 models is 2,700 and we have 2,699 rows: every model answered every prompt, with one `claude-fable-5` passage missing. Classes are balanced, and models can be compared on identical prompts, which removes topic as an explanation for any difference.

## Recall per model, worst first

Share of each model's passages that the baseline attributes correctly, out of fold. Balanced accuracy is the mean of these 18 numbers.

Recall Chance, 0.056

claude-fable-5Anthropic

0.094

glm-5.3ZAI

0.147

gpt-5.6-solOpenAI

0.147

glm-5.3-flashZAI

0.153

gemini-3.8-flashGoogle

0.267

claude-opus-4-8Anthropic

0.267

gpt-5.5OpenAI

0.267

kimi-k3Moonshot AI

0.267

qwen3.8-maxQwen

0.267

gpt-5.6-terraOpenAI

0.280

gpt-5.6-lunaOpenAI

0.287

claude-sonnet-5Anthropic

0.300

claude-opus-4-6Anthropic

0.373

gemini-3.7-flashGoogle

0.387

gemini-3.6-flashGoogle

0.433

gpt-6-astraOpenAI

0.447

claude-opus-5Anthropic

0.600

gemini-3.1-pro-previewGoogle

0.680

*0.0* *0.2* *0.4* *0.6* *0.8*

## Ten largest confusions

Share of the true model's passages that were given the wrong label shown.

| True model | Predicted as | Share | Type |
| --- | --- | --- | --- |
| `gemini-3.8-flash` | `gemini-3.7-flash` | 0.347 | Same lab |
| `gemini-3.7-flash` | `gemini-3.8-flash` | 0.273 | Same lab |
| `gpt-5.6-sol` | `gpt-5.6-luna` | 0.267 | Same lab |
| `gemini-3.6-flash` | `gemini-3.7-flash` | 0.247 | Same lab |
| `glm-5.3` | `claude-opus-5` | 0.227 | Cross lab |
| `gemini-3.7-flash` | `gemini-3.6-flash` | 0.227 | Same lab |
| `gemini-3.8-flash` | `gemini-3.6-flash` | 0.200 | Same lab |
| `glm-5.3-flash` | `glm-5.3` | 0.187 | Same lab |
| `gpt-5.6-terra` | `gpt-5.6-luna` | 0.187 | Same lab |
| `kimi-k3` | `gpt-5.5` | 0.180 | Cross lab |

## Where `claude-fable-5` passages go

Share of its 149 passages by the label the baseline gave them.

| Predicted as | Share | Detail |
| --- | --- | --- |
| Another Anthropic model | 0.450 | `claude-opus-5` 0.168, `claude-sonnet-5` 0.121, `claude-opus-4-8` 0.107, `claude-opus-4-6` 0.054 |
| Models from the other four labs | 0.248 | Largest are `gpt-5.6-luna` 0.047 and `kimi-k3` 0.040 |
| A GLM model | 0.208 | `glm-5.3-flash` 0.121, `glm-5.3` 0.087 |
| Correct | 0.094 |  |

## Labels the baseline over-uses and under-uses

How often each label is predicted. An even spread would be about 150 each.

| Model | Times predicted | Recall | Precision |
| --- | --- | --- | --- |
| `claude-opus-5` | 253 | 0.600 | 0.356 |
| `gpt-5.6-luna` | 220 | 0.287 | 0.195 |
| `gemini-3.7-flash` | 188 | 0.387 | 0.309 |
| `glm-5.3-flash` | 109 | 0.153 | 0.211 |
| `gpt-5.6-sol` | 92 | 0.147 | 0.239 |
| `claude-fable-5` | 82 | 0.094 | 0.171 |

Three most and three least predicted of the 18. `gemini-3.1-pro-preview` is the one model that is both well recalled (0.680) and precise (0.650).

## How this was measured

- Model: word TF-IDF (1 to 2 words) plus character TF-IDF (3 to 5 characters) into a logistic regression. No external data or pretrained models.
- Validation: 5 folds grouped by `prompt_id`, so every validation prompt is unseen, as in the hidden test set.
- All figures are out-of-fold predictions on the 2,699 training passages. The pooled out-of-fold score equals the fold mean, 0.3145.
- Each class has about 150 passages, so one recall figure carries roughly ±0.07 of sampling noise. Differences between neighbouring bars are not meaningful.

## Next checks

- Test the equal-counts step offline on these predictions: does forcing an even spread of labels raise balanced accuracy, and does the gain survive when the test mix of models is uneven?
- Repeat every table on this page for the stacked models, to see which patterns are the weak baseline's and which belong to the task.
- Look for features that separate `claude-fable-5` from its Claude siblings first, GLM second.

## Experiment log

| Run | Date | What we tried | Hypothesis | CV score | Leaderboard | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 14 Dec | Starter TF-IDF and logistic regression, plus out-of-fold diagnostics | Pipeline runs end to end and lands near 0.30 to 0.37 | 0.3145 | Not submitted yet | Confirmed offline |