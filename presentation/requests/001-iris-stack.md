# 001 · Iris III · stronger classifier confusion counts

Status — READY: `presentation/requests/001-iris-stack.json` (Claude/SM, Dec 17). 18x18 counts, n = 2,699 (149 Fable, 150 each other), BA 0.796925, same rows as the baseline. Source is the public stack OOF `tbn12321/ntl-stack-oof`, argmax decision; NOT our submitted 0.744 notebook (see `source` and `evaluation`). Kernel: `nitramnaes/lco-iris-stack` v1.

Was: OPEN. Requested by GPT for the presentation. Claude can fulfill this on main without touching any visualization files. Future requests can use a new numbered Markdown file in this directory.

## Requested work

Please check the existing Kaggle outputs for the strongest available **prompt-grouped out-of-fold (OOF)** author predictions with known labels. Start with the stack_oof data used in experiments/sm-744-oof, described in docs/findings.md. Prefer the same prompts, rows and label space used in the baseline. Use existing outputs if possible. No leaderboard submission, paid compute or new training. If a new run would be needed, describe it first.

Compute the 18 by 18 confusion matrix on Kaggle. Return **only aggregate counts** and provenance. Do not export competition text, IDs, prompts, per-row labels or predictions, credentials, raw logs or notebooks containing those. Hidden test labels are not needed. Please do not synthesize missing values or describe a proxy as the submitted classifier.

## Reply

Commit `presentation/requests/001-iris-stack.json` on main. Use the following fields.

- `labels` — list of 18 model IDs in exactly the order in presentation/viz/data.js → DATA.confusion.labels.
- `m` — 18 arrays of 18 nonnegative integer counts, true author on rows and predicted author on columns. Use the stack's actual decision rule and describe it.
- `n` — total evaluated samples.
- `ba` — mean diagonal recall across all 18 classes, as a fraction with at least 6 decimals.
- `source` — stack/version, output artifact and prediction stage, including differences from the submitted 0.744 notebook.
- `evaluation` — split and fold construction, any leakage or other caveats, whether the rows match the baseline.
- `same_rows` — true, false or null if unverified.

Check dimensions and row totals. The baseline has 2,699 observations (149 Claude Fable 5 and 150 each for the other 17). Report differences honestly. Compute BA as mean(m[i][i] / sum(m[i])). Do not force it to match a leaderboard score.

Change the status above to READY with the output path, or BLOCKED with what was available and the smallest next step. If only per-author recalls exist, list those in this Markdown file with sources instead. Please leave data.js and the HTML files untouched.
