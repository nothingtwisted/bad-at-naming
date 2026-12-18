# Discussion and public-notebook watch

Monitors https://www.kaggle.com/competitions/name-that-llm/discussion and the Code tab
(https://www.kaggle.com/competitions/name-that-llm/code?sortBy=scoreDescending) for new posts and
notebooks that could help, especially notebooks scoring above what we use.
Index of what has been reviewed, with the rule for new vs already seen: `docs/review-index.md`.
Earlier scan: docs/findings.md, "## Discussion scan (SM via a browser Claude session, Dec 14)".
Our reference points: team best public 0.738 (lco-fa-margin30, docs/ledger.md); guarded public-0.744
fork lco-sm-744-edge built, not yet submitted (docs/ledger.md).

> **How this log is kept (added Wed Dec 16 2026, per Star):** the hourly discussion / public-notebook
> check and the hourly leaderboard check are routines run by Tada (Star's assistant) outside this repo.
> They run hourly on weekdays, 9 AM-5 PM CT, until the hackathon freeze on Fri Dec 18 2026 at
> 10:00 AM CT. They are not GitHub Actions and nothing in this repo schedules them. Updates are
> appended here, in docs/review-index.md and in docs/lco-leaderboard.md, and pushed to main.
> **Method change (Wed Dec 16 2026, ~4:30 PM CT, per Star):** both checks now read Kaggle through the
> Kaggle CLI/API (see docs/kaggle-cli.md). Discussions: threads and new replies are found via
> `competition_list_topics` (`lastCommentPostDate`) and read via the API. Notebooks: `kernels list` /
> `kernels pull`; the browser/web page is used only for a notebook's public score and version number,
> which the API does not return. The leaderboard check downloads the full CSV and also tracks our
> team's submission status.

"Read" = the post or page text was opened. "Snippet only" = seen only as a title, a listing score, or
a search-result summary; not verified.

## Initial review, Wed Dec 16 2026, ~7:50 AM CT (rechecked ~7:51 AM CT)

### Public notebook ceiling
- **No public notebook scores above 0.744.** Code tab sorted by score: top entries all 0.744, next
  tier 0.743. Many 0.744 entries are forks or re-titled copies. (Listing read; notebooks not opened.)
- Notebook titles are not scores: several 0.744 listings carry older numbers in the title, e.g.
  "🏆 0.734 | GLM Ramp + Class-Tagged GPT Sibling LM" and "0.730+ | Residual Sibling Gating + PB115
  Hybrid" both list 0.744.

### New since the Dec 14 scan
| item | when | status | why it matters |
|---|---|---|---|
| sanpier, "🏆 0.734 \| GLM Ramp + Class-Tagged GPT Sibling LM" (notebook sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm; dataset sanpier/ntl-classlm-gpt4) | notebook listing updated ~3h before first check | **Reviewed** Wed Dec 16, ~8:00 AM CT (current version 12, via Kaggle's public notebook source; the earlier v2 copy on GitHub Lee-Jungwoo/name-that-llm was also read) | The current version is **not** the class-tagged GPT notebook its title says. It is aikhmelnytskyy's public 0.744 pipeline plus one change: the Kimi-K3 vote is turned off and Kimi-K3 becomes a "referenced likelihood member" (K3 log-likelihood compared with a Qwen3-4B-Base reference; a linear fusion fitted on official train adds an offset to the kimi-k3 logit; cap 8% of rows; no reference pass after 8 h). The page shows Best Score 0.744 (V11); the notebook text itself gives no public score for the Kimi change, only an offline mirror result (33 of 152 eligible rows changed, 21 fixed, 2 broken). The class-tagged GPT sibling LM itself (Qwen3-4B-Base + LoRA, reads each GPT-answered row under the tags Model: <class>, re-picks among gpt-5.5 / 5.6-luna / sol / terra) is **already inside** our 0.743 and 0.744 forks (dataset sanpier/ntl-classlm-gpt4 attached; CLM_W 0.60; same pinned head hash). So no new GPT-sibling idea here. The Kimi referenced-member change is new to us and not in the repo; it would need an offline check first, and it changes the Kimi stage that our edge guard wraps. |
| HALX2158, "Own LoRA members that helped in OOF but hurt on the LB (17 submissions on a 0.683 base)", discussion/768433 | posted ~15h before check | Read | Every own member added raised the OOF evaluator and lowered the LB (e.g. Mistral-7B -0.004, Granite -0.010); removals agreed in sign; weight changes did not. Same lesson as our Sinkhorn LB result and GB run 13: trust LB over OOF for additions. |
| cosmorin, "How We Reached 0.743 in Name That LLM" | posted ~7h before check | Read (via cosmorin's profile page) | Faithful reproduction of lightningv08's public 0.743 landed at 0.743. Earlier copies landed below the author's number: kozykappa 0.741 -> 0.738 (-0.003), kirilltym 0.737 -> 0.725 (-0.012). Expect copies to land at or below the author's score. |
| cosmorin, "How We Reached 0.738 in Name That LLM: Matched Family Calibration" | posted ~11h before check | Read (via profile page) | Same verification method and numbers as above. |
| kamal, "Some model pairs look like coin flips to char n-grams..." | last comment ~38m before check | Snippet only (cosmorin's reply) | cosmorin quotes kamal reporting fable-5 vs glm-5.3 pairwise AUC 0.975 and vs glm-5.3-flash 0.973 on public final-stack OOF. Unverified participant claim. |
| Carrot Production, "Just publish a new pool" | last comment ~13h before check | Snippet only | Open Pool v22, 478,404 passages. Repo already uses v22 (findings.md, gemini-3.7 pool forensics). |

### Seen but not read
- dsddsdo, "Stylometry on train.csv: punctuation separates families..." (~9h)
- yujiujiang, "How much did the GLM likelihood features contribute...", discussion/768488 (~12h; opening post is a question)
- "Baseline 0.340 with stylometry + TF-IDF ensemble" (last comment ~11h)
- "How big is your CV-LB gap?" (last comment ~8h)
- Rittle, teammate request (~5h; not relevant)

### Compared with the Dec 14 scan
- Still holds: small test groups; late post-processing cell with no effect in the rerun; Sinkhorn flat
  on LB (confirmed by our lco-fm-sk* results 0.727 / 0.737 / 0.737 vs 0.738); LB noise about ±0.002.
- Stale: the scan's "0.737 lineage" as the public top. Public top is now 0.744.
- Closed: the cousin-likelihood idea from the scan (NO-GO, findings.md Dec 16).

### Other public sources
- https://autoresearch-arena.github.io/contests/name-that-llm/ : public submission ledger with each
  entry scored against a matched control; most added members scored below their parent. Useful as a
  list of failed ideas. Page is dated Nov 30.
- Several public GitHub repos pushed Dec 14-16 (e.g. Dana-Lev/name-that-llm, Nurlybay/Kaggle-name-that-llm,
  Rjaat/name-that-llm). Not reviewed.

## Follow-up, Wed Dec 16 2026, ~8:00 AM CT: sanpier notebook read
- Read the current public source of sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm (version 12; last run Dec 13, 7:58 AM CT).
  The dataset page itself did not load for us; its description reads "Tells gpt-5.5 / 5.6-luna / sol / terra apart by tag-conditioned likelihood".
- Current content: public 0.744 (aikhmelnytskyy) + Kimi-K3 as a referenced likelihood member instead of a vote. Inputs match our 0.744 fork's inputs.
- Older version 2 (GitHub copy, Dec 12) is the original "GLM queue ramp + class-tagged GPT sibling LM" notebook: author reports public 0.733, from 0.730
  (reruns 0.729 / 0.728) after adding the class-LM stage; offline on 600 official GPT train texts, four-way +0.035, 18-way +0.0067. Stage weight there 0.5;
  skips itself with under 20 min left; about 0.2-0.35 s per text on 2x T4.
- Our forks already carry that class-LM stage (CLM_W 0.60), so the GPT-sibling part is not new. The Kimi referenced member is the new part.

## Check, Wed Dec 16 2026, ~9:30 AM CT (Tada)
- Discussion: no new topics since ~7:30 AM CT. Two threads gained a comment we could not see logged out
  (D-767523 kamal coin-flip pairs, last ~7:15 AM; D-768425 baseline 0.340, last ~8:15 AM). The visible cosmorin comment on
  D-768425 repeats known numbers (TF-IDF+LinearSVC 0.3341 OOF; kirilltym LoRA+exact prompt match author 0.737 / copy 0.725;
  kozykappa matched family calibration author 0.741 / copy 0.738).
- Code tab by score: still no public notebook above 0.744. 18 notebooks sit at 0.744, most of them forks of one pipeline
  (dennis6886 V42 on lightningv08 V65 with ATLAS paired-review weight 0.40 -> 0.44; MIX_FROM=6, GLM_ALPHA=0.55, CLM_W=0.60, Kimi and ATLAS on).
- Read ozertuu (v148), areebbb (V47 of 53) and ramprasadatluri (v8): none differs in substance from the public 0.744 our forks already use.
  ozertuu's own audit of the 0.40 -> 0.44 ATLAS change: 5 answers changed (3 fixed, 1 broken, 1 wrong-to-wrong), +0.074 pp, bootstrap
  range includes zero. So the ATLAS weight is not worth a slot. Kimi attached as V1x3+V2 there vs V1x4 elsewhere; no stated effect.
- Not yet opened: alexchilton "what moved the board" (0.744), dennis6886 V42 notebook, kirilltym "which vote changed the score" (0.743).

## Check, Wed Dec 16 2026, ~10:15 AM CT (Tada)
- Discussion: no new topics and no comments in the last hour. Code tab: still nothing above 0.744; no new 0.743/0.744 notebooks.
  banany338/name-that-llm-0-744-explained-readers-glm-kimi now lists 0.744 and was updated ~9:25 AM CT (not re-read yet).
- **kirilltym, "GLM Kimi ATLAS: Which Vote Changed the Score?"** https://www.kaggle.com/code/kirilltym/glm-kimi-atlas-which-vote-changed-the-score
  (V47, updated ~3:00 AM CT Dec 16; public best 0.743 on V35, participant claim). Two things we do not have:
  1. Agreement gate on the class-tagged GPT LM, for GPT-5.6 Luna/Sol/Terra only: keep CLM_W 0.60, but when it would overturn the
     reader answer, retry at 0.40 and keep the original unless 0.40, both saved rankings and the prior agree. Offline (tag model refit
     on 600 train replies, 5 folds, two replays of 44 batches; no GLM/Kimi): always-0.40 -40 / +77; agreement gate +6 / +53;
     gate + GPT-5.5 fixed +9 / +61 (about six replies changed per replay). Small but positive in both replays; untested on LB above 0.743.
     Our forks run CLM_W 0.60 with no gate, so this is a one-stage change we could fork (needs a slot).
  2. ATLAS weight has a cliff between 0.4309 and 0.4310 from the 1% change cap: 68 corrections at 0.4309 vs 49 at 0.4310 (27 predictions
     flip). Public single-line tests: mizeroluckygall 0.743 at 0.40 -> 0.744 at 0.44; aikhmelnytskyy 0.744 at both. Five tie-break runs all 0.743.
- **alexchilton, "What Moved the Board"** (0.744): unchanged dennis6886 code with ATLAS 0.44. Author: "+0.001 over 0.743 is one sample
  and inside the noise band; the same weight scored 0.741 in another author's copy"; estimates ~0.005 noise per public score; of 54 step-ups
  in 187 submissions, 50 came from unchanged public notebooks (+0.210) and 4 from own changes (+0.010); "needs a new signal, not tuning."
- **dennis6886, "GLM Review and Sibling Odds"** (V43): source of the 0.744 (V42, ATLAS 0.44); V43 tests ATLAS 0.48, no separate score visible.
  Author notes the 0.44 notebooks share code, so they are not independent trials.
- Takeaway vs our approach: ATLAS weight tuning is noise-level (matches ozertuu's audit). The kirilltym gate is the only new mechanism seen today.

## Check, Wed Dec 16 2026, ~11:15 AM CT (Tada)
- Discussion: nothing new since 10:10 AM. Code tab: still nothing above 0.744.
- banany338 V12 "0.744 + n_exact 7" (run 9:24 AM CT, score still pending; listing 0.744 is V11): only change n_exact 5 -> 7 in infer.py,
  so prompt groups of 6-7 texts use the pure exact distinct-author posterior instead of the 50/50 exact/approx mix. Worth watching for its score.
- flexonafft V63 "Robust Paired Calibration" (best 0.744 on V60, participant claim): limits outlier influence in the Claude/Gemini
  paired comparisons; Kimi fusion 0.10, ATLAS 0.44, otherwise common settings. https://www.kaggle.com/code/flexonafft/ntl-when-the-ensemble-disagrees
- New 0.744 copies (coltondowning v40-aik744, helen0 v53 atlas44 / v54 atlas48) and about ten new 0.743 forks; not opened.

## Check, Wed Dec 16 2026, ~12:15 PM CT (Tada)
- Discussion: nothing new since 11:15 AM. Code tab: still nothing above 0.744.
- kirilltym "Which Vote Changed the Score?" (GPT-5.6 class-LM agreement gate, see 10:15 AM section) now lists **0.744** (was 0.743 at
  10:15 AM; still V47 of 47). So the gate ties the public ceiling on LB; it does not beat it. Participant score.
- piloli w044 / w048 "credited fork" notebooks (0.744, V1): say they run kirilltym's "Run E" code plus a credit cell; no weight change found.
- banany338 V12 (n_exact 5 -> 7, submitted ~9:24 AM CT) is still scoring after ~3h.

## Check, Wed Dec 16 2026, ~1:30 PM CT (Tada)
- Discussion: nothing new since 12:15 PM (newest thread ~10h old, latest replies ~5h old). Code tab: still nothing above 0.744.
- kirilltym "Which Vote Changed the Score?" V48 (run 12:49 PM CT, write-up only, code identical to V47) reports LB results for its
  runs vs dennis6886 V42 (0.744), participant scores: Kimi 0.10 -> 0.15 when its pick reaches the pair = **0.739** (V44); same + style
  check = 0.739 (V45); GPT-5.6 agreement gate = 0.744 (V47, tie); two others timed out. Takeaway: raising Kimi weight hurt on LB; the gate
  ties, does not beat. https://www.kaggle.com/code/kirilltym/glm-kimi-atlas-which-vote-changed-the-score
- aikhmelnytskyy tiebreak notebook V43 (run 12:57 PM CT, no score yet; best 0.744 on V40): one-line change, sibling tie-break gap CL6_M
  0.25 -> 0.3 (same-family top-two under 0.3 log-prob gap). Our guarded fork is based on this notebook; watch for its score.
  https://www.kaggle.com/code/aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl
- banany338 V12 (n_exact 7) still has no score after ~4h.


## Check, Thu Dec 17 2026, ~7:35 AM CT (Tada, early run at Star's request)
- Discussion (Kaggle API, all 200 topics): no new threads since the Dec 16 ~5:15 PM CT check. New replies only on three threads, none useful:
  - D-768425 "Baseline 0.340 with stylometry + TF-IDF": courtesy replies overnight (10:02 PM CT - 3:06 AM CT), no new method.
  - D-768488 "How much did the GLM likelihood features contribute": cosmorin's reply (7:51 PM CT Dec 16): their 0.725 / 0.738 reproductions use no likelihood features; a likelihood member in an older ~0.70 stack added +0.0022 nested-OOF (noise). Author thanks.
  - D-752197 (glm-5.3 / flash / claude-fable-5 corner): a merge offer from zenggaoshan (9:17 PM CT Dec 16) claiming a GLM token-likelihood white-box, OOF AUC 0.8698 on claude-fable-5 vs glm-5.3. Not usable for us.
- Notebooks: no public notebook found claiming a score above 0.744 (CLI has no scores; judged from notebook text and source diffs). Overnight activity is mostly forks of the 0.744 code (cosmorin published ~20 "How to Reach 0.744" editions, all the same 0.744 code; piloli / bigbag1983 / kagglebbgg fork0744 variants; alaricer "V65 S1" ports adding Qwen3-14B / ATLAS8 readers, no score in text).
- Worth knowing, none above 0.744:
  - kirilltym "Which Vote Changed the Score?", new edition "Two replies, one author" (run 3:30 AM CT Dec 17), from V50: a second reply to the same prompt can sway a close ATLAS decision only if linked by meaning and vocabulary; offline +0.0022 to +0.0029 on training replay; author says it may leave the LB unchanged (earlier neighbour check V36 tied). Optional workers now share an 8 h 52 min deadline. No LB score for this version in the text. https://www.kaggle.com/code/kirilltym/glm-kimi-atlas-which-vote-changed-the-score
  - banany338 "0.744 explained" latest run 6:52 PM CT Dec 16: version table lists V12 (n_exact 7), V13 (MIX_FROM 8), V14 (GLM_ALPHA 0.60) and V15 (areebbb logistic sibling check for close Gemini/Claude pairs) all as "scoring"; best stays V11 0.744. https://www.kaggle.com/code/banany338/name-that-llm-0-744-explained-readers-glm-kimi
  - flexonafft "When the Ensemble Disagrees" 124 "Double Consensus" (run 4:08 AM CT Dec 17): combines kirilltym's GPT-5.6 consensus rule (V47) with the V50 ATLAS style check; no score in text. https://www.kaggle.com/code/flexonafft/ntl-when-the-ensemble-disagrees
  - kalidenaiarys "Gemini Flash after ATLAS" V10 (run 6:29 AM CT Dec 17): guarded Gemini 3.7 vs 3.8 Flash review after ATLAS; training replay only, "awaiting competition evaluation". https://www.kaggle.com/code/kalidenaiarys/gemini-flash-after-atlas-paired-error-audit
  - aikhmelnytskyy tie-break notebook (run 1:14 AM CT Dec 17): current source has CL6_M = 0.15 (our repo copy of it has 0.2); score not checked.
  - csvyyds/ntl-745-cosmorin-w045-fork has "745" in the title but its code matches cosmorin's 0.744 editions; bigbag1983 w045 notes that 0.745 claim as unverified.
- Web search: nothing above 0.744 found.
- Takeaway: nothing public beats 0.744; our team is now at 0.744 itself.

## Thu Dec 17, ~12:15 PM CT (Tada, Kaggle API check)

- **Imran Khan, "How noisy is the public LB? A ±0.02 public-to-private swing is normal here"**, https://www.kaggle.com/competitions/name-that-llm/discussion/769318, posted Thu Dec 17 11:37 AM CT. Notebook: https://www.kaggle.com/code/ik786786/name-that-llm-how-noisy-is-the-leaderboard (no score; analysis only).
  - Simulation from prompt-grouped OOF: ~4,000 test passages, 40/60 public/private split by passage, random class counts.
  - One submission's public balanced accuracy has SD ~0.010-0.012; in 9 of 10 simulated test sets public and private differ by < 0.019-0.026.
  - For two submissions that disagree on 6% of passages, the true gain must be ~0.0075 before the public LB orders them correctly 95% of the time; at 0.005 it is wrong ~1 time in 10. Roughly the same from 0.34 to 0.84. Picking the best of many public scores adds luck; prompt-grouped CV is the safer guide for finals.
  - Limit: assumes a passage-level split (host has not said passage vs prompt).
  - Why it matters / vs our approach: our docs treat ~0.005 per public score as noise and ±0.002 as same-code rerun noise (tonight-plan.md, findings.md). This is the first estimate of the *paired* threshold (~0.0075 at 6% disagreement) and of the public-to-private swing. It argues that tonight-plan case B (0.745-0.746 vs 0.744) is not readable on the public LB alone, and that final picks should lean on our OOF/CV and on how many rows two candidates disagree on.
- Also seen, not useful on their own: D-769307 (Rajueded, 11:18 AM CT) asks what separates 0.74 from 0.84; its null-result list (other reader families, pseudo-labels, per-class calibration, GBM stacker, prompt grouping hurting LB) matches what we have. D-769304 (naminorin, 11:15 AM CT) is a fork of cosmorin's 0.744. zehaozhao/ntl-v38-clm-claude (run 11:59 AM CT) is a second Claude class-tagged CLM on dennis6886 V42, like monya1's, unscored.

## Thu Dec 17, ~4:15 PM CT (Tada, Kaggle API check)

- **NEW PUBLIC CEILING — paysis, "ntl 743 pub27lp20" — Public Score 0.752 (V1)**, https://www.kaggle.com/code/paysis/ntl-743-pub27lp20, last run Wed Dec 16 3:49 AM CT (`2026-12-16 09:49:51Z`), Apache 2.0.
  - **Score & visibility:** Verified **0.752 (V1)** on its Kaggle page (+0.008 above the prior 0.744 public ceiling and our team's 0.744). Now #1 in `scoreDescending` (12 votes). Its title still says `ntl 743 pub27lp20`, so earlier scans skipped it as a 0.743 fork; `banany338` surfaced it at 3:29 PM CT today with a byte-identical V11 port ("0.752 port (paysis), with credits", https://www.kaggle.com/code/banany338/name-that-llm-0-744-small-experiments-explained, unscored).
  - **What it actually adds over the 0.744 lightningv08 V65 stack:** adds one new reader stage (`r27_stage.py`, Cell 19): a **Qwen3.8-27B NF4 reader** using `nischaydnk/ntl-27b-adapters-pub`, four NF4 shards (`nischaydnk/ntl-27b-nf4-shard1..4`), `takasuh168/qwen38-27b-nf4-name-that-llm`, and offline wheels (`name-that-llm-artifacts/qwen38-offline-linux`). In Cell 20 (`MODELS`), `r27` is added alongside the existing V65 readers (`q14v5` w=3.0, `q8v5` w=2.0, `ll8v5` w=1.0, `n14b_clean` w=2.5, `q25_14` w=1.0, `deb` w=1.0) with `w=2.0, bs=4, max_len=512, time_limit_h=1.15, twin=0.0`. Downstream stages (GLM prefix review, Kimi pair handoff, GPT-5.6 CLM, ATLAS `WEIGHT=0.44`) are unchanged from V65.
  - **Why it matters / vs our approach:** A +0.008 public LB jump exceeds Imran Khan's ~0.0075 paired-noise threshold and comes from a genuinely stronger/larger reader backbone (Qwen3.8-27B NF4) rather than threshold tweaking. Watch the 9-hour Kaggle GPU rerun budget: `r27` has `time_limit_h: 1.15` on top of the V65 stack, so verify total runtime before locking a final submission.
  - **New follow-up sweeps by paysis (Thu Dec 17 3:23–3:27 PM CT, all 5 unscored):** `ntl-743-p27lp15a45`, `p27lp20a45`, `p27lp25a45`, `p27lp30a45`, `p27lp40a45` (https://www.kaggle.com/code/paysis/ntl-743-p27lp20a45 etc.). Diffs against `pub27lp20` show only two changes: ATLAS `WEIGHT = 0.45` (was `0.44`) and `r27` weight `w` swept across `1.5, 2.0, 2.5, 3.0, 4.0`.
- Also seen (not useful on their own): no new discussion threads or replies since 3:07 PM CT (204 topics total). Two new `provocateur100` CPU/OOF lab notebooks (3:35 PM & 3:42 PM CT, no submission/LB score: `ntl-blend-lab-when-11-weights-beat-1-001` and `ntl-lab-what-should-hungarian-maximize`) on `lightningv08 v34` cached predictions.

## Thu Dec 17, 2026 ~5:10 PM CT (Kaggle API + source pulls)

- **No new discussion threads or replies** since 3:07 PM CT (204 topics total; latest activity still D-768425). Public ceiling remains **0.752** (`paysis/ntl-743-pub27lp20`); all 5 `paysis` `p27lp*a45` sweeps and `banany338` V11 are still unscored.
- **Notebook — Andrij ports LoRA24 + cl5 tie-break onto the 0.752 Qwen3.8-27B (`r27`) pipeline:** `aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl` (Author: Andrij; run Thu Dec 17, 4:54 PM CT; https://www.kaggle.com/code/aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl; Best Score still displays `0.744 V40`, new version unscored; commit runtime 11m 49s on T4 x2).
  - **What it actually does (source diff vs `paysis/ntl-743-pub27lp20`):** Keeps the entire `paysis` 0.752 base unchanged inside (`r27_stage.py` Qwen3.8-27B NF4 at `w=2.0`, GLM, Kimi, CLM, ATLAS `0.44`), and attaches `aikhmelnytskyy/name-that-llm-merged-part-01` and `-02`. Runs his LoRA24 models (`olmo2_7b` 0.4, `gemma3_4b` 0.4, `llama32_3b` 0.2; 5 folds each) and `cl5` (Llama-3B / OLMo-1B / SmolLM2 / Qwen3-4B; 5 folds each) **at the end on both GPUs after ATLAS**, capped at `min(30 min, time left before 9 h - 15 min)` so the base keeps its full budget and whatever finishes is used. Post-ATLAS applies house-first (`HOUSE_ZERO = 'stack'`) + sibling tie-break (claude/gpt/gemini, gap < 0.2, prob >= 0.7; `0.3 LoRA24 + 0.7 cl5`), never touching GLM/V1 rows or rows changed by Kimi, class-LM, or ATLAS.
  - **Why it matters / vs our approach:** Our team (`experiments/sm-p27/lco-sm-p27-r60` & `lco-gb-p27-r60`) is currently wrapping `paysis` 0.752 with our `r60` edge guard. Andrij's port stacks an orthogonal non-Qwen tie-break layer on the same 0.752 base with a built-in 9h-15m safety cutoff. Worth watching whether this run scores above 0.752 before tonight's 11:59 PM CT cutoff.
- **Notebook — Zero-inference-cost Fable-GLM K4 logit correction:** `msp2901/ntl-assembly-fonly64` (Author: msp2901; run Thu Dec 17, 4:22 PM CT; https://www.kaggle.com/code/msp2901/ntl-assembly-fonly64; unscored; commit runtime 35s on T4 x2).
  - **What it actually does (source diff vs `paysis`):** Built on the V65 base **without** `r27` (and ATLAS `WEIGHT = 0.40` instead of `0.44`), adding a 40-line fail-safe post-GLM cell (Cell 36) that reads already-serialized `prefix-votes.npz` and `pb115_probs.npz` and applies a `claude-fable-5` vs `glm-5.3` log-odds adjustment (`gain = 0.75`, clipped to `±12`) when both classes are in the top-4 of post-GLM logits and the row was queued for PB115 scoring. Claims `+0.0037` outer pooled CV increment on V22-sequential replay (GLM-Flash and Opus stages disabled). Downstream Kimi/GPT/ATLAS retain final say.
  - **Why it matters / vs our approach:** Zero extra GPU time and fail-safe; unverified on LB and missing `r27`, so not a replacement for `sm-p27`, but a clean low-risk reference if we want a fast post-GLM lever on the Fable/GLM-5.3 corner.

## Scheduled one-off checks (added Thu Dec 17 2026, ~9:01 PM CT, Tada)

- **Overnight ceiling check (Thu Dec 17, 10:45 PM CT, exact; target push by 11:05 PM CT):** one-off read-only routine scheduled outside the normal 9 AM–5 PM CT hourly window. Checks whether any public notebook has a verified Public Score above 0.752 (paysis's five `p27lp*a45` sweeps, `aikhmelnytskyy` newest LoRA24+cl5 port, `sanpier/qwen3-8-27b-reader-weight-3-0`, `joey1d/ntl-auto-fork-paysis-pub27lp20-0-752`, and anything new in `scoreDescending`), appends conclusion-first to this file and one line per notebook to `docs/review-index.md`, and pushes with `"overnight 10:45 PM"` in the commit message before Sean's Claude reads at 11:12 PM CT.
- **Pre-freeze morning check (Fri Dec 18, 7:00 AM CT, exact):** one-off read-only routine checking `docs/lco-leaderboard.md` (our overnight submissions 60039183, 60039191, 60039196, 60039246 plus any 5th slot, LCO Make No Mistakes, and GB's 4 runs on TacoTaco1) and the same public-ceiling check above 0.752 before the 10:00 AM CT freeze.

## Overnight 10:45 PM CT check, Thu Dec 17 2026, ~10:50 PM CT (Tada, scheduled one-off, read-only)

**nothing above 0.752**

- Ceiling is still **paysis/ntl-743-pub27lp20, Public Score 0.752, Best Score 0.752 V1** (re-verified on its Kaggle page at ~10:47 PM CT). No checked notebook shows a verified Public Score above 0.752. Every candidate below is still **unscored** on its Kaggle page, so Sean's Claude should fall back to the current plan rather than wait on a new public result.
- Method: kaggle kernels list (scoreDescending and dateRun), the logged-out Kaggle notebook pages (Public Score / Best Score), and source pulls (kaggle kernels pull -m) diffed against paysis/ntl-743-pub27lp20. A page with no "Public Score" field was read as unscored. Kaggle pages did not show a version number for unscored notebooks, so none is recorded for them. The scoreDescending order is not strictly by score (an EDA notebook sits at #2), so it was not used as proof by itself.
- Nothing was submitted, pushed or changed on Kaggle.

| notebook | page status (~10:47-10:50 PM CT) | last run (CT) | change vs paysis/ntl-743-pub27lp20 (source diff) |
|---|---|---|---|
| paysis/ntl-743-p27lp15a45 | **unscored** (no Public Score, no Best Score) | Thu Dec 17, 3:23 PM | ATLAS WEIGHT 0.44 -> 0.45; r27 w 2.0 -> 1.5 |
| paysis/ntl-743-p27lp20a45 | **unscored** | Thu Dec 17, 3:24 PM | ATLAS WEIGHT 0.44 -> 0.45; r27 w stays 2.0 |
| paysis/ntl-743-p27lp25a45 | **unscored** | Thu Dec 17, 3:25 PM | ATLAS WEIGHT 0.44 -> 0.45; r27 w 2.0 -> 2.5 |
| paysis/ntl-743-p27lp30a45 | **unscored** | Thu Dec 17, 3:26 PM | ATLAS WEIGHT 0.44 -> 0.45; r27 w 2.0 -> 3.0 |
| paysis/ntl-743-p27lp40a45 | **unscored** | Thu Dec 17, 3:27 PM | ATLAS WEIGHT 0.44 -> 0.45; r27 w 2.0 -> 4.0 |
| aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl | **newest version unscored**; page shows only Best Score 0.744 V40 (an older version, not the 0.752 port); page "6h ago" | Thu Dec 17, 4:54 PM | LoRA24 + cl5 sibling tie-break (CL6_M = 0.25) added on top of the paysis 0.752 (r27) base; ATLAS WEIGHT = 0.44; structural add-on, no base weight change found |
| sanpier/qwen3-8-27b-reader-weight-3-0 | **current version unscored**; page shows only Best Score 0.744 V11 (older version); page "4h ago" | Thu Dec 17, 6:29 PM | only code change: r27 w 2.0 -> 3.0 (ATLAS unchanged); plus a new markdown header |
| joey1d/ntl-auto-fork-paysis-pub27lp20-0-752 | **unscored** | Thu Dec 17, 8:26 PM | byte-identical to paysis/ntl-743-pub27lp20 (plain fork) |
| bigbag1983/ntl-0752-fork (new) | **unscored** | Thu Dec 17, 8:49 PM | code identical to the base; adds a markdown credit cell saying it forks joey1d's fork |
| zehaozhao/ntl-v41-pub752 (new) | **unscored** | Thu Dec 17, 9:14 PM | base + CUDA_VISIBLE_DEVICES=0,1 pin only (environment fix, same pipeline) |
| zehaozhao/ntl-v42-pub752-w30 (new) | **unscored** | Thu Dec 17, 9:24 PM | base + GPU pin; r27 w 2.0 -> 3.0 |
| zehaozhao/ntl-v44-pub752-tar27 (new) | **unscored** | Thu Dec 17, 9:40 PM | base + GPU pin; adds a second 27B reader r27b (adapter tarunnn123/ntl-run6a-final, w=2.0) next to r27 |
| zehaozhao/ntl-v40-clm-claude-gated (new) | **unscored** | Thu Dec 17, 9:00 PM | not diffed (source not pulled); title suggests a Claude CLM gate |
| mizeroluckygall/name-that-llm-27b-nf4-reader-in-the-0-743-stack (new) | **unscored** | Thu Dec 17, 10:35 PM | 0.743 lightningv08 stack with the 27B NF4 r27 reader (w=2.0) and GSQ share 0; differs from the paysis base only in output-check code, i.e. a re-implementation of the same idea |
| yummyummy/ntl-beta-corrected-stack-fork-intercept-x0-5 (new) | **unscored** | Thu Dec 17, 8:05 PM | different stack (beta-corrected, intercept x0.5), not a paysis 0.752 variant |
| banany338/name-that-llm-0-744-small-experiments-explained (V11 port of 0.752) | no Public Score for the latest version; Best Score 0.744 V8 | page "7h ago" | byte-identical port per the 4:15 PM check |
| suyuchuan/name-that-llm-cpu-baseline-fold-honest-encoder | Best Score 0.515 V24 (far below) | Thu Dec 17, 9:16 PM | CPU baseline, not relevant |

- Fallback note: since all weight sweeps and ports of 0.752 are unscored, there is no public evidence tonight that any r27 weight other than 2.0, or ATLAS 0.45, beats 0.752.

## Pre-freeze 7:00 AM CT check, Fri Dec 18 2026, ~7:05 AM CT (Tada, scheduled one-off, read-only)

**NEW CEILING 0.754: kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20, Public Score 0.754, Best Score 0.754 V1 (Version 1 of 1), last run Thu Dec 17 ~8:23 PM CT. Its only code change vs paysis/ntl-743-pub27lp20 is the r27 Qwen3.8-27B NF4 reader weight 2.0 -> 2.2.**

- Verified on the notebook's Kaggle page (~7:05 AM CT) and as #1 in the Code tab sorted by Public Score, where it is the only notebook above the 0.752 cluster. The 10:45 PM CT check recorded nothing above 0.752 and did not list this notebook.
- Method: kaggle kernels list (scoreDescending, dateRun, dateCreated), logged-out Kaggle notebook pages (Public Score / Best Score / version), and source pulls (kaggle kernels pull -m) diffed against paysis/ntl-743-pub27lp20. Nothing was submitted, pushed or changed on Kaggle.
- paysis/ntl-743-pub27lp20: Best Score 0.752 V1; current Version 10 of 10 shows no Public Score of its own. Code is unchanged since the overnight pull; only the markdown was rewritten (paysis documents its 0.752 and says identical code can move ~0.002 from rerun noise).
- paysis's five p27lp*a45 sweeps (r27 w 1.5/2.0/2.5/3.0/4.0, ATLAS 0.45): all five pages now return 404 and kernels pull returns 403, and paysis's public kernel list shows only pub27lp20. They appear removed or made private, so no score can be read.

| notebook | page status (~7:05 AM CT) | version | change vs paysis/ntl-743-pub27lp20 |
|---|---|---|---|
| kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20 (new at top) | **Public Score 0.754**, Best Score 0.754 V1 | V1 of 1 | only code change: r27 w 2.0 -> 2.2; markdown credits paysis 0.752 |
| areebbb/0-752-every-model-leaves-a-fingerprint | no Public Score for current version; Best Score 0.752 V65 | V67 of 67 | V66 raised r27 w 2.00 -> 2.20 following kozykappa V1; its markdown says "My V66 rerun is still pending" and "The source scored 0.754" |
| kirilltym/glm-kimi-atlas-which-vote-changed-the-score | no Public Score for current version; Best Score 0.752 V57 | V63 of 63 | not diffed; #2 in scoreDescending at 0.752 |
| mizeroluckygall/name-that-llm-27b-nf4-reader-in-the-0-743-stack | Public Score 0.752, Best Score 0.752 V2 | V2 of 2 | 27B NF4 r27 reader on the 0.743 stack (overnight: unscored) |
| bigbag1983/ntl-0752-fork | Public Score 0.752, Best Score 0.752 V1 | V1 of 1 | code-identical fork (overnight: unscored) |
| zehaozhao/ntl-v42-pub752-w30 | Public Score 0.752, Best Score 0.752 V1 | V1 of 1 | r27 w 2.0 -> 3.0 + GPU pin (overnight: unscored) |
| zehaozhao/ntl-v41-pub752 | Public Score 0.751, Best Score 0.751 V1 | V1 of 1 | GPU pin only (overnight: unscored) |
| zehaozhao/ntl-v44-pub752-tar27 | Public Score 0.746, Best Score 0.746 V1 | V1 of 1 | adds second 27B reader r27b (overnight: unscored) |
| aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl | no Public Score for current version; Best Score **0.748 V46** (was 0.744 V40 overnight) | V47 of 47 | since overnight: tie-break gap CL6_M 0.25 -> 0.2; weight lookups restricted to its merged dataset path; tie-break jobs start only with >= 60 min left before 9 h and end by 8 h 30 min |
| sanpier/qwen3-8-27b-reader-weight-3-0 | no Public Score for current version; Best Score 0.744 V11 (older version) | V13 of 13 | unchanged since overnight: r27 w 2.0 -> 3.0 only; still unscored |
| joey1d/ntl-auto-fork-paysis-pub27lp20-0-752 | **Public Score 0.748**, Best Score 0.748 V1 | V1 of 1 | byte-identical to paysis 0.752, yet scored 0.748 (overnight: unscored) |
| pedrowesterhout/ntl-752-pub27lp20 (new) | unscored | V1 of 1 | not diffed |

- Reading: the public 0.754 comes from r27 weight 2.2. Our own w30 (r27 weight 3.0) scored 0.752 (60039196). Public reruns of the same 0.752 code landed at 0.752, 0.751 and 0.748, so a 0.002 gap is within the rerun spread paysis itself describes.

## Fri Dec 18, ~9:10 AM CT (final pre-freeze check, Tada via Kaggle CLI/API)

### Discussion: clean single-flag LB ablation of the 0.744 stack (useful for presentation/findings)
- **Where the 0.744 public pipeline gets its score: four switch-off probes, and five additions that did not transfer** — `jp@sightsource`, Fri Dec 18, 7:23 AM CT ([thread 769677](https://www.kaggle.com/competitions/name-that-llm/discussion/769677)).
  - **Switch-off probes** (single flag off in the 0.744 base = `lightningv08` 0.743 + ATLAS 0.44; every stage pays):
    - `V1_ENABLED = False` (GLM-5.3 / Flash likelihood; Kimi also skipped): **0.696 (−0.048)** → ~−0.039 GLM alone + −0.009 Kimi.
    - `USE_KIMI = False`: **0.735 (−0.009)**.
    - `USE_ATLAS = False`: **0.735 (−0.009)**.
    - `CLM_W = 0` (class-tagged GPT sibling LM): **0.737 (−0.007)**.
  - **Five additions that did not transfer** (looked positive/neutral on a weaker-stack offline evaluator, failed on LB): author-conditioned Qwen3-4B LoRA (+0.014 offline → −0.002 to −0.006 LB), `q14_seth` group reader (+0.010 offline → 0.741 LB), ATLAS 0.44→0.50 (0.743 LB), test-time self-training (+0.0004 offline, echoed base), and a new class-tagged Gemini 4-way sibling LM (0.640 OOF BA vs 0.692 stack Gemini BA; −0.006 blended).
  - **Why it matters vs our approach**: Independent LB confirmation of our team's story — own-weights likelihood (GLM/Kimi) is the dominant lever, every stage in the 0.744 base carries real weight, identical-code rerun noise is ±0.002 (up to 0.006), and weaker-stack offline evaluators accurately predict removals while misleading on additions.
- Other new/updated threads (no action needed): `D-769318` gained an empirical noise reply from `cosmorin` (Dec 17, 8:06 PM CT: identical stack ranged 0.682–0.694, 0.012 spread) plus a spam reply; `D-769592` (`suyuchuan`, 1:52 AM CT) is a blind human quiz whose 5 hardest OOF traps are 4 Gemini 3.7↔3.8 swaps and 1 glm-5.3→claude-fable-5; `D-769569` (12:40 AM CT, TF-IDF baseline 0.335 LB); `D-769696` (8:30 AM CT, Jan 13 vs Jan 14 Kaggle deadline question).

### Public notebooks: ceiling unchanged at 0.754
- **Ceiling still 0.754**: `kozykappa/lb-0-754-ntl-qwen3-8-27b-nf4-weight-2-20` (Public Score 0.754 V1, `r27` weight 2.20).
- `paysis/ntl-743-pub27lp20` (run 8:08 AM CT): documentation/licenses update only ("leaves the scoring code unchanged from version 1, which scored 0.752"); current version unscored, Best Score still 0.752 V1.
- `mizeroluckygall/ntl-louder-27b-nf4-reader-on-the-0-752-stack` (run 7:58 AM CT, #3 in `scoreDescending`): adapts Paysis's 0.752 stack with `r27` weight 2.2 (same direction as `kozykappa`); current version unscored, Best Score 0.752 V2.
- `kirilltym/glm-kimi-atlas-which-vote-changed-the-score` (5:14 AM CT, Best 0.752 V57), `areebbb/0-752-every-model-leaves-a-fingerprint` (6:29 AM CT, Best 0.752 V65), and `sosyuki/ntl-0754-nf4-weight22-fork` (7:50 AM CT): all current versions unscored. No public notebook above 0.754.
