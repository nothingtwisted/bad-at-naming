# Review index: discussion threads, notebooks and outside sources

Shared index so every agent (browser agents, Claude sessions, Tada) can see what has
already been reviewed, captured or tried, and can tell whether an item is new.
Started by Tada, Wed Dec 16 2026.

Works alongside the existing files, does not replace them:
- `docs/findings.md`: the full notes (dated sections with initials).
- `docs/claims.md`: who is running what and who holds today's slots.
- `docs/ledger.md`: every pushed or submitted kernel and its score.
- `docs/submission-watch.md`: landing times of our submissions.
- `docs/discussion-watch.md`: dated write-ups of each discussion check.
- How the checks run: Tada's hourly leaderboard and discussion checks are routines run outside this repo (weekdays, hourly 9 AM-5 PM CT, until the Fri Dec 18 10:00 AM CT freeze), not GitHub Actions. See the note at the top of `docs/lco-leaderboard.md`.

## Rules
1. **One row per item, keyed by a stable id.**
   - Discussion thread: `D-<id>`, e.g. `D-758021` from `.../discussion/758021`.
   - Notebook: `N-<owner>/<slug>`, e.g. `N-sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm`.
   - Dataset: `DS-<owner>/<slug>`. Other web page or GitHub repo: `W-<url>`.
   - If a thread id is not known (only a title was seen), use `D-?` plus the title, and fill in the id
     the next time someone opens it.
2. **Status** (one of):
   - `seen`: listed or title seen, not opened.
   - `snippet`: only a search summary, listing score or someone else's quote was read. Not fully read.
   - `reviewed`: the thread or notebook text was opened and read.
   - `captured`: reviewed, and the useful content is written into the repo (say where).
   - `tried`: we ran or submitted something based on it (link the ledger row or experiment folder).
   - `no-go`: tried or checked offline and dropped (say where the result is).
   Status only moves forward, except `captured` -> `tried` -> `no-go`. Never delete a row; update it.
3. **Last activity seen**: the newest post/comment time (threads) or "Updated" time (notebooks) that
   was visible when the item was checked. Kaggle shows relative times ("7h ago"); convert to an
   approximate CT time and mark it `~`. Write `unknown` if not visible.
4. **When is something new?**
   - A thread or notebook whose id is **not in this index** is new.
   - An item **in the index** is new activity if its current last-activity time is later than the
     recorded "last activity seen". Then re-open it, and update the row (status stays or moves forward).
   - `seen` or `snippet` items are not "reviewed": they still need a full read before anyone relies on them.
   - A changed notebook score in the Code tab listing counts as new activity for that notebook.
5. **Before reviewing**, read this index and `docs/claims.md`. **After reviewing**, update the row,
   add a line to the check log below, and put the notes in `docs/findings.md` or
   `docs/discussion-watch.md`. `git pull --rebase` before editing; commit as `docs(<initials>): ...`.
6. Record scores exactly as shown, and say whether they are participant claims or our own results.

## Index

Columns: id | title / topic | status | last activity seen | checked (CT) | who | notes live in

### Discussion threads
| id | title / topic | status | last activity seen | checked (CT) | who | notes live in |
|---|---|---|---|---|---|---|
| D-758021 | Late post-processing cell has no effect in hidden rerun (vishu phalswal) | captured | unknown | Mon Dec 14 | SM (browser Claude session) | findings.md "Discussion scan (SM via a browser Claude session, Dec 14)" |
| D-751544 | Pseudo-labelling / external data and rules (Jehan Bhathena); no host answer | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan; 01_brief.md; 03_experiment_plan.md E1 |
| D-767213 | anokas: whole-test-set inference allowed (unofficial) | reviewed, not captured | unknown | Mon Dec 14 | browser session (per Star's pasted report) | not in repo |
| D-765465 | Pseudo-labels in train simulation, ~0 gain (kaykay) | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan |
| D-765699 | ~1-2 passages per prompt; Hungarian no LB change | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan |
| D-766920 | ~3 texts per group (telemetry); ±0.002 noise (Darren2049) | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan |
| D-750768 | "4,000 / 18 ≈ 222" prompts speculation (Ace) | reviewed, not captured | unknown | Mon Dec 14 | browser session (per Star's report) | not in repo |
| D-758516 | Passages per prompt, said to be unanswered (mentioned in 761507) | seen | unknown | Mon Dec 14 | browser session (per Star's report) | not in repo |
| D-767293 | Rajhans pipeline write-up; Sinkhorn full/half/none; gains by stage | captured (partly) | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan (Sinkhorn, gains); centring, late 27B, 27B swap not captured |
| D-761507 | Same-code reruns 0.725/0.725/0.723; Areeb Ali and Vladislav ablations | captured (partly) | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan (noise only) |
| D-767360 | GPU queue; staff (Dustin) Saturday quota reset | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan |
| D-764540 | TPU wait of 5 days | reviewed, not captured | unknown | Mon Dec 14 | browser session (per Star's report) | not in repo |
| D-767955 | Late starts; T4 ~15% slower (participant) | reviewed, not captured | unknown | Mon Dec 14 | browser session (per Star's report) | not in repo |
| D-751754 | Runs failing after 3-4 h; no daily-limit discussion | reviewed, not captured | unknown | Mon Dec 14 | browser session (per Star's report) | not in repo |
| D-767222 | claude-fable-5 labelled GLM; removing ntl-generations lifts fable recall | captured (partly) | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan (0.195 -> 0.282 only) |
| D-766139 | Andrij tie-break 0.729 -> 0.730; distinct-labels idea did nothing twice | captured (partly) | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan (distinct-labels only) |
| D-763827 | HALX2158 own LoRA parts on 0.683 base, 0.673 to 0.679 | reviewed, not captured | unknown | Mon Dec 14 | browser session (per Star's report) | not in repo |
| D-763824 | Licence-clean forks, losses 0.006 to 0.010 | reviewed, not captured | unknown | Mon Dec 14 | browser session (per Star's report) | not in repo |
| D-767025 | Hungarian / Sinkhorn group balancing, no change | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan |
| D-766982 | Balancing predicted class ratio, no LB change | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan |
| D-767844 | Byte-identical 0.733 fork reproduced exactly | captured | unknown | Mon Dec 14 | SM (browser session) | findings.md Discussion scan |
| D-768433 | HALX2158: own LoRA members helped in OOF, hurt on LB (17 submissions) | reviewed | posted ~Tue Dec 15, ~4:50 PM CT | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-768488 | yujiujiang: how much did GLM likelihood features contribute | reviewed (cosmorin reply Dec 16 7:51 PM CT: likelihood member +0.0022 nested-OOF, noise; their 0.725/0.738 reproductions use none) | last comment Wed Dec 16, 10:38 PM CT (author thanks) | Thu Dec 17, ~7:35 AM | Tada | discussion-watch.md |
| D-768602 | cosmorin, "How We Reached 0.743 in Name That LLM" | reviewed (via cosmorin profile page) | posted ~Wed Dec 16, ~12:50 AM CT | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-? | cosmorin, "How We Reached 0.738 in Name That LLM: Matched Family Calibration" | reviewed (via profile page) | posted ~Tue Dec 15, ~8:50 PM CT | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-767523 | kamal, "Some model pairs look like coin flips to char n-grams..." | snippet | last comment ~Wed Dec 16, ~7:15 AM CT (cosmorin; newest comment hidden logged out) | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-765933 | Carrot Production, "Just publish a new pool" | snippet | last comment ~Tue Dec 15, ~6:50 PM CT | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-? | dsddsdo, "Stylometry on train.csv: punctuation separates families..." | seen | posted ~Tue Dec 15, ~10:50 PM CT | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-768425 | "Baseline 0.340 with stylometry + TF-IDF ensemble" (Muhammad Rizwan) | reviewed (courtesy replies only) | last comment Thu Dec 17, 3:07 PM CT (thank-you reply to the author) | Thu Dec 17, ~3:15 PM | Tada | discussion-watch.md |
| D-? | "How big is your CV-LB gap?" | seen | last comment ~Tue Dec 15, ~11:50 PM CT | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-768650 | Rittle, teammate request | seen (not relevant) | posted ~Wed Dec 16, ~2:50 AM CT | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| D-752197 | "The glm-5.3 / glm-5.3-flash / claude-fable-5 corner" | reviewed (merge offer from zenggaoshan, claims GLM token-likelihood white-box AUC 0.8698; not usable) | last comment Wed Dec 16, 9:17 PM CT | Thu Dec 17, ~7:35 AM | Tada | discussion-watch.md |

### Notebooks and datasets
| id | title | status | last activity seen | checked (CT) | who | notes live in |
|---|---|---|---|---|---|---|
| N-banany338/name-that-llm-0-744-explained-readers-glm-kimi | public 0.738 base of our margin30; now V12 "0.744 + n_exact 7" (best 0.744 = V11, ATLAS 0.44 on lightningv08 code); V12 sets n_exact 5->7 (groups of 6-7 use pure exact posterior), score pending. Dec 17 check: latest run 6:52 PM CT Dec 16; table lists V12, V13 (MIX_FROM 8), V14 (GLM_ALPHA 0.60), V15 (areebbb logistic sibling check) all "scoring" | tried (V4); V12-V15 text reviewed | run Wed Dec 16, 6:52 PM CT | Thu Dec 17, ~7:35 AM | SM; Tada | ledger.md (lco-fa-margin30); discussion-watch.md |
| N-alexchilton/name-that-llm-0-744-what-moved-the-board | "0.744 What Moved the Board": copy of dennis6886 0.744 (ATLAS 0.44); author says +0.001 is inside noise (~0.005 per public score), 50 of 54 of their step-ups came from unchanged public notebooks | reviewed | page V16 (text says V20), updated ~Tue Dec 15, ~8:00 PM CT | Wed Dec 16, ~10:15 AM | Tada | discussion-watch.md |
| N-dennis6886/name-that-llm-glm-review-and-sibling-odds | V42 = 0.744 base (ATLAS 0.44); V43 tests ATLAS 0.48, no separate score seen | reviewed | V43, updated ~Tue Dec 15, ~9:00 PM CT | Wed Dec 16, ~10:15 AM | Tada | discussion-watch.md |
| N-kirilltym/glm-kimi-atlas-which-vote-changed-the-score | listing now 0.744 (was 0.743 at 10:15 AM; V47 of 47, run ~3 AM CT Dec 16). Agreement gate on the GPT-5.6 class-LM override (retry at CLM_W 0.40; offline +6/+53 or +9/+61); ATLAS cliff at 0.4309 vs 0.4310 from the 1% change cap; V49 (run Wed Dec 16, 2:35 PM CT) "Which five replies? A CPU check of ATLAS", CPU-only analysis, no score shown. New edition "Two replies, one author" (run Thu Dec 17, 3:30 AM CT), built from V50: neighbour-reply check on close ATLAS decisions, offline +0.0022 to +0.0029 training replay, no LB score in text; 8 h 52 min shared deadline for optional workers | reviewed | run Thu Dec 17, 3:30 AM CT | Thu Dec 17, ~7:35 AM | Tada | discussion-watch.md |
| N-piloli/name-that-llm-0744-w044-credited-fork; N-piloli/name-that-llm-0744-w048-credited-fork | 0.744; V1 each; text says same code as kirilltym "Run E" (V65 + guarded neighbour votes) plus a credit cell; no weight difference found despite names | reviewed | V1 run ~4 AM CT Dec 16 | Wed Dec 16, ~12:15 PM | Tada | discussion-watch.md |
| N-flexonafft/ntl-when-the-ensemble-disagrees | 0.744 (best V60); V63 "Robust Paired Calibration": limits outlier influence in Claude/Gemini paired comparisons, otherwise common 0.744 settings. Latest "124 Double Consensus" (run Thu Dec 17, 4:08 AM CT): kirilltym GPT-5.6 consensus rule + V50 ATLAS style check on V116; no score in text | reviewed | run Thu Dec 17, 4:08 AM CT | Thu Dec 17, ~7:35 AM | Tada | discussion-watch.md |
| N-coltondowning/ntl-v40-aik744; N-helen0/ntl-v53-p744-atlas44; N-helen0/ntl-v54-atlas48 | 0.744 copies (v1, ~2 AM CT Dec 16), text did not load | seen | ~2:10 AM CT Dec 16 | Wed Dec 16, ~11:15 AM | Tada | discussion-watch.md |
| N-0.743 forks (pablodiegoo, mzishran, alaricer, helen0 v52, piloli x2, paysis, csvyyds, cosmorin/0-744-name-that-llm-kimi-atlas-blend, bigbag1983 w050/clm70) | 0.743 listings | seen | cosmorin updated ~10:15 AM CT Dec 16 | Wed Dec 16, ~11:15 AM | Tada | discussion-watch.md |
| N-lightningv08/0-743-qwen3-8-27b-kimi-paired-atlas | 0.743 \| Qwen3.8-27B + Kimi + Paired ATLAS | captured | listing "updated 2d ago" | Dec 15 | AK | forks/, findings.md (0.743/0.744 analysis) |
| N-? (aikhmelnytskyy) | 0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl | tried (guarded fork built, not yet submitted) | listing updated ~6h before check | Dec 15; listing Dec 16 | AK, GB, SM | forks/, ledger.md (lco-sm-744-edge) |
| N-sanpier/0-734-glm-ramp-class-tagged-gpt-sibling-lm | "🏆 0.734 \| GLM Ramp + Class-Tagged GPT Sibling LM" (listing score 0.744). Current v12 = public 0.744 + Kimi-K3 referenced likelihood member; v2 = original class-tagged GPT LM notebook (author 0.733) | captured | current version 12; last run Dec 13, 7:58 AM CT | Wed Dec 16, ~9:15 AM | Tada; code diff by SM's Claude | discussion-watch.md follow-up; findings.md "The 0.744's Kimi vote may be a no-op on the hidden test" |
| DS-sanpier/ntl-classlm-gpt4 | Class-Tagged GPT Sibling LM dataset | captured (already an input of our 0.743 / 0.744 forks; dataset page itself not loaded) | unknown | Wed Dec 16, ~8:00 AM | Tada | discussion-watch.md, follow-up section; forks/0-743..., forks/0-744... |
| N-ozertuu/0-730-residual-sibling-gating-pb115-hybrid | "0.730+ \| Residual Sibling Gating + PB115 Hybrid" (listing 0.744). v148, replay of dennis6886 V42 / lightningv08 V65 with ATLAS 0.40->0.44; own audit: 5 answers changed, +0.074 pp, bootstrap includes zero | reviewed | v148 run ~Wed Dec 16, ~8:35 AM CT | Wed Dec 16, ~9:30 AM | Tada | discussion-watch.md |
| N-areebbb/0-744-every-model-leaves-a-fingerprint | "0.744 \| Every Model Leaves a Fingerprint". Page shows V47 of 53 (exact replay of V42); listing updated ~3h before check, newer version not visible logged out | reviewed (V47) | listing updated ~Wed Dec 16, ~6:30 AM CT | Wed Dec 16, ~9:30 AM | Tada | discussion-watch.md |
| N-ramprasadatluri/name-that-llm-multi-backbone-hybrid-ensemble | Multi-Backbone Hybrid Ensemble (0.744). v8 "Subset DP", same settings as V42 replay, extra unused-looking stylometry dataset input | reviewed | v8 run ~Tue Dec 15, ~10:30 PM CT | Wed Dec 16, ~9:30 AM | Tada | discussion-watch.md |
| N-proamari/ntl-the-line-up-who-is-mistaken-for-whom; N-zehaozhao/ntl-v36-nexact18-0-744-base | proamari: confusion EDA (char TF-IDF 0.307 OOF) + unchanged dennis6886 V42 submission, best 0.737 (V6); zehaozhao: V42 child testing ATLAS 0.48 / MIX_FROM 6, unscored | reviewed | proamari V7 ~3:33 PM CT Dec 16; zehaozhao V1 ~2:15 PM CT Dec 16 | Wed Dec 16, ~4:15 PM | Tada | discussion-watch.md not updated (not useful) |
| DS-crtproduction/name-that-llm-open-pool | Open Pool (v22, 478,404 passages per snippet) | tried (used in our analyses) | unknown | Dec 15-16 | SM, GB, Tada | findings.md (gemini-3.7 pool forensics) |
| N-banany338/name-that-llm-0-744-explained-readers-glm-kimi (follow-up); N-banany338/name-that-llm-0-743-small-experiments-explained; N-lbjyang/ntl-744-atlas-0-44-v42-verbatim; low/unscored: davidalejandrojorge/ntl-frontier-plus, ghazarosbarseghyan91/name-that-llm-three-readers-hard-labels, kozykappa/ntl-atlas-prompt-matching-kimi-refinement | banany338 0.744-explained page now shows Public Score 0.738 (best still 0.744 V11) after a run at 4:40 PM CT Dec 16, so the n_exact 5->7 change (V12) most likely did not help (version number not shown logged out); 0.743 small-experiments best 0.743 V7, re-run 4:38 PM CT; lbjyang = verbatim V42 ATLAS 0.44 copy, unscored; frontier-plus 0.733, three-readers 0.477, kozykappa 0.730 | reviewed (pages via web; Kaggle API listing) | banany338 runs 4:38-4:40 PM CT Dec 16 | Wed Dec 16, ~5:15 PM | Tada | discussion-watch.md not updated (not useful) |
| N-kalidenaiarys/gemini-flash-after-atlas-paired-error-audit | V10 guarded Gemini 3.7 vs 3.8 Flash review after ATLAS; training replay only, awaiting evaluation | reviewed | run Thu Dec 17, 6:29 AM CT | Thu Dec 17, ~7:35 AM | Tada | discussion-watch.md |
| N-cosmorin/* (about 20 "How to Reach 0.744 in NTL" editions, e.g. sibling-lab-x-neon, calibration-deep-dive, dense-rows-fix); N-csvyyds/ntl-745-cosmorin-w045-fork; N-rahulkrttty/ntl-v17-cosmorin-0-744-calibration-deep-dive | same 0.744 code (dennis6886 V42 / lightningv08 V65, ATLAS 0.44), cosmorin measured 0.744 ref 59944351; "745" title unverified | reviewed (source diff) | runs overnight to Thu Dec 17, 7:26 AM CT | Thu Dec 17, ~7:35 AM | Tada | discussion-watch.md |
| N-piloli/ntl-fork0744-*, N-bigbag1983/ntl-fork0744-*, N-kagglebbgg/ntl-fork0744-*, N-ztyz11/ntl-probe*, N-alaricer/ntl-v65-s1-*, N-lbjyang/ntl-744-*, N-dushiqi2026/*, N-hhhhhhyc/*, N-huanansu/*, N-zehaozhao/ntl-v37-* | overnight forks/variants of the 0.744 or aikhmelnytskyy tie-break code (CL6_M, ATLAS weight, Qwen3-14B readers); no score in text | reviewed (source diff) | overnight Dec 16-17 | Thu Dec 17, ~7:35 AM | Tada | discussion-watch.md |
| N-aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl | **Ported LoRA24 + cl5 tie-break onto paysis 0.752 (`r27`) base** (end-of-run GPUs, `min(30m, 9h-15m left)`, unscored; Best Score still shows 0.744 V40) | reviewed (source diff) | run Thu Dec 17, 4:54 PM CT | Thu Dec 17, ~5:10 PM | Tada | discussion-watch.md |

### Other sources
| id | what | status | checked (CT) | who | notes live in |
|---|---|---|---|---|---|
| W-https://autoresearch-arena.github.io/contests/name-that-llm/ | public submission ledger vs matched controls | reviewed | Wed Dec 16, ~7:50 AM | Tada | discussion-watch.md |
| W-github Dana-Lev/name-that-llm, Nurlybay/Kaggle-name-that-llm, Rjaat/name-that-llm, YeshwanthUdayshankar/name-that-llm (TF-IDF baseline), PiKa919/kaggle-name-that-llm (best LB 0.661) | public repos | seen | Wed Dec 16, ~7:50 AM; ~3:20 PM | Tada | discussion-watch.md |
| D-769262 | CHERRYPASHKA, "Do non-Qwen readers add diversity? A null result on public OOFs (Mistral, OLMo2, Llama3)", posted Thu Dec 17 9:48 AM CT, 0 comments: non-Qwen 7-8B readers -0.0005 CV (CI -0.006 to +0.005), same as a Qwen control; also says grouping test by predicted prompt cost 0.027 LB (0.690 -> 0.663). Author solo at 0.744, open to a merge | reviewed | Thu Dec 17 9:48 AM CT | Thu Dec 17, ~10:20 AM | Tada | confirms findings.md (Llama/Qwen add-ons ~0) and findings-gemini prompt-group LB loss; no write-up |
| D-762971 (reply) | 益田幸太 reply Thu Dec 17 9:30 AM CT: rules question (3.6.b/3.6.c/3.14.a) on adapting one component of a public notebook; no organizer answer yet | reviewed | Thu Dec 17 9:30 AM CT | Thu Dec 17, ~10:20 AM | Tada | watch for an organizer answer |
| N-csvyyds/ntl-745-cosmorin-w050-fork; N-csvyyds/ntl-745-cosmorin-w048-fork | cosmorin 0.744 replay with ATLAS WEIGHT 0.44 -> 0.50 / 0.48 (the only diff); "745" is in the title only, no score visible via API or logged-out page | reviewed (source) | run Thu Dec 17 9:43 AM CT | Thu Dec 17, ~10:20 AM | Tada | same sweep as dennis6886 V43 (0.48); recheck score |
| N-monya1/ntl-0-744-ensemble-claude-5-lora-clm-tie-break | 0.744 base + new Qwen3-4B LoRA class-tagged CLM for the 5 Claude siblings (fold-0 balanced acc 0.433), blend 0.25, <=25% flip guard; trained with an external pool; unscored | reviewed (source) | run Thu Dec 17 9:40 AM CT | Thu Dec 17, ~10:20 AM | Tada | idea only until scored |
| D-769318 | Imran Khan: LB noise simulation, public SD ~0.010-0.012, public-private swing < ~0.02, ~0.0075 paired gain for 95% ordering | reviewed | Thu Dec 17 11:37 AM CT | Thu Dec 17, ~12:15 PM | Tada | discussion-watch.md |
| D-769307; D-769304 | Rajueded "0.74 vs 0.84" question with null results (matches ours); naminorin 0.744 cosmorin fork | reviewed | 11:18 AM / 11:15 AM CT Dec 17 | Thu Dec 17, ~12:15 PM | Tada | discussion-watch.md (one line) |
| N-zehaozhao/ntl-v38-clm-claude; N-ik786786/name-that-llm-how-noisy-is-the-leaderboard | zehaozhao: Claude class-tagged CLM on dennis6886 V42, unscored; ik786786: noise analysis for D-769318 | reviewed (source / post) | run 11:59 AM / 11:27 AM CT Dec 17 | Thu Dec 17, ~12:15 PM | Tada | discussion-watch.md |
| N-kirilltym/glm-kimi-atlas-which-vote-changed-the-score (V50-V54) | rerun 12:12 PM CT Dec 17; scored base still V47 0.744; V50 style-confirm late switch 0.728, V51 require both votes 0.740, V54 1%-capped final check 0.743; explains how a 1% cap can move 0.015 | reviewed | 12:12 PM CT Dec 17 | Thu Dec 17, ~1:15 PM | Tada | no write-up: all variants below 0.744 |
| N-gatewood/ntl-runtime-risk-9-hour-rerun-survival-public-lab; N-gatewood/ntl-sibling-specialist-survey-public-verified-lab; N-gatewood/ntl-claude-panel-sibling-specialist-public-lab (+2 more gatewood labs) | analysis notebooks: their verbatim cosmorin 0.744 fork got no score (hidden rerun exceeded runtime, ref 59988663); aikhmelnytskyy tie-break fork 0.743 completed; GLM stage budgeted 8.8 of 9 h; proposes max-cover 0.40 -> 0.30 (unmeasured) | reviewed | 12:21-12:32 PM CT Dec 17 | Thu Dec 17, ~1:15 PM | Tada | matches our own timeout findings (claims.md r60 / killtest); no write-up |
| N-paysis/ntl-743-pub27lp20 | **Public 0.752 (V1)** — V65 + Qwen3.8-27B NF4 reader (`r27_stage.py`, w=2.0); 5 new `p27lp*a45` sweeps + `banany338` V11 port (all unscored) | reviewed | run Wed Dec 16 3:49 AM CT (sweeps/port Thu Dec 17 3:23-3:29 PM CT) | Thu Dec 17, ~4:15 PM | Tada | discussion-watch.md |
| N-msp2901/ntl-assembly-fonly64 | V65 (no `r27`, ATLAS 0.40) + zero-inference post-GLM `Fable-GLM K4` PB115 logit correction (gain 0.75, claims +0.0037 CV; unscored) | reviewed (source diff) | run Thu Dec 17, 4:22 PM CT | Thu Dec 17, ~5:10 PM | Tada | discussion-watch.md |

## Check log
| checked (CT) | who | what was checked | result |
|---|---|---|---|
| Mon Dec 14 | SM's browser Claude session | Discussion tab, ~20 of 30 latest threads opened | findings.md "Discussion scan (SM via a browser Claude session, Dec 14)"; some points in the pasted report were not copied into findings.md |
| Wed Dec 16, ~7:50 AM | Tada | Leaderboard ?search=lco, discussion list (default and sort=published), Code tab by score | discussion-watch.md; no public notebook above 0.744 |
| Wed Dec 16, ~8:00 AM | Tada | sanpier notebook (current v12) and its v2 copy | discussion-watch.md follow-up; Kimi referenced-member change is new to the repo |
| Wed Dec 16, ~9:15 AM | SM's Claude | sanpier v12 code diffed vs our 0.744 fork | only change is the Kimi stage; 0.744 Kimi vote is all-or-nothing and gates fuse_pair; findings.md |
| Wed Dec 16, ~9:30 AM | Tada | Discussion list (sort=published), Code tab by score, ozertuu / areebbb / ramprasadatluri notebooks | no new threads since ~7:30 AM; no notebook above 0.744 (18 at 0.744, mostly forks of one V42 replay); the three 0.744 notebooks add nothing beyond ATLAS 0.40->0.44 |
| Wed Dec 16, ~10:15 AM | Tada | Discussion list, Code tab by score, alexchilton / kirilltym / dennis6886 notebooks | no new threads; still nothing above 0.744; kirilltym class-LM agreement gate and ATLAS cliff worth noting; banany338 listing updated ~9:25 AM, not re-read |
| Wed Dec 16, ~11:15 AM | Tada | Discussion list, Code tab by score, banany338 V12, flexonafft V63 | no new threads; nothing above 0.744; banany338 n_exact 7 pending; flexonafft robust paired calibration at 0.744; no ping |
| Wed Dec 16, ~12:15 PM | Tada | Discussion list, Code tab by score, banany338 V12, piloli forks | no new threads; nothing above 0.744; kirilltym gate notebook now lists 0.744; banany338 V12 still scoring |
| Wed Dec 16, ~1:30 PM | Tada | Discussion list, Code tab by score, kirilltym V48, aikhmelnytskyy V43, banany338 V12 | no new threads; nothing above 0.744; kirilltym V48 reports Kimi 0.15 = 0.739 on LB; aikhmelnytskyy V43 CL6_M 0.25->0.3 unscored; no ping |
| Wed Dec 16, ~2:15 PM | Tada | Discussion list (published + comments), Code tab by score, aikhmelnytskyy V43, kirilltym V48, banany338 V12 | no new threads or replies since ~1:25 PM; nothing above 0.744; no new versions; all three still unscored; no ping |
| Wed Dec 16, ~3:20 PM | Tada | Discussion list (published + recent comments), Code tab by score, kirilltym V49, aikhmelnytskyy V43, banany338 V12, web search + 2 public GitHub repos | no new threads or replies since ~11:15 AM; nothing above 0.744; kirilltym V49 is a CPU-only ATLAS analysis, unscored; aikhmelnytskyy and banany338 unchanged; repos are low-score baselines; no ping |
| Wed Dec 16, ~4:15 PM | Tada | Discussion list (published + recent comments), Code tab by score, Kaggle API kernel list (dateRun, scoreDescending), proamari V7, zehaozhao V1 | no new threads or replies since ~11:15 AM; top score still 0.744; two new notebooks are not useful (0.737 EDA fork; unscored ATLAS 0.48 test); no ping |
| Wed Dec 16, ~5:15 PM | Tada | Kaggle API: competition_list_topics (all 200 topics, lastCommentPostDate), kernels list (dateRun, scoreDescending); pages for banany338 x2, lbjyang, frontier-plus, three-readers, kozykappa; web search | no new threads or replies (latest activity 11:01 AM CT); top score still 0.744; banany338 0.744-explained now public 0.738 after its 4:40 PM CT run (n_exact 7 likely no gain); lbjyang verbatim copy; nothing useful new; no ping |
| Thu Dec 17, ~7:35 AM | Tada | Kaggle API: competition_list_topics (all 200 topics), kernels list (dateRun, scoreDescending), source pulls of ~35 recently run notebooks, D-768425 / D-768488 / D-752197 comments; web search | no new threads; new replies not useful; nothing public above 0.744; kirilltym neighbour-reply edition and banany338 V13-V15 unscored in text; no ping |
| Thu Dec 17, ~9:15 AM | Tada | Kaggle API: competition_list_topics (all 200 topics), kernels list (dateRun, scoreDescending); D-768425 new reply (7:44 AM CT); pages for hazard1919 0.743 / katsudonchan / mrkunkun "Verified Public Lab" notebooks, banany338 small-experiments (best still 0.744 V8); ~35 new cosmorin 0.744 editions | only new reply is the D-768425 author (TF-IDF baseline 0.340) picking final submissions; new notebooks are 0.743/0.744 replays (35-38 s runtime); nothing public above 0.744; no ping |
| Thu Dec 17, ~10:20 AM | Tada | Kaggle API: competition_list_topics (all 200 topics), topics show / topic-messages D-769262 and D-762971, kernels list (dateRun, scoreDescending); source pulls csvyyds w050/w048, monya1 Claude-5 CLM, cosmorin silver; web search | 1 new thread (D-769262, non-Qwen readers null result, confirms what we have) and 1 rules reply (D-762971); new notebooks: ~20 more cosmorin 0.744 editions, csvyyds ATLAS 0.48/0.50 sweeps titled "745" (unscored), monya1 Claude-5 CLM tie-break (unscored); nothing verified above 0.744; no ping |
| Thu Dec 17, ~11:10 AM | Tada | Kaggle API: competition_list_topics (all 201 topics), D-768425 latest comments, kernels list (dateRun, scoreDescending) | only new activity: cosmorin thank-you reply on D-768425 (11:04 AM CT, low-score TF-IDF thread); new notebook runs are 9 more cosmorin 0.744 editions and an evgendvorkin EDA; score order unchanged, nothing above 0.744; no ping |
| Thu Dec 17, ~12:15 PM | Tada | Kaggle API: competition_list_topics (all 204 topics), topic-messages D-769318 / D-769307 / D-769304, kernels list (dateRun, scoreDescending), zehaozhao v38 source | 3 new threads; D-769318 LB-noise estimate written up (relevant to final picks); new notebooks: zehaozhao Claude CLM (unscored), no new cosmorin runs; score order unchanged, nothing above 0.744; ping |
| Thu Dec 17, ~1:15 PM | Tada | Kaggle API: competition_list_topics (204 topics), kernels list (dateRun, scoreDescending), source pulls kirilltym V54, gatewood runtime / sibling labs | no new threads or replies since 11:37 AM CT; kirilltym V50-V54 all below 0.744; gatewood labs confirm runtime-timeout risk we already track; sameershaikh27 EDA notebooks not relevant; score order unchanged, nothing above 0.744; no ping |
| Thu Dec 17, ~2:15 PM | Tada | Kaggle API: competition_list_topics (204 topics), D-768425 latest comment, kernels list (dateRun, scoreDescending), source pulls areebbb (rerun 1:26 PM CT), pedrowesterhout kimi-atlas | only new reply: D-768425 author made his 0.340 TF-IDF notebook public (1:35 PM CT); areebbb rerun is the same V42 replay text; pedrowesterhout is a copy of lightningv08 V65; score order unchanged, nothing above 0.744; no ping |
| Thu Dec 17, ~3:15 PM | Tada | Kaggle API: competition_list_topics (204 topics), D-768425 latest comment, kernels list (dateRun, scoreDescending), source pulls prvsiyan beauty-in-residual-voices, kalidenaiarys fable-vs-glm V10, tanimationtv starter | no new threads; only new reply is a thank-you on D-768425 (3:07 PM CT); prvsiyan (2:38 PM CT run) is a lightningv08 V65 reuse claiming public 0.744, kalidenaiarys Fable-vs-GLM V10 is 0.743/0.744, tanimationtv is a small starter; score order unchanged, nothing above 0.744; no ping |
| Thu Dec 17, ~4:15 PM | Tada | Kaggle API: competition_list_topics (204 topics), kernels list (dateRun, scoreDescending), source pulls + Kaggle pages for paysis pub27lp20 + 5 p27lp*a45 sweeps, banany338 small-experiments V11, provocateur100 x2 | no new discussion threads/replies; **NEW PUBLIC CEILING 0.752**: paysis/ntl-743-pub27lp20 (V1, stale 743 title) adds Qwen3.8-27B NF4 reader (`r27_stage.py`, w=2.0) to V65; banany338 V11 ports it byte-identical (unscored); paysis launched 5 ATLAS=0.45 / r27 w=1.5-4.0 sweeps (unscored); written up; ping |
| Thu Dec 17, ~5:10 PM | Tada | Kaggle API: competition_list_topics (204 topics), kernels list (dateRun, scoreDescending), source pulls + Kaggle pages for aikhmelnytskyy (4:54 PM CT), msp2901 fonly64 (4:22 PM CT), paysis 5 sweeps, banany338 V11; web/GitHub search | no new discussion threads/replies; ceiling still 0.752 (`paysis` sweeps & `banany338` V11 still unscored); **NEW**: `aikhmelnytskyy` ported LoRA24+cl5 tie-break onto paysis 0.752 (`r27`) base (unscored, 9h-15m cap); `msp2901/ntl-assembly-fonly64` adds zero-inference post-GLM Fable-GLM K4 PB115 correction on V65 (unscored); written up; ping |

- Reference (Tada, Wed Dec 16, ~4:30 PM CT): `docs/kaggle-cli.md` describes the Kaggle CLI/API for leaderboard CSVs, our submission status, discussion topics/comments (the Python API gives `lastCommentPostDate`), and notes that notebook scores are not in the CLI output.

- Models tab scan (Tada, Thu Dec 17, ~7:55 AM CT): `docs/models-tab-scan.md` lists the competition-tagged Kaggle model hub uploads and verdicts on adding one as an extra vote.
