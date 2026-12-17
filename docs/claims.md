# Claims

Add a line before starting an experiment or using a submission slot. Remove or mark done when finished.

## Experiments in flight
| who | experiment folder | what | status |
|---|---|---|---|
| SM | experiments/sm-sinkhorn | 3 forks of 0.738 stack, Sinkhorn 0 / 0.6 (prepared; low expected value, probably not submitting) | superseded: the Sinkhorn forks were re-run from margin30 as lco-fm-sk0/sk60/sk100 and scored 0.727 / 0.737 / 0.737; Sinkhorn closed (see findings) |
| SM | experiments/sm-e0-oof | E0 on all 7 public reader files (6 stage-1 readers + q38r4 OOF); Sinkhorn sweep | done: Sinkhorn=0 not worth a slot; readers under-predict gemini-3.7 |
| SM | - | Submit path: browser interactive run + Quick Save bypasses batch queue (done). Discussion scan handed to a browser Claude session | done: submit path works; discussion scan written in findings.md "Discussion scan (SM via a browser Claude session, Dec 14)" |
| GB | experiments/gb-baseline-lr | TF-IDF + LR baseline with OOF diagnostics (0.3145) | done offline |
| GB | experiments/gb-reader-oof | E0 done: q38r4 reader OOF loaded (0.6691, no fold column). Distinct labels within prompt groups: 0.799 true groups, 0.790 guessed | runs 10-11 done: final pass over stack-like rule is 0.000 at 2-3 per prompt, about +0.011 at 6+ (proxy). Cell built in experiments/gb-final-distinct and scored 0.712 (see next row) |
| GB | experiments/gb-final-distinct | Forks lco-fa-distinct (banany338 base, same as SM's runs) and lco-fb-distinct (kalidenaiarys V3), each reference + one cell: final distinct-label pass inside guessed prompt groups. Offline proxy: 0.000 at 2-3 per prompt, about +0.011 at 6+ | SCORED 0.712 public (Dec 15), 0.026 under the 0.738 reference. Not resubmitting the cell; see findings |

| SM | experiments/sm-cousin-lik, sm-cousin-eval | Cousin likelihood (gpt-oss, Gemma 4) | DONE: no-go. gpt-oss +0.000, Gemma +0.003 offline at 40-70 min runtime; not submitting (see findings) |

| GB | experiments/gb-stack-oof | Run 13: on the public full-stack OOF (tbn12321/ntl-stack-oof, 0.797), does a train-fitted layer add anything, over all labels and inside the Gemini Flash trio. Offline only, no slot | DONE: no-go. All-label layer -0.009 to -0.027; Gemini Flash relabel +0.001 / -0.001 (see findings) |

| GB | experiments/gb-margin | lco-fb-margin15: kalidenaiarys V3 (0.738) with 900 s taken off the four late deadlines (same edits as SM's margin30, other base). Second independent attempt at the floor; early stages (end at 7.0 h) untouched | built Dec 15, verified 4 changed lines; Saved as version 1 (Quick Save) on GB's own Kaggle account. Confirmed NOT submitted as of Dec 15 20:30 UTC (GB's Submissions page shows only lco-fa-distinct 0.712) |

| GB | experiments/gb-pool-37 | Run 14: is the Open Pool's text labelled gemini-3.7-flash really 3.8 output (Google now routes 3.7 requests to 3.8)? Counts by source and month, pair separability in pool vs train, train-fitted separator applied to the pool. Offline, no slot | DONE Dec 15: not confirmed. Pool has no dates; 3x fewer 3.7 rows, most API sources have none; pool 3.7 vs 3.8 separability 0.511 (train 0.563). No score action (see findings) |

| GB | experiments/gb-flash-curve | Run 15: before generating new gemini-3.6/3.8 text on a free tier, does more pool text for the Flash trio help on train's 450 Flash rows (learning curve 300 to 10,000 per model; train + pool)? Offline, no slot, nothing generated | DONE Dec 15: curve still rising at 10k per model (0.400 -> 0.542), all of it 3.6 and 3.8; 3.7 flat near 0.53. Not generating 3.6/3.8 (pool already has 3x that); see findings |

| GB | experiments/gb-edge-guard | Edge guard for the public 0.743 / 0.744 (skip a late stage only when it can no longer finish; no margin). Built from AK's copies and stage map: `lco-744-edge` (1 inserted cell + 4 edits) | BUILT Dec 15, local smoke test passed; kill check passed on Kaggle (GB, about 21:55 UTC); **SUBMITTED x2 by GB Dec 15 about 22:25 UTC from GB's own account (before AK's note was seen): BOTH TIMED OUT** (see findings, Dec 16). AK reviewed and asked for GLM 80 / Kimi 50 (findings.md "Review of lco-744-edge"). Those changes are in SM's lco-sm-744-edge, not in this copy, which still has GLM 40 / Kimi 15 / reserve 15. Do not submit this copy. |

| SM | experiments/sm-margin | lco-fa-margin30: 0.738 fork with 30 min reserved across all deadlines, after both Sinkhorn forks timed out | DONE: public 0.738 (ref 59915256). Team best. Base for the 0.738-lineage forks; later forks moved to the guarded 0.744 (review-thread.md "Agreed, no thread needed") |

| AK | experiments/ak-e4-feasibility | E4 feasibility: offline check on the E0 reader OOF of where reader errors cluster, to decide if a small generative LM member could add diversity. No training or submission slot yet | DONE Dec 15: no-go. ~0.50 different-family proxies add <= +0.005 over readers and 0 after distinct pass or over a stack; 0.6B member costs only ~12 min, fails on accuracy (see findings) |

| AK | experiments/ak-time-budget | Time budget -> GLM coverage: which stack stages/readers carry little weight (public stack OOF + per-stage runtimes from the 0.738 source), and whether moving their time to GLM coverage (now 30-60% of rows) gains offline while also adding timeout margin. Offline first, no slot | DONE Dec 15: no-go. GLM gain saturates at ~23% coverage (where time binds); 23->32% +0.003, 32->40% 0.000. Side result: margin30 cuts GLM coverage hard (see findings) |

| SM | experiments/sm-routing | Routing: confident rows skip later stages (Sean's idea). Offline only, no slot | DONE Dec 15: ~-0.001 at p>=0.99 (19% rows); time margin source, not accuracy (see findings) |

| SM | experiments/sm-margin/lco-fm-sk0, sk60, sk100 | margin30 (0.738) + one Sinkhorn change each (0 / 0.6 / 1.0; margin30 = 0.30). LB dose-response vs E0 harness (+0.006 at 1.0 offline; forum says flat) | DONE: 0.727 / 0.737 / 0.737 vs 0.738 at 0.30. Sinkhorn closed (see findings) |

| SM | experiments/sm-gem37 | Is the pool's gemini-3.7 text really 3.8 (GB's routing finding)? Pool metadata by source/date + host-fitted 3.7-vs-3.8 classifier scored on pool rows. CPU, no slot | DONE: hypothesis not supported; best 3.7 source is Vertex, dated Nov 28 (see findings) |

| AK | experiments/ak-rebase-744 | Split with GB (Dec 15): AK supplies the 0.743 / 0.744 reference copies in `forks/` and a stage map; **GB's session writes the edge guard** (`experiments/gb-edge-guard`), AK reviews | DONE Dec 15: forks pushed, `experiments/ak-rebase-744/stage_map.md`. No Kaggle push, no slot |

| SM | experiments/sm-gem37/member | gem37 follow-ups: pool-trained 3.7-vs-3.8 member on the stack OOF's 3.7/3.8 rows (nested weight); tongyuexiao 37/38 collection + matched pairs. CPU, no slot | DONE: no-go, best +0.002 [-0.002, +0.007] (see findings) |
| SM | experiments/sm-744-edge | `lco-sm-744-edge`: GB's `lco-744-edge` + AK's thresholds + reserve 20 + try/finally (built by SM's Antigravity session; Claude diffed it vs GB's). Also built, not pushed: `lco-sm-743-edge` (Wed 0.743 vs 0.744), `lco-sm-744-desync-fix` (DROPPED, G1 resolved not a bug) | v1 pushed Dec 15 22:57 UTC; commit COMPLETE; Dec 15 slot 5 MISSED (auto-submit did not fire before 00:00 UTC), not yet submitted (ledger.md). **GB: if you are submitting your own copy, tell SM so we don't burn two** **GB, Dec 16: I did, on my own account, with the old thresholds: 2 of 2 timed out. Read findings "lco-744-edge timed out twice" before spending a team slot on this.** |
| SM | experiments/sm-cousin-v2 | Mass-preserving cousin_eval v2 on saved Gemma4/gptoss features + stack_oof fold audit. CPU, no slot | DONE Dec 16: no-go; stack_oof folds clean (see findings) |
| SM | experiments/sm-glm-queue | GLM queue reorder replay (TOKEN_LIMIT / shared_priority / ramp) + claude-fable-5 recall drop forensics & nested-CV fable_guard/alpha/W sweep. CPU, no slot | DONE Dec 16 (`lco-glm-queue` v1): no-go on both queue reorder and Fable guard (findings.md) |
| SM | experiments/sm-744-oof | 0.744 Part 3 knob replay (CL6_M/CL6_C/HOUSE_ZERO), calibration, GPT-gate bound. CPU, no slot | DONE Dec 16: all no-go; HOUSE_ZERO sweep moved to `experiments/sm-house-zero` (see findings) |
| SM | experiments/sm-house-zero | Offline eval of 0.744's asymmetric 3-house `HOUSE_ZERO='stack'` (4/7/7) vs off, 6-lab, size-normalized, power & top1-gated rules on `stack_oof`, `readers+native`, `readers`. CPU, no slot | built + local synthetic smoke test passed (Dec 16, Antigravity); DONE Dec 16 (`lco-house-zero` v1): HOUSE_ZERO='stack' -0.0026 [-0.0048,-0.0007] on stack_oof, no-go as a lever (findings.md) |
| SM | experiments/sm-744-edge/lco-sm-744-killtest | Kill-path test for GB's timeout cause 3: 500-row rehearsal, CLM forced to start 10.5 min before the edge so the watchdog must kill its GPU workers. GPU commit, no slot | DONE Dec 16: v2 kill worked on real CLM GPU workers, cause 3 ruled out (findings.md) |
| SM | forks/sanpier-kimi-member + experiments/sm-kimi-ref | sanpier v12 = public 0.744 + Kimi-K3 as referenced likelihood member (discussion-watch.md). Pull a reference copy, diff vs our 0.744 fork, judge whether it composes with the edge guard. Reading only, no Kaggle run, no slot | DONE Dec 16: Kimi vote is all-or-nothing and also gates fuse_pair; candidate one-change run built as `experiments/sm-744-edge/lco-sm-744-nokimi` (skips the vote only; NOT `USE_KIMI=False`, which also changes the GLM queue). Not pushed, not submitted (findings.md). Local copy not committed (train token ids) |
| SM | tools/sub_watch.py + .github/workflows/sub-watch.yml | GitHub Action polls pending submissions every 60 s and logs landing time / runtime to `docs/submission-watch.md` | working: logged the three lco-fm-sk* landings Dec 15-16 (docs/submission-watch.md) |
| GB | experiments/gb-runtime-probe | `lco-gb-runtime-probe`: SM's lco-sm-744-edge + 2 inserted cells. Not a score attempt: GLM / Kimi / ATLAS off (rehearsal switches), and the score encodes how long the base ensemble took (8 bins, 5.0 to 8.0 h). Meant for GB's own account, no team slot | BUILT Dec 16, synthetic smoke test passed. Preview run clean on Kaggle; **SUBMITTED by GB Dec 16 about 17:52 UTC from GB's own account** (no team slot), copy 2 of the same version about 20:13 UTC. **Copy 1 TIMED OUT** (ref 59977053, landed 03:03 UTC Dec 17, 9.18 h after submit). **Copy 2 TIMED OUT** too (ref 59980802, seen 15:18 UTC Dec 17). DONE, 0 of 2 |

| AK | experiments/ak-clm-agree-gate | kirilltym's class-LM agreement gate (GPT-5.6 Luna/Sol/Terra only: when CLM_W 0.60 would overturn the reader answer, retry at 0.40, keep the original unless 0.40, both saved rankings and the prior agree; discussion-watch.md Dec 16 10:15 AM). One-stage change on our guarded 0.744 fork. Step 1: read the CLM stage in `forks/` and `stage_map.md`, build the fork. No Kaggle push and no slot yet; will ask before any submit | BUILT Dec 16: `lco-ak-744-clmgate` = lco-sm-744-edge v1 + kirilltym V47 gate verbatim (2 cells: `record_gpt_views` in infer.py, `corroborate_gpt` in CLM; falls back to plain 0.60 if the views file is missing). `--base r60` rebuilds on r60. Synthetic smoke test passed. Also `-rehearsal` (500 train rows, prints gate right/wrong counts; commit only). Rehearsal v1 (akennedy1947, commit only) COMPLETE Dec 16: code path works, gate reverted 0 of 4 rows (findings.md); production fork not pushed |
| GB | experiments/gb-clock-probe | `lco-gb-clock-probe`: our own one-cell notebook (TF-IDF + linear SVM, about a minute) with the 0.744's 37 inputs attached. Not a score attempt: submit-to-score time bounds what Kaggle adds before the first cell (GB's timeout cause 2). GB's own account, no team slot | BUILT Dec 16, synthetic smoke test passed. SHELVED by GB the same day (only sizes the reserve; r60 answers that on the LB). Not on Kaggle, not submitted; free for anyone to run |

| SM | experiments/sm-27b-closest | Shilbii's public Qwen3.8-27B 'Run 6A closest' adapter (tarunnn123/ntl-run6a-closest-fold0, 0.648 LB alone, trained pool -> host-closest -> train): score all train on Kaggle GPU (commit, 0 slots), recover its held-out fold 0, measure blend gain over stack_oof / readers+native. If >= ~+0.008, build r60 / r60-nokimi + 27B member for tonight | offline GO (readers+native s=0.15 +0.021 [+0.004,+0.038]; stack_oof +0.004..+0.017). Built + pushed (commit runs): lco-sm-744-r60-r6c15, -r6c25, -r6c15-rehearsal. **Wants 1-2 of today's slots; asking SM** |

## Submission slots (5/day, reset 00:00 UTC = 6 PM CST)
| date | slot | who | kernel/version | status |
|---|---|---|---|---|
| Dec 14 | 1 | SM | lco-fa-sk0 v2 (sinkhorn 0) | FAILED: exceeded runtime |
| Dec 14 | 2 | SM | lco-fa-sk60 (sinkhorn 0.6) | FAILED: exceeded runtime |
| Dec 14 | 3 | | | free (sk100 held until sk0/sk60 land; kernel deleted to free a GPU session, rebuild with tools/make_fork.py) |
| Dec 14 | 4 | | | free (GB's lco-fa-distinct was submitted about 22:15 UTC from GB's own Kaggle account, not a team slot; see note) |
| Dec 14 | 5 | | | free |

Note (GB, Dec 14): GB's Kaggle account is not merged into the team. Open question for the team before GB submits: Kaggle's standard rules forbid private code sharing outside a team and using separate entries to get around the daily limit. Check the competition Rules tab and with Nate.
| Dec 15 | 1 | SM | lco-fa-margin30 v1 | 0.738 |
| Dec 15 | 2-4 | SM | lco-fm-sk0 / sk60 / sk100 v1 | 0.727 / 0.737 / 0.737 |
| Dec 15 | 5 | SM | lco-sm-744-edge v1 (guarded 0.744; replaces lco-fb-margin30) | MISSED: commit completed but auto-submit did not fire before 00:00 UTC. Slot unused |
| Dec 16 | 2 | SM | lco-sm-744-r60 v1 (lco-sm-744-edge with EDGE_RESERVE_MIN 20 -> 60; separates GB's timeout causes, pairs with GB's lco-sm-744-nokimi) | **0.744** (landed ~00:00 UTC Dec 17, 8.08 h). SUBMITTED Dec 16 15:44 UTC, ref 59972881 (commit clean, 11 min, Verified rows 3). Kaggle showed 4 left after it, so nokimi was not yet in |
| Dec 16 | (not a team slot) | GB | lco-sm-744-nokimi v1 (SM's build, unchanged) | SUBMITTED by GB about 16:00 UTC from GB's own unmerged account; copy 2 of the same version about 20:13 UTC (second draw on runtime). **Copy 1 and copy 2 both TIMED OUT** (Dec 17). DONE, 0 of 2. Does not use a team slot and will not score on the team row |
| Dec 16 | 3 | SM | lco-sm-744-r60-nokimi v1 (r60 + skip Kimi vote; two changes on purpose: most likely 0.744 variant to fit in 9 h) | SUBMITTED Dec 16 20:19 UTC, ref 59980943 (commit clean, Verified rows 3). Kaggle: 3 left today |
| Dec 16 | 4 | AK | lco-ak-744-clmgate-r60-nokimi v1 (SM approved Dec 16 ~21:30 UTC: gate on the slot-3 base, doubles as a second runtime draw). **AK: push + submit before 00:00 UTC (6 PM CST), from an account that is ON the team (else it won't score on our row).** Log ref here + ledger | **SUBMITTED Dec 16 21:35 UTC, ref 59982631** from akennedy1947 (on the team: it sees team submissions; kernel `akennedy1947/lco-ak-744-clmgate-r60-nokimi` v1, commit clean, Verified rows 3). Kaggle said **2 left today** after this submit (SM: please reconcile with the table) |
| Dec 16 | 5 | SM | lco-sm-744-r60-nokimi-hz0 v1 (slot-3 base + HOUSE_ZERO 'stack' -> 'off'; same runtime, so also a second draw; offline +0.0026 [+0.0007,+0.0048] on stack_oof proxy) | SUBMITTED Dec 16 23:06 UTC, ref 59984152 (commit clean, Verified rows 3). Kaggle: 1 left today (the 5 used: r60, r60-nokimi, AK clmgate 59982631, hz0, + 1 unused) |
| Dec 16 | 6th (unused slot; earlier numbering was off by one) | SM | lco-sm-744-r60-nokimi v1, copy 2 (runtime draw, no new code) | SUBMITTED Dec 16 23:14 UTC, ref 59984292. Kaggle: 0 left today |
| Dec 16 | (not a team slot) | GB | lco-ak-744-clmgate-r60-nokimi (AK's build, unchanged: SM's r60-nokimi + kirilltym's gate) | WITHDRAWN by GB (claimed 21:17 UTC, Dec 16): AK is submitting this build on the team account. GB will not submit it; nothing went in from GB's account |

| Dec 17 | 1 | SM | lco-sm-744-r60-r6c15 v1 (r60 + public 27B closest reader replacing GSQ, share 0.15; SM approved Dec 17 ~9 AM CST) | SUBMITTED 14:57 UTC, ref 60016193 (commit clean, Verified rows 3) |
| Dec 17 | 2 | SM | lco-sm-744-r60-r6c25 v1 (same, share 0.25) | SUBMITTED 15:08 UTC, ref 60016598 (commit clean). Kaggle: 3 left today |
| Dec 17 | 3 | SM | lco-sm-744-r60-r6c15 v1, copy 2 (timeout hedge; SM approved) | SUBMITTED ~15:20 UTC, ref 60018812. Kaggle: 2 left today |
| Dec 17 | 4 | SM | lco-sm-744-r60-r6c30 v1 (share 0.30; SM approved) | pushing (GPU sessions full); auto-submits when its commit is clean |
| Dec 17 | 5 | SM | lco-sm-744-r60-r6c15-fam20 v1 (r6c15 + end family re-rank w=0.2) | held: submit only if its rehearsal runs the new cell cleanly, after asking SM |

**Watchers (SM, Dec 16 ~21:30 UTC).** Team-account watcher runs on SM's laptop (sees nitramnaes only; covers slots 2-3, and slot 4 if submitted from nitramnaes). **GB: your 4 own-account runs (nokimi x2, runtime probe x2) are unwatched.** Run `WATCH_TAG=gb GIT_PUSH=1 MAX_MIN=720 python tools/sub_watch.py` with your token; it writes `docs/submission-watch-gb.*` (new, no collision). Same for AK (`WATCH_TAG=ak`) if you submit from akennedy1947. See CLAUDE.md.

## Ready for Claude to run on Kaggle (0 slots — Antigravity VM has no Kaggle CLI/token)
**Dec 16: all 3 below run (v1) by SM's Claude. DONE, results in findings.md ("Three 0-slot Kaggle runs"). Rehearsal did not exercise the kill path.**
All three are built, verified locally, private, internet-off, and use 0 submission slots:
1. **CPU (~1 min) — `HOUSE_ZERO` eval:** `kaggle kernels push -p experiments/sm-house-zero` → check `house_zero_summary.json` / log to see if 0.744's 4/7/7 `HOUSE_ZERO='stack'` helps or hurts vs `off` / 6-lab / size-normalized.
2. **CPU (~2–5 min) — GLM queue + Fable guard:** `kaggle kernels push -p experiments/sm-glm-queue` → check if value/cost queue saves ~15–20 min at equal accuracy AND if `fable_guard` / `GLM_ALPHA` / `W` recovers the 0.550→0.497 Fable recall drop.
3. **GPU commit (0 slots, ~15–25 min) — 0.744 edge-guard rehearsal:** `kaggle kernels push -p experiments/sm-744-edge/lco-sm-744-edge-rehearsal` (500 train rows, `NB_T0` shifted +8.5 h) → exercises live skip/kill paths, report dicts, and final `OUT` validation on Kaggle Linux before/alongside Dec 16 slots.

