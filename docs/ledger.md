# Ledger

One row per pushed kernel version. Score column filled only from `kaggle competitions submissions`.

| kernel (nitramnaes/...) | ver | source | change (one) | expected | submitted | public | runtime |
|---|---|---|---|---|---|---|---|
| lco-ntl-baseline | 1 | ours | TF-IDF char1-5 + word1-2 + typography, LinearSVC, grouped CV (CV 0.3626) | 0.33-0.37 | no | | ~10 min commit |
| lco-fa-sk0 | 2 (browser Quick Save after interactive run) | banany338/name-that-llm-0-738-explained-readers-glm-kimi (0.738) | `--sinkhorn 0.30 -> 0.0` | offline -0.0014 vs w=0.30 (E0) | Dec 14 21:47 UTC, ref 59888482 | **ERROR: exceeded runtime** (status COMPLETE, blank score) | >9 h |
| lco-fb-sk0 (deleted) | 1 | kalidenaiarys/0-738-kimi-atlas-adaptive-prompts-v3 (0.738) | `--sinkhorn 0.30 -> 0.0` | 0.733-0.740 | no | | |
| lco-fa-sk60 | browser Quick Save | banany338 (0.738) | `--sinkhorn 0.30 -> 0.60` | offline +0.0038 vs w=0.30 (E0) | Dec 14 21:59 UTC, ref 59888834 | **ERROR: exceeded runtime** (status COMPLETE, blank score) | >9 h |
| lco-fa-sk100 | 1 (pushed, batch-queued) | banany338 (0.738) | `--sinkhorn 0.30 -> 1.0` | offline +0.0061 vs w=0.30 (E0) | no | | |
| lco-fa-distinct (GB's own Kaggle account, not nitramnaes) | 2 (browser) | banany338 (0.738) | one added cell: final distinct-label pass before the last `validate_submission(OUT)` | about 0.738, no change (run 11 + SM's scan: test groups small) | Dec 14 about 22:15 UTC | **0.712** (read from GB's Submissions page screenshot Dec 15, status Succeeded; not from the CLI) | under 9 h (finished) |
| lco-fa-margin30 | 1 (batch commit completed overnight) | banany338 (0.738) | reserve 1800 s in all four stack deadlines (GLM V1 8.8->8.3 h; Kimi, CLM, ATLAS -1800 s) | ~0.735-0.738 if it fits in time | Dec 15 10:56 UTC via CLI, ref 59915256 | **0.738** | finished by ~18:20 UTC (<= 7.4 h incl. any wait) |
| akennedy1947/ak-e4-feasibility (AK account) | 1 | ours (analysis, CPU) | E4 proxy blend gains on public prompt-grouped OOF; not a submission | n/a | no | | ~1 min |
| akennedy1947/ak-e4-timing (AK account) | 1 | ours (timing probe, T4) | Qwen3-0.6B 18-label likelihood cost; not a submission | n/a | no | | ~25 min (result: ~11-12 min per 4k test rows on 2 T4) |
| akennedy1947/ak-glm-coverage (AK account) | 1 | ours (analysis, CPU) | GLM-stage replay on train at coverage 0-100% (time budget -> coverage); not a submission | n/a | no | | CPU, minutes |
| lco-routing | 1 | ours (analysis, CPU) | routing feasibility on public OOF (L24 gate vs tbn12321 stack); not a submission | n/a | no | | ~1 min |
| lco-fm-sk0 | 1 | lco-fa-margin30 (0.738) | `--sinkhorn 0.30 -> 0.0` | E0 offline -0.0014 vs 0.30; forum says flat | Dec 15 21:04 UTC, ref 59936489 | **0.727** | 8.08 h submit-to-landed (sub_watch, +/-0.5 min) |
| lco-fm-sk60 | 1 | lco-fa-margin30 (0.738) | `--sinkhorn 0.30 -> 0.60` | E0 offline +0.0038 vs 0.30; forum says flat | Dec 15 21:04 UTC, ref 59936495 | **0.737** | 7.11 h submit-to-landed (sub_watch, +/-0.5 min) |
| lco-fm-sk100 | 1 | lco-fa-margin30 (0.738) | `--sinkhorn 0.30 -> 1.0` | E0 offline +0.0061 vs 0.30; forum says flat | Dec 15 21:04 UTC, ref 59936498 | **0.737** | 7.74 h submit-to-landed (sub_watch, +/-0.5 min) |
| lco-gem37 | 1 | ours (analysis, CPU) | pool gemini-3.7 provenance + host-fitted 3.7/3.8 classifier; not a submission | n/a | no | | ~3 min |
| lco-gem37-member | 1 | ours (analysis, CPU) | pool-trained 3.7-vs-3.8 member on stack OOF, nested weight; tongyuexiao collection; not a submission | n/a | no | | ~5 min |
| lco-744-edge (GB's own Kaggle account, not nitramnaes) | 1 (Save & Run All commit; preview run ended `Verified rows 3`) | aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl (0.744) | one inserted cell + 4 edits: edge guard, GB's original thresholds (GLM 40 / Kimi 15 / CLM 10 / ATLAS 10, reserve 15 min) | 0.744 +-0.002 if it fits in 9 h | Dec 15 about 22:25 UTC, **two copies of the same version** (browser, GB's account; refs not recorded) | **both ERROR: Notebook Timeout** (GB's Submissions page screenshot, Dec 16 about 15:10 UTC; not from the CLI) | > 9 h, both |
| lco-sm-744-edge | 1 | public 0.744 + GB's edge guard (`lco-744-edge`) | edge guard with AK's thresholds (GLM 80 / Kimi 50 min), `EDGE_RESERVE_MIN` 20 (+ cell [59] 15->20 min), try/finally guard release in Kimi/CLM/ATLAS | ~0.744 (guard only acts on a slow run) | pushed Dec 15 ~22:57 UTC (SM); commit COMPLETE; Dec 15 slot 5 MISSED (auto-submit did not fire before 00:00 UTC), not yet submitted | | |
| lco-cousin-v2 | 1 | ours (analysis, CPU) | mass-preserving cousin fusion on Gemma4/gpt-oss + stack_oof fold audit | | not submitted | stack_oof +0.002 [-0.002,+0.006]; no-go | 194 s |
| lco-744-oof | 1 | ours (analysis, CPU) | [45] desync replay, calibration, GPT bound, stylometry, links, em_marginals | | not submitted | all no-go (see findings) | 545 s |
| lco-house-zero | 1 | ours (Antigravity-built, SM's Claude reviewed + pushed Dec 16) | offline eval of 0.744 HOUSE_ZERO rule variants on cached OOF (CPU, aggregates only) | n/a (analysis) | no | | COMPLETE, 90 s; no-go |
| lco-glm-queue | 1 | ours (Antigravity-built, SM's Claude reviewed + pushed Dec 16) | offline GLM queue policy + Fable-guard nested-CV replay (CPU, aggregates only) | n/a (analysis) | no | | COMPLETE, 9.4 min; no-go |
| lco-sm-744-edge-rehearsal | 1 | lco-sm-744-edge v1 | `REHEARSAL_N 0 -> 500` + NB_T0 shifted -8.5 h on non-rerun (exercise edge-guard skip paths) | commit only; never submit | no | | COMPLETE, 1.8 h; skip paths only, kill not exercised |
| lco-sm-744-nokimi (run from GB's own Kaggle account, not nitramnaes) | 1 (browser: interactive Run All, then Quick Save) | lco-sm-744-edge v1 | skip the Kimi vote cell only (`if False and USE_KIMI ...`); GLM queue unchanged (`NTL_KIMI=1` kept, since `USE_KIMI=False` would also reorder GLM) | same answers as lco-sm-744-edge if sanpier's 'cap fires on hidden test' holds; ~50-80 min less runtime | Dec 16 about 16:00 UTC by GB from GB's own account (time as reported by GB, ref not recorded); one copy | pending | |
| lco-sm-744-r60 | 1 | lco-sm-744-edge v1 | `EDGE_RESERVE_MIN 20 -> 60` (+ matching tie-break `20*60 -> 60*60`) | 0.740-0.744 if it fits in 9 h | Dec 16 15:44 UTC, ref 59972881 | | |
| lco-sm-744-killtest | 1 | lco-sm-744-edge-rehearsal v1 | global shift 8.5 h -> 0; in rehearsal only, NB_T0 reset right before the CLM guard so CLM starts with 10.5 min before the edge (tests GB's cause 3: does the watchdog kill real GPU workers) | commit only; never submit | no | | running |

Notes
- Forks also set `is_private: true`, `enable_internet: false` (banany338 source had internet on), `machine_shape: NvidiaTeslaT4` (= T4 x2). Not counted as "changes".
- Dataset sources are pushed as unversioned slugs (latest version). The source notebooks pin dataset *versions*; if an upstream dataset changes, our run can differ from the public score.
- Submit path that bypasses the stuck GPU batch queue: browser Edit -> GPU T4 x2, internet off -> Run All (fast path, seconds) -> Save Version: Quick Save with output -> "Submit to competition" on the output file. The scored rerun is still the full pipeline.
- **CLI gotcha:** a scored-run failure shows as `status COMPLETE` with a blank score in `kaggle competitions submissions`. The reason is only in the API's `errorDescription` field. Check it with the Python API (see findings).
