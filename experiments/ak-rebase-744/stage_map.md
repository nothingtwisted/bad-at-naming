# Stage map: public 0.744 (aikhmelnytskyy tie-break on lightningv08's 0.743)

For GB's edge guard (`experiments/gb-edge-guard`). Code read only, nothing run. AK, Dec 15.

Source: `forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl/` (`.py.txt` line numbers below).
The 0.743 (`forks/0-743-qwen3-8-27b-kimi-paired-atlas/`) is the same pipeline (code cells compared verbatim)
except: the 0.744 adds cells [4]-[9], [30], [45], [58]-[60] (rehearsal, merged-dataset symlinks, tie-break
workers and parts 1-3), and changes one constant in `atlas_rules.py` ([52]): ATLAS `WEIGHT = 0.40 -> 0.44`.
Cell numbers are `# %% [n]` in the `.py.txt`.

## Start time
- `NOTEBOOK_STARTED = time.monotonic()` in cell [3] (first code cell).
- `NB_T0 = time.time() - (time.monotonic() - NOTEBOOK_STARTED)` in cell [15] (L1863): wall-clock notebook
  start. It is a notebook global, passed to Kimi, CLM and ATLAS as an argument (`started` / `nb_t0`), but
  **only the tie-break [58] reads it**. No other stage has a deadline.

## Stages in run order
| stage | cell that starts it | in-process / subprocess | time limit today | `OUT` valid before it starts? | on failure |
|---|---|---|---|---|---|
| Base ensemble (readers, DeBERTa, GSQ 27B, Qwen embeddings, prompt DP) | [28] (L4326), `run(cmd)` of `infer.py` | subprocess, blocking, no timeout | **none** | **no**: it writes the first `OUT` (L4447 `validate_submission(OUT)`) | `RuntimeError`: notebook fails, no file |
| GLM V1 (GLM-5.3 INT4 streamed + Flash IQ3, PB115) | [42] (L7596), `subprocess.run(_cmd, check=True)` of `v1_stage.py` | subprocess, blocking, no timeout | **none**. Work fixed by `--max-cover 0.30` and `TOKEN_LIMIT = 184_000` | yes | writes to `candidate.parquet`, `os.replace` into `OUT` only after checks; any exception -> `fallback_s10`, keeps `OUT` |
| Sibling / typography | [44] (L7692) | in-process | n/a (CPU, short) | yes | (not checked in detail) |
| 0.744 snapshot | [45] (L7856) reads `OUT` into `_SUB_STYLE` | in-process | n/a | yes | needed by [60]; keep it if a stage is skipped |
| Kimi-K3 INT3 + layer-69 probe | [49] (L9332), `run_kimi(..., NB_T0, ...)`; body `kimi_apply.run` from L9239 | subprocess (`kimi_worker.py`), `subprocess.run(check=True)`, no timeout | **none** (`started` unused). Work fixed by `KIMI_POSITIONS = 104_000`, `GLM_POSITIONS_FOR_KIMI = 20_000` | yes | candidate to temp file, `validate`, then replace; exception -> `status: skipped`, `OUT` kept |
| CLM (class-tagged GPT reader, 4 GPT classes) | [51] (L9545), `_clm_member(OUT, ..., NB_T0, CLM_DIR)` at L9773 | subprocesses (`Popen`, one per GPU), waited with `.wait()` without timeout | **none** (`nb_t0` unused) | yes | writes `_tmp`, `os.replace(_tmp, out)`; exception -> `status: skipped`, `OUT` kept |
| ATLAS duel (Qwen3-4B ATLAS adapter, top-2) | [57] (L10550), `compare_final_pairs(..., NB_T0, ...)`; body `duel_apply.run` from L10461 | subprocess workers (`Popen`) | **none** (`started` unused) | yes | temp file + `validate` + `os.replace`; "a failure in this optional pass must leave the already validated file usable" |
| Tie-break jobs start (LoRA24 + cl5) | [58] (L10569) | background `Popen` on both GPUs (`start_new_session=True`) | **yes**: `CL6_LIMIT_MIN = min(30, minutes left before NB_T0 + 9 h - 15 min)`; not started if < 10 min | yes | errors printed, base kept |
| Tie-break wait / kill | [59] (L10588) | in-process wait, `killpg` at the limit | same limit | yes | whatever folds finished are used |
| Part 3: house-first + sibling tie-break | [60] (L10611) | in-process | n/a (CPU) | yes | writes `OUT` directly (L10679) |
| Final check | [62] (L10706) `validate_submission(OUT)` | in-process | n/a | yes | |

## What this means for an edge guard
- **Safe to skip:** GLM V1 [42], Kimi [49], CLM [51], ATLAS [57]. Each one runs only after `OUT` is a
  validated file, and each replaces it atomically after its own checks. Skipping = keeping `OUT` as is.
  [45] must still run (it only reads `OUT`); [58]-[60] already guard themselves.
- **Cannot be skipped:** the base ensemble [28]. If it runs past 9 h there is no file at all. A guard does not
  help there; only a cap inside `infer.py` would (the 0.738 had one: `RUN_LIMIT_S = 7.0 h`).
- **Skip after start is not possible today** for GLM/Kimi/CLM/ATLAS: their subprocesses have no timeout.
  A start-time check (`time.time() - NB_T0 > latest_safe_start`) is the simplest edit; adding
  `timeout=` to `subprocess.run` would also need the stage to catch `TimeoutExpired` (all four already wrap
  their work in `try/except Exception`, which catches it).
- The tie-break reserves its own 15 min before 9 h. A guard on ATLAS should leave room for [58] to still
  start with >= 10 min, or accept that the tie-break is skipped (part 3's house-first still runs).

## Timing we have (no measured scored runtime for the 0.743 or 0.744)
- GLM V1 cost constants in [29] (L4466): `fixed_s_flash=638.4, row_s_flash=0.01172, fixed_s_glm53=1325.7,
  row_s_glm53=0.019489` ("measured on this hardware", per token position). At the 184k-position cap that is
  about 2,800 s (Flash) + 4,900 s (GLM-5.3) = **~2.1 h if run one after the other** (the paired reader
  times `int4` then `flash` in sequence). Estimate from the notebook's own constants; not measured by us.
  These constants are passed to `v1_stage.py` but do not limit anything.
- Tie-break: author's comments in [9] (L460-461): Llama-3B ~10 min, OLMo-7B ~30 min, Gemma-4B ~14 min after
  cl5; capped at 30 min total.
- Kimi, CLM, ATLAS, base ensemble: no cost constants in the notebook. The 0.738 had Kimi gates of
  `PROBE_SECONDS = 3000`, `FULL_SECONDS = 4000` and a 5,000 s cap; the 0.743 dropped them.
- Our only real data point is the 0.738 lineage: same-code runs took > 9 h twice and <= 7.4 h once.

## Fast path and rehearsal
- Same fast path as the 0.738: `FAST_COMMIT = is_public_preview(TEST_CSV)` ([3]), true only on the 3
  public preview rows and never when `KAGGLE_IS_COMPETITION_RERUN` is set. A commit run proves nothing
  about late stages or a guard.
- **Useful for testing a guard:** the 0.744 adds `REHEARSAL_N` (cell [4], default 0). With
  `REHEARSAL_N = 500` a saved version runs the whole scoring path on 500 train passages as the test, with
  GLM / Kimi / ATLAS turned off ([30] etc.), and prints balanced accuracy. That exercises the readers, CLM
  and the tie-break, but not the stages a guard would skip; a guard test there needs a fake `NB_T0`
  (e.g. shift it back 8.5 h) to force the skips.
