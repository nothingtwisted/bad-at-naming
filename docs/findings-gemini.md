# Name That LLM — independent Gemini review, Dec 15

Independent review using four parallel audit lenses (main agent + three subagents across `pro`, `inherit`, and `flash` tiers), refreshed through [`07c51ae`](https://github.com/nothingtwisted/bad-at-naming/commit/07c51ae) (including [GPT's review](findings-gpt.md), AK's [0.744 stage map](../experiments/ak-rebase-744/stage_map.md), GB's [edge guard](../experiments/gb-edge-guard/edge_guard_cell.py), SM's `lco-gem37-member` log, and GB's Run 15 Flash curve). Source code and team logs only — no Kaggle runs or submissions were executed from this environment, and no claims or submission slots are taken here. Check [claims](claims.md) and [ledger](ledger.md) before acting.

**Bottom line:** Ship a guarded `0.744` (`lco-744-edge`, ideally with `EDGE_RESERVE_MIN = 20–25` and the 1-line `clm_member` `p_full` waste removed) in **Dec 15 Slot 5 before 6:00 PM CST** instead of spending it on `lco-fb-margin30` (0.738). In parallel tonight (0 slots, CPU), run four targeted offline audits/experiments that fix real bugs we caught in both the `0.744` stack and earlier team NO-GOs.

---

## 1. Strategic & Bias Diagnosis (Claude Code Sessions)

1. **Asymmetric evidence bar ("NO-GO factory"):** The [experiment plan](03_experiment_plan.md) requires `+0.005` with a 95% prompt-bootstrap CI strictly `> 0` (escalated to `+0.008` for cousin likelihoods in [findings](findings.md)), even though public LB leaps in this competition have been `+0.001` to `+0.007` (Kimi `+0.007`, ATLAS `+0.007`, `0.738 -> 0.743` `+0.005`, `0.743 -> 0.744` `+0.001`). Meanwhile, **5 of 6 team submissions (83%)** went to Sinkhorn on a stale `0.738` base despite negative forum LB evidence and a biased offline proxy (`e0_oof.py` excluded `q38r4__oof` and tested Sinkhorn on 6 raw pool-only readers where `gemini-3.7-flash` collapsed to 16/2,699 predictions).
2. **Tiebreaker inversion:** Per [CLAUDE.md](../CLAUDE.md), the live vote on originality/insight/clarity only triggers **if you finish within 0.01 of #1 on Public LB**. At `0.738` vs. public `0.744` (`+0.006` ahead), rebasing onto a reliable `0.744+` floor is mandatory to stay inside the tiebreaker window.
3. **Evaluation pitfalls to fix before trusting future offline reads:**
   - **Single-draw percentile fallacy:** [`e0_oof.py`](../experiments/sm-e0-oof/e0_oof.py) and [`e4_feas.py`](../experiments/ak-e4-feasibility/e4_feas.py) report `np.percentile([2.5, 97.5])` over ~375-row draws — that measures single-draw variance (~4× noisier than the ~1,600-row public LB), not a confidence interval on the mean gain.
   - **Unverified `tbn12321/ntl-stack-oof` (`0.7969`):** Four experiments used `stack_oof.npz` as ground truth without inspecting `z["folds"]` for prompt-grouping or 18-row prompt-DP inflation; honest add-ons can look artificially flat against an inflated reference.
   - **Fold leakage in [`gem37_member.py`](../experiments/sm-gem37/member/gem37_member.py#L109-L150):** Outer host+pool `GroupKFold(5)` uses the exact same split as inner `nested(zl)` (also flagged independently by [GPT](findings-gpt.md)), and `base_set` at L145 omits the `train_h` hash exclusion.

---

## 2. Audit of GB's `lco-744-edge` (Ready for Slot 5 — With 4 Caveats)

Line-by-line audit of [`lco-744-edge.py.txt`](../experiments/gb-edge-guard/lco-744-edge/lco-744-edge.py.txt), [`build_fork.py`](../experiments/gb-edge-guard/build_fork.py), and [`edge_guard_cell.py`](../experiments/gb-edge-guard/edge_guard_cell.py):

- **Verified clean across all skip and `SIGKILL` paths:**
  - **No `NameError` or broken invariants** in `[43]` GLM, `[45]` Sibling/Typography, `[46]` `_SUB_STYLE`, `[50]` Kimi, `[52]` CLM, `[58]` ATLAS, `[59]-[61]` Tiebreak/`HOUSE_ZERO`, or `[63]-[64]` Final Audit when any stage is skipped (`edge_open == False`) or killed mid-run (`edge_begin`).
  - **CLM partial-kill question (GB / GPT) — verified SAFE:** [`clm_member.py`](../experiments/gb-edge-guard/lco-744-edge/lco-744-edge.py.txt#L9636-L9637) writes `out_{k}.npz` atomically via `.tmp.npz` + `os.replace` only after finishing its shard, and `_clm_member` (`L9783-9848`) maps only completed `ids` back to exact `test.csv` indices, validates `changed_share <= 0.25`, checks ID order and unchanged GPT-4 total count, and swaps `OUT` atomically. If neither GPU finishes, `assert _ids` triggers a clean skip keeping `OUT`.
  - **Linux kill mechanics verified on Kaggle** (`07c51ae`: worker + grandchild stopped with `-9`, older process survived).
- **Four residual risks to be aware of (and harden for Wed/Thu):**
  1. **Kaggle mount-time clock offset:** `NOTEBOOK_STARTED` runs in `[3]` *after* Kaggle mounts all 37 attached sources (15 datasets, 1 kernel, 20 models, competition — often 5–15 min). `EDGE_RESERVE_MIN = 15.0` (and upstream `[59]`'s `15 * 60`) leaves very thin room if mounting takes >12 min. Consider `EDGE_RESERVE_MIN = 20–25` (and matching `[59]`) on safety-hedged runs.
  2. **Base ensemble `[28]` (`infer.py`) has no timeout cap:** Unlike `0.738`, `0.744` does not write a fallback `OUT` in `[3]` and has no `RUN_LIMIT_S`, so a timeout inside `[28]` still produces no file.
  3. **Minor watchdog / disk / upstream write notes:**
     - `[50]` Kimi, `[52]` CLM, and `[58]` ATLAS don't wrap `edge_end(_eg)` in `try...finally` (low risk since each inner `run*` catches `Exception`, and `give_up` caps watchdog lifetime at 180s).
     - `SIGKILL` during GLM strands `/kaggle/temp/v1-work/aligned-*` temp files (benign at 8h45m since later GPU stages skip, relevant only if killing early).
     - Upstream `0.744` Tiebreak (`cl6_worker.py` L233, `cl5_infer_worker.py` L447) uses non-atomic `np.savez`; if `[60]` kills a worker mid-write, `[61]` catches the load error and silently skips both Tiebreak and `HOUSE_ZERO` (safe fallback to `OUT`).
  4. **Unversioned dataset slugs in `kernel-metadata.json`:** All 15 `dataset_sources` and `estopadilla/ntl-glm-prefix-ab` are unversioned slugs (while `model_sources` pin versions). Pinning versions from `.ipynb` `dataSources` prevents silent upstream drift or SHA-256 failures.

*(Side finding on `lco-fa-margin30` / `lco-fm-sk*`: cutting `V1_DEADLINE_H` to `8.3h` and Kimi to `8.0h` without cutting `RUN_LIMIT_S = 7.0h` created two hidden cliffs in `0.738`: `left() >= 10_600` drops Kimi contrast at `5.31h`, `remaining() < 3450` kills INT4 GLM at `7.025h`, and Kimi skips whenever GLM finishes past `7h10m`. Keep this in mind when reading tonight's `lco-fm-sk*` scores!)*

---

## 3. Concrete Code Bugs & Untapped Levers Still Present in `0.744`

Checking [`forks/0-744-...`](../forks/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl.py.txt) confirmed what drove `0.738 -> 0.743 -> 0.744` (`fuse_pair` Kimi→ATLAS handoff + `sibling_variant.py` prompt-paired 3D LDA in ATLAS + `n_exact=5` + deadline removal + `ATLAS WEIGHT 0.40->0.44` + `HOUSE_ZERO` + `LoRA24/cl5` sibling tie-break). **Importantly, `0.744` already includes `sibling_variant.py`, `fuse_pair`, and a 7-model neural tie-break across Claude, Gemini, and all 5 GPT classes (including `gpt-6-astra`)** — and still passes `--max-cover 0.40` (despite `v1_stage.py`'s `0.30` default).

However, **six real bugs / omissions remain unfixed inside `0.744` and our experiments:**

1. **Cell `[45]` (`P_final` vs `OUT`) desync — actively suppresses `0.744` Part 3 (`HOUSE_ZERO` + Tiebreak):**
   - In [`lco-744-edge [45]`](../experiments/gb-edge-guard/lco-744-edge/lco-744-edge.py.txt#L7843-L7893), `sibling odds` modifies `refined_preds` without updating `refined_lp`, and `P_final[_v1_sel_mask]` is overwritten with `softmax(_post)` even on non-GLM rows where `OUT` kept `refined_preds`.
   - Downstream, Part 3 (`[61]` L10774, L10780) gates BOTH `HOUSE_ZERO` and Tiebreak on `_cur == _P.argmax(1)` (`_cur == _t1`), so **every desynced row silently disables Part 3**. Similarly, CLM (`[52]` L9808) reads stale `_post` logits ignoring `Residual`, sibling odds, and Kimi.
2. **Mass-leaking bug in [`cousin_eval.py`](../experiments/sm-cousin-eval/cousin_eval.py#L66-L74) (false negative on Gemma 4):**
   - `out[:, cols] += a * (C[:, cols] - logaddexp(C[:, cols]))` adds strictly negative values (`-1.39` nats mean on Gemini, `-1.61` on GPT) without restoring `logsumexp(out[:, cols])` (unlike `pngy_residual.py`). That penalized the entire target lab, crashing `gpt-5.5` (`0.73 -> 0.51`).
   - **Even with this bug subtracting ~0.7–1.4 nats from Gemini**, `gemma4` still gained **`+0.0030` overall (`0.6924 -> 0.6954`)** and lifted `gemini-3.7-flash` recall **`0.44 -> 0.51`**! Re-evaluating the already-saved `feat_gemma4.parquet` / `feat_gptoss.parquet` with mass-preserving fusion + `C=0.02–0.1`/LGBM within-lab heads on `readers+native` and `stack_oof` takes **<2 minutes on Kaggle CPU**.
3. **Uninvestigated `claude-fable-5` recall drop inside GLM V1 ([`ak-glm-coverage.log`](../experiments/ak-time-budget/output/ak-glm-coverage.log#L75-L79)):**
   - On `readers+native`, `claude-fable-5` recall peaks at `0.550` at 10% GLM coverage and **drops `-0.053` to `0.497`** by 23% coverage as GLM overrides steal Fable rows. Also `glm_cov.py` L225 omitted Dirichlet class skew in test-like draws. Sweeping `GLM_ALPHA`, `W`, `MARG_W`, and `fable_return` on `pb_train_int4_d9.parquet` is a pure CPU offline check.
4. **Prompt-DP / grouping bugs & missing `links.py` in `0.744`:**
   - [`gauss.py`](../experiments/gb-edge-guard/lco-744-edge/lco-744-edge.py.txt#L820-L835) (`em_marginals`): divides Gaussian log-likelihood `L` by `T = 3.0`, then adds the repulsion term `(lo.sum(0)[None] - lo)` **without `/ T`**, tripling repulsion weight for `n > 5`.
   - [`infer.py`](../experiments/gb-edge-guard/lco-744-edge/lco-744-edge.py.txt#L4069-L4076): applies the group-centered `twin=0.35` head to size-2 clusters (`Zc[0] = -Zc[1]`, halved variance; impure 2-row merges repel each other).
   - `0.744` lacks [`links.py`](../ref/vote/glm-kimi-atlas-which-vote-changed-the-score.py.txt#L530-L625) (reciprocal lexical+semantic prompt-fragment rejoining) and V3's JS-weighted `posterior_blend`, and `gsq_stage.py` still discards `centered_logits`.
5. **Free runtime reclaim in `0.744` (for safety margin or extra Tiebreak folds):**
   - `0.744`'s `clm_member.py` computes `p_full` on untruncated `>288`-token GPT-4 passages, **which `_clm_member` never reads** (it only reads `_z["p"]` = prefix). Dropping `p_full` saves pure wasted GPU time.
   - `sm-routing` (`p >= 0.99` on L24 skips 18.7% of rows and **40% of `>160w` rows** for `-0.0007`) remains available if `[28]` base runtime ever threatens the 9h limit or blocks a new specialist.
6. **Structured calibration + `0.744` Part 3 tuning (`CL6_M`, `CL6_C`, `HOUSE_ZERO`):**
   - `gb-stack-oof` failed because it fit 360 unconstrained parameters; a 19-parameter temperature+bias layer or length-bucket calibration (`<60w` acc `0.51` vs `>160w` `0.78`) was never tested. Likewise, `0.744`'s Part 3 (`CL6_M = 0.2`, `CL6_C = 0.7`, `HOUSE_ZERO = 'stack'`) is an unablated knob set targeting Claude, GPT, and Gemini siblings directly.

---

## 4. Agreement & Disagreement with [GPT's Review](findings-gpt.md)

- **Agree:**
  - Rebase onto guarded `0.744` (`lco-744-edge`) first; separate `0.744`'s bundled changes (`ATLAS WEIGHT 0.44` vs `LoRA24+cl5` tie-break) rather than blind duplicate reruns.
  - Fix the `gem37_member.py` fold leakage before reusing that script; keep two evaluation views (full OOF + sparse/skewed test-like draws); avoid over-interpreting `0.712`; hold further Sinkhorn runs until `lco-fm-sk*` finishes; resolve GB's separate Kaggle account immediately.
- **Refinements / Pushback (code-verified against `0.744`):**
  1. **GLM queue reordering (`findings-gpt.md` §2):** Good idea to replay on CPU, **but note 3 code realities in `0.744`**: (a) `0.744` has no GLM wall-clock cap — it binds on `TOKEN_LIMIT = 184_000` using `min(ntok, 512) + 1` (shared 29-tok prefix KV), not `+29`, so saving tokens only saves time if you also lower `TOKEN_LIMIT` or hit the 8h45m guard; (b) `paired_reader.py` L6664 overwrites `[0.20*N:]` with `kimi_plan.shared_priority` (clobbering a `v1_stage.py`-only reorder); and (c) `order` position controls both the `0.30–0.40` marginal-odds ramp (`v1_stage.py` L7031) and `kimi_plan.extra_references`. Account for all three in the replay.
  2. **GPT-gate reachability (`findings-gpt.md` §3):** Premise is stale for `0.744` — Part 3 (`[61]` L10780) *already* runs `LoRA24 + cl5` across all 5 GPT classes (including `gpt-6-astra`) on non-flipped rows with `gap < 0.2`. Bound only the remaining errors (`gap >= 0.2` or cross-family argmax).
  3. **Gemini ("remains closed"):** Agreed for *TF-IDF + Open Pool* (`tongyuexiao` is 89% duplicate of Open Pool; Run 15 shows 3.7 flat on TF-IDF). **Not closed** for: (a) fixing the `[45]` desync that suppresses `0.744` Part 3 on Gemini rows, (b) the 2-minute CPU re-eval of bug-fixed `feat_gemma4.parquet` (plus paired `Gemma-3-4B-it − pt` if promising), and (c) a routed 3-class Gemini Flash `clm_member` LoRA (exact recipe `clm_member.py` uses for GPT-4 in ~5–8 min on 2×T4) if we have GPU training time Wed.
  4. **Slot 5 timing before 6:00 PM CST today:** We agree with rehearsing failure paths, *and* since `lco-744-edge` already passed GB's Kaggle kill check + our full skip/kill/CLM audit, don't let rehearsal delay cost Dec 15 Slot 5 — run a quick rehearsal if time permits, then submit `lco-744-edge` before 6:00 PM CST.

---

## 5. Recommended Offline Work & 48-Hour Slot Plan

### Immediate Operational Hygiene
- **Merge GB (and AK) into one `LCO` Kaggle team before any more submissions** ([claims.md](claims.md)).
- **Stop submitting on `0.738`** — drop `lco-fb-margin30` from Dec 15 Slot 5.

### Before 6:00 PM CST Today (Dec 15 Slot 5 + Fast Offline Prep)
- **Slot 5 (before 6:00 PM CST):** Submit **`lco-744-edge`** (optionally bump `EDGE_RESERVE_MIN` `15 -> 20` or `22` to absorb Kaggle mount-time overhead, and drop the unused `p_full` pass in `clm_member.py`). Poll near the end to measure actual `0.744` scored runtime.
- **Offline CPU scripts to prep/run tonight (0 slots, ~5 min each on Kaggle CPU):**
  1. **Bug-fixed `cousin_eval` v2** (preserve lab `logsumexp`, regularized within-lab LR+LGBM on already-saved `feat_gemma4.parquet` & `feat_gptoss.parquet`, scored on `readers+native` + `stack_oof`).
  2. **GLM replay v2** (combine GPT's `value/cost` queue test respecting `shared_priority` + `TOKEN_LIMIT` **with** investigating the `claude-fable-5` `0.550 -> 0.497` recall drop + Dirichlet skew).
  3. **`stack_oof` fold audit + `[45]` desync / `em_marginals / T` / size-2 `twin` / `links.py` offline checks** on honest L24 + `q38r4` OOF.
  4. **Check `lco-fm-sk0/60/100` LB scores** once they land overnight to settle the Sinkhorn question empirically.

### Wed Dec 16 & Thu Dec 17 (10 Remaining Team Slots — All on Guarded `0.743/0.744`)
- **Wed Slots 1–2:** Guarded `0.743` (`lco-743-edge`, isolating `0.743` vs `0.744`'s tiebreak + `WEIGHT 0.44`) and/or `lco-744-edge` with **`[45]` `P_final` desync fix + `p_full` cleanup + pinned dataset versions**.
- **Wed Slots 3–4:** Top offline-validated wins from tonight (e.g., `links.py` + `em_marginals / T` + size-2 `twin` fix; OR GLM Fable/queue upgrade; OR bug-fixed 4-bit Gemma / `Instruct − Base` on close Gemini rows; OR best Sinkhorn value from `lco-fm-sk*`).
- **Wed Slot 5 / Thu Slots 1–3:** If Wed offline GPU training clears the bar, test a **routed 3-class Gemini Flash `clm_member` LoRA** (mirroring `clm_member.py` on GPT-4 — ~5–8 min runtime) or `0.744` Part 3 threshold/weight tuning (`CL6_M/C`, `HOUSE_ZERO`, `ATLAS WEIGHT`); combine confirmed winners.
- **Thu Slots 4–5 (submit early, well before 11:59 PM CST):** Two clean low-variance runs / tight reserve variants of the best combined `0.744+` pipeline to capture the upper tail of Kaggle's `±0.002` run-to-run variance.

### Friday Recap (If Within 0.01 Live-Vote Tiebreaker)
Combine four crisp, verifiable findings (each clearly separating offline proxy vs. Public LB): (1) **Train–Test Structural Mirage** (distinct-label gain vs. answers/prompt: `+0.130` at 18/prompt → `0.000` at 2–3/prompt → `0.712` forced on test), (2) **GLM 23% Saturation Cliff & Fable Trade-off** (accuracy vs. GLM tokens), (3) **Gemini 3.7 Forensics** (AI Studio routing vs. Vertex matched pairs, 3× pool deficit), and (4) **Systems Engineering at the 9h Cliff** (diagnosing silent deadline inversions in `margin30` and unguarded `0.744`, building the verified `edge_guard` + fixing the `[45]` desync that silently gated Part 3).

[Team findings](findings.md) · [GPT review](findings-gpt.md) · [Competition brief](01_brief.md) · [Working rules](../CLAUDE.md)
