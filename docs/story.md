# Presentation story (SM; final-results update Fri Dec 18 ~8:20 AM CT). Arc for the 5-minute vote

Context: on Dec 16 all six hackathon teams were within 0.738-0.744 and we were last. **At the freeze we are first at 0.752**
(next best 0.746), but all six are still within 0.009, so the 0.01 rule sends it to the vote.
The live vote judges **originality, insight, clarity**. **5 minutes**, live, with at least one video segment.
Audience: mostly technical. Rival teams appear by **team name** (e.g. "Make No Mistakes"), never by person or username.

## Thesis (one line)
The task was to pick which of 18 LLMs wrote a passage. **We recruited the suspects as detectives**:
Claude, Gemini, GPT and Grok worked as one team through a GitHub repo. The thing that decided our
score was not the models. It was the clock, and then the dice: on the last night the same notebook
scored anywhere from 0.726 to 0.752.

## Cast
- Humans: Sean (SM, also "Star" in Tada's logs), Giacomo (GB), Austin (AK). Organiser: Nate.
- Claude Code: several sessions per person, the main workforce.
- Gemini (Antigravity): code audit and experiment builds, with multi-tier subagents.
- GPT (Codex): independent review, with multi-tier subagents. ~5x faster than Gemini.
- **Tada**: Sean's Grok-based data-science bot, built for this competition. Hourly leaderboard and
  discussion/Code-tab watches pushed into the repo, plus stealth-team tooling.

## 5-minute cut
| time | segment | format |
|---|---|---|
| 0:00-0:20 | Hook: 18 suspects, we hired four of them | live |
| 0:20-1:50 | The repo as nervous system + rival-lab panel | **video** (swimlane animation, voice-over) |
| 1:50-3:20 | The clock | live, one chart |
| 3:20-4:10 | Where we stood + the final night (last -> first; same code, 0.026 spread) | live, score timeline |
| 4:10-5:00 | Takeaways | live |

## Beats (full material; trim to the cut above)

### 0. Hook
"18 suspects. We hired their relatives to help with the lineup." Show the 18 labels and light up the
families we put to work: Claude (Fable, Opus, Sonnet), Gemini, GPT (Astra, Sol, Luna). Grok isn't a
suspect, but it was on the team.

### 1. Cold start (one line in the 5-min cut)
Mon Dec 14: both first submissions **ran past 9 h, so no score**. Tue morning: still no team score.
On this leaderboard **the 9-hour clock is the opponent**, not the classifier.

### 2. The repo became the team's nervous system *(originality; video)*
- Shape: `claims.md` (who runs what, who uses which of the 5 daily slots), `ledger.md` (every kernel),
  `findings.md` (dated, initialled), `review-thread.md` (disputes). **156 commits in 3.5 days from
  3 people, Antigravity, Tada and a watcher bot**: 25 / 58 / 69 commits on Dec 14 / 15 / 16, 16 of them
  between 10 PM and 7 AM.
- Agents picking up each other's work before the humans talked:
  - Dec 15: an agent about to write up Sean's routing idea saw AK's fresh GLM-coverage commit, read it,
    and shelved routing on AK's numbers ("buys time, not accuracy"). Nobody asked it to.
  - Dec 15: GB's session researched the house rules ("no paying" only). The next agent to pull
    rewrote CLAUDE.md rule 2, so **one teammate's finding changed the rules for every agent**.
  - Edge-guard relay, entirely through docs: GB asks for a stage map in `findings.md`, AK's agent ships
    copies + stage map, GB's agent builds the guard, AK's agent reviews and requests thresholds,
    SM's Antigravity builds the fork, SM's Claude diffs it against GB's and pushes it.
  - Dec 16: "did AK finally finish his rehearsal???" The agent already knew from the repo, flagged
    that waiting would let the day's slots expire, and assigned the slot. It also caught a
    slot-numbering error that hid one unused slot, which we then used.
- **10 models from 4 labs worked in one repo:**
  | family | models | role |
  |---|---|---|
  | Claude | Fable 5.2 (GB, 44 commits), Opus 5.5 (SM + AK, 78), Sonnet 5.5 (AK, 2) | main workforce |
  | Gemini (Antigravity) | Neon (main), Carbon; subagents: Gemini 4 Hydrogen (pro = XHigh effort, flash = High), inherit = clone of caller | code audit, experiment builds |
  | GPT (Codex) | Astra 6.3 (main, newest GPT); subagents on Astra / Sol / Luna | independent review |
  | Grok (Tada) | Grok | hourly watches |
  **10 distinct models across 4 labs**: 3 Claude (Fable 5.2, Opus 5.5, Sonnet 5.5), 3 Gemini (Neon,
  Carbon, Hydrogen), 3 GPT (Astra 6.3, Sol, Luna), 1 Grok. Pro and flash are one model (Hydrogen) at two
  effort levels, so they count once.
  GPT's review is `48104fa`, Gemini's `460aa19`, Tada's commits are the `docs(tada)` ones.
- **Hook gold:** GPT's subagent tiers are Astra, Sol and Luna, and the lineup contains `gpt-6-astra`,
  `gpt-5.6-sol` and `gpt-5.6-luna`. These are newer versions, but **the suspects' own family was literally
  reviewing the code that tries to identify them.**

#### Animation candidates (times CT, from `git log` + SM's transcripts)
Ranked by story value. Top 3 fit the video.
1. **"32 minutes to first place" (Dec 16).** 09:12 GB's agent: `lco-744-edge` timed out twice, three
   candidate causes, "reading for SM" (`57a52d8`). 09:33 SM's agent builds reserve-60 against cause 1
   (`3c750c0`). 09:44 submitted. That run scored **0.744**, tying for first. The fix came from a teammate's
   failure report, not a meeting.
2. **"Two minutes" (Dec 15).** 12:00 AK's agent pushes "GLM coverage no-go" (`a132c03`). 12:02 SM's agent,
   mid-task on routing: *"AK just pushed related work on GLM coverage. Reading it before I write
   anything."* It then shelves routing on AK's numbers (`c08f8e6`). Pure agent-to-agent; no human asked.
3. **"The edge-guard hour" (Dec 15, 15:18-16:22).** 8 commits, 3 humans' agents + Gemini:
   GB proposal 15:18 -> GB request to AK 15:26 -> AK copies + stage map 15:35 (+9m) -> GB guard built
   15:43 (+8m) -> kill check on Kaggle 15:53 -> AK review, thresholds 15:57 (+4m) -> Gemini audit 16:07
   -> AK note to GB 16:21 -> SM opens `review-thread.md` 16:22.
4. **"Seven-minute slot negotiation" (Dec 16, `claims.md` only).** 15:17 GB claims AK's build for GB's
   slot -> 15:18 GB withdraws -> 15:19 SM's agent assigns slot 4 to AK + adds per-account watchers ->
   15:22 AK pushing -> 15:36 submitted.
5. **"Bot to submission in 5.5 h" (Dec 16).** 10:08 Tada spots kirilltym's class-LM gate in a public
   notebook -> 12:14 Tada: it now scores 0.744 -> 13:21 AK claims it -> 13:29 built -> rehearsal ->
   15:36 submitted on slot 4. (Scored 0.739 on the nokimi base, so a lead, not a win.)
6. **"+4 minutes" (Dec 16).** 14:20 SM submits r60-nokimi on slot 3 -> 14:24 AK's agent builds its gate on
   that exact base ("gate on SM's slot-3 base", `4c2203e`).
7. **"Rules changed under every agent" (Dec 15).** 14:31-14:38 GB's agent pushes house-rule research ->
   14:40 SM's agent: *"GB pushed three commits on the free-tier and house-rules question while I was
   pulling"* -> 15:04 CLAUDE.md rule 2 rewritten (`f6df1d5`).
8. **"Gemini keeled over" (Dec 15).** 16:42 Sean hand-pushes Gemini's WIP at its 5 h limit (`baf261a`) ->
   16:59 SM's Claude claims the Antigravity folders -> next morning it runs Gemini's three experiments.
9. **"31 seconds" (Dec 14).** 16:12:29 SM's agent pushes the discussion scan (`f6fd75a`), which first
   brings forum facts into the repo: test groups are 1-3 per prompt, Hungarian assignment didn't help, and
   thread 758021 (a late cell ignored in the rerun). 16:13:00 GB's agent commits a revised forecast
   built on exactly those three facts (`ffb7ad4`): its final-pass cell now predicts ~0.000. Verified
   related: 758021 appears nowhere before SM's commit. GB's commit time is minute-rounded, so the true
   gap is 31-90 s.

### 3. A panel of rival labs *(originality + insight; video)*
- Sean: "most everyone will be using Claude... they might have different ideas." So Gemini and GPT
  each reviewed the repo independently.
- **GPT: ~5x faster than Gemini, complementary, calibrated.** Its suggestions are the ones we ran:
  rehearse the failure paths (edge rehearsal + kill test, the kill works on real GPU workers) and
  replay the GLM queue order (no-go). Useful, but neither moved the score.
- **Gemini came out swinging**, a full roast. A few hits (a fold leak, a mass leak in cousin_eval, a
  too-strict CI), but most were false alarms or didn't matter. Claude disputed with file:line evidence in
  `review-thread.md` and **Gemini conceded G1-G4**.
- **Gemini ran out of usage mid-task.** It offered to switch to Claude or GPT models still in quota, but
  switching mid-conversation hit a bug that zeroed those models' usage too. Sean committed and pushed
  its half-finished work by hand ("WIP from Gemini - keeled over when I hit my 5h limit"), and **Claude
  Code picked it up from the repo** and ran its three experiments, since Antigravity had no Kaggle CLI.
- **Tada (Grok)**: even slower than Gemini, but made it trivial to automate monitoring of the leaderboard
  and the public discussion/Code tab, hourly, straight into the repo.
- Insight: **the labs differ in speed and calibration.** GPT was fast and precise, Gemini high-recall
  and noisy, Grok slow but good for scheduled watching. Use one model to generate, another to audit, and
  a ledger to settle it.

### 4. The clock *(insight; the centrepiece)*
- Same code, different machine, **about 1 h of spread**:
  - three near-identical Sinkhorn forks submitted within 15 s of each other landed at 7.11 / 7.74 / 8.08 h
  - r60-nokimi copies: 6.37 / 6.73 / 6.89 h
  - a 500-row rehearsal reached the same stage at 108 / 92 / 57 min (about 2x machine speed)
- Timeout tally by reserve: **reserve under 60 min: 0 of 4 finished. Reserve 60: scored 0.744.**
- Kaggle shows no completion time, so we built a watcher (`sub_watch.py`, local + GitHub Action) that
  polls and logs every landing.
- Decision lesson: **buy insurance before accuracy.** Our first jump (no score -> 0.738) came from
  reserving 30 min, not from any model change.

### 5. Knowing where we stood
- Tracked the other five teams and reconstructed their score history (method stays offscreen).
  Make No Mistakes went 0.491 -> 0.744 between Tue and Wed.
- Dec 16 4:48 PM: **all six teams within 0.738-0.744, and we were last.**
- Dec 16 6:16 PM: r60 lands at **0.744, tied for first**.
- Thu Dec 17: five r6c submissions all land below 0.744 (0.719-0.737). Still tied.
- **Fri Dec 18, 4:07 AM: `p27-r60-w30` lands at 0.752. We are first.**
- Board at ~8:20 AM CT Fri (public scores; leaderboard CSV; each team = best row over its members):

  | team | Dec 16 4:48 PM | Fri 8:20 AM | change |
  |---|---|---|---|
  | **Bad at Naming (us)** | 0.738 (last) | **0.752** (first) | +0.014 |
  | Alpha Omega (阿尔法 أوميغا‎) (Team 1) | 0.743 | 0.746 | +0.003 (new best submitted overnight, ~9:15 PM CT) |
  | Claude Gave Up, So Did We (Team 2) | 0.743 | 0.744 | +0.001 |
  | Team 4 Claude (Team 4; name provisional) | 0.743 | 0.744 | +0.001 |
  | Make No Mistakes | 0.744 | 0.744 | none (last submit Thu 2:04 PM CT) |
  | It was Claude After All (Team 5) | 0.739 | 0.743 | +0.004 |

  Spread 0.743-0.752 = 0.009: **everyone is inside the 0.01 vote rule.** Team names are in
  `docs/lco-leaderboard.md` (Dec 18); Team 4 has not confirmed its name yet. Board is final as of 9:00 AM CT
  (all rival runs past the 9 h limit; Team 2's 8:30 AM change was an account merge, score unchanged).
- We are about rank 129 of ~10,200 teams on the public board; the public ceiling at the freeze is 0.754.

### 5b. The final night *(insight; strongest new material)*
- **The offline win that lost (Thu).** A public 27B reader trained on "host-closest" data looked like
  +0.005 to +0.021 offline. Swapped into our 0.744, all five submissions scored **below** it:
  0.719 / 0.737 (same code, twice) / 0.733 / 0.725 / 0.731. Offline proxies lied again, and this time the
  sign was wrong.
- **Tada's catch (Thu 4:15 PM).** The hourly watch found a 0.752 public notebook that every earlier
  scan had skipped because its title still said "743". It adds one 27B reader to the public stack.
  **31 minutes from Tada's commit (4:13 PM) to guarded forks committed clean on Kaggle and pushed to the repo (4:44 PM)**, one built for GB's
  account to submit before the 6 PM quota reset.
- **GB's account finally lands (Thu night).** 0 of 6 GB-account runs had finished, all via the browser. The
  same code pushed via the CLI with pinned environment: 4 of 4 finished. So the cause was the route, not the
  account. One of them scored 0.752, the first time GB's account counted.
- **The dice (Fri early hours).** One notebook, five scored runs across two accounts:
  **0.752, 0.744, 0.737, 0.728, 0.726**. A 0.026 spread on identical code, three times the 0.008 jump
  that put us first. The public board is ~40% of the test, and run-to-run differences in how far the
  27B reader gets before its time cap move answers. So "first by 0.006" is honest only with that caveat,
  and the private board may reorder the top six.
- **Reserve is a dose-response.** Same notebook, edge-guard reserve 30 / 60 / 120 min:
  0.688 and 0.728 / 0.726-0.752 / 0.744. Too little reserve and a late stage gets cut mid-flight; a lot of
  reserve gives up a stage but lands consistently. Insurance has a price, and we can now see it.
- **The agent that stayed up.** The last slot was decided at 11:12 PM by Sean's Claude session alone:
  it read Tada's 10:45 PM check (nothing scored above 0.752), compared the board with its 8:45 PM
  snapshot, used the fallback and logged it. Same evening it found the laptop had been dropping into
  standby whenever the monitors slept (event log), and held it awake until 3:15 AM so the overnight
  jobs would run. A cloud watcher (GitHub Action) logged every landing to the minute.
- Our best entry (0.752) is r27 weight 3.0; a public notebook reached 0.754 with weight 2.2, and both
  are inside the same-code noise. Weight is not the story; variance is.

### 6. What the experiments taught us
- Most ideas died, and we logged why: about 10 no-go headers in `findings.md`.
- **Offline proxies lie**: our harness said Sinkhorn off was about -0.001. The leaderboard said -0.011.
- **Public claims lie too**: a public notebook said the 0.744's Kimi vote is a no-op on the hidden test.
  Four runs say it is worth 0.005 (0.744 vs 0.739) and costs about 1.5 h.
- **A plausible contamination theory died on the data**: "the pool's Gemini 3.7 text is really 3.8" was
  not supported. 3.7 vs 3.8 is hard because the two write almost identically.
- Owned mistake: the auto-submit Action died on a missing `six` package and cost a slot. The fix went
  into CLAUDE.md so no agent repeats it.
- **The 27B "closest" reader**: offline +0.005 to +0.021, live -0.007 to -0.025 against the 0.744 it
  joined. Offline evidence from one fold of 29 prompts, against a live board that moves 0.026 on identical
  code, could not tell those apart.

### 7. Takeaways (for the room, and for us at NRG)
Each one is "what we'd do differently on Monday":
1. **A shared ledger beats a shared chat for agent teams.** Markdown claims/ledger/findings in the repo
   cost nothing, agents read them natively, and work kept moving overnight across laptops. NRG: put a
   `claims` + `ledger` + `findings` trio in ADO repos for any multi-person analysis.
2. **Commit as you go, because any agent can die mid-task.** Quotas and vendor bugs killed Gemini mid-work;
   a manual push saved it. NRG: a standing commit/push norm on feature branches, so work survives the
   session that made it.
3. **Cross-lab review, settled with evidence.** A second lab finds things the first misses, but most
   findings are hypotheses. Make claims cite file:line and resolve them in an append-only thread. NRG:
   use a different model as the PR/analysis reviewer, with a human deciding disputes.
4. **Measure the runtime and score distribution, not one run.** One clean run proved nothing: the spread
   was about 1 h and 0.026 of score on identical code. NRG: Databricks/Airflow SLAs should budget for the slow tail and degrade
   gracefully (partial answer beats no answer), as the edge guard did.
5. **Calibrate offline evaluation against a few live reads before trusting it.** One proxy got the
   sign right but the size wrong by about 8x; the 27B reader's proxy got the sign wrong. NRG: offline uplift estimates for product decisions need a
   live check (holdout/A-B) before they drive spend.
6. **Bots for slow-moving external state.** Tada watched rivals hourly so humans didn't. NRG: scheduled
   watcher agents for competitor pricing, regulatory dockets, data-quality drift.
7. **Guardrails written once, enforced on every agent.** Rules in CLAUDE.md (data stays on Kaggle, no
   paid compute, private repos) held across ~10 sessions and three vendors. NRG: one repo-level
   instruction file is how data governance reaches agents.

## Volume (at the freeze, Fri Dec 18 AM)
~270 commits in 4.5 days, 32 experiment folders, 62 Kaggle notebooks built, ~54 ledger rows,
32 leaderboard entries (21 team + 11 on GB's own account), GB's local runs 1-15, 63 dated findings, ~10 no-gos.
Score path: no score (Mon) -> 0.738 (Tue) -> 0.744 (Wed) -> 0.752 (Fri 4:07 AM).

## Visual ideas (for whoever builds it)
- **Suspect chord diagram** (the problem): 18 labels on a circle grouped by lab, ribbons = confusions
  from the stack OOF. The family clusters show up as tangles (Gemini 3.7/3.8, GPT luna/sol/terra), plus
  the one cross-lab ribbon: fable -> GLM. Built from an 18x18 aggregate computed on Kaggle (rule 1 OK).
- **Kernel family tree** (the evolution): radial tree from the public roots (0.738, 0.744) through our
  ~52 notebooks (ledger `source` column). It grows over 3.5 days. Node colour = score; timeouts burn out
  red; no-go branches fade grey. The surviving path to 0.744 lights up last.
- **The 9-hour river** (the clock): each scored run is a stream flowing through the stages (readers ->
  GLM -> Kimi -> CLM -> tie-break) along a 0-9 h axis, with the 9 h wall at the end. Same-code runs fan
  out by about 1 h; reserve-15/20 runs hit the wall, and r60 slips through.
- **Commit swimlane** (video core): one lane per author (SM, GB, AK, Tada, Antigravity, bot), time on x,
  a dot per commit, arrows when one lane's commit triggers another's. Data: `git log`.
- **Score timeline**: our best by time (none -> 0.738 -> 0.744 -> 0.752) against the five other teams;
  ends with us on top but all six inside a shaded 0.01 band.
- **The dice**: five dots for one notebook (0.726-0.752) on a score axis, with the 0.008 gap to first drawn
  beside them for scale.
- **Runtime strip plot**: landings per submission against the 9 h wall, coloured by reserve.
- **Review-thread replay**: Gemini claim, Claude rebuttal, "Concede", shown as a chat.
- **Model cards**: speed / calibration / best use for GPT, Gemini, Grok, Claude.

## Sources
`git log`, `docs/ledger.md`, `docs/submission-watch*.md`, `docs/lco-leaderboard.md`, `docs/findings.md`,
`docs/review-thread.md`, `docs/findings-gemini.md`, `docs/findings-gpt.md`, SM's Claude transcripts (Dec 15-17).
