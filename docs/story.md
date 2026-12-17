# Presentation story (draft, SM, Dec 17). Not a deck yet; gathering the arc

Context: all six hackathon teams were within 0.738-0.744 on Dec 16, so the 0.01 rule covers everyone.
The live vote judges **originality, insight, clarity**. Assume <= 10 min (to confirm with Nate).

## Thesis (one line)
The task was to pick which of 18 LLMs wrote a passage. **We recruited the suspects as detectives**:
Claude, Gemini, GPT and Grok worked as one team through a GitHub repo. The thing that decided our
score was not the models. It was the clock.

## Arc (beats, ~10 min)

### 0. Hook (0:30)
"18 suspects. We hired four of them to help with the lineup." Show the 18 labels and highlight the
families we put to work (Claude, Gemini, GPT; Grok is not a suspect but was on the team).

### 1. Cold start: zero on the board (1:00)
- Mon Dec 14: both first submissions **ran past 9 h, so no score**. Our only number (0.712) came in on
  a teammate's solo account, not the team row.
- Tue morning: still no team score. First lesson: on this leaderboard, **the 9-hour clock is the
  opponent**, not the classifier.

### 2. The repo became the team's nervous system (2:00) *(originality)*
- Shape: `claims.md` (who is running what, who uses which of the 5 daily slots), `ledger.md` (every
  kernel), `findings.md` (dated, initialled), `review-thread.md` (disputes). **156 commits in 3.5 days
  from 4 humans, Antigravity (Gemini), and a watcher bot**: 25 / 58 / 69 commits on Dec 14 / 15 / 16,
  16 of them between 10 PM and 7 AM.
- Agents picking up each other's work before the humans talked:
  - Dec 15: an agent about to write up Sean's routing idea saw AK's fresh GLM-coverage commit, read it,
    and shelved routing on AK's numbers ("buys time, not accuracy"). Nobody asked it to.
  - Dec 15: GB's session researched the house rules ("no paying" only). The next agent to pull
    rewrote CLAUDE.md rule 2, so **one teammate's finding changed the rules for every agent**.
  - Edge guard relay, all through docs: GB asks for a stage map in `findings.md`, AK's agent ships
    copies + stage map, GB's agent builds the guard, AK's agent reviews and requests thresholds,
    SM's Antigravity builds the fork, SM's Claude diffs it against GB's and pushes it.
  - Dec 16: "did AK finally finish his rehearsal???" The agent already knew from the repo, flagged
    that waiting would let the day's slots expire, and assigned the slot. It also caught a
    slot-numbering error that hid one unused slot, which we then used.
- Moment to dramatise: a teammate's agent finishes on another laptop and ours reacts to it before
  anyone sends a message. Pick one or two exact commit pairs with timestamps for the animation.

### 3. A panel of rival labs (1:30) *(originality + insight)*
- Sean: "most everyone will be using Claude... they might have different ideas." So Gemini
  (Antigravity) and GPT (Codex) each reviewed the repo independently.
- **Gemini came out swinging**: many claims, low hit rate. It audited real bugs (a fold leak, a
  mass leak in cousin_eval, a too-strict CI) and also called things bugs that weren't. Through
  `review-thread.md`, Claude disputed with file:line evidence and **Gemini conceded G1-G4**.
- **GPT: fewer claims, better calibrated**, none wrong. But its proposals sat built and unrun.
- Gemini had no Kaggle CLI, so **Claude acted as Gemini's hands**, running its three designed
  experiments (all no-go, which was the useful answer).
- Antigravity "keeled over" at its 5 h limit mid-task. Its WIP commit is in the history.
- Grok bot (Tada): hourly leaderboard, discussion and Code-tab watches, pushed straight into the repo.
- Insight: **different labs, different calibration.** Use one model to generate, another to audit.

### 4. The clock (2:00) *(insight; the centrepiece)*
- Same code, different machine, **about 1 h of spread**:
  - three near-identical Sinkhorn forks submitted within 15 s of each other landed at 7.11 / 7.74 / 8.08 h
  - r60-nokimi copies: 6.37 / 6.73 / 6.89 h
  - a 500-row rehearsal reached the same stage at 108 / 92 / 57 min (about 2x machine speed)
- Timeout tally by reserve: **reserve under 60 min: 0 of 4 finished. Reserve 60: scored 0.744.**
- We could not see completion times, so we built a watcher (`sub_watch.py`, local + GitHub Action)
  that polls and logs every landing. We also ran a kill test proving the edge guard stops real GPU
  workers (it did).
- Decision lesson: **buy insurance before accuracy.** Our first jump (no score -> 0.738) came from
  reserving 30 min, not from any model change.

### 5. Knowing where we stood (1:00)
- Tracked the other five teams: rows matched to the roster (method stays offscreen), plus a
  reconstructed history. One rival went 0.491 -> 0.744 overnight Tue.
- Dec 16 4:48 PM: **all six teams within 0.738-0.744, and we were last.**
- Dec 16 6:16 PM: r60 lands at **0.744, tied for first**.

### 6. What the experiments taught us (1:30) *(insight)*
- Most ideas died, and we logged why: about 10 no-go headers in `findings.md` (cousin likelihoods,
  GLM routing, train-fitted layers, Gemini 3.7-vs-3.8 member, HOUSE_ZERO, queue reorder...).
- **Offline proxies lie**: removing Sinkhorn cost about 8x what our harness predicted (0.738 -> 0.727).
- **Public claims lie too**: a public notebook said the 0.744's Kimi vote is a no-op on the hidden
  test. We tested it four times: it is worth 0.005 (0.744 vs 0.739) and about 1.5 h of runtime.
- **A plausible contamination theory died on the data**: "the pool's Gemini 3.7 text is really 3.8"
  was not supported. Gemini 3.7 vs 3.8 is hard because the two write almost identically.
- Owned mistakes: the auto-submit Action died on a missing `six` package and cost a slot. The fix
  went into CLAUDE.md so no agent repeats it.

### 7. Close (0:30)
- Today's final-day result (TBD).
- What we'd do differently / what a product team should take from it: TBD. Candidates: agent
  teams need a shared ledger more than a shared chat; budget for variance; run cross-lab review.

## Visual ideas (for whoever builds it)
- **Commit swimlane**: one lane per author (SM, GB, AK, Tada, Antigravity, bot), time on x, a dot
  per commit, with arrows when one lane's commit triggers another's. Data: `git log`.
- **Score timeline**: our best by time (none -> 0.738 -> 0.744) vs the rival snapshots.
- **Runtime strip plot**: landings per submission against the 9 h wall, coloured by reserve.
- **Review-thread replay**: Gemini claim, Claude rebuttal, "Concede", shown as a chat.

## Sources
`git log`, `docs/ledger.md`, `docs/submission-watch*.md`, `docs/lco-leaderboard.md`, `docs/findings.md`,
`docs/review-thread.md`, `docs/findings-gemini.md`, `docs/findings-gpt.md`, SM's Claude transcripts (Dec 15-17).
