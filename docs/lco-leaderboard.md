# LCO leaderboard watch

Tracks public-leaderboard rows for teams whose name starts with `LCO`, from
https://www.kaggle.com/competitions/name-that-llm/leaderboard?search=lco
(the search also returns teams that do not start with "LCO"; those are ignored).
Our team is listed as `LCO | 🥴 Bad at Naming`.

Also tracked as part of our team (Star, Wed Dec 16 2026): the Kaggle user `tacotaco1`, which appears
on the leaderboard as its own team row named `TacoTaco1` (search: `?search=tacotaco1`). It does not
start with "LCO", so it is checked separately. Our team's standing is the better public score of
`LCO | 🥴 Bad at Naming` and `TacoTaco1`.

> **How this log is kept (added Wed Dec 16 2026, per Star):** the hourly leaderboard check and the
> hourly discussion / public-notebook check are routines run by Tada (Star's assistant) outside this
> repo. They run hourly on weekdays, 9 AM-5 PM CT, until the hackathon freeze on Fri Dec 18 2026 at
> 10:00 AM CT. They are not GitHub Actions and nothing in this repo schedules them, so do not look for
> a workflow that produces these updates. Each routine appends to its log (docs/lco-leaderboard.md,
> docs/discussion-watch.md, plus docs/review-index.md) and pushes to main.

Append a row only when something changes for an LCO-prefix team: score, entries, a new team
appearing, or a team disappearing. Rank alone moves when other teams move, so a rank-only
change is not logged as a change. Times are Central Time (CT) unless marked UTC.
Metric: balanced accuracy; higher is better. Public board = about 40% of test.

## Log

| checked (CT) | team (exact) | rank | public score | entries | last submit (Kaggle relative) | change |
|---|---|---|---|---|---|---|
| Wed Dec 16 2026, ~7:50 AM CT | LCO Make No Mistakes | 347 | 0.744 | 5 | 8h ago (about Tue Dec 15, ~11:50 PM CT) | initial snapshot |
| Wed Dec 16 2026, ~7:50 AM CT | LCO \| 🥴 Bad at Naming | 1253 | 0.738 | 6 | 17h ago (about Tue Dec 15, ~2:50 PM CT) | initial snapshot |

Notes
- Wed Dec 16, ~7:51 AM CT recheck: LCO Make No Mistakes unchanged (rank 347, 0.744, 5 entries). Bad at Naming unchanged at 0.738 with 6 entries; its rank moved 1253 -> 1254, which is not logged as a change.
- Gap at the initial snapshot: LCO Make No Mistakes is 0.006 above Bad at Naming. The hackathon
  tie rule in CLAUDE.md applies when top teams are within 0.01.
- Our 6 entries match docs/ledger.md (2 submitted Dec 14, 4 submitted Dec 15).

## Earlier scores reported by Star (not leaderboard readings we fetched)

| as of | team | public score | source |
|---|---|---|---|
| Tue Dec 15 2026 | LCO Make No Mistakes | 0.491 | reported by Star (confirmed Dec 16) |
| Tue Dec 15 2026 | Bad at Naming | 0.712 | corrected from 0.717 (misremembered); GB's lco-fa-distinct from GB's own Kaggle account (ledger.md) |

- These are Star's own observations from Tuesday. We did not fetch them from the leaderboard, and
  the repo does not record them. Star noted the other team's history is not visible to us and that
  one team member is not on our Kaggle team yet.
- Change from Tuesday (Star-reported) to this morning's fetched snapshot:
  LCO Make No Mistakes 0.491 -> 0.744; Bad at Naming 0.712 -> 0.738.
- The 0.712 was not on the team board: the team's only scores before margin30 (0.738, landed ~12:20 PM CT Tue)
  were the two Dec 14 runtime errors.

## Snapshot Wed Dec 16 2026, ~9:12 AM CT: TacoTaco1 added as part of our team

| checked (CT) | team (exact) | rank | public score | entries | last submit (Kaggle relative) | change |
|---|---|---|---|---|---|---|
| Wed Dec 16 2026, ~9:12 AM CT | LCO Make No Mistakes | 352 | 0.744 | 5 | 9h ago | unchanged (rank only) |
| Wed Dec 16 2026, ~9:12 AM CT | LCO \| 🥴 Bad at Naming | 1273 | 0.738 | 6 | 18h ago | unchanged (rank only) |
| Wed Dec 16 2026, ~9:12 AM CT | TacoTaco1 | 3569 | 0.712 | 3 | 17h ago | first reading; tracked as part of our team (Star, Dec 16) |

- `TacoTaco1` has its own leaderboard row. It is not listed under `LCO | 🥴 Bad at Naming`.
- Our team's standing at this check is the better of the two: `LCO | 🥴 Bad at Naming` 0.738 beats
  `TacoTaco1` 0.712, so our team stands at 0.738 (rank 1273).
- Gap to LCO Make No Mistakes (0.744): 0.006, unchanged.

- Wed Dec 16, ~4:30 PM CT (Tada): how to use the Kaggle CLI/API for the leaderboard, our submission status, discussions and team history, plus a method for matching a roster to leaderboard rows: see `docs/kaggle-cli.md`. The hourly leaderboard check now uses the CLI leaderboard CSV download.

## All six hackathon teams, Wed Dec 16 2026, ~4:48 PM CT (SM)

Leaderboard CSV snapshot 22:48 UTC. Rows were matched to the hackathon roster by name, email, past LCO
team rosters (Home Credit, OTTO) and TeamId proximity. The person-to-account mapping is kept **local only**
(not in this repo, by design: coworker identities). Team numbers follow the organiser's team list. Each
team's standing = best public score over its members' rows (most members submit from solo accounts, like
our TacoTaco1); confirm with Nate that this is how teams are counted.

| hackathon team | best public | rows found | confidence |
|---|---|---|---|
| Team 1 | 0.743 | 2 | one row high, the 0.743 row medium |
| Team 2 | 0.743 | 3 | high (confirmed via a past LCO team name) |
| Team 3 (us) | 0.738 | 2 | known |
| Team 4 | 0.743 | 1 | high |
| Team 5 | 0.739 | 3-4 | high |
| Team 6 (LCO Make No Mistakes) | 0.744 | 1 | known |

- All six within 0.738-0.744: the 0.01 tie rule covers every team; we are lowest. Clearing the tie on
  score needs >= ~0.755.
- Several roster members have no row yet (not submitted, or unrecognised usernames), incl. two whose
  past usernames we know. New TeamIds near 17612000-17615000 are worth a look in `lb_diff.py` output.

## Snapshot Wed Dec 16 2026, ~5:25 PM CT (Tada): two new team submissions, still pending

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Wed Dec 16 2026, ~5:25 PM CT | LCO Make No Mistakes | 389 | 0.744 | 5 | 2026-12-16 05:47:11 UTC (Tue Dec 15, 11:47 PM CT) | unchanged (rank only) |
| Wed Dec 16 2026, ~5:25 PM CT | LCO \| 🥴 Bad at Naming | 1454 | 0.738 | 6 | 2026-12-15 21:03:57 UTC (Tue Dec 15, 3:03 PM CT) | unchanged (rank only) |
| Wed Dec 16 2026, ~5:25 PM CT | TacoTaco1 | 3637 | 0.712 | 3 | 2026-12-15 22:25:23 UTC (Tue Dec 15, 4:25 PM CT) | unchanged (rank only) |

- Leaderboard CSV snapshot 23:24:58 UTC (5:24 PM CT), Kaggle CLI. Member lists unchanged (Bad at Naming:
  akennedy1947, nitramnaes; TacoTaco1: tacotaco1). No LCO-prefix team appeared or disappeared; TacoTaco1 still present.
- Our team's standing: better of Bad at Naming 0.738 and TacoTaco1 0.712 = 0.738. Gap to LCO Make No
  Mistakes (0.744): 0.006, unchanged.
- Change logged: two new submissions from our Kaggle team since the 4:08 PM CT check, both PENDING:
  - 59984152 lco-sm-744-r60-nokimi-hz0, submitted 5:06 PM CT (23:06 UTC)
  - 59984292 lco-sm-744-r60-nokimi copy 2 (runtime draw), submitted 5:14 PM CT (23:14 UTC)
- Still PENDING, not yet scored: 59972881 lco-sm-744-r60 (submitted 9:44 AM CT, ~7 h 40 min ago),
  59980943 lco-sm-744-r60-nokimi (2:19 PM CT), 59982631 lco-ak-744-clmgate-r60-nokimi (3:35 PM CT).

## Snapshot Thu Dec 17 2026, ~7:30 AM CT (Tada): all five pending runs scored; we tie LCO Make No Mistakes at 0.744

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Thu Dec 17 2026, ~7:30 AM CT | LCO Make No Mistakes | 451 | 0.744 | 6 | 2026-12-16 21:30:14 UTC (Wed Dec 16, 3:30 PM CT) | one more entry (5 -> 6), score unchanged at 0.744 |
| Thu Dec 17 2026, ~7:30 AM CT | LCO \| 🥴 Bad at Naming | 222 | 0.744 | 11 | 2026-12-16 23:14:38 UTC (Wed Dec 16, 5:14 PM CT) | 0.738 -> 0.744, entries 6 -> 11 |
| Thu Dec 17 2026, ~7:30 AM CT | TacoTaco1 | 3728 | 0.712 | 7 | 2026-12-16 20:12:52 UTC (Wed Dec 16, 2:12 PM CT) | entries 3 -> 7, score unchanged at 0.712 |

- Leaderboard CSV snapshot 13:27:54 UTC (7:27 AM CT), Kaggle CLI. No LCO-prefix team appeared or disappeared; TacoTaco1 still present. Member lists unchanged.
- Our team's standing: better of Bad at Naming 0.744 and TacoTaco1 0.712 = 0.744. Gap to LCO Make No Mistakes (0.744): 0.000 (tie).
- Our five pending submissions all COMPLETE with a score (no error text; totalBytes 60068 each):
  - 59972881 lco-sm-744-r60 (nitramnaes), submitted 9:44 AM CT Dec 16: **0.744**; landed between 5:23 PM and 6:15 PM CT Dec 16, ~8.08 h +/- 26 min after submit (docs/submission-watch.md).
  - 59980943 lco-sm-744-r60-nokimi (nitramnaes), submitted 2:19 PM CT: 0.739; landed ~9:13 PM CT, ~6.89 h.
  - 59982631 lco-ak-744-clmgate-r60-nokimi (akennedy1947), submitted 3:35 PM CT: 0.739; landed ~10:19 PM CT, ~6.73 h.
  - 59984292 lco-sm-744-r60-nokimi copy 2 (runtime draw) (nitramnaes), submitted 5:14 PM CT: 0.739; landed ~11:37 PM CT, ~6.37 h.
  - 59984152 lco-sm-744-r60-nokimi-hz0 (nitramnaes), submitted 5:06 PM CT: 0.739; landed ~11:45 PM CT, ~6.64 h.
- No new submissions from our Kaggle team since 5:14 PM CT Dec 16; nothing pending at this check. Already analysed in findings.md (SM, Dec 16 ~11:46 PM CT).
- LCO Make No Mistakes' new entry was submitted 3:30 PM CT Dec 16 and did not raise its 0.744.

## Snapshot Thu Dec 17 2026, ~9:20 AM CT (Tada): two new team submissions, both pending

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Thu Dec 17 2026, ~9:20 AM CT | LCO Make No Mistakes | 461 | 0.744 | 6 | 2026-12-16 21:30:14 UTC (Wed Dec 16, 3:30 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~9:20 AM CT | LCO \| 🥴 Bad at Naming | 227 | 0.744 | 11 | 2026-12-16 23:14:38 UTC (Wed Dec 16, 5:14 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~9:20 AM CT | TacoTaco1 | 3744 | 0.712 | 7 | 2026-12-16 20:12:52 UTC (Wed Dec 16, 2:12 PM CT) | unchanged (rank only) |

- Leaderboard CSV snapshot 15:20:48 UTC (9:20 AM CT), Kaggle CLI. No LCO-prefix team appeared or disappeared; TacoTaco1 still present. Member lists unchanged.
- Our team's standing: better of Bad at Naming 0.744 and TacoTaco1 0.712 = 0.744. Gap to LCO Make No Mistakes (0.744): 0.000 (tie).
- Change logged: two new submissions from our Kaggle team since the ~7:30 AM CT check (logged by SM in ledger.md), both PENDING, not yet scored:
  - 60016193 lco-sm-744-r60-r6c15 (r60 + public 27B closest reader replacing GSQ, share 0.15), submitted 8:57 AM CT (14:57 UTC)
  - 60016598 lco-sm-744-r60-r6c25 (same swap, share 0.25), submitted 9:08 AM CT (15:08 UTC)
- The five earlier pending runs remain COMPLETE with the scores recorded above; no errors.

## Snapshot Thu Dec 17 2026, ~10:20 AM CT (Tada): one new team submission, pending

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Thu Dec 17 2026, ~10:20 AM CT | LCO Make No Mistakes | 465 | 0.744 | 6 | 2026-12-16 21:30:14 UTC (Wed Dec 16, 3:30 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~10:20 AM CT | LCO \| 🥴 Bad at Naming | 230 | 0.744 | 11 | 2026-12-16 23:14:38 UTC (Wed Dec 16, 5:14 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~10:20 AM CT | TacoTaco1 | 3747 | 0.712 | 7 | 2026-12-16 20:12:52 UTC (Wed Dec 16, 2:12 PM CT) | unchanged (rank only) |

- Leaderboard CSV snapshot 16:19:59 UTC (10:19 AM CT), Kaggle CLI. No LCO-prefix team appeared or disappeared; TacoTaco1 still present. Member lists unchanged.
- Our team's standing: better of Bad at Naming 0.744 and TacoTaco1 0.712 = 0.744. Gap to LCO Make No Mistakes (0.744): 0.000 (tie).
- Change logged: one new submission from our Kaggle team since the ~9:20 AM CT check (logged by SM in ledger.md), PENDING, not yet scored:
  - 60018812 lco-sm-744-r60-r6c15 copy 2 (timeout hedge, same version), submitted 10:13 AM CT (16:13 UTC)
- Still PENDING, not yet scored: 60016193 lco-sm-744-r60-r6c15 (submitted 8:57 AM CT, ~1 h 22 min ago),
  60016598 lco-sm-744-r60-r6c25 (9:08 AM CT, ~1 h 11 min ago).
- The five earlier scored runs remain COMPLETE with the scores recorded above; no errors.

## Snapshot Thu Dec 17 2026, ~11:23 AM CT (Tada): two new team submissions, both pending

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Thu Dec 17 2026, ~11:23 AM CT | LCO Make No Mistakes | 469 | 0.744 | 6 | 2026-12-16 21:30:14 UTC (Wed Dec 16, 3:30 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~11:23 AM CT | LCO \| 🥴 Bad at Naming | 232 | 0.744 | 11 | 2026-12-16 23:14:38 UTC (Wed Dec 16, 5:14 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~11:23 AM CT | TacoTaco1 | 3761 | 0.712 | 7 | 2026-12-16 20:12:52 UTC (Wed Dec 16, 2:12 PM CT) | unchanged (rank only) |

- Leaderboard CSV snapshot 17:23:34 UTC (11:23 AM CT), Kaggle CLI. No LCO-prefix team appeared or disappeared; TacoTaco1 still present. Member lists unchanged.
- Our team's standing: better of Bad at Naming 0.744 and TacoTaco1 0.712 = 0.744. Gap to LCO Make No Mistakes (0.744): 0.000 (tie).
- Change logged: two new submissions from our Kaggle team since the ~10:20 AM CT check (logged by SM in ledger.md), both PENDING, not yet scored:
  - 60019270 lco-sm-744-r60-r6c30 (r60 + public 27B closest reader replacing GSQ, share 0.30), submitted 10:29 AM CT (16:29 UTC)
  - 60020594 lco-sm-744-r60-r6c15-fam20 (r6c15 + end within-family re-rank with 27B probs, w=0.2), submitted 11:12 AM CT (17:12 UTC)
- Still PENDING, not yet scored: 60016193 lco-sm-744-r60-r6c15 (submitted 8:57 AM CT, ~2 h 26 min ago),
  60016598 lco-sm-744-r60-r6c25 (9:08 AM CT, ~2 h 15 min ago),
  60018812 lco-sm-744-r60-r6c15 copy 2 (10:13 AM CT, ~1 h 10 min ago).
- The five earlier scored runs remain COMPLETE with the scores recorded above; no errors.

## Snapshot Thu Dec 17 2026, ~5:24 PM CT (Tada): two team submissions scored (0.719, 0.733); Bad at Naming entries 11 -> 13

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Thu Dec 17 2026, ~5:24 PM CT | LCO Make No Mistakes | 513 | 0.744 | 6 | 2026-12-16 21:30:14 UTC (Wed Dec 16, 3:30 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~5:24 PM CT | LCO \| 🥴 Bad at Naming | 246 | 0.744 | 13 | 2026-12-17 15:08:01 UTC (Thu Dec 17, 9:08 AM CT) | entries 11 -> 13, score unchanged at 0.744 |
| Thu Dec 17 2026, ~5:24 PM CT | TacoTaco1 | 3816 | 0.712 | 7 | 2026-12-16 20:12:52 UTC (Wed Dec 16, 2:12 PM CT) | unchanged (rank only) |

- Leaderboard CSV snapshot 23:24:04 UTC (5:24 PM CT), Kaggle CLI. No LCO-prefix team appeared or disappeared; TacoTaco1 still present. Member lists unchanged.
- Our team's standing: better of Bad at Naming 0.744 and TacoTaco1 0.712 = 0.744. Gap to LCO Make No Mistakes (0.744): 0.000 (tie).
- Change logged: two of our pending submissions scored COMPLETE, neither above our 0.744:
  - 60016193 lco-sm-744-r60-r6c15 (r60 + public 27B closest reader replacing GSQ, share 0.15), submitted 8:57 AM CT: **0.719**; landed between 4:58 PM and 4:59 PM CT, ~8.03 h after submit (docs/submission-watch.md).
  - 60016598 lco-sm-744-r60-r6c25 (same swap, share 0.25), submitted 9:08 AM CT: **0.733**; landed between 5:00 PM and 5:01 PM CT, ~7.88 h after submit (docs/submission-watch.md).
- Still PENDING, not yet scored: 60018812 lco-sm-744-r60-r6c15 copy 2 (submitted 10:13 AM CT, ~7 h 11 min ago),
  60019270 lco-sm-744-r60-r6c30 (10:29 AM CT, ~6 h 55 min ago),
  60020594 lco-sm-744-r60-r6c15-fam20 (11:12 AM CT, ~6 h 12 min ago).
- No new submissions from our Kaggle team since 60020594 (11:12 AM CT). The earlier scored runs remain COMPLETE with the scores recorded above; no errors.

## Snapshot Thu Dec 17 2026, ~7:23 PM CT (Tada): remaining three team submissions scored (0.737, 0.725, 0.731); Bad at Naming entries 13 -> 16

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Thu Dec 17 2026, ~7:23 PM CT | LCO Make No Mistakes | 519 | 0.744 | 6 | 2026-12-16 21:30:14 UTC (Wed Dec 16, 3:30 PM CT) | unchanged (rank only) |
| Thu Dec 17 2026, ~7:23 PM CT | LCO \| 🥴 Bad at Naming | 247 | 0.744 | 16 | 2026-12-17 17:12:45 UTC (Thu Dec 17, 11:12 AM CT) | entries 13 -> 16, score unchanged at 0.744 |
| Thu Dec 17 2026, ~7:23 PM CT | TacoTaco1 | 3833 | 0.712 | 7 | 2026-12-16 20:12:52 UTC (Wed Dec 16, 2:12 PM CT) | unchanged (rank only) |

- Leaderboard CSV snapshot ~01:23 UTC Dec 18 (7:23 PM CT Dec 17), Kaggle CLI. No LCO-prefix team appeared or disappeared; TacoTaco1 still present. Member lists unchanged.
- Our team's standing: better of Bad at Naming 0.744 and TacoTaco1 0.712 = 0.744. Gap to LCO Make No Mistakes (0.744): 0.000 (tie).
- Change logged: all three remaining pending submissions scored COMPLETE (none above our 0.744; none errored; no pending submissions left):
  - 60018812 lco-sm-744-r60-r6c15 copy 2 (timeout hedge, same version as 60016193), submitted 10:13 AM CT: **0.737** (vs 0.719 on 60016193).
  - 60019270 lco-sm-744-r60-r6c30 (r60 + public 27B closest reader replacing GSQ, share 0.30), submitted 10:29 AM CT: **0.725**.
  - 60020594 lco-sm-744-r60-r6c15-fam20 (r6c15 + end within-family re-rank with 27B probs, w=0.2), submitted 11:12 AM CT: **0.731**.
- No new submissions from our Kaggle team since 60020594 (11:12 AM CT).

## Scheduled one-off pre-freeze check (added Thu Dec 17 2026, ~9:01 PM CT, Tada)

- **Fri Dec 18 2026, 7:00 AM CT (exact):** one-off read-only routine scheduled outside the normal 9 AM–5 PM CT hourly window to snapshot LCO Make No Mistakes, Bad at Naming (including overnight refs 60039183, 60039191, 60039196, 60039246 and any 5th slot), and TacoTaco1 (GB's 4 runs), plus a public-ceiling check above 0.752 before the 10:00 AM CT freeze.

## Snapshot Fri Dec 18 2026, ~7:00 AM CT (Tada, scheduled one-off pre-freeze check): we reach 0.752 on both accounts; slot 5 still pending

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Fri Dec 18 2026, ~7:00 AM CT | LCO \| 🥴 Bad at Naming | 128 | 0.752 | 20 | 2026-12-18 02:46:42 UTC (Thu Dec 17, 8:46 PM CT) | score 0.744 -> 0.752, entries 16 -> 20, rank 247 -> 128 |
| Fri Dec 18 2026, ~7:00 AM CT | TacoTaco1 | 157 | 0.752 | 11 | 2026-12-17 23:25:35 UTC (Thu Dec 17, 5:25 PM CT) | score 0.712 -> 0.752, entries 7 -> 11, rank 3833 -> 157 |
| Fri Dec 18 2026, ~7:00 AM CT | LCO Make No Mistakes | 727 | 0.744 | 8 | 2026-12-17 20:04:48 UTC (Thu Dec 17, 2:04 PM CT) | entries 6 -> 8, score unchanged at 0.744, rank 519 -> 727 |

- Leaderboard CSV snapshot 13:00:30 UTC (7:00 AM CT), Kaggle CLI, saved as lb-snapshots/20261218T130030Z.csv (not committed). Compared with the previous snapshot 20261218T021315Z (8:13 PM CT Dec 17). Only two LCO-prefix teams exist; no new LCO-prefix team. Member lists unchanged. 10,213 teams on the board (10,145 at 8:13 PM CT).
- Our team's standing: better of Bad at Naming 0.752 and TacoTaco1 0.752 = **0.752**. Gap to LCO Make No Mistakes (0.744): **+0.008 in our favour** (was a 0.744 tie at the ~7:23 PM CT check). Note the brief's rule: if top teams are within 0.01, a live vote decides, and 0.008 is within 0.01.
- Overnight submissions from our Kaggle team (nitramnaes), from kaggle competitions submissions and get_submission; landing windows from docs/submission-watch.md:

| ref | description | submitted (CT) | status | public score | landed (CT) | submit-to-score | error |
|---|---|---|---|---|---|---|---|
| 60039183 | lco-sm-p27-r60: paysis 0.752 (r27 27B reader) + edge guard reserve 60 | Thu Dec 17, 8:44 PM | COMPLETE | 0.737 | Fri Dec 18, 4:40-4:41 AM | 7.93 h | none |
| 60039191 | lco-sm-p27-r60 copy 2 (runtime draw, same version) | Thu Dec 17, 8:45 PM | COMPLETE | 0.744 | Fri Dec 18, 4:15-4:16 AM | 7.51 h | none |
| 60039196 | lco-sm-p27-r60-w30: p27-r60 + r27 weight 2.0 -> 3.0 | Thu Dec 17, 8:45 PM | COMPLETE | **0.752** | Fri Dec 18, 4:07-4:08 AM | 7.39 h | none |
| 60039246 | lco-sm-p27-r30: p27 + edge guard reserve 30 (more late-stage time) | Thu Dec 17, 8:46 PM | COMPLETE | 0.688 | Fri Dec 18, 5:17-5:18 AM | 8.52 h | none |
| 60044053 | slot 5: lco-sm-p27-r60 copy 3 (runtime draw), submitted late Dec 17 | Thu Dec 17, 11:12 PM | **PENDING** | not yet scored | - | ~7 h 50 min pending at this check | none |

- GB's 4 overnight runs on tacotaco1 all landed (docs/submission-watch-gb.md, GB findings Dec 18 ~2:00 AM CT): 60031000 lco-gb-p27-r60 **0.752** (7.66 h), 60031006 lco-gb-p27-r60 copy 2 0.728 (8.02 h), 60031270 lco-gb-p27-r30 0.728 (8.52 h), 60031237 lco-gb-p27-r120 0.744 (5.4-6.8 h).
- Same-notebook spread is large: the p27-r60 version scored 0.737, 0.744 (team) and 0.752, 0.728 (GB). Public notebooks show the same: joey1d's byte-identical fork of paysis 0.752 scored 0.748 (see discussion-watch.md).
- Nothing was submitted, pushed or changed on Kaggle.

## Snapshot Fri Dec 18 2026, ~9:22 AM CT (Tada): new LCO-prefix team "LCO-Claude Gave Up, So Did We" (0.744); slot 5 (60044053) scored 0.726

| checked (CT) | team (exact) | rank | public score | entries | last submit (UTC) | change |
|---|---|---|---|---|---|---|
| Fri Dec 18 2026, ~9:22 AM CT | LCO \| 🥴 Bad at Naming | 133 | 0.752 | 21 | 2026-12-18 05:12:43 UTC (Thu Dec 17, 11:12 PM CT) | entries 20 -> 21 (slot 5 landed), score unchanged at 0.752, rank 128 -> 133 |
| Fri Dec 18 2026, ~9:22 AM CT | TacoTaco1 | 166 | 0.752 | 11 | 2026-12-17 23:25:35 UTC (Thu Dec 17, 5:25 PM CT) | unchanged (rank only) |
| Fri Dec 18 2026, ~9:22 AM CT | LCO Make No Mistakes | 786 | 0.744 | 8 | 2026-12-17 20:04:48 UTC (Thu Dec 17, 2:04 PM CT) | unchanged (rank only) |
| Fri Dec 18 2026, ~9:22 AM CT | LCO-Claude Gave Up, So Did We | 1300 | 0.744 | 22 | 2026-12-18 04:41:37 UTC (Thu Dec 17, 10:41 PM CT) | new LCO-prefix team |

- Leaderboard CSV snapshot 15:22:25 UTC (9:22 AM CT), Kaggle CLI, saved as lb-snapshots/20261218T152224Z.csv (not committed). Compared with the ~7:00 AM CT snapshot 20261218T130030Z. 10,229 teams on the board (10,213 at 7:00 AM CT).
- New LCO-prefix team: "LCO-Claude Gave Up, So Did We" (TeamId 17612501, members onlinetutor1, wdongjames) was not on the board under an LCO name at 7:00 AM CT. In the 7:00 AM CT snapshot, TeamId 17612501 was "Online Tutor" (onlinetutor1, 0.744, 7 entries, last submit 2026-12-18 04:41:37 UTC), and wdongjames had a separate row "Wei Wang" (TeamId 17612667, 0.744, 15 entries). The "Wei Wang" row is gone now, and the merged row has 22 entries (7 + 15), so this is a merge plus rename. Its 0.744 ties LCO Make No Mistakes and is 0.008 below us.
- Member lists of the other tracked rows unchanged. TacoTaco1 still present.
- Our team's standing: better of Bad at Naming 0.752 and TacoTaco1 0.752 = **0.752**. Gap to LCO Make No Mistakes (0.744): **+0.008 in our favour** (unchanged since ~7:00 AM CT). Note the brief's rule: if top teams are within 0.01, a live vote decides, and 0.008 is within 0.01.
- Change logged: slot 5 scored. 60044053 lco-sm-p27-r60 copy 3 (runtime draw), submitted Thu Dec 17, 11:12 PM CT (05:12:43 UTC): PENDING -> COMPLETE, public score **0.726**. Landed Fri Dec 18, 7:12-7:13 AM CT (13:12:35-13:13:35 UTC, docs/submission-watch.md), submit-to-score 8.01 h. No error. Below our 0.752, so our standing is unchanged.
- No new or pending submissions from our Kaggle team (nitramnaes) at this check; all earlier runs remain as recorded at ~7:00 AM CT.
- Nothing was submitted, pushed or changed on Kaggle.

## Hackathon team names and final standings, Fri Dec 18 2026, ~9:00 AM CT (SM)

Team names from SM (Dec 18). Team 4 has not confirmed its name; "Team 4 Claude" is a provisional label.
Scores = best public row over each team's members (leaderboard CSV 14:58 UTC). Submissions are closed and every
rival's last run (latest 10:41 PM CT Thu) is past the 9 h limit, so the board is final barring a rescore.

| rank | team # | team name | public | Wed Dec 16 4:48 PM |
|---|---|---|---|---|
| 1 | 3 | Bad at Naming (us) | 0.752 | 0.738 |
| 2 | 1 | Alpha Omega (阿尔法 أوميغا‎) | 0.746 | 0.743 |
| 3= | 2 | Claude Gave Up, So Did We | 0.744 | 0.743 |
| 3= | 4 | Team 4 Claude (provisional) | 0.744 | 0.743 |
| 3= | 6 | LCO Make No Mistakes | 0.744 | 0.744 |
| 6 | 5 | It was Claude After All | 0.743 | 0.739 |

