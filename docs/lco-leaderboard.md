# LCO leaderboard watch

Tracks public-leaderboard rows for teams whose name starts with `LCO`, from
https://www.kaggle.com/competitions/name-that-llm/leaderboard?search=lco
(the search also returns teams that do not start with "LCO"; those are ignored).
Our team is listed as `LCO | 🥴 Bad at Naming`.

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
