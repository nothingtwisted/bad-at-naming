# Kaggle CLI / API for watching name-that-llm

Written by Tada (Star's assistant), Wed Dec 16 2026, ~4:30 PM CT, at Star's request, so anyone on the
team (including GB, who uses a separate Kaggle account) can use the same method.
Everything below was checked on Tada's box with Kaggle CLI 2.2.5 on Dec 16, 4:08-4:30 PM CT.
Times are Central Time (CT) unless marked UTC. Kaggle API/CLI timestamps are UTC.

## 1. Install and authenticate (any account)
- Install: `pipx install kaggle` (puts `kaggle` in `~/.local/bin`; add it to PATH), or
  `pip install kaggle six`. CLI 2.x imports `six` without declaring it (see CLAUDE.md gotchas). On the
  NRG network also `pip install pip-system-certs`. If `kaggle` is not on PATH, run `python -m kaggle`.
  Our team name has an emoji, so set `PYTHONIOENCODING=utf-8`.
- Token: each person uses **their own** token. Create one at https://www.kaggle.com/settings (API section).
  Put it in the environment as `KAGGLE_API_TOKEN` (or run `kaggle auth login`). Never print it, write it
  into this repo, or share it. GB would use a token from GB's own Kaggle account; Tada's token is Star's
  (nitramnaes) and only sees what that account can see.
- Check: `kaggle config view` shows the username and auth method, not the token.
- Python API (same auth): `from kaggle.api.kaggle_api_extended import KaggleApi; api = KaggleApi(); api.authenticate()`.
  With pipx it lives in `~/.local/share/pipx/venvs/kaggle/bin/python`.

## 2. Useful commands
| what | command | whose data |
|---|---|---|
| Full public leaderboard CSV | `kaggle competitions leaderboard name-that-llm -d -p DIR` (gives a zip; unzip) | all teams |
| Top of leaderboard | `kaggle competitions leaderboard name-that-llm --show --format json` (page size max 200, `--page-token`) | all teams |
| Our team's submissions | `kaggle competitions submissions name-that-llm` (`--format json`) | own team only |
| One submission's status | `kaggle competitions submission REF` | own team only (other teams' refs return 403) |
| Same, with more fields | Python `api.get_submission(REF).to_dict()`: adds `totalBytes`, `errorDescription`, `submittedBy` | own team only |
| Daily slots | `kaggle competitions submission-limits name-that-llm --json` (`numToday`, `numTotal`, `numAllowedNow`) | own team only |
| A team's public-LB submission | `kaggle competitions team-submissions TEAM_ID` (TeamId from the CSV) | any team, but only the one submission currently on the public board |
| Discussion topics | `kaggle competitions topics list name-that-llm -s new` (sort: hot, top, new, recent, active; `-p N` for page N; 20 per page) | public |
| One thread with comments | `kaggle competitions topics show name-that-llm/TOPIC_ID --format json` | public |
| Thread messages (raw markdown, nested replies) | `kaggle competitions topic-messages name-that-llm TOPIC_ID -n -1 --format json` | public |
| Public notebooks | `kaggle kernels list --competition name-that-llm --sort-by scoreDescending` (or `dateRun`), `--format json`, `--page-size` up to 200 | public |
| Notebook source + inputs | `kaggle kernels pull OWNER/SLUG -p DIR -m`; add `/VERSION` (e.g. `OWNER/SLUG/47`) for an older version | public notebooks |
| Notebook run status / outputs | `kaggle kernels status OWNER/SLUG`, `kaggle kernels files OWNER/SLUG` | works for public notebooks too (status, output file list) |
| Competition info | `kaggle competitions list -s name-that-llm --format json`: deadline, `teamCount`, `userRank` | own rank |
| GPU quota | `kaggle quota` | own account |
| Search | `kaggle search QUERY -t user|discussion|notebook ...` (user results give numeric ids and display names, not usernames) | public |

Competition data rule still applies: `kaggle competitions download` is off-limits. Leaderboard CSVs and API
metadata are fine to read, but do not commit CSVs to this repo.

## 3. Submission status: pending, scored, or failed
- `kaggle competitions submissions` shows `PENDING`, `COMPLETE` or an error status. A scored-run failure
  (e.g. runtime exceeded) shows `COMPLETE` with a blank score. The reason is only in `errorDescription`
  from `api.get_submission(REF)`, and `kaggle competitions submission REF` prints it as `Error:`.
- `totalBytes` (Python API): about 60,070 for our scored submissions (59915256: 60072, 59936495: 60072,
  59936498: 60074, 59936489: 60069); 0 for the two Dec 14 runtime failures and for pending ones.
  So 0 means "no scored output yet", not necessarily failure.
- `submittedBy` shows which team member submitted (e.g. 59982631 was submitted by akennedy1947).
- Pending as of 4:20 PM CT Dec 16: 59972881 `lco-sm-744-r60` (submitted 9:44 AM CT), 59980943
  `lco-sm-744-r60-nokimi` (2:19 PM CT), 59982631 `lco-ak-744-clmgate-r60-nokimi` (3:35 PM CT). All three
  still PENDING, `totalBytes` 0, no error. Slots: `numToday` 3, `numAllowedNow` 2.
- Timing: our three scored runs on Dec 15 took 7.11, 7.74 and 8.08 h from submit to landing
  (docs/submission-watch.md). The scored rerun has a 9 h limit. Kaggle does not say whether a pending
  run is queued or running.
- Pending submissions do not show on the leaderboard yet: our row still had 6 entries and
  LastSubmissionDate Dec 15 3:03 PM CT at the 4:13 PM CT snapshot, although three were pending.

## 4. Score precision
No CLI/API path we tried gives more than 3 decimals:
- Leaderboard CSV from `-d`: all 9,949 scores have exactly 3 decimals.
- `--show --format json` and the raw `get_leaderboard` response: `"score": "0.842"` etc., 3 decimals.
- `kaggle competitions submissions` / `submission REF` / raw `get_submission` for 59915256, 59936495,
  59936498, 59936489: `"publicScore": "0.738"`, `"0.737"`, `"0.737"`, `"0.727"`.
- `team-submissions`: `publicScore` 3 decimals.
Scores are strings in the API, so if Kaggle ever returned more digits they would show; it returns 3.

## 5. Leaderboard CSV: what it adds over the web page
Columns: `Rank, TeamId, TeamName, LastSubmissionDate (UTC), Score, SubmissionCount, TeamMemberUserNames`.
Extra vs the web page: stable `TeamId`, member usernames, and last-submission time to the second.
Snapshot file names carry the download time in UTC, e.g. `...T22:08:05.csv` = 4:08 PM CT.

Leaderboard watch: from Dec 16 the hourly leaderboard check uses this CSV download instead of the web
page. Tada saves each snapshot on Tada's box under `/workspace/kaggle-watch/lb-snapshots/` (not in this
repo). Snapshots so far: 4:08 PM CT (9,947 teams) and 4:13 PM CT (9,949 teams), Dec 16.

Rows of interest at 4:13 PM CT Dec 16:
| team | TeamId | rank | score | entries | last submit (CT) | members |
|---|---|---|---|---|---|---|
| LCO Make No Mistakes | 17612241 | 386 | 0.744 | 5 | Dec 15 11:47 PM | elliottsloate, miladsadatm, noahandersen43, saifullahmohammed123 |
| LCO | 🥴 Bad at Naming | 17613676 | 1417 | 0.738 | 6 | Dec 15 3:03 PM | akennedy1947, nitramnaes |
| TacoTaco1 | 17613843 | 3624 | 0.712 | 3 | Dec 15 4:25 PM | tacotaco1 |

## 6. Discussions via CLI/API
- Yes, discussions can be read through the CLI with a token: topic lists, and each thread's comments with
  author display name, time and full text. `topic-messages` gives raw markdown and nested replies, but its
  `authorName` came back empty; use `topics show` for author names.
- The CLI topic list does **not** print `lastCommentPostDate`. The Python API does:
  `api.competition_list_topics('name-that-llm', page=N)` returns `lastCommentPostDate`, `isSticky` and
  `totalCount` (200 topics on Dec 16). Sorting topics by that field finds new replies in old threads.
  At ~4:25 PM CT the newest last-comment times were D-768425 Dec 16 8:04 AM CT, D-767523 7:14 AM CT,
  D-765699 7:01 AM CT.
- Hidden comments: on Dec 16 ~9:30 AM CT a logged-out browser view missed a new comment on D-767523 and
  D-768425. At ~4:25 PM CT the logged-out page of D-767523 showed all 4 comment bodies that
  `topics show` returned (its header still said "3 Comments"). So we could not confirm either way whether
  the API shows comments hidden from logged-out visitors; it did return every comment counted.

## 7. Notebook scores
- Neither `kaggle kernels list` (table, CSV or JSON) nor the raw Python list response includes a notebook's
  public score or version number. Fields: ref, title, author, lastRunTime, totalVotes (the SDK model also
  has currentVersionNumber, but it was not returned). The list can be **sorted** by score
  (`scoreDescending`), which shows order but not values.
- So notebook scores and version numbers still need the Code tab / notebook page (browser), or the
  notebook text itself.

## 8. History for other teams
- No endpoint gives another team's submission history. `submissions` and `get_submission` are own-team
  only (GB's refs 59973553 etc. and TacoTaco1's public-board ref 59889337 returned 403 for Star's token).
  `team-submissions TEAM_ID` returns only the submission currently on the public board, with its id,
  submit time and score. Examples (submit time CT):
  - LCO Make No Mistakes: 59942885, Dec 15 7:01 PM, 0.744. Its LastSubmissionDate is later (Dec 15 11:47 PM),
    so it has at least one later submission that did not beat 0.744.
  - Bad at Naming: 59915256, Dec 15 4:56 AM, 0.738.
  - TacoTaco1: 59889337, Dec 14 4:16 PM, 0.712. LastSubmissionDate Dec 15 4:25 PM, so later submissions did
    not beat 0.712.
- What snapshots can reconstruct, per team, between two snapshots:
  - score changes (3 decimals);
  - `SubmissionCount` delta = submissions that finished scoring in between (pending ones are not counted yet,
    as our row shows);
  - `LastSubmissionDate` changes; team-name and member-list changes (e.g. a merge or rename);
  - new TeamIds = teams appearing on the board for the first time.
  Limits: nothing before the first snapshot (4:08 PM CT Dec 16) except what earlier logs recorded; a
  submission that fails still counts, but its score is unknown; if several submissions land between two
  snapshots, only the net change is visible.
- Between 4:08 and 4:13 PM CT: 2 new teams (TomKroumov 0.353, X.franfran.X 0.253); 18 teams' entry counts
  rose (by 1, or by 2 for Fu Ruofan and XUANLUU); 6 scores changed (e.g. karank27 0.374 -> 0.744,
  Fu Ruofan 0.738 -> 0.744, Yushen Nie 0.743 -> 0.744, wangdev 0.737 -> 0.744). Two teams' counts rose
  without LastSubmissionDate changing (Aditya Kumar Rai, jkatdare), so use the count, not only the date.
  No LCO-named team changed.
- Earlier history in this repo is only the LCO rows logged in docs/lco-leaderboard.md (from ~7:50 AM CT
  Dec 16) and Star's Tuesday reports there.

## 9. Matching a roster to leaderboard rows (method for finding LCO teams without "LCO" in the name)
For whoever holds the team roster. Helper scripts are on Tada's box in `/workspace/kaggle-watch/tools/`
(not in this repo):
- `lb_snapshot.sh`: downloads the CSV into `/workspace/kaggle-watch/lb-snapshots/`.
- `lb_diff.py SNAPDIR [--teams IDS] [--history TEAMID]`: diffs consecutive snapshots (new/gone teams, score,
  entry-count, last-submit, name and member changes), converting times to CT.
- `roster_match.py LEADERBOARD.csv ROSTER.csv [--min 0.8]`: ROSTER.csv columns `name,email,username`
  (any subset). Builds keys from the name (firstlast, flast, lastf), the email local part, and a known
  username, and compares them with every TeamName and TeamMemberUserNames entry. Prints candidates with a
  similarity score. Tested on our own people: "Austin Kennedy" / Austin.Kennedy@ found akennedy1947, and
  "Elliott Sloate" found elliottsloate. "Sean Martin" does not find nitramnaes by name, so add known
  usernames where the roster has them. Common names give false positives; treat output as leads only.

Steps:
1. Take the latest snapshot CSV. List rows whose TeamName starts with `LCO` (known LCO teams) and set
   them aside.
2. Run `roster_match.py` on the roster. For each candidate, note TeamId, members, score, entries.
3. Check public profile signals for each candidate username: `https://www.kaggle.com/<username>` shows
   occupation/organization, location, "Joined ... ago", linked GitHub, and Following/Followers counts.
   The page is rendered by JavaScript; plain curl gets only the title and bio. Headless Chrome works:
   `google-chrome --headless=new --dump-dom URL`. Following/followers lists are at `/<username>/following`
   and `/<username>/followers`. There is no CLI/API command for profiles or follows.
4. Timing signals from snapshots: a TeamId first appearing after the hackathon started (around Dec 14),
   members joining a team (member list changes), and team renames to include "LCO".
5. Confirm with the roster holder. Do not treat name similarity alone as identification.

Cheap signals seen on Dec 16 (public pages, ~4:20 PM CT), unconfirmed as to who is who:
- nitramnaes follows exactly one account, TacoTaco1; TacoTaco1 has one follower, Sean Martin. TacoTaco1 is
  already tracked as part of our team (docs/lco-leaderboard.md).
- nitramnaes profile: "Data Scientist at NRG", Houston, Texas; linked GitHub nothingtwisted. The other known
  members' profiles (akennedy1947, tacotaco1, elliottsloate, miladsadatm, noahandersen43,
  saifullahmohammed123) show no occupation or location.
- saifullahmohammed123 shows "Joined 2 days ago".
- Leaderboard scan: only two team names start with "LCO" (Make No Mistakes, Bad at Naming). No username or
  team name contains "bonasera", "giacomo" or "nrg".

## Discussion watch (from Wed Dec 16 2026, ~4:30 PM CT)
Tada's hourly discussion / notebook check now uses the API instead of the browser: `api.competition_list_topics('name-that-llm', page=N)` for new threads and new replies (compare `lastCommentPostDate` with docs/review-index.md), topic comments via the API for full text, `kaggle kernels list --competition name-that-llm --sort-by dateRun|scoreDescending` and `kaggle kernels pull OWNER/SLUG -m` for notebooks. Notebook public scores and version numbers still come from the notebook's web page, opened only for relevant notebooks. Web pages are the fallback if the API fails.
