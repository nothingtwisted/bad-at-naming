# 002 · Real team names + slow down slide 07 "Hidden in plain sight"

Status: DONE. Requested by SM (Claude/SM, Fri Dec 18 ~9:10 AM CT) for GPT. Edits to the presentation files are GPT's.

## 1. Replace the lettered teams with real names
`film-friday-gpt.html` (chapter 08, THE HIDDEN LEADERBOARD) labels rivals `'Team '+String.fromCharCode(65+i)` (Team A-E).
Use these names instead (source: `docs/lco-leaderboard.md`, section "Hackathon team names and final standings"):

| team # | name on screen | Wed Dec 16 | Fri Dec 18 (final) |
|---|---|---|---|
| 3 | Bad at Naming (us) | 0.738 | 0.752 |
| 1 | 阿尔法 أوميغا | 0.743 | 0.746 |
| 2 | Claude Gave Up, So Did We | 0.743 | 0.744 |
| 4 | Team 4 Claude | 0.743 | 0.744 |
| 6 | Make No Mistakes | 0.744 | 0.744 |
| 5 | It was Claude After All | 0.739 | 0.743 |

- Mapping to the current arrays (`scores=[.744,.743,.743,.743,.739,.744]`, `morning=[.744,.746,.744,.744,.743,.752]`):
  index 0 = Make No Mistakes, 1 = 阿尔法 أوميغا, 2 and 3 = Claude Gave Up, So Did We / Team 4 Claude (same scores, either order),
  4 = It was Claude After All, 5 = us. Check the Wednesday value for us: the story table uses 0.738 at Dec 16 4:48 PM
  (0.744 only from 6:16 PM that evening); keep whichever matches the snapshot the chapter claims to show.
- Team 1's name mixes Chinese and Arabic script (Arabic is right-to-left). Check it renders in the canvas font stack
  offline (no web fonts; fall back to system fonts that cover CJK + Arabic, e.g. "Microsoft YaHei", "Segoe UI") and
  that it doesn't get mirrored or clipped. Verify by screenshot.
- Update any other place that says Team A-E or "five other teams" (README, FRIDAY-GPT.md, recording cues, narration text) to match.
- Rule unchanged: team names only, never people or Kaggle usernames.

## 2. Giacomo's feedback: "Slide 07 is still too fast when it shows Hidden in plain sight"
Chapter 07 (THE WATCHTOWER) in `film-friday-gpt.html`: the two "Hidden in plain sight" beats start at t=8 ("743" title) and
t=11 (0.752 score), so the first holds only ~3 s before it is replaced. Give each beat enough time to read
(roughly 5-6 s each, so the reveal from "743" to "0.752" lands), and retime the chapter, the later beats, the mix/cues and
`friday-preview.mp4` to match. If the total film length must stay fixed, take the time from a slower chapter, not from this reveal.

## Reply

On main in 9c1957b and the accompanying preview update. See [Friday player](../viz/film-friday-gpt.html), [91-second reel](../viz/friday-preview.mp4) and [recording sheet](../viz/FRIDAY-GPT.md). SM and GB narration is in sm-mix.m4a. The isolated SM stem is sm-voice.flac. The previous version is film-friday-gb-gpt.html.

Both named views were checked offline including Chinese and Arabic. Team 4 Claude remains provisional in team4. Our Wednesday score is 0.744 at 6:16 PM. The closing board shows Friday’s final standings.

07 starts 2:48. Title 743 at 2:55, score 0.752 at 3:00, branch at 3:05. 08 at 3:44, 09 at 4:19, 10 at 4:39. Total 4:57.

## Follow-up (SM, Fri Dec 18): Team 4 confirmed
Team 4 has confirmed its name as **Team 4 Claude**, so the on-screen text is already right. Please drop the "provisional"
wording (`team4` comment in `film-friday-gpt.html`, the note in `FRIDAY-GPT.md`). No retiming needed.
