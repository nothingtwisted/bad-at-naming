# Bad at Naming · offline presentation cuts

For the latest film, open [film-stealth-gpt.html](film-stealth-gpt.html) from a local checkout of `main`. See [the presenter cues](STEALTH-CUT-GPT.md). The table below covers the original four cuts.

Open any HTML file beside the shared data.js. No build or network required. Use Space to pause or resume, R to replay, arrows to step one second, H to hide the controls and ?t=SECONDS to start at a cue. Each film holds its last frame. The HTML is the source of truth. Push updates directly to `main` as you go so everyone can see the latest version.

| Cut | Length | Presenter cues |
| --- | --- | --- |
| 01-iris-gpt.html | 34 s | Flash at 5 s, Sol at 11 s, the four labs at 17 s, time limit at 22.5 s, leaderboard at 28 s |
| 02-relay-gpt.html | 36 s | All commits, edge guard at 6 s, timeout report at 18.5 s, resubmission at 26 s, score at 30.5 s |
| 03-orchard-gpt.html | 30 s | First public notebook, second family at 11 s, reserve at 17.5 s, Kimi comparison at 20.5 s |
| 04-deadline-gpt.html | 30 s | Three variants, four timeout examples at 11 s, reserve-60 run at 18 s, result at 24 s |

## Data and editorial decisions

Use the frozen aggregate data.js and docs/story.md on `main`. Recheck the captions and layout if the data changes. No competition rows are needed.

- Iris uses one strand per baseline confusion count. Cross-validation and public scores come from different evaluations. The four-lab braid depicts collaboration. The dial shows the measured r60 runtime. Neither represents a reconstructed final confusion matrix.
- Relay uses Central time. The 32 minutes run from the failure report to submission, rounded to the nearest minute. The result came later. The final point in that close-up comes from the submission record.
- Orchard shows the descendants of two public notebooks. The independent baseline is in Iris. Use the notebook IDs to maintain the hand-positioned nodes. Branch length and reveal order are editorial. The gold path traces ancestry, including a failed parent. A red node still indicates a timeout.
- Deadline compares selected runs on an elapsed-hour axis. The race is staged, with separate playback speeds for each group. Timeout marks show the nine-hour cap because watcher timestamps can include polling delays. The 58-minute spread comes from 8.08 minus 7.11 hours. Reserve and actual time remaining are distinct.
