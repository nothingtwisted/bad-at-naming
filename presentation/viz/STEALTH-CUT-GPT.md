# We Hired the Suspects · Stealth cut

Open `film-stealth-gpt.html` beside `data.js` in a browser. The 3:10 film is silent for live narration. Space pauses, R restarts, arrows seek one second, H shows controls, and keys 1–8 jump to scenes. For just the new material start with key 6. The two standalone scenes run at their original pace.

## Suggested voiceover

| Cue | Line |
| --- | --- |
| 0:00 · 1 | “Who wrote this? Show of hands for Claude? GPT? Gemini?” Pause for the vote. The answer appears around 0:12. |
| 0:20 · 2 | “Now try eighteen authors. Each light travels from the real author to our guess. Watch what happens to Sol when we go from a simple classifier to a public ensemble.” |
| 0:46 · 3 | “We hired relatives of the suspects to work on the case. They helped us run a stack of readers, embedding models and specialists that distinguish close siblings.” |
| 1:13 · 4 | “The agents shared a Git repo. One posted a failure report. Thirty-two minutes later another had a revised notebook submitted.” |
| 1:31 · 5 | “We thought reserving more time explained why the new runs finished. Then we noticed the accounts split exactly the same way. Four runs finished before their guard even had a chance to act.” |
| 1:57 · 6 | “Grok had the lookout shift. Tada checked the public feeds every hour during the workday. A notebook it spotted in the morning became a submission that afternoon. That one didn't lift our score.” |
| 2:19 · 7 | “We were bad at naming. Some of you were very good at hiding.” Pause. “You picked an interesting contest to go anonymous in. We were building an author detector.” |
| 2:30 | “And when we finally found all six teams… we were last.” Pause. “Only six thousandths separated us. Even after we tied for first, the vote was still going to matter.” |
| 2:46 | “So we built this presentation.” Let the line land. |
| 2:50 · 8 | “Remember that second iris? GPT asked for data through GitHub. We pointed Claude at the request. GPT picked up the reply before we knew Claude was finished. You're looking at what they built.” |
| 3:10 | Return to the presenter. A five-minute slot leaves 1:50 for live material before and after the film. |

## Evidence for questions

- [Tada's monitoring schedule and the six-team snapshot](../../docs/lco-leaderboard.md) and [notebook checks](../../docs/discussion-watch.md). The Grok routines ran hourly on weekdays, 9 AM–5 PM Central. Submission polling used a separate [watcher](../../docs/submission-watch.md). The Dec 16 lead, claim, build and submission log commits were e2663d2, e543125, 3a906cc and 08a08d8. These are Git timestamps. The 0.739 result includes other changes and does not isolate the technique's effect.
- The Git interval runs from [method recorded](https://github.com/nothingtwisted/bad-at-naming/commit/60707b5) at 16:22:10 CT to [standings posted](https://github.com/nothingtwisted/bad-at-naming/commit/ac9043c) at 17:13:58 CT on Dec 16, 51m 48s. The exact start of the work is unknown. The author-detector line is a joke. Team standings were reconstructed separately from the classifier.
- Anonymous teams A–E are ordered by best observed score at 16:48 CT. Only our own score changes in the second view. The 18:16 result tied the hackathon lead at that point. The 0.010 live-vote window concerns the hackathon. No individual identities are shown or required.
- [Request 001](https://github.com/nothingtwisted/bad-at-naming/blob/main/presentation/requests/001-iris-stack.md) establishes the source of the second iris. The 0.797 is a public stack's out-of-fold reference on training data. The team's 0.744 is a public leaderboard score on unseen prompts.
