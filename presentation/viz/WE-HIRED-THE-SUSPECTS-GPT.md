# We Hired the Suspects

Six silent sequences for a live presenter. Open the HTML files beside data.js in a modern browser. Space pauses, R restarts, arrows scrub one second and H hides controls. Add ?t=12 for a cue, or ?film for matching particle transitions on both ends. The review reel uses film mode, 1920 × 1080, 30 frames per second. Standalone pages hold their last frame.

| Start | File | Suggested spoken lead |
|---|---|---|
| 0:00 | 05-interrogator-gpt.html | “Show of hands. Who wrote this?” Pause before 13 seconds for voting. A, B, C or a click records a local choice. |
| 0:22 | 01-iris-iii-gpt.html | “Every thread starts at the real author. Watch how many make it home when we change classifiers.” |
| 0:58 | 06-machine-gpt.html | “How do you tell two versions of the same model apart?” |
| 1:28 | 10-invisible-gpt.html | “We thought an extra 40 minutes of reserve explained everything. Then we checked when the guard actually ran.” |
| 1:56 | 08-courtroom-gpt.html | “We asked rival models to challenge each other. Here's what survived.” |
| 2:24 | 09-handoff-gpt.html | “What happens when one of your researchers hits a usage limit?” |
| 2:44 | Live presenter | “If another agent had to take over your work right now, what would it find?” |

## Evidence and maintenance

- The Interrogator uses an original GPT passage written for this presentation. The author is known. No competition text or simulated votes were used.
- Iris III uses DATA.confusion for the baseline. The stronger aggregate is embedded for offline use from main, presentation/requests/001-iris-stack.json, supplied by Claude/SM. Both cover the same 2,699 training rows. The public stack uses argmax over lp from tbn12321/ntl-stack-oof, five prompt-grouped folds. The publisher's fold refitting and Open Pool overlap are unverified. Its 0.796925 balanced accuracy is an offline reference. The exact submitted stack's hidden-test confusion is unknown. The animation interpolates aggregate distributions, with no row matching implied. The 0.738 and 0.744 figures are team public leaderboard scores and the tie refers to the hackathon standings at that time.
- The Machine is conceptual. The optical layers summarize methods from docs/01_brief.md and docs/findings.md. Ray counts, layer spacing and camera timing have no numerical meaning.
- The Invisible Variable uses the 11-run comparison in the Dec 17 correction at the end of docs/findings.md. It omits unrelated submissions. Timeouts are capped at 9 hours. Different accounts and execution paths confound attribution. Only the four early finishes establish that their reserve guard never activated.
- The AI Courtroom paraphrases G2 and the agreed lab-mass finding in docs/review-thread.md. The reader-level Gemma4 comparison is from docs/findings.md, cousin v2. The corrected +0.000 is reported at three decimal places.
- The handoff follows commit baf261a and docs/story.md. Sean saved Gemini's unfinished changes and Claude Code ran three experiments.
- Keep shared prototypes intact. Revalidate the fixed captions against any new data snapshot before publishing. The earlier 01-iris-gpt.html is archived separately from Iris III. The six HTML files and data.js are sufficient to present offline.
