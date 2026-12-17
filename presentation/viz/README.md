# Viz prototypes (presentation, 5-min slot)

Story: `docs/story.md`. Data: `data.js` (`window.DATA`), rebuilt by `python -I presentation/viz/build_data.py`.
Aggregates only (git log, watch logs, ledger facts, baseline confusion counts). Never add per-row competition data.

## Shared design language (keep every piece consistent)
- **Stage:** 1920x1080 logical canvas, letterboxed to the window (`devicePixelRatio`-aware). Recordable as video.
- **Self-contained:** one HTML file each. No CDN or network (the presentation room may be offline). Load `data.js` via `<script src="data.js">`.
- **Background:** near-black ink `#06070b` with a faint vignette and very subtle grain. Glow via additive blending (`globalCompositeOperation = 'lighter'`).
- **Lab colours (same everywhere):**
  - Claude: warm coral `#ff7a59`
  - Gemini: electric blue-violet `#7b8cff`
  - GPT: mint `#3ee6b0`
  - GLM: amber `#ffc145`
  - Kimi: magenta `#ff4fa3`
  - Qwen: cyan `#38d6ff`
  - Grok / Tada: pale silver `#cfd6e6`
- **People lanes:** SM `#ff7a59` (Claude Opus), GB `#ffb38a` (Claude Fable), AK `#ff9d7a`, Tada `#cfd6e6`, Gemini `#7b8cff`, GPT `#3ee6b0`, bot `#59607a`.
- **Status colours:** score/success = soft gold `#ffd47a`; timeout = ember red `#ff3b3b`; no-go = desaturated grey `#4a5068`.
- **Type:** `Inter, "Segoe UI", system-ui`, light weights, generous letter-spacing on small caps labels. Minimal text: one title line plus a few labels.
- **Motion:** eased, physical (springs, flow fields, curl noise). Nothing jittery. 60 fps on a laptop. Prefer canvas 2D; WebGL only if needed.
- **Controls:**
  - Space: play/pause.
  - R: restart.
  - Left/right arrows: scrub.
  - `?t=SECONDS`: start mid-way.
  - Auto-plays once in about 20-40 s, then holds on a beautiful end frame.
  - H: hide the small hint text (for recording).

## Pieces
| file | beat | idea |
|---|---|---|
| `01-suspects.html` | hook / the problem | 18 suspects as glowing attractors grouped by lab; thousands of particles stream from each true model to where the baseline classifier sends them (the confusion matrix as fluid); lab families tangle |
| `02-nervous-system.html` | the repo | commit swimlanes over 3.5 days; cross-teammate reactions fire as light pulses between lanes; the named moments surface as captions |
| `03-lineage.html` | evolution | force-directed radial tree growing from the public roots through our notebooks; timeouts flare and burn out, no-gos fade, the path to 0.744 lights last |
| `04-nine-hour-river.html` | the clock | each scored run is a luminous stream along a 0-9 h axis; same-code runs fan out ~1 h; low-reserve runs hit the 9 h wall and shatter; r60 slips through |
