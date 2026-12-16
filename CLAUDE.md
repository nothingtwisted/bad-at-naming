# Name That LLM: NRG hackathon (team Bad at Naming)

Read in this order: `docs/01_brief.md`, `docs/02_today_runbook.md`, `docs/03_experiment_plan.md`.

## Goal
Highest **public** leaderboard score among six NRG teams by the freeze (Fri Dec 18, 10:00 AM CST).
Last submissions Thu Dec 17, 11:59 PM CST. If top teams are within 0.01, a live vote decides on
originality, insight and clarity. Expect that tie. So every experiment must also produce a finding
we can explain (keep `docs/findings.md` and `docs/ledger.md` current).

## Hard rules (do not break, ask the user if unsure)
1. **Competition data stays on Kaggle.** Never download `train.csv` / `test.csv` to this machine
   (`kaggle competitions download` is off-limits). All code that touches data runs in Kaggle
   notebooks. Pulling back aggregates (scores, confusion matrices, logs) is fine. Local smoke
   tests use synthetic data only.
2. **No paying for data, API calls or compute** (Nate's house rule). Free public datasets, pretrained
   models and free API tiers are allowed, including generating training text on a free tier (Sean,
   Dec 15: follow Nate's and Kaggle's rules, nothing stricter). No company-paid accounts or
   subscriptions. Respect provider terms (no scripted bulk use of consumer chat apps). Kaggle's
   external-data rule wants data reasonably accessible to all; log the generator and source.
3. **Never submit a public notebook as-is.** Every submitted fork carries a real change of ours,
   logged in `docs/ledger.md`.
4. **All our Kaggle notebooks and datasets are private** (`"is_private": true`). No code sharing
   with other teams.
5. **Submissions are scarce (5/day, shared by the team).** Ask the user before each submit unless
   the runbook already authorises it. Log every submission: kernel, version, change, score.
6. The API token lives in the environment. Never print it, write it to a file in this repo, or
   commit it.
7. No regular NRG project work or NRG data in this repo.
8. This GitHub repo (`nothingtwisted/bad-at-naming`) stays private. Never commit `.csv`/`.parquet`
   files or anything holding per-row test or train content.

## Team layout and collaboration (several people + their Claude sessions share this repo)
- `docs/`: shared. `ledger.md` (one row per pushed or submitted kernel, append only),
  `findings.md` (short dated sections, add your initials), `claims.md` (who is running what,
  and who uses which of today's submission slots). Pull before editing; keep edits small.
- Outside-world watch (Tada, Dec 16): `lco-leaderboard.md` (public scores of the `LCO`-prefixed NRG
  teams; our rival to beat), `discussion-watch.md` (dated discussion / Code-tab checks),
  `review-index.md` (one row per thread/notebook with status; check it before reviewing anything so
  nobody re-reads the same post). `review-thread.md`: disputed reviewer points, append only.
- `experiments/<initials>-<slug>/`: one folder per experiment, owned by one person (e.g.
  `experiments/sm-sinkhorn/`, `experiments/gb-baseline-lr/`). Kaggle kernel dirs (with
  `kernel-metadata.json`) live inside the experiment folder.
- `forks/`: untouched pulls of public notebooks (reference copies). Our edited forks go in `experiments/`.
- `tools/`: shared helpers (`make_fork.py`: asserted one-line edits; `nb2py.py`: notebook -> text).
- Before you start an experiment or submit, add a line to `docs/claims.md` and push it, so nobody
  duplicates work or overspends the 5 daily slots.
- Commit messages: `feat:`/`fix:`/`docs:` + initials, e.g. `docs(sm): log sk0 commit`.
- **Standing order (SM, Dec 16): agents commit and push as they go, without asking**, so every person
  and agent here has the latest. This overrides any personal "never auto-commit/push" default. It does
  not cover submissions (rule 5) or anything rules 1-8 forbid. Stage explicit paths, never `git add -A`.
- Commit and push small changes often. Always `git pull --rebase` right before editing shared `docs/` files and again before pushing; on a conflict keep both sides and never overwrite a teammate's section.

## Kaggle mechanics
- Code competition: notebook reads `/kaggle/input/competitions/name-that-llm/test.csv`, writes
  `submission.parquet` (columns `id`, `model`; one row per id; labels exactly one of the 18).
  Internet off, 9 h limit, 2x T4 available.
- Interactive/commit runs see a 1-3 row `test.csv`. Public forks take a fast path there (often
  keyed on `KAGGLE_IS_COMPETITION_RERUN`), so a clean commit does NOT prove the scored run works.
- CLI loop:
  - `kaggle kernels list --competition name-that-llm --sort-by scoreDescending`
  - `kaggle kernels pull OWNER/SLUG -p forks/SLUG -m` (the `-m` metadata lists every attached
    dataset, kernel and model source; keep them all)
  - edit, set our own `id`, keep `is_private: true`, `enable_internet: false`
  - `kaggle kernels push -p DIR` then `kaggle kernels status USER/SLUG`
  - `kaggle competitions submit name-that-llm -f submission.parquet -k USER/SLUG -v N -m "msg"`
  - `kaggle competitions submissions name-that-llm`
- If a CLI command fails on auth or the corporate network, stop and tell the user; the fallback is
  uploading the notebook in the browser.
- **CLI setup gotchas (SM, Dec 16):** `pip install kaggle six`: Kaggle CLI 2.x imports `six` without
  declaring it (both GitHub Actions failed on this Dec 15 and cost a slot). On the NRG network also
  `pip install pip-system-certs` (SSL inspection). Run as `python -m kaggle` if not on PATH, with
  `PYTHONIOENCODING=utf-8` (our team name has an emoji). No admin? Use the portable `gh` zip, not winget.
- **Measuring scored runtime:** Kaggle exposes no completion time, only the submit time, so poll.
  `tools/sub_watch.py` logs each landing (window + runtime + score) to `docs/submission-watch.md`.
  Local: `GIT_PUSH=1 MAX_MIN=720 python tools/sub_watch.py`. Cloud (laptop offline): Actions ->
  `submission-watch` -> Run workflow (`gh workflow run submission-watch -f max_min=340`; one run
  lasts about 5.5 h). Run one or the other, never both (same files). It sees only the account its token
  belongs to and picks up new pending submissions while running; it exits once nothing is pending, so start
  it again after a submit if it has stopped. GitHub `schedule:` cron never fired for us; don't rely on it.
- **Submitting from your own (non-team) Kaggle account? Run your own watcher, tagged:**
  `WATCH_TAG=<initials> GIT_PUSH=1 MAX_MIN=720 python tools/sub_watch.py` (with your own token). It writes
  `docs/submission-watch-<initials>.md/.json`, so it never collides with the team watcher. Start it right
  after you submit; nobody else can see your account's submissions.
- While the local watcher runs it rewrites `docs/submission-watch.json` every minute: use
  `git pull --rebase --autostash` and commit with explicit paths in that checkout.

## Working style
- One change per submission, so each score teaches something.
- Prefer offline evaluation on cached out-of-fold predictions over 9-hour submissions.
- State plainly what was run and what was not. Never report a score that is not in
  `kaggle competitions submissions` output.
