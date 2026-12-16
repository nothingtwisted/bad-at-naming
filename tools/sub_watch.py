"""Watch pending Kaggle submissions and log when each one lands (Kaggle exposes no completion time).

Polls every POLL_S seconds for up to MAX_MIN minutes while anything is pending. On each landing it appends a
row to docs/submission-watch.md: landed in (last poll seen pending, first poll seen complete], runtime
measured from the submit time (includes any queue wait). State survives restarts in docs/submission-watch.json.
Run: python tools/sub_watch.py  (needs KAGGLE_API_TOKEN). Set GIT_PUSH=1 to commit and push each update.
Watching your own (non-team) Kaggle account: set WATCH_TAG=<initials> so it writes docs/submission-watch-<initials>.*
"""

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "name-that-llm"
POLL_S = int(os.environ.get("POLL_S", 60))
MAX_MIN = float(os.environ.get("MAX_MIN", 340))
ROOT = Path(__file__).resolve().parents[1]
TAG = os.environ.get("WATCH_TAG", "")  # set per account (e.g. gb) when watching a non-team Kaggle account
_SUFFIX = f"-{TAG}" if TAG else ""
STATE = ROOT / "docs" / f"submission-watch{_SUFFIX}.json"
LOG = ROOT / "docs" / f"submission-watch{_SUFFIX}.md"
HEADER = (
    "# Submission watch (auto, tools/sub_watch.py)\n\n"
    "Landed in (last seen pending, first seen complete], UTC. Runtime = landed - submitted (includes queue wait).\n\n"
    "| ref | description | submitted | last pending | first complete | runtime (h) | +/- (min) | score | error |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


def utc(d: datetime) -> datetime:
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d


def fmt(d: datetime) -> str:
    return d.strftime("%m-%d %H:%M:%S")


def git_push(msg: str) -> None:
    if os.environ.get("GIT_PUSH") != "1":
        return
    paths = [str(STATE), str(LOG)]
    subprocess.run(["git", "add", *paths], cwd=ROOT, check=True)
    if subprocess.run(["git", "diff", "--cached", "--quiet", "--", *paths], cwd=ROOT).returncode == 0:
        return
    subprocess.run(["git", "commit", "-qm", msg, "--", *paths], cwd=ROOT, check=True)
    for _ in range(5):
        subprocess.run(["git", "pull", "-q", "--rebase", "--autostash"], cwd=ROOT)
        if subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
            return
        time.sleep(10)


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if not LOG.exists():
        LOG.write_text(HEADER)
    t_end = time.time() + MAX_MIN * 60
    while True:
        now = datetime.now(timezone.utc)
        try:
            subs = api.competition_submissions(COMP)
        except Exception as e:
            print(f"{fmt(now)} poll failed ({type(e).__name__}), retrying", flush=True)
            if time.time() + POLL_S > t_end:
                break
            time.sleep(POLL_S)
            continue
        landed = []
        for s in subs:
            ref, status = str(s.ref), str(s.status).split(".")[-1].split(":")[0].strip("<> ")
            if status == "PENDING":
                st = state.setdefault(ref, {"desc": s.description, "submitted": utc(s.date).isoformat()})
                st["last_pending"] = now.isoformat()
            elif ref in state and "landed" not in state[ref]:
                st = state[ref]
                lo, sub = datetime.fromisoformat(st["last_pending"]), datetime.fromisoformat(st["submitted"])
                mid = lo + (now - lo) / 2
                st.update(landed=now.isoformat(), score=s.public_score, error=s.error_description)
                LOG.write_text(
                    LOG.read_text()
                    + f"| {ref} | {st['desc']} | {fmt(sub)} | {fmt(lo)} | {fmt(now)} | "
                    f"{(mid - sub).total_seconds() / 3600:.2f} | {(now - lo).total_seconds() / 120:.1f} | "
                    f"{s.public_score or '-'} | {s.error_description or ''} |\n"
                )
                landed.append(ref)
        pending = [r for r, st in state.items() if "landed" not in st]
        print(f"{fmt(now)} pending={pending} landed_now={landed}", flush=True)
        STATE.write_text(json.dumps(state, indent=1))
        if landed:
            git_push(f"docs(watch): submission(s) {', '.join(landed)} landed")
        if not pending or time.time() + POLL_S > t_end:
            break
        time.sleep(POLL_S)
    git_push("docs(watch): state checkpoint")


if __name__ == "__main__":
    main()
