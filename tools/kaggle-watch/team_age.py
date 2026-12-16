#!/usr/bin/env python3
"""Estimate when a Kaggle team was created in the competition, from its TeamId.

Idea: TeamIds look sequential in creation order. A team exists by the time it submits, and
LastSubmissionDate >= its first submission >= its creation. So for team T:
    creation(T) <= U(T) = earliest LastSubmissionDate (or best-submission date) among teams with TeamId >= T.
The estimate "created around U(T)" is biased LATE by an unknown amount (the gap between creation and
the earliest submission of any later-created team). Treat U(T) as an upper bound, not a date.
If the team has exactly 1 submission, its LastSubmissionDate is its first submission (another upper bound).

usage: python3 team_age.py SNAPSHOT.csv TEAMID [TEAMID ...]
       python3 team_age.py SNAPSHOT.csv --best best_dates.csv TEAMID ...
  best_dates.csv: optional, columns TeamId,best_date_utc (from `kaggle competitions team-submissions TEAM_ID`).
Times printed in CT (UTC-6).
"""
import csv, sys
from datetime import datetime, timedelta

def P(s):
    return datetime.strptime(s[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S")

def ct(t):
    return (t - timedelta(hours=6)).strftime("%a %b %d %H:%M CT")

def main():
    a = sys.argv[1:]
    best = {}
    if "--best" in a:
        i = a.index("--best"); bf = a[i + 1]; del a[i:i + 2]
        for r in csv.DictReader(open(bf, encoding="utf-8-sig")):
            best[r["TeamId"]] = P(r["best_date_utc"])
    snap, tids = a[0], a[1:]
    rows = [r for r in csv.DictReader(open(snap, encoding="utf-8-sig")) if r["TeamMemberUserNames"]]
    for r in rows:
        r["id"] = int(r["TeamId"]); r["e"] = P(r["LastSubmissionDate"])
        if r["TeamId"] in best and best[r["TeamId"]] < r["e"]:
            r["e"] = best[r["TeamId"]]
    rows.sort(key=lambda r: r["id"])
    # suffix minimum of earliest-known submission time over teams with id >= this one
    n = len(rows); suf = [None] * n
    for i in range(n - 1, -1, -1):
        cands = [rows[i]] + ([suf[i + 1]] if i + 1 < n else [])
        suf[i] = min(cands, key=lambda r: r["e"])
    for t in tids:
        tid = int(t)
        idx = next((i for i, r in enumerate(rows) if r["id"] >= tid), None)
        if idx is None:
            print(t, "above all TeamIds in snapshot"); continue
        me = next((r for r in rows if r["id"] == tid), None)
        u = suf[idx]
        line = f"TeamId {tid}: created <= {ct(u['e'])} (upper bound set by TeamId {u['id']} {u['TeamName']!r})"
        if me:
            line += f" | team {me['TeamName']!r}, entries {me['SubmissionCount']}, last submit {ct(P(me['LastSubmissionDate']))}"
            if me["SubmissionCount"] == "1":
                line += f" | only 1 submission, so first submission = {ct(P(me['LastSubmissionDate']))}"
        else:
            line += " | TeamId not on this snapshot"
        print(line)

if __name__ == "__main__":
    main()
