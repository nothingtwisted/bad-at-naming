#!/usr/bin/env python3
"""Diff public-leaderboard CSV snapshots (kaggle competitions leaderboard <comp> -d).

usage: python3 tools/kaggle-watch/lb_diff.py SNAP_DIR            # diff consecutive snapshots, all teams
       python3 lb_diff.py SNAP_DIR --teams 17612241,17613676,17613843   # track specific TeamIds
       python3 lb_diff.py SNAP_DIR --history 17612241                  # per-snapshot history of one team

Columns: Rank,TeamId,TeamName,LastSubmissionDate(UTC),Score,SubmissionCount,TeamMemberUserNames
File names carry the download time in UTC: name-that-llm-publicleaderboard-YYYY-MM-DDTHH:MM:SS.csv
"""
import csv, glob, os, sys
from datetime import datetime, timedelta

def ct(utc_str):
    try:
        return (datetime.strptime(utc_str[:19], "%Y-%m-%d %H:%M:%S") - timedelta(hours=6)).strftime("%b %d %H:%M:%S CT")
    except Exception:
        return utc_str

def load(p):
    with open(p, encoding="utf-8-sig") as f:
        return {r["TeamId"]: r for r in csv.DictReader(f)}

def members(r):
    return set(m for m in r["TeamMemberUserNames"].split(",") if m)

def main():
    d = sys.argv[1]
    files = sorted(glob.glob(os.path.join(d, "*publicleaderboard-*.csv")))
    snaps = [(os.path.basename(f), load(f)) for f in files]
    print(f"{len(snaps)} snapshots in {d}")
    if "--history" in sys.argv:
        tid = sys.argv[sys.argv.index("--history") + 1]
        for name, s in snaps:
            r = s.get(tid)
            print(name, "->", "not on board" if not r else
                  f"rank {r['Rank']} score {r['Score']} entries {r['SubmissionCount']} last {ct(r['LastSubmissionDate'])} name {r['TeamName']!r} members {r['TeamMemberUserNames']}")
        return
    watch = None
    if "--teams" in sys.argv:
        watch = set(sys.argv[sys.argv.index("--teams") + 1].split(","))
    for (na, a), (nb, b) in zip(snaps, snaps[1:]):
        print(f"\n== {na} -> {nb}")
        for k in b:
            if k not in a:
                print(f"  NEW team {k} {b[k]['TeamName']!r} members={b[k]['TeamMemberUserNames']} score={b[k]['Score']}")
        for k in a:
            if k not in b:
                print(f"  GONE team {k} {a[k]['TeamName']!r}")
        for k in b:
            if k not in a or (watch and k not in watch):
                continue
            x, y = a[k], b[k]
            ch = []
            if x["Score"] != y["Score"]:
                ch.append(f"score {x['Score']} -> {y['Score']}")
            dc = int(y["SubmissionCount"]) - int(x["SubmissionCount"])
            if dc:
                ch.append(f"entries +{dc} ({x['SubmissionCount']} -> {y['SubmissionCount']})")
            if x["LastSubmissionDate"] != y["LastSubmissionDate"]:
                ch.append(f"last submit {ct(x['LastSubmissionDate'])} -> {ct(y['LastSubmissionDate'])}")
            if x["TeamName"] != y["TeamName"]:
                ch.append(f"name {x['TeamName']!r} -> {y['TeamName']!r}")
            if members(x) != members(y):
                ch.append(f"members {sorted(members(x))} -> {sorted(members(y))}")
            if ch:
                print(f"  {k} {y['TeamName']!r}: " + "; ".join(ch))

if __name__ == "__main__":
    main()
