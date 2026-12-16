#!/usr/bin/env python3
"""Match a roster of people to leaderboard rows by name/username/email-local-part similarity.

usage: python3 tools/kaggle-watch/roster_match.py LEADERBOARD.csv ROSTER.csv [--min 0.6]
  ROSTER.csv columns (any subset): name, email, username   (header names case-insensitive)
  Prints, per roster person, leaderboard rows whose TeamName or any TeamMemberUserNames
  look like the person's name, email local part or known username, with a similarity score.
  Output is a list of CANDIDATES to check by hand, not identifications.
"""
import csv, re, sys, unicodedata
from difflib import SequenceMatcher

def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())

def keys_for(p):
    ks = set()
    name = p.get("name", "")
    parts = [norm(x) for x in re.split(r"[\s,.-]+", name) if norm(x)]
    if parts:
        ks.add("".join(parts))
        if len(parts) >= 2:
            ks.add(parts[0] + parts[-1]); ks.add(parts[0][0] + parts[-1]); ks.add(parts[-1] + parts[0][0])
            pass  # surname alone is too ambiguous (e.g. 'martin')
    if p.get("email"):
        local = p["email"].split("@")[0]
        ks.add(norm(local))
        ep = [norm(x) for x in re.split(r"[._-]+", local) if norm(x)]
        if len(ep) >= 2:  # first.last -> firstlast, flast, lastf
            ks.add(ep[0] + ep[-1]); ks.add(ep[0][0] + ep[-1]); ks.add(ep[-1] + ep[0][0])
    if p.get("username"):
        ks.add(norm(p["username"]))
    return {k for k in ks if len(k) >= 4}

def sim(a, b):
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    short, long_ = sorted((a, b), key=len)
    # key contained in a username (e.g. 'akennedy' in 'akennedy1947'); ignore very short strings
    if len(short) >= 6 and short in long_ and len(short) / len(long_) >= 0.5:
        return 0.9
    r = SequenceMatcher(None, a, b).ratio()
    return r

def main():
    lb, roster = sys.argv[1], sys.argv[2]
    mn = float(sys.argv[sys.argv.index("--min") + 1]) if "--min" in sys.argv else 0.8
    rows = list(csv.DictReader(open(lb, encoding="utf-8-sig")))
    people = [{k.lower().strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(open(roster, encoding="utf-8-sig"))]
    first_seen = {}
    for p in people:
        ks = keys_for(p)
        hits = []
        for r in rows:
            cands = [("team", r["TeamName"], norm(r["TeamName"]))] + [("member", m, norm(m)) for m in r["TeamMemberUserNames"].split(",")]
            best = max(((sim(k, c), kind, raw) for k in ks for kind, raw, c in cands), default=(0, "", ""))
            if best[0] >= mn:
                hits.append((round(best[0], 2), r, best[1], best[2]))
        hits.sort(key=lambda h: -h[0])
        label = p.get("name") or p.get("username") or p.get("email")
        print(f"\n## {label}  (keys: {sorted(ks)})")
        if not hits:
            print("  no candidate at similarity >=", mn)
        for s, r, kind, raw in hits[:10]:
            lco = "LCO-named" if r["TeamName"].lower().startswith("lco") else "not LCO-named"
            print(f"  {s}  match on {kind} {raw!r}: TeamId {r['TeamId']} team {r['TeamName']!r} ({lco}) members {r['TeamMemberUserNames']} rank {r['Rank']} score {r['Score']} entries {r['SubmissionCount']} lastUTC {r['LastSubmissionDate']}")

if __name__ == "__main__":
    main()
