# Builds presentation/viz/data.js from repo aggregates only (git log, ledger facts, watch logs,
# baseline confusion counts). No per-row competition data. Run: python -I presentation/viz/build_data.py
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("data.js")


def lane(author: str, subject: str) -> str:
    if subject.startswith("docs(watch)") or author == "sub-watch":
        return "bot"
    if author == "Antigravity":
        return "gemini"
    if author == "nothingtwisted":
        return "tada"
    if author == "Bonasera":
        return "gb"
    if author.startswith("Austin"):
        return "ak"
    if subject.startswith("docs: add independent GPT"):
        return "gpt"
    return "sm"


def commits() -> list[dict]:
    fmt = "%h%x1f%aI%x1f%an%x1f%s%x1f%b%x1e"
    raw = subprocess.run(["git", "-C", str(ROOT), "log", f"--format={fmt}"],
                         capture_output=True, text=True, encoding="utf-8").stdout
    rows = []
    for rec in raw.split("\x1e"):
        parts = rec.strip("\n").split("\x1f")
        if len(parts) < 5:
            continue
        h, iso, author, subj, body = parts
        t = datetime.fromisoformat(iso).astimezone(timezone.utc)
        model = next((m for m in ("Fable 5.2", "Opus 5.5", "Sonnet 5.5") if m in body), "")
        rows.append({"h": h, "t": t.timestamp(), "lane": lane(author, subj), "s": subj, "m": model})
    return sorted(rows, key=lambda r: r["t"])


# Cross-teammate reactions verified in docs/story.md ("Animation candidates")
LINKS = [
    ("f6fd75a", "ffb7ad4", "31 seconds"),
    ("a132c03", "c08f8e6", "two minutes"),
    ("ac5b085", "f6df1d5", "rules changed under every agent"),
    ("b11f240", "8b353ec", "edge-guard hour"), ("8b353ec", "1796a4d", "edge-guard hour"),
    ("1796a4d", "a1d3f0a", "edge-guard hour"), ("1796a4d", "460aa19", "edge-guard hour"),
    ("a1d3f0a", "9600a3b", "edge-guard hour"), ("460aa19", "07021d9", "edge-guard hour"),
    ("baf261a", "ae6ac83", "Gemini keeled over"),
    ("57a52d8", "3c750c0", "32 minutes to first place"),
    ("e2663d2", "e543125", "bot to submission"), ("e543125", "6601b30", "bot to submission"),
    ("178d3f4", "4c2203e", "+4 minutes"),
    ("6505f33", "c880444", "slot negotiation"), ("c880444", "a3ca5d5", "slot negotiation"),
    ("a3ca5d5", "6601b30", "slot negotiation"),
]


def confusion() -> dict:
    lines = (ROOT / "docs/baseline_v1_confusion.txt").read_text(encoding="utf-8").splitlines()
    labels = lines[1].split()[1:]
    m = [[int(x) for x in ln.split()[1:]] for ln in lines[3:3 + len(labels)]]
    return {"labels": labels, "m": m, "ba": 0.3626}


def ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def submissions() -> list[dict]:
    reserve = {"lco-fm": 30, "lco-sm-744-r60": 60, "lco-ak-744": 60, "744nokimi": 20, "runtime": 20}
    out = []
    for f, acct in (("docs/submission-watch.json", "team"), ("docs/submission-watch-gb.json", "gb")):
        for ref, r in json.loads((ROOT / f).read_text(encoding="utf-8")).items():
            if not r.get("landed"):
                continue
            lo, hi = ts(r["last_pending"]), ts(r["landed"])
            run_h = ((lo + hi) / 2 - ts(r["submitted"])) / 3600
            rv = next((v for k, v in reserve.items() if r["desc"].startswith(k)), None)
            out.append({"ref": ref, "desc": r["desc"].split(":")[0], "acct": acct, "submitted": ts(r["submitted"]),
                        "hours": round(run_h, 2), "pm_min": round((hi - lo) / 120, 1),
                        "score": r["score"] or None, "timeout": bool(r["error"]), "reserve": rv})
    # earlier runs from docs/ledger.md (not watched; runtime only bounded)
    out += [
        {"ref": "59888482", "desc": "lco-fa-sk0", "acct": "team", "hours": None, "score": None, "timeout": True, "reserve": 0},
        {"ref": "59888834", "desc": "lco-fa-sk60", "acct": "team", "hours": None, "score": None, "timeout": True, "reserve": 0},
        {"ref": "-", "desc": "lco-744-edge copy 1", "acct": "gb", "hours": None, "score": None, "timeout": True, "reserve": 15},
        {"ref": "-", "desc": "lco-744-edge copy 2", "acct": "gb", "hours": None, "score": None, "timeout": True, "reserve": 15},
        {"ref": "59915256", "desc": "lco-fa-margin30", "acct": "team", "hours": None, "score": "0.738", "timeout": False, "reserve": 30},
    ]
    return out


# Lineage of our notebooks (ledger `source` column). t = Dec day.hour CT, approx from commits.
TREE = [
    ("public-0.738", None, "root", None, 14.12),
    ("public-0.744", None, "root", None, 15.14),
    ("lco-ntl-baseline", None, "ours", "0.36 CV", 14.14),
    ("lco-fa-sk0", "public-0.738", "timeout", None, 14.15),
    ("lco-fa-sk60", "public-0.738", "timeout", None, 14.16),
    ("lco-fa-sk100", "public-0.738", "held", None, 14.16),
    ("lco-fa-distinct", "public-0.738", "scored", "0.712", 14.16),
    ("lco-fa-cousin", "public-0.738", "nogo", None, 14.17),
    ("lco-fa-margin30", "public-0.738", "scored", "0.738", 15.01),
    ("lco-fb-margin15", "public-0.738", "held", None, 15.11),
    ("lco-fm-sk0", "lco-fa-margin30", "scored", "0.727", 15.14),
    ("lco-fm-sk60", "lco-fa-margin30", "scored", "0.737", 15.14),
    ("lco-fm-sk100", "lco-fa-margin30", "scored", "0.737", 15.14),
    ("lco-744-edge", "public-0.744", "timeout", None, 15.15),
    ("lco-sm-743-edge", "public-0.744", "held", None, 15.16),
    ("lco-sm-744-desync-fix", "public-0.744", "nogo", None, 15.16),
    ("lco-sm-744-edge", "lco-744-edge", "built", None, 15.16),
    ("lco-sm-744-edge-rehearsal", "lco-sm-744-edge", "probe", None, 16.07),
    ("lco-sm-744-killtest", "lco-sm-744-edge-rehearsal", "probe", "kill works", 16.09),
    ("lco-sm-744-nokimi", "lco-sm-744-edge", "timeout", None, 16.09),
    ("lco-sm-744-r60", "lco-sm-744-edge", "best", "0.744", 16.09),
    ("lco-gb-runtime-probe", "lco-sm-744-edge", "timeout", None, 16.10),
    ("lco-ak-744-clmgate-rehearsal", "lco-sm-744-edge", "probe", None, 16.12),
    ("lco-sm-744-r60-nokimi", "lco-sm-744-r60", "scored", "0.739", 16.14),
    ("lco-ak-744-clmgate-r60-nokimi", "lco-sm-744-r60-nokimi", "scored", "0.739", 16.14),
    ("lco-sm-744-r60-nokimi-hz0", "lco-sm-744-r60-nokimi", "scored", "0.739", 16.16),
    ("lco-sm-744-r60-nokimi copy 2", "lco-sm-744-r60-nokimi", "scored", "0.739", 16.17),
    ("lco-sm-744-r60-r6c15", "lco-sm-744-r60", "built", None, 17.08),
    ("lco-sm-744-r60-r6c25", "lco-sm-744-r60", "built", None, 17.08),
    ("lco-sm-744-r60-r6c30", "lco-sm-744-r60", "built", None, 17.08),
    # offline analysis kernels hang off the lineage they study
    ("lco-e0-oof", "public-0.738", "nogo", None, 14.15),
    ("lco-routing", "public-0.738", "nogo", None, 15.12),
    ("lco-gem37", "public-0.738", "nogo", None, 15.15),
    ("lco-gem37-member", "lco-gem37", "nogo", None, 15.15),
    ("lco-cousin-v2", "lco-fa-cousin", "nogo", None, 15.21),
    ("lco-744-oof", "public-0.744", "nogo", None, 15.21),
    ("lco-house-zero", "public-0.744", "nogo", None, 16.08),
    ("lco-glm-queue", "public-0.744", "nogo", None, 16.08),
    ("ak-e4-feasibility", "public-0.738", "nogo", None, 15.08),
    ("ak-glm-coverage", "public-0.738", "nogo", None, 15.10),
]

data = {
    "commits": commits(),
    "links": [{"a": a, "b": b, "label": l} for a, b, l in LINKS],
    "confusion": confusion(),
    "submissions": submissions(),
    "tree": [{"id": i, "parent": p, "kind": k, "score": s, "day": d} for i, p, k, s, d in TREE],
    "scores": [  # team best public over time (CT); rivals from docs/lco-leaderboard.md
        {"t": "2026-12-15T12:20-06:00", "team": "Bad at Naming", "v": 0.738},
        {"t": "2026-12-16T18:15-06:00", "team": "Bad at Naming", "v": 0.744},
        {"t": "2026-12-15T12:00-06:00", "team": "Make No Mistakes", "v": 0.491},
        {"t": "2026-12-15T23:47-06:00", "team": "Make No Mistakes", "v": 0.744},
    ],
}
OUT.write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB): {len(data['commits'])} commits, "
      f"{len(data['submissions'])} submissions, {len(data['tree'])} tree nodes")
