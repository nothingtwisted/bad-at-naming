# Tonight's 5 slots: decision plan (AK, Dec 17 ~10:30 AM CST). DRAFT for SM to review

Quota resets 00:00 UTC = **6 PM CST**. Last submit **11:59 PM CST**; a run submitted then (~8 h) lands ~8 AM,
before the 10 AM freeze. Results from tonight's runs come back too late to inform anything else, so the batch
should **spread risk**: the public score is our best entry, one hit is enough.

## What we will know, and when (CST, assuming ~8 h submit-to-landed like r60)
| run | submitted (UTC) | expected landing (CST) |
|---|---|---|
| r6c15 (60016193) | 14:57 | ~5:00 PM |
| r6c25 (60016598) | 15:08 | ~5:10 PM |
| r6c15 copy 2 (60018812) | 16:13 | ~6:15 PM |
| r6c30 (60019270) | 16:29 | ~6:30 PM |
| r6c15-fam20 (slot 5, held) | after its rehearsal | likely 8-10 PM if it goes today |

**So stagger tonight:** by ~6:30 PM we know all three shares (0.15 x2, 0.25, 0.30). Submit 3 at ~6:30 PM, **hold 2 until ~9-10 PM** for fam20 (if it goes in today's last slot).
Hard stop for the held 2: 11:30 PM CST (leave margin for a failed push).

Noise: one public score moves ~0.005 on chance (alexchilton, review-index.md). Treat +0.001/+0.002 as a tie.

## Decision table (key on the best landed r6c score, call it R)
| outcome at ~6 PM | reading | tonight's batch (3 now + 2 held) |
|---|---|---|
| **A. R >= 0.747** | swap works on the hidden test | best share S* (+ the next share past it if the best was an end: 0.30 -> 0.40); S* + fam20 (if fam20 did not go today); S* log-mix (if built). Held 2: follow r6c30 / fam20 |
| **B. 0.745 <= R <= 0.746** | small or noise | vary *how* the 27B is used: fam20 w=0.2 and w=0.4 on S*, log-mix, one larger share. Held 2: whichever of r6c30 / fam20 looks better |
| **C. R <= 0.744, all landed clean** | swap neutral or hurts | r6c line closed. No strong non-r6c candidate exists (public ATLAS 0.48/0.50 sweeps are inside noise, nothing verified above 0.744). Spend slots only on cheap long shots; our 0.744 stands either way. Shift people to the vote write-up (story.md) |
| **D. any r6c timed out** | the 27B swap is not runtime-neutral on some machines | **timeout-safe build** (T1 below) for the best share; also a copy of it. If *all* r6c runs timed out, treat the scores as unknown and run T1 at 0.15 and 0.25 |
| **E. nothing landed by 6 PM** | slow queue | submit T1-r6c15 + r6c25 copy blind, hold 3 until ~9 PM |

## Builds needed before 5 PM
| id | what | owner | status |
|---|---|---|---|
| T1 | r6c (share S) with `EDGE_RESERVE_MIN 60 -> 90` and the 27B scoring deadline 5.5 h -> 5.0 h (`build_r6c.py --deadline-h 5.0` + reserve edit), plus a 300-row rehearsal | AK | building |
| S-x | other shares (0.20, 0.40): one `build_r6c.py --share` command each | whoever submits | trivial, build on demand |
| F-x | fam20 at other weights (`--fam-w 0.4`) | SM | depends on fam20 rehearsal |
| L1 | log-mix of the 27B (offline best on the stack: w=0.2 +0.017 [+0.000,+0.033]); needs a change to how `infer.py` mixes GSQ, not just a flag | unassigned (SM?) | not built |

## Rules for whoever is online
- Every submit still needs SM's (or the user's) OK and a line in claims.md + ledger.md.
- Submit only from team accounts via the CLI (`kaggle kernels push` with pinned metadata): 5 of 5 landed that way, 0 of 6 via GB's browser route.
- Start a watcher after submitting (`tools/sub_watch.py`, `WATCH_TAG=ak` if from akennedy1947).
