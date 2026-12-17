# Score all train rows with the 27B closest adapter, recover its held-out fold 0, measure blend gains. Aggregates only.
import glob
SCORE_ALL = not DRY_RUN
tr = train.reset_index(drop=True)
if SCORE_ALL:
    lg, ok = score(tr["text"].fillna("").tolist(), "train")
    assert ok.all()
else:
    lg = np.random.default_rng(0).normal(0, 3, (len(tr), 18)).astype(np.float32)
np.savez_compressed(WORK / "r6c_train_logits.npz", ids=tr["id"].to_numpy(), labels=np.array(LABELS), logits=lg)


def lsm(a):
    a = np.asarray(a, np.float64)
    m = a.max(1, keepdims=True)
    return a - m - np.log(np.exp(a - m).sum(1, keepdims=True))


def find(pat):
    h = sorted(glob.glob(str(INPUT / "**" / pat), recursive=True))
    return h[0] if h else None


def align(z, key="lp"):
    labs = [str(x) for x in z["labels"]] if "labels" in z.files else LABELS
    arr = np.asarray(z[key], np.float64)[:, [labs.index(l) for l in LABELS]]
    id2 = {str(k): i for i, k in enumerate(z["ids"])}
    return lsm(arr[[id2[k] for k in tr["id"]]])


y = np.array([LABELS.index(m) for m in tr["model"]])
P = tr["prompt_id"].astype(str).to_numpy()
L27 = lsm(lg)

# fold 0 = the 30 prompts the adapter never trained on: lowest mean log p(true)
per = pd.Series(L27[np.arange(len(y)), y]).groupby(P).mean().sort_values()
acc_p = pd.Series(L27.argmax(1) == y).groupby(P).mean()
print("lowest 40 prompts, mean logp(true):", np.round(per.values[:40], 2).tolist())
print("acc of those prompts:", np.round(acc_p[per.index[:40]].values, 2).tolist())
print("gap at 30:", round(per.values[30] - per.values[29], 3), "| median prompt logp", round(per.median(), 3))
f0 = np.isin(P, per.index[:30])
print("fold0 rows", f0.sum(), "| all-train acc", round((L27.argmax(1) == y).mean(), 4))


def ba(pred, m):
    yy, pp = y[m], pred[m]
    return np.mean([(pp[yy == c] == c).mean() for c in range(18) if (yy == c).any()])


FAM = [[i for i, l in enumerate(LABELS) if l.startswith(f)] for f in ("claude", "gemini", "glm", "gpt", "kimi", "qwen")]


def fam_blend(base, add, w):
    # within-family only: keep base family mass, re-split it with add's within-family odds
    out = base.copy()
    for cols in FAM:
        if len(cols) < 2:
            continue
        b = base[:, cols]
        mass = np.logaddexp.reduce(b, axis=1, keepdims=True)
        mix = (b - mass) + w * (add[:, cols] - np.logaddexp.reduce(add[:, cols], axis=1, keepdims=True))
        out[:, cols] = mass + mix - np.logaddexp.reduce(mix, axis=1, keepdims=True)
    return out


bases = {}
p = find("stack_oof.npz")
if p:
    bases["stack_oof"] = align(np.load(p, allow_pickle=True))
p = find("oof__q38r4__oof.npz")
if p:
    bases["q38r4"] = align(np.load(p, allow_pickle=True))
print("bases:", list(bases), "| 27B alone fold0 BA", round(ba(L27.argmax(1), f0), 4))

rng = np.random.default_rng(0)
pf = np.unique(P[f0])
boot = [np.concatenate([np.flatnonzero(P == g) for g in rng.choice(pf, len(pf))]) for _ in range(400)]


def ba_idx(pred, idx):
    yy, pp = y[idx], pred[idx]
    return np.mean([(pp[yy == c] == c).mean() for c in range(18) if (yy == c).any()])


res = {}
for name, B in bases.items():
    b0 = B.argmax(1)
    print(f"\n== {name}: fold0 BA {ba(b0, f0):.4f} | all-train BA {ba(b0, np.ones(len(y), bool)):.4f}")
    for kind in ("full", "fam"):
        for w in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5):
            M = lsm(B + w * L27) if kind == "full" else fam_blend(B, L27, w)
            pr = M.argmax(1)
            d = [ba_idx(pr, i) - ba_idx(b0, i) for i in boot]
            chg = (pr != b0) & f0
            fix = (chg & (pr == y)).sum(); brk = (chg & (b0 == y)).sum()
            res[f"{name}|{kind}|{w}"] = round(ba(pr, f0) - ba(b0, f0), 4)
            print(f"  {kind:4s} w={w:<4} dBA {ba(pr, f0) - ba(b0, f0):+.4f} CI [{np.percentile(d, 2.5):+.4f},{np.percentile(d, 97.5):+.4f}] "
                  f"chg {chg.sum():3d} fix/brk {fix}/{brk}")
    # per-class recall at w=0.5 full
    pr = lsm(B + 0.5 * L27).argmax(1)
    print("  recall delta w=0.5 full:", {LABELS[c]: float(round((pr[f0 & (y == c)] == c).mean() - (b0[f0 & (y == c)] == c).mean(), 3))
                                         for c in range(18)})
json.dump(res, open(WORK / "r6c_blend_summary.json", "w"), indent=1)
print("done")
