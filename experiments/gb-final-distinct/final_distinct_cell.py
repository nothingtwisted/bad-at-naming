# ---- GB final distinct-label pass (team Bad at Naming). One added cell, placed just before the
# ---- notebook's last `validate_submission(OUT)` cell. ASCII only on purpose.
#
# Idea: passages that answer the same prompt come from different models. The readers already use
# that inside their prompt heads, but six later stages edit rows one at a time, so two passages of
# one guessed prompt group can end with the same label. Inside each such group this pass reassigns
# labels so that no label repeats, maximising the total log-probability (Hungarian assignment).
# Groups without a repeated label are left exactly as they are.
#
# Safety: any error, a late clock, or too many changed rows leaves submission.parquet untouched.
import numpy as np


def fd_assign(current, labels, texts, P, groups, keep_nats=1.0, log=print):
    """Return (new label names, report). `current`: label names per row. `P`: rows x labels scores
    (probabilities, zero = ruled out). `groups`: integer group id per row."""
    from scipy.optimize import linear_sum_assignment

    labels = list(labels)
    n, k = len(current), len(labels)
    P = np.asarray(P, dtype=np.float64)
    groups = np.asarray(groups)
    assert P.shape == (n, k) and len(texts) == n and len(groups) == n and np.isfinite(P).all()
    index = {name: i for i, name in enumerate(labels)}
    cur = np.array([index[name] for name in current])
    rows_all = np.arange(n)

    # Labels a row may not receive: the notebook's own typography rules, and anything it zeroed.
    spaced_ok = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    not_spaced = np.array([name not in spaced_ok for name in labels])
    no_curly = np.array([name.startswith(("claude-", "glm-")) for name in labels])
    gemini = np.array([name.startswith("gemini-") for name in labels])
    banned = P <= 0.0
    for i, text in enumerate(texts):
        veto = np.zeros(k, dtype=bool)
        if " \u2014 " in text:
            veto |= not_spaced
        if any(ch in text for ch in ("\u2019", "\u2018", "\u201c", "\u201d")):
            veto |= no_curly
        if "\u2014" in text:
            veto |= gemini
        if not veto.all():
            banned[i] |= veto
    banned[rows_all, cur] = False  # never rule out the answer the chain already gave

    FLOOR = -1.0e6
    S = np.where(banned, FLOOR, np.log(np.clip(P, 1e-12, None)))
    # Where a later stage overrode the scores, treat its answer as the row's best by `keep_nats`.
    top = S.max(axis=1)
    overridden = S[rows_all, cur] < top
    S[overridden, cur[overridden]] = top[overridden] + keep_nats

    new = cur.copy()
    report = dict(rows=n, groups_2_to_18=0, groups_with_repeat=0, groups_skipped=0,
                  repeats_before=0, repeats_after=0)
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        if not 2 <= len(rows) <= k:
            continue
        report["groups_2_to_18"] += 1
        repeats = len(rows) - len(np.unique(cur[rows]))
        if repeats == 0:
            continue
        report["groups_with_repeat"] += 1
        report["repeats_before"] += repeats
        r, c = linear_sum_assignment(-S[rows])
        if len(r) != len(rows) or (S[rows[r], c] <= FLOOR / 2).any():
            report["groups_skipped"] += 1  # only a ruled-out label was free: leave the group alone
            report["repeats_after"] += repeats
            continue
        new[rows[r]] = c
    report["rows_changed"] = int((new != cur).sum())
    report["share_changed"] = round(report["rows_changed"] / max(n, 1), 4)
    return np.asarray(labels, dtype=object)[new], report


def fd_groups(n, texts, log=print):
    """The notebook's guessed prompt groups, from what it left on disk; no GPU, no model."""
    import os

    saved = "/kaggle/temp/gsq/groups.npy"  # exactly the groups the readers used, if GSQ ran
    if os.path.isfile(saved):
        g = np.load(saved, allow_pickle=False)
        if g.shape == (n,):
            return g, "gsq/groups.npy"
    from prompt_groups import capped_agglo

    emb = "/kaggle/temp/qgroups/group_emb.npy"
    if os.path.isfile(emb):
        E = np.load(emb).astype(np.float32)
        if E.shape[0] == n and np.isfinite(E).all():
            return capped_agglo(E @ E.T, 18, 0.70), "qwen embeddings"
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(texts)
    return capped_agglo((X @ X.T).toarray(), 18, 0.15), "tf-idf"


FD_MAX_CHANGE = 0.30       # more changed rows than this means something is off: keep the file
FD_LATEST_START_H = 8.90   # the run is killed at 9 h; this pass takes well under a minute

if not FAST_COMMIT:
    try:
        import os as _fd_os
        import time as _fd_time

        _fd_t0 = _fd_time.time()
        assert _fd_t0 - NB_T0 < FD_LATEST_START_H * 3600, "too late in the run"
        _fd_sub = validate_submission(OUT)
        _fd_texts = query_df.text.fillna("").astype(str).tolist()
        assert _fd_sub.id.astype(str).tolist() == query_df.id.astype(str).tolist()
        _fd_g, _fd_source = fd_groups(len(_fd_sub), _fd_texts)
        _fd_new, _fd_report = fd_assign(_fd_sub.model.tolist(), labels, _fd_texts, P_final, _fd_g)
        _fd_report["group_source"] = _fd_source
        _fd_report["seconds"] = round(_fd_time.time() - _fd_t0, 1)
        print("final distinct pass:", _fd_report, flush=True)
        assert _fd_report["share_changed"] <= FD_MAX_CHANGE, "too many rows would change"
        if _fd_report["rows_changed"]:
            _fd_out = _fd_sub.copy()
            _fd_out["model"] = _fd_new
            _fd_tmp = _fd_os.path.join(_fd_os.path.dirname(OUT), "final-distinct.tmp.parquet")  # same disk as OUT
            _fd_out.to_parquet(_fd_tmp, index=False)
            assert validate_submission(_fd_tmp).model.tolist() == list(_fd_new)
            _fd_os.replace(_fd_tmp, OUT)
            print("final distinct pass applied:", _fd_report["rows_changed"], "rows", flush=True)
    except Exception as _fd_error:  # the file from the previous stage stays as it was
        print("final distinct pass left out:", repr(_fd_error), flush=True)
