# ---- ours (LCO): end re-rank with the public 27B closest reader, within the family of the current answer ----
# Rows: not protected (GLM/V1 or changed after the style step), current answer is the stack's argmax, family claude / gpt / gemini.
# New answer = argmax over the same family of log P_final + R6C_FAM_W * log Q27 (both renormalised inside the family). Never leaves the family.
R6C_FAM_W = __W__
if not FAST_COMMIT:
    try:
        import numpy as _np, pandas as _pd
        _z = _np.load('/kaggle/temp/r6c/q27_final.npz')
        _sub = _pd.read_parquet(OUT); _ids = _sub.id.astype(str).tolist()
        _lab = list(labels); _zl = _z['labels'].astype(str).tolist()
        assert _z['ids'].astype(str).tolist() == _ids, 'r6c row order differs'
        _Q = _z['probs'][:, [_zl.index(l_) for l_ in _lab]].astype(_np.float64); _qok = _z['ok'].astype(bool)
        _P = _np.asarray(P_final, dtype=_np.float64)
        _cur = _np.array([_lab.index(m_) for m_ in _sub.model.values])
        _prot = _np.zeros(len(_P), bool)
        for _mk in ('_v1_glm_mask', '_v1_sel_mask'):
            if globals().get(_mk) is not None: _prot |= _np.asarray(globals()[_mk], bool)
        if globals().get('_SUB_STYLE') is not None: _prot |= _sub.model.to_numpy(dtype=object) != _SUB_STYLE
        _fam = _np.array([l_.split('-')[0] for l_ in _lab])
        _new = _cur.copy()
        for _f in ('claude', 'gpt', 'gemini'):
            _c = _np.flatnonzero(_fam == _f)
            _rows = (~_prot) & _qok & (_fam[_cur] == _f) & (_cur == _P.argmax(1))
            if not _rows.any(): continue
            _lp = _np.log(_np.clip(_P[_rows][:, _c], 1e-300, None)); _lp -= _np.log(_np.exp(_lp).sum(1, keepdims=True))
            _lq = _np.log(_np.clip(_Q[_rows][:, _c], 1e-300, None)); _lq -= _np.log(_np.exp(_lq).sum(1, keepdims=True))
            _new[_rows] = _c[(_lp + R6C_FAM_W * _lq).argmax(1)]
        _chg = _new != _cur
        _sub['model'] = _np.array(_lab)[_new]; assert _sub.model.isin(_lab).all() and len(_sub) == len(_ids)
        _sub.to_parquet(OUT, index=False)
        print('R6C FAM RE-RANK w=%.2f: changed %d of %d rows (protected %d)' % (R6C_FAM_W, int(_chg.sum()), len(_sub), int(_prot.sum())), flush=True)
    except Exception as _e:
        print('R6C FAM RE-RANK SKIPPED, submission kept:', repr(_e), flush=True)
