# sm-p27: guarded variants of paysis/ntl-743-pub27lp20 (public 0.752)

paysis = public 0.743 stack (GSQ share 0.0) + one new reader `r27`: Qwen3.8-27B NF4 + `nischaydnk/ntl-27b-adapters-pub`
(same NF4 base shards as our r6c reader), w=2.0, bs 4, max_len 512, 1.15 h internal limit. Everything downstream unchanged.

Our change: the r60 edge guard (`experiments/sm-744-edge/edge_guard_cell.py`, reserve 60, GLM 80 / Kimi 50 / CLM 10 / ATLAS 10).

```
python -I experiments/sm-p27/build_p27.py --slug SLUG [--owner nitramnaes] [--reserve 60] [--r27-w 2.0] [--atlas-w 0.44] [--rehearsal 300]
```

## GB: submit `lco-gb-p27-r60` from your account before 6 PM CT (00:00 UTC)
Use the CLI, not the browser. All 6 of your browser-route runs timed out; the team's CLI pushes with pinned
`docker_image` + `machine_shape` landed 5 of 5.
```
pip install kaggle six pip-system-certs
export PYTHONIOENCODING=utf-8                    # your own token in the env
# check "id" in kernel-metadata.json matches your username (set to tacotaco1/lco-gb-p27-r60)
python -m kaggle kernels push -p experiments/sm-p27/lco-gb-p27-r60
python -m kaggle kernels status tacotaco1/lco-gb-p27-r60     # wait for COMPLETE (~10-15 min)
python -m kaggle competitions submit name-that-llm -f submission.parquet -k tacotaco1/lco-gb-p27-r60 -v 1 -m "lco-gb-p27-r60: paysis 0.752 + edge guard r60"
WATCH_TAG=gb GIT_PUSH=1 MAX_MIN=720 python tools/sub_watch.py
```
Then log the ref in docs/claims.md and docs/ledger.md.
