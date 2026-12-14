# Ledger

One row per pushed kernel version. Score column filled only from `kaggle competitions submissions`.

| kernel (nitramnaes/...) | ver | source | change (one) | expected | submitted | public | runtime |
|---|---|---|---|---|---|---|---|
| lco-ntl-baseline | 1 | ours | TF-IDF char1-5 + word1-2 + typography, LinearSVC, grouped CV (CV 0.3626) | 0.33-0.37 | no | | ~10 min commit |
| lco-fa-sk0 | 1 | banany338/name-that-llm-0-738-explained-readers-glm-kimi (0.738) | `--sinkhorn 0.30 -> 0.0` | 0.733-0.740 | no | | |
| lco-fb-sk0 | 1 | kalidenaiarys/0-738-kimi-atlas-adaptive-prompts-v3 (0.738) | `--sinkhorn 0.30 -> 0.0` | 0.733-0.740 | no | | |
| lco-fa-sk60 | - | banany338 (0.738) | `--sinkhorn 0.30 -> 0.60` | 0.733-0.740 | no | | |

Notes
- Forks also set `is_private: true`, `enable_internet: false` (banany338 source had internet on), `machine_shape: NvidiaTeslaT4` (= T4 x2). Not counted as "changes".
- Dataset sources are pushed as unversioned slugs (latest version). The source notebooks pin dataset *versions*; if an upstream dataset changes, our run can differ from the public score.
