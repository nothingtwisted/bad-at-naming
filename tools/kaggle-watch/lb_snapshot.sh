#!/bin/bash
# Download the full public leaderboard CSV into a snapshot folder (default ./lb-snapshots).
# usage: tools/kaggle-watch/lb_snapshot.sh [SNAP_DIR] [COMPETITION]
# Auth: your own KAGGLE_API_TOKEN env var (or ~/.kaggle/kaggle.json). Never print the token.
# Needs the kaggle CLI on PATH (pipx puts it in ~/.local/bin) and unzip.
export PATH="$HOME/.local/bin:$PATH"
export PYTHONIOENCODING=utf-8
D="${1:-${LB_SNAPSHOT_DIR:-./lb-snapshots}}"
C="${2:-name-that-llm}"
mkdir -p "$D" && cd "$D" || exit 1
kaggle competitions leaderboard "$C" -d -q || exit 1
for z in *.zip; do [ -f "$z" ] && unzip -o -q "$z" && rm -f "$z"; done
ls -1t ./*publicleaderboard-*.csv | head -3
