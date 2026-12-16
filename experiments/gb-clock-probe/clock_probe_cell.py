# ---- ours (team Bad at Naming, GB): clock probe. NOT a score attempt. ----
# Question: how long does Kaggle take around a scored run (queue, machine start, mounting the 37 inputs of the
# 0.744 pipeline) when the notebook itself does almost nothing? Same inputs and accelerator as the 0.744, about
# a minute of work: a TF-IDF + linear SVM baseline fitted on train. Time from "Submit" to a score on the
# Submissions page, minus this cell's own minute, is an upper bound on what Kaggle adds before the first cell.
import os, time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

CP_T0 = time.time()


def cp_find_data(roots=("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm")):
    return next(Path(r) for r in roots if (Path(r) / "train.csv").is_file() and (Path(r) / "test.csv").is_file())


def cp_run(data, out):
    train = pd.read_csv(Path(data) / "train.csv")
    test = pd.read_csv(Path(data) / "test.csv", dtype={"id": str})
    labels = sorted(train.model.unique())
    assert len(labels) == 18 and test.columns.tolist() == ["id", "text"] and test.id.is_unique
    features = make_union(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), min_df=2, max_features=200000, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True),
    )
    model = make_pipeline(features, LinearSVC(C=1, random_state=113)).fit(train.text.fillna(""), train.model)
    frame = pd.DataFrame({"id": test.id, "model": model.predict(test.text.fillna(""))})
    assert frame.model.isin(labels).all() and len(frame) == len(test)
    frame.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    assert back.columns.tolist() == ["id", "model"] and back.id.tolist() == test.id.tolist()
    return back


if os.path.isdir("/kaggle/input"):
    cp_result = cp_run(cp_find_data(), "/kaggle/working/submission.parquet")
    try:  # shown in an interactive run only; a scored run leaves no log
        import psutil

        print(f"machine up {(CP_T0 - psutil.boot_time()) / 60:.1f} min before this cell; kernel process {(CP_T0 - psutil.Process().create_time()) / 60:.1f} min", flush=True)
    except Exception as error:
        print("no uptime reading:", repr(error))
    print(f"CLOCK PROBE done: {len(cp_result)} rows in {time.time() - CP_T0:.0f} s", flush=True)
