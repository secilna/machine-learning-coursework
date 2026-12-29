"""
cv_utils.py  -  shared chronological validation for MATH482 wind power.

Rules enforced here:
  * folds are split on issue_time (a whole 24h forecast stays in one side)
  * anything learned (medians, scalers, imputers) is fit on the fold's train part only
  * features may only combine rows that share the same issue_time
  * power is never used as an input feature
"""
import os
import random
import numpy as np
import pandas as pd

WEATHER = ["u", "v", "ws"]
FARMS = [1, 2, 3, 4, 5, 6, 7]

# Expanding-window folds. F1 (Apr-Jun 2011) is the same season as the test set.
FOLDS = [
    ("F1_2011Q2", "2011-04-01", "2011-07-01"),
    ("F2_2011Q3", "2011-07-01", "2011-10-01"),
    ("F3_2011Q4", "2011-10-01", "2012-01-01"),
    ("F4_2012Q1", "2012-01-01", "2012-04-01"),
]


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(path="."):
    tr = pd.read_csv(os.path.join(path, "train.csv"), parse_dates=["issue_time", "target_time"])
    te = pd.read_csv(os.path.join(path, "test.csv"), parse_dates=["issue_time", "target_time"])
    sample = pd.read_csv(os.path.join(path, "sample_submission.csv"))
    return tr, te, sample


def iter_folds(train):
    for name, start, end in FOLDS:
        trn = train[train.issue_time < start].copy()
        val = train[(train.issue_time >= start) & (train.issue_time < end)].copy()
        # sanity: no issue_time on both sides, no target overlap
        assert trn.issue_time.max() < val.issue_time.min()
        assert trn.target_time.max() < val.target_time.min()
        yield name, trn, val


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def summarize(oof, label="model"):
    """oof: DataFrame with fold, power, pred, weather_available, farm."""
    rows = []
    for f, d in oof.groupby("fold"):
        rows.append({
            "fold": f,
            "rmse": rmse(d.power, d.pred),
            "rmse_wx_present": rmse(d.power[d.weather_available == 1], d.pred[d.weather_available == 1]),
            "rmse_wx_missing": rmse(d.power[d.weather_available == 0], d.pred[d.weather_available == 0]),
            "n": len(d),
        })
    s = pd.DataFrame(rows).set_index("fold")
    print(f"\n===== {label} =====")
    print(s.round(5))
    print(f"mean fold RMSE   : {s.rmse.mean():.5f}  (std {s.rmse.std():.5f})")
    print(f"pooled OOF RMSE  : {rmse(oof.power, oof.pred):.5f}")
    print(f"F1 (Apr-Jun) RMSE: {s.loc['F1_2011Q2', 'rmse']:.5f}")
    print("per-farm pooled RMSE:",
          oof.groupby("farm").apply(lambda d: round(rmse(d.power, d.pred), 4)).to_dict())
    return s


def make_submission(test, sample, pred, filename):
    assert len(test) == len(sample) and test["id"].is_unique
    assert set(test["id"]) == set(sample["id"])
    sub = sample[["id"]].merge(pd.DataFrame({"id": test["id"].values, "mu": np.clip(pred, 0, 1)}),
                               on="id", how="left", validate="one_to_one")
    assert sub["mu"].notna().all() and np.isfinite(sub["mu"]).all() and len(sub) == 9408
    for protected in ["nn_crossfarm.csv"]:
        assert filename != protected, "do not overwrite the protected submission"
    sub.to_csv(filename, index=False)
    print(f"saved {filename}  rows={len(sub)}  mu mean={sub.mu.mean():.4f}")
    return sub
