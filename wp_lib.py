"""
wp_lib.py  -  reusable pieces for experiments >= 01b.
Copies (not imports) the logic of exp00/exp01 so those scripts stay untouched.
Imputed fold data are cached in cache/ so each fold's imputer is trained once.
"""
import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn

from cv_utils import WEATHER, FARMS, seed_everything, rmse

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
KEY = ["issue_time", "target_time"]
NUMERIC = ["u", "v", "ws", "weather_available", "horizon", "ws_squared", "ws_cubed",
           "hour_sin", "hour_cos", "month_sin", "month_cos", "direction_sin", "direction_cos"]
IMP_SEED, IMP_EPOCHS, IMP_HIDE_P = 42, 30, 0.35      # identical to exp01


# ---------------------------------------------------------------- features
def base_features(d):
    d = d.copy()
    d["horizon"] = (d.target_time - d.issue_time).dt.total_seconds() / 3600
    d["hour"] = d.target_time.dt.hour
    d["month"] = d.target_time.dt.month
    d["weather_available"] = d[WEATHER].notna().all(axis=1).astype(int)
    d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * d.hour / 24), np.cos(2 * np.pi * d.hour / 24)
    d["month_sin"] = np.sin(2 * np.pi * (d.month - 1) / 12)
    d["month_cos"] = np.cos(2 * np.pi * (d.month - 1) / 12)
    return d


def derived(d):
    d = d.copy()
    d["ws_squared"], d["ws_cubed"] = d.ws ** 2, d.ws ** 3
    ang = np.arctan2(d.v, d.u)
    d["direction_sin"], d["direction_cos"] = np.sin(ang), np.cos(ang)
    return d


# ---------------------------------------------------------------- exp00 imputation
def crossfarm_mean_impute(fit_df, d):
    d = d.copy()
    g_med = fit_df[WEATHER].median()
    f_med = fit_df.groupby("farm")[WEATHER].median()
    fm_med = fit_df.groupby(["farm", "month"])[WEATHER].median()
    for c in WEATHER:
        cf = d.groupby(KEY)[c].transform("mean")
        fm = pd.Series(pd.MultiIndex.from_frame(d[["farm", "month"]]).map(fm_med[c]), index=d.index)
        d[c] = d[c].fillna(cf).fillna(fm).fillna(d.farm.map(f_med[c])).fillna(g_med[c])
    return derived(d)


# ---------------------------------------------------------------- exp01 learned imputation
def wide(d):
    w = d.pivot_table(index=KEY, columns="farm", values=["u", "v", "ws"])
    w = w.reindex(pd.MultiIndex.from_frame(d[KEY].drop_duplicates()))
    w.columns = [f"{c}_{f}" for c, f in w.columns]
    w = w.reindex(columns=[f"{c}_{f}" for c in ["u", "v", "ws"] for f in FARMS])
    for f in FARMS:
        w[f"a_{f}"] = w[f"u_{f}"].notna().astype(np.float32)
    t = w.index.get_level_values("target_time")
    w["h_sin"], w["h_cos"] = np.sin(2 * np.pi * t.hour / 24), np.cos(2 * np.pi * t.hour / 24)
    w["m_sin"], w["m_cos"] = np.sin(2 * np.pi * (t.month - 1) / 12), np.cos(2 * np.pi * (t.month - 1) / 12)
    return w


class _Imp(nn.Module):
    def __init__(self, k, out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, out))

    def forward(self, x):
        return self.net(x)


class FarmImputers:
    """Exp01 'rescaled' imputer: predicts u, v, ws; direction from (u,v), magnitude from ws."""

    def fit(self, wtr):
        cols = [c for c in wtr.columns if c.split("_")[0] in ("u", "v", "ws")]
        self.mu = {c: wtr[c].mean() for c in cols}
        self.sd = {c: wtr[c].std() for c in cols}
        self.models = {}
        issue = wtr.index.get_level_values("issue_time")
        for f in FARMS:
            seed_everything(IMP_SEED + f)
            donors = [g for g in FARMS if g != f]
            rows = wtr[f"a_{f}"].values == 1
            X, A_obs, T = self._arrays(wtr[rows], donors)
            y = np.stack([self._z(wtr[rows], c) for c in (f"u_{f}", f"v_{f}", f"ws_{f}")], 1).astype(np.float32)
            codes = pd.factorize(issue[rows])[0]
            model = _Imp(X.shape[1] * 2 + T.shape[1], 3).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
            for _ in range(IMP_EPOCHS):
                keep = np.random.rand(codes.max() + 1, len(donors)) > IMP_HIDE_P
                A = A_obs * np.repeat(keep, 2, axis=1)[codes]
                none = A.sum(1) == 0
                A[none] = A_obs[none]
                Xin = np.hstack([X * A, A, T]).astype(np.float32)
                perm = np.random.permutation(np.where(A.sum(1) > 0)[0])
                for b in range(0, len(perm), 512):
                    i = perm[b:b + 512]
                    opt.zero_grad()
                    nn.functional.mse_loss(model(torch.from_numpy(Xin[i]).to(device)),
                                           torch.from_numpy(y[i]).to(device)).backward()
                    opt.step()
            self.models[f] = model.eval()
        return self

    def _z(self, w, c):
        return ((w[c] - self.mu[c]) / self.sd[c]).values

    def _arrays(self, w, donors):
        X = np.stack([np.nan_to_num(self._z(w, f"{c}_{g}")) for g in donors for c in ("u", "v")], 1)
        A = np.stack([w[f"a_{g}"].values for g in donors for _ in ("u", "v")], 1)
        return X, A, w[["h_sin", "h_cos", "m_sin", "m_cos"]].values

    def predict(self, w, f):
        donors = [g for g in FARMS if g != f]
        X, A, T = self._arrays(w, donors)
        with torch.no_grad():
            z = self.models[f](torch.from_numpy(np.hstack([X * A, A, T]).astype(np.float32)).to(device)).cpu().numpy()
        u = z[:, 0] * self.sd[f"u_{f}"] + self.mu[f"u_{f}"]
        v = z[:, 1] * self.sd[f"v_{f}"] + self.mu[f"v_{f}"]
        ws = np.maximum(z[:, 2] * self.sd[f"ws_{f}"] + self.mu[f"ws_{f}"], 0.0)
        norm = np.maximum(np.hypot(u, v), 1e-6)
        return pd.DataFrame({"u": u * ws / norm, "v": v * ws / norm, "ws": ws,
                             "has_donor": A.sum(1) > 0}, index=w.index)


def learned_impute(d, imp, fit_df):
    d = d.copy()
    w = wide(d)
    fm_med = fit_df.groupby(["farm", "month"])[WEATHER].median()
    f_med = fit_df.groupby("farm")[WEATHER].median()
    for f in FARMS:
        p = imp.predict(w, f).reset_index()
        idx = d.index[(d.farm == f) & d.ws.isna()]
        m = d.loc[idx, KEY].merge(p, on=KEY, how="left")
        m.index = idx
        for c in WEATHER:
            d.loc[idx, c] = np.where(m.has_donor, m[c], np.nan)
    for c in WEATHER:
        fm = pd.Series(pd.MultiIndex.from_frame(d[["farm", "month"]]).map(fm_med[c]), index=d.index)
        d[c] = d[c].fillna(fm).fillna(d.farm.map(f_med[c]))
    return derived(d)


def cached_rescaled(name, trn, val):
    """Train the fold imputer once; reuse from cache/ afterwards."""
    os.makedirs("cache", exist_ok=True)
    path = f"cache/rescaled_{name}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as fh:
            trn_i, val_i = pickle.load(fh)
        if len(trn_i) == len(trn) and len(val_i) == len(val):
            return trn_i, val_i
    print(f"  [{name}] training imputers (cached afterwards)")
    imp = FarmImputers().fit(wide(trn))
    trn_i, val_i = learned_impute(trn, imp, trn), learned_impute(val, imp, trn)
    with open(path, "wb") as fh:
        pickle.dump((trn_i, val_i), fh)
    return trn_i, val_i


# ---------------------------------------------------------------- exp00/01 MLP
class WindPowerMLP(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(k, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                     nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, farm_idx=None):
        return self.network(x)


def baseline_matrix(d, scaler):
    farm = pd.get_dummies(d.farm, prefix="farm", dtype=int).reindex(
        columns=[f"farm_{i}" for i in range(1, 8)], fill_value=0)
    return np.hstack([scaler.transform(d[NUMERIC]), farm.to_numpy()]).astype(np.float32)


def train_eval(model_fn, Xtr, ytr, Xva, yva, seed, epochs=10, ftr=None, fva=None, lr=1e-3, wd=1e-4):
    """Fixed-epoch training; returns final-epoch val prediction and the per-epoch val curve.
    ftr/fva: optional farm indices (0..6) passed to the model (farm-specific heads)."""
    seed_everything(seed)
    model = model_fn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    ftr = np.zeros(len(Xtr), np.int64) if ftr is None else ftr
    fva = np.zeros(len(Xva), np.int64) if fva is None else fva
    ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ftr),
                                        torch.from_numpy(ytr.reshape(-1, 1).astype(np.float32)))
    loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
    Xv, Fv = torch.from_numpy(Xva).to(device), torch.from_numpy(fva).to(device)
    curve = []
    for _ in range(epochs):
        model.train()
        for xb, fb, yb in loader:
            xb, fb, yb = xb.to(device), fb.to(device), yb.to(device)
            opt.zero_grad()
            nn.functional.mse_loss(model(xb, fb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = np.clip(model(Xv, Fv).cpu().numpy().ravel(), 0, 1)
        curve.append(rmse(yva, p))
    return p, curve, model


# ---------------------------------------------------------------- reporting helpers
def fold_stats(oof, col="pred"):
    s = oof.groupby("fold").apply(lambda g: rmse(g.power, g[col]))
    return {"mean_cv": s.mean(), "pooled": rmse(oof.power, oof[col]), "F1": s["F1_2011Q2"],
            **{f: s[f] for f in s.index}}


def paired_report(m, a, b, label_a, label_b, n_boot=2000):
    """m: merged frame with power, fold, issue_time, farm, weather_available, columns a and b."""
    rows = []
    for f, g in m.groupby("fold"):
        w0 = g.weather_available == 0
        rows.append({"fold": f, label_a: rmse(g.power, g[a]), label_b: rmse(g.power, g[b]),
                     "delta": rmse(g.power, g[b]) - rmse(g.power, g[a]),
                     "d_present": rmse(g.power[~w0], g[b][~w0]) - rmse(g.power[~w0], g[a][~w0]),
                     "d_missing": rmse(g.power[w0], g[b][w0]) - rmse(g.power[w0], g[a][w0])})
    t = pd.DataFrame(rows).set_index("fold")
    print(t.round(5))
    print(f"folds improved: {(t.delta < 0).sum()}/4   mean-fold delta: {t.delta.mean():+.5f}")
    d = (m.power - m[b]) ** 2 - (m.power - m[a]) ** 2
    per = d.groupby(m.issue_time).agg(["sum", "size"])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    boots = per["sum"].values[idx].sum(1) / per["size"].values[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"pooled MSE diff ({label_b} - {label_a}): {d.mean():+.6f}  95% CI [{lo:+.6f}, {hi:+.6f}]")
    print("per-farm pooled RMSE delta:",
          {f: round(rmse(g.power, g[b]) - rmse(g.power, g[a]), 4) for f, g in m.groupby("farm")})
    return t
