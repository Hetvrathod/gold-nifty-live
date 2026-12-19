"""Train the models used by the live dashboard and export them for NumPy inference.

Runs on the full 2016-2026 dataset of the study (data/history.csv). Needs PyTorch; the dashboard
itself does not. Re-run it to refresh the models on newer data:  python train_live.py

Models
  nifty5   5-day Nifty return from past Nifty and gold returns: the study's tuned LSTM-Gold design
           (settings chosen for 2026: 40-day lookback, 64 units, dropout 0.3, learning rate 0.002)
  spread5  5-day Nifty return minus 5-day gold return (which asset does better), same inputs,
           base LSTM design; evaluated walk-forward 2019-2026 before the final fit
  nifty1   next-day Nifty return from past Nifty returns: the study's core LSTM
Each model averages 5 random seeds. Track records come from walk-forward (out-of-sample) forecasts.
"""
import os, sys, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn

torch.set_num_threads(max(1, os.cpu_count() // 2))
HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data", "history.csv"), parse_dates=["date"], index_col="date")
OUT = os.path.join(HERE, "models"); os.makedirs(OUT, exist_ok=True)
STUDY = sys.argv[1] if len(sys.argv) > 1 else None          # optional: the study package folder, for track records
SEEDS = [11, 22, 33, 44, 55]
BATCH, MAX_EPOCHS, PATIENCE, VAL_FRAC = 64, 150, 15, 0.15
R, G = df["r_nifty"].values, df["r_gold"].values; N = len(df)
cum = lambda x, H: np.r_[[x[i + 1:i + 1 + H].sum() for i in range(N - H)], [np.nan] * H]
TARGETS = {"nifty5": cum(R, 5), "spread5": cum(R, 5) - cum(G, 5), "nifty1": cum(R, 1), "gold5": cum(G, 5), "gold1": cum(G, 1)}
SPEC = {"nifty5": dict(feats=["r_nifty", "r_gold"], H=5, LB=40, units=64, dropout=0.3, lr=2e-3),
        "spread5": dict(feats=["r_nifty", "r_gold"], H=5, LB=20, units=50, dropout=0.2, lr=1e-3),
        "nifty1": dict(feats=["r_nifty"], H=1, LB=20, units=50, dropout=0.2, lr=1e-3),
        "gold5": dict(feats=["r_nifty", "r_gold"], H=5, LB=20, units=50, dropout=0.2, lr=1e-3),
        "gold1": dict(feats=["r_gold"], H=1, LB=20, units=50, dropout=0.2, lr=1e-3)}
WALK = ["spread5", "gold5", "gold1"]   # models with no walk-forward record in the study: tested here first


class RNN(nn.Module):
    def __init__(s, n, units, dropout):
        super().__init__(); s.rnn = nn.LSTM(n, units, 2, batch_first=True, dropout=dropout); s.drop = nn.Dropout(dropout); s.head = nn.Linear(units, 1)
    def forward(s, x):
        h, _ = s.rnn(x); return s.head(s.drop(h[:, -1]))


def design(name, t_end, t1=None):
    """Scaling from data before index t_end; training origins whose targets close before t_end."""
    sp = SPEC[name]; raw = df[sp["feats"]].values.astype(float); H, LB = sp["H"], sp["LB"]; tgt = TARGETS[name]
    lo, hi = np.percentile(raw[:t_end], [0.5, 99.5], axis=0); mu, sd = raw[:t_end].mean(0), raw[:t_end].std(0)
    F = (np.clip(raw, lo, hi) - mu) / sd
    tr_o = np.arange(LB - 1, t_end - H); tr_o = tr_o[np.isfinite(tgt[tr_o])]
    ymu, ysd = tgt[tr_o].mean(), tgt[tr_o].std()
    nv = int(len(tr_o) * VAL_FRAC); fit_o, va_o = tr_o[:-nv - (H - 1)], tr_o[-nv:]
    W = lambda idx: torch.tensor(np.stack([F[i - LB + 1:i + 1] for i in idx]), dtype=torch.float32)
    T = lambda idx: torch.tensor((tgt[idx] - ymu) / ysd, dtype=torch.float32)
    te_o = np.arange(t_end - 1, t1 - 1) if (t1 and H == 1) else (np.array([t for t in range(t_end, t1) if t + H < N]) if t1 else None)
    return dict(Xf=W(fit_o), Yf=T(fit_o), Xv=W(va_o), Yv=T(va_o), Xt=W(te_o) if te_o is not None else None, te_o=te_o,
                scale=dict(lo=lo.tolist(), hi=hi.tolist(), mu=mu.tolist(), sd=sd.tolist(), ymu=float(ymu), ysd=float(ysd)))


def fit(name, D, seed):
    sp = SPEC[name]; torch.manual_seed(seed); np.random.seed(seed)
    net = RNN(len(sp["feats"]), sp["units"], sp["dropout"]); opt = torch.optim.Adam(net.parameters(), lr=sp["lr"])
    best, state, wait = np.inf, None, 0
    for ep in range(MAX_EPOCHS):
        net.train(); perm = torch.randperm(len(D["Xf"]))
        for b in range(0, len(perm), BATCH):
            j = perm[b:b + BATCH]; opt.zero_grad(); nn.functional.mse_loss(net(D["Xf"][j])[:, 0], D["Yf"][j]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = nn.functional.mse_loss(net(D["Xv"])[:, 0], D["Yv"]).item()
        if v < best - 1e-5: best, state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE: break
    net.load_state_dict(state); net.eval(); return net


# ---- 1. walk-forward tests, 2019-2026, of the models the study did not test (skipped if already done)
ONLY = [a for a in sys.argv[2:]] or list(SPEC)
for name in [w for w in WALK if w in ONLY]:
    if os.path.exists(f"{OUT}/{name}_walkforward.csv"): continue
    rows = []
    for yr in range(2019, 2027):
        t = time.time(); t0 = np.searchsorted(df.index, pd.Timestamp(f"{yr}-01-01")); t1 = np.searchsorted(df.index, pd.Timestamp(f"{yr + 1}-01-01"))
        D = design(name, t0, t1); P = []
        for s in SEEDS:
            net = fit(name, D, s)
            with torch.no_grad(): P.append(net(D["Xt"])[:, 0].numpy() * D["scale"]["ysd"] + D["scale"]["ymu"])
        rows.append(pd.DataFrame({"date": df.index[D["te_o"] + (1 if SPEC[name]["H"] == 1 else 0)], "actual": TARGETS[name][D["te_o"]], "pred": np.mean(P, 0)}))
        print(f"{name} walk-forward {yr} {time.time() - t:.0f}s", flush=True)
    pd.concat(rows).to_csv(f"{OUT}/{name}_walkforward.csv", index=False, float_format="%.6f")

# ---- 2. final fits on all data, exported as NumPy weights
meta = json.load(open(f"{OUT}/model_meta.json")) if os.path.exists(f"{OUT}/model_meta.json") else {"models": {}}
meta["trained_through"] = str(df.index[-1].date())
for name, sp in SPEC.items():
    if name not in ONLY: continue
    t = time.time(); D = design(name, N); W = {}; checks = []
    for k, s in enumerate(SEEDS):
        net = fit(name, D, s)
        for p, v in net.state_dict().items(): W[f"s{k}.{p}"] = v.numpy()
        with torch.no_grad(): checks.append(net(D["Xv"][:50])[:, 0].numpy())
    np.savez_compressed(f"{OUT}/{name}.npz", **W)
    np.save(f"{OUT}/{name}_check_in.npy", D["Xv"][:50].numpy()); np.save(f"{OUT}/{name}_check_out.npy", np.mean(checks, 0))
    meta["models"][name] = dict(sp, seeds=len(SEEDS), scale=D["scale"])
    print(f"final {name} {time.time() - t:.0f}s", flush=True)


# ---- 3. track records from out-of-sample (walk-forward) forecasts
def record(y, f, H):
    e = y - f
    hit = float(((y > 0) == (f > 0)).mean())
    up, dn = f > 0, f <= 0
    return dict(n=int(len(y)), r2_vs_zero=float(100 * (1 - (e ** 2).sum() / (y ** 2).sum())), direction_hit=100 * hit,
                hit_when_up=float(100 * (y[up] > 0).mean()) if up.any() else None, hit_when_down=float(100 * (y[dn] <= 0).mean()) if dn.any() else None,
                share_up_signals=float(100 * up.mean()), err_q10=float(np.percentile(e, 10)), err_q90=float(np.percentile(e, 90)),
                base_rate_up=float(100 * (y > 0).mean()))
meta.setdefault("track", {})
for name in WALK:
    if os.path.exists(f"{OUT}/{name}_walkforward.csv"):
        w = pd.read_csv(f"{OUT}/{name}_walkforward.csv"); meta["track"][name] = record(w.actual.values, w.pred.values, SPEC[name]["H"])
if os.path.exists(f"{OUT}/gold1_walkforward.csv"):
    w = pd.read_csv(f"{OUT}/gold1_walkforward.csv")
    meta["track"]["gold1"]["naive_rmse"] = float(np.sqrt((w.actual ** 2).mean())); meta["track"]["gold1"]["model_rmse"] = float(np.sqrt(((w.actual - w.pred) ** 2).mean()))
if STUDY:
    t5 = pd.read_csv(os.path.join(STUDY, "results", "advanced", "Tuned-LSTM-Gold_H5.csv"))
    p1 = pd.read_csv(os.path.join(STUDY, "results", "predictions.csv"))
    meta["track"]["nifty5"] = record(t5.actual.values, t5.pred.values, 5)
    meta["track"]["nifty1"] = record(p1.actual.values, p1.LSTM.values, 1)
    meta["track"]["nifty1"]["naive_rmse"] = float(np.sqrt((p1.actual ** 2).mean())); meta["track"]["nifty1"]["model_rmse"] = float(np.sqrt(((p1.actual - p1.LSTM) ** 2).mean()))
# gold-rally warning: quintiles of gold's past 20-day return and the Nifty's next 5 days (whole sample, as in the study)
g20 = pd.Series(G, index=df.index).rolling(20).sum(); n5 = pd.Series(TARGETS["nifty5"], index=df.index)
q = pd.qcut(g20, 5, labels=False)
meta["gold_rally"] = {"cutoffs": [float(x) for x in g20.quantile([0.2, 0.4, 0.6, 0.8])],
                      "next5_nifty_by_quintile": [float(n5[q == k].mean()) for k in range(5)]}
json.dump(meta, open(f"{OUT}/model_meta.json", "w"), indent=1)
print(json.dumps(meta["track"], indent=1)); print(meta["gold_rally"])
