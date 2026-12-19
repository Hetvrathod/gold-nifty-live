"""Live data, NumPy inference and analysis for the Gold-Nifty dashboard (no PyTorch needed).

fetch_prices()     daily closes of the Nifty 50 (^NSEI) and Gold BeES (GOLDBEES.NS) from Yahoo Finance;
                   while the NSE is open the last row is today's live price. Falls back to bundled data.
fetch_vix()        India VIX (^INDIAVIX), if Yahoo provides it.
forecast(px)       the five trained models' forecasts with 80% ranges and out-of-sample track records.
attribution()      how much of a forecast comes from gold vs the Nifty's own history (exact two-group
                   Shapley values) and which past days moved it (occlusion).
scenario()         re-runs the models after a hypothetical gold and Nifty move.
risk_panel()       GJR-GARCH(1,1)-t one-day volatility and Value-at-Risk, and the Markov-switching
                   probability of the turbulent market state (the study's risk models).
Diary              record_forecasts() / load_diary() / score_diary(): a live, growing track record.
"""
import json, os
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
DIARY = os.path.join(HERE, "diary", "forecast_diary.csv")
META = json.load(open(os.path.join(MODELS, "model_meta.json")))
IST = timezone(timedelta(hours=5, minutes=30))
TICKERS = {"nifty": "^NSEI", "gold": "GOLDBEES.NS"}
NAMES = ["nifty5", "nifty1", "gold5", "gold1", "spread5"]
LABEL = {"nifty5": "Nifty 50, next 5 days", "nifty1": "Nifty 50, next day", "gold5": "Gold BeES, next 5 days",
         "gold1": "Gold BeES, next day", "spread5": "Gold vs Nifty, next 5 days"}


# ------------------------------------------------------------------ data
def _yahoo(ticker, period):
    import yfinance as yf
    h = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if h is None or h.empty: raise ValueError(f"no data for {ticker}")
    h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
    return h["Close"][~h.index.duplicated(keep="last")]


def market_open_now():
    now = datetime.now(IST)
    return now.weekday() < 5 and (9, 15) <= (now.hour, now.minute) < (15, 30)


def fetch_prices(period="10y"):
    """Daily closes and log returns (%). Returns (DataFrame, source, note)."""
    try:
        px = pd.DataFrame({k: _yahoo(t, period) for k, t in TICKERS.items()}).dropna()
        if len(px) < 300: raise ValueError("too little data returned")
        live = px.index[-1].date() == datetime.now(IST).date() and market_open_now()
        note = "Live: today's price, NSE market open" if live else f"Latest close: {px.index[-1]:%d %b %Y}"
        source = "Yahoo Finance"
    except Exception as e:  # offline fallback: the study's own data
        h = pd.read_csv(os.path.join(HERE, "data", "history.csv"), parse_dates=["date"], index_col="date")
        px = h[["nifty", "gold"]]
        source, note = "Bundled study data (offline)", f"Live download failed ({type(e).__name__}); using data to {px.index[-1]:%d %b %Y}"
    px = px.copy()
    px["r_nifty"] = 100 * np.log(px["nifty"]).diff()
    px["r_gold"] = 100 * np.log(px["gold"]).diff()
    return px.dropna(), source, note


def fetch_vix(period="2y"):
    try:
        return _yahoo("^INDIAVIX", period)
    except Exception:
        return None


# ------------------------------------------------------------------ NumPy LSTM (same maths as PyTorch nn.LSTM, gates i, f, g, o)
_sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -60, 60)))
_WEIGHTS = {}


def _weights(name):
    if name not in _WEIGHTS:
        z = np.load(os.path.join(MODELS, f"{name}.npz"))
        seeds = sorted({k.split(".")[0] for k in z.files})
        _WEIGHTS[name] = [{k.split(".", 1)[1]: z[k] for k in z.files if k.startswith(s + ".")} for s in seeds]
    return _WEIGHTS[name]


def lstm_predict(W, X):
    """X: (batch, time, features) scaled inputs -> (batch,) scaled output."""
    x = X
    for layer in (0, 1):
        Wih, Whh = W[f"rnn.weight_ih_l{layer}"], W[f"rnn.weight_hh_l{layer}"]
        b = W[f"rnn.bias_ih_l{layer}"] + W[f"rnn.bias_hh_l{layer}"]
        H = Whh.shape[1]; h = np.zeros((x.shape[0], H)); c = np.zeros_like(h); out = []
        for t in range(x.shape[1]):
            z = x[:, t] @ Wih.T + h @ Whh.T + b
            i, f, g, o = _sig(z[:, :H]), _sig(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), _sig(z[:, 3 * H:])
            c = f * c + i * g; h = o * np.tanh(c); out.append(h)
        x = np.stack(out, 1)
    return (h @ W["head.weight"].T + W["head.bias"])[:, 0]


def window(name, px):
    """The scaled input window (LB x features) for a model, from a returns frame."""
    m = META["models"][name]; sc = m["scale"]
    raw = px[m["feats"]].values[-m["LB"]:].astype(float)
    return (np.clip(raw, sc["lo"], sc["hi"]) - np.array(sc["mu"])) / np.array(sc["sd"])


def run_scaled(name, Xs):
    """Batch of scaled windows (batch, LB, features) -> forecasts in % (seed average)."""
    sc = META["models"][name]["scale"]
    p = np.mean([lstm_predict(W, Xs.astype(float)) for W in _weights(name)], 0)
    return p * sc["ysd"] + sc["ymu"]


def model_output(name, px):
    return float(run_scaled(name, window(name, px)[None])[0])


# ------------------------------------------------------------------ forecasts
def _pack(name, pred, last_price=None):
    t = META.get("track", {}).get(name, {})
    d = dict(pred=pred, lo=pred + t.get("err_q10", np.nan), hi=pred + t.get("err_q90", np.nan), track=t,
             signal="UP" if pred > 0 else "DOWN", hit=t.get("hit_when_up") if pred > 0 else t.get("hit_when_down"))
    if last_price is not None:
        d.update(price=last_price * np.exp(pred / 100), price_lo=last_price * np.exp(d["lo"] / 100), price_hi=last_price * np.exp(d["hi"] / 100))
    return d


def gold_rally(px):
    g20 = float(px["r_gold"].iloc[-20:].sum()); cut = META["gold_rally"]["cutoffs"]; qn = int(np.searchsorted(cut, g20))
    return dict(g20=g20, quintile=qn + 1, warning=qn == 4, next5=META["gold_rally"]["next5_nifty_by_quintile"][qn],
                all_q=META["gold_rally"]["next5_nifty_by_quintile"])


def forecast(px):
    out = {"as_of": px.index[-1], "nifty": float(px["nifty"].iloc[-1]), "gold": float(px["gold"].iloc[-1])}
    for n in NAMES:
        price = out["nifty"] if n.startswith("nifty") else out["gold"] if n.startswith("gold") else None
        out[n] = _pack(n, model_output(n, px), price)
    out["spread5"]["leader"] = "Nifty 50" if out["spread5"]["pred"] > 0 else "Gold BeES"
    out["gold_rally"] = gold_rally(px)
    return out


# ------------------------------------------------------------------ why this forecast
def attribution(name, px):
    """Exact Shapley split of (forecast - baseline) between the Nifty's and gold's input histories,
    where 'baseline' replaces inputs by their training-period average (scaled value 0); plus the effect
    of each past day (forecast minus forecast with that day set to average)."""
    m = META["models"][name]; X = window(name, px); feats = m["feats"]
    out = {"forecast": None, "baseline": None, "parts": {}, "days": None}
    if len(feats) == 2:
        Z = np.zeros_like(X); N_only, G_only = X.copy(), X.copy()
        N_only[:, 1] = 0; G_only[:, 0] = 0
        f_full, f_base, f_n, f_g = run_scaled(name, np.stack([X, Z, N_only, G_only]))
        out["parts"] = {"Nifty's own history": 0.5 * ((f_n - f_base) + (f_full - f_g)), "Gold's history": 0.5 * ((f_g - f_base) + (f_full - f_n))}
    else:
        f_full, f_base = run_scaled(name, np.stack([X, np.zeros_like(X)]))
        out["parts"] = {feats[0].replace("r_", "").capitalize() + "'s own history": f_full - f_base}
    out["forecast"], out["baseline"] = float(f_full), float(f_base)
    occl = np.repeat(X[None], len(X), 0)
    for k in range(len(X)): occl[k, k] = 0
    eff = f_full - run_scaled(name, occl)
    out["days"] = pd.DataFrame({"date": px.index[-len(X):], "effect": eff, "nifty_ret": px["r_nifty"].values[-len(X):], "gold_ret": px["r_gold"].values[-len(X):]})
    return out


# ------------------------------------------------------------------ what-if
def _append(px, gold_move, nifty_move, days):
    """Add `days` hypothetical trading days on which gold and the Nifty move evenly by the given totals (%)."""
    idx = pd.bdate_range(px.index[-1] + pd.Timedelta(days=1), periods=days)
    add = pd.DataFrame({"r_nifty": nifty_move / days, "r_gold": gold_move / days}, index=idx)
    add["nifty"] = px["nifty"].iloc[-1] * np.exp(add["r_nifty"].cumsum() / 100)
    add["gold"] = px["gold"].iloc[-1] * np.exp(add["r_gold"].cumsum() / 100)
    return pd.concat([px[["nifty", "gold", "r_nifty", "r_gold"]], add])


def scenario(px, gold_move, nifty_move, days):
    s = _append(px, gold_move, nifty_move, days)
    return {"nifty5": model_output("nifty5", s), "spread5": model_output("spread5", s), "gold5": model_output("gold5", s),
            "rally": gold_rally(s), "end_date": s.index[-1]}


def response_curve(px, nifty_move, days, grid=np.arange(-10, 10.5, 1.0)):
    """5-day Nifty forecast as a function of gold's hypothetical move (batched for speed)."""
    Xs = np.stack([window("nifty5", _append(px, g, nifty_move, days)) for g in grid])
    return pd.DataFrame({"gold_move": grid, "nifty5": run_scaled("nifty5", Xs)})


# ------------------------------------------------------------------ risk
def risk_panel(px):
    from arch import arch_model
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    from scipy import stats
    r = px["r_nifty"].iloc[-2500:]
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
    f = am.forecast(horizon=1, reindex=False); sig = float(np.sqrt(f.variance.values[-1, 0])); mu = float(am.params["mu"]); nu = float(am.params["nu"])
    q = lambda a: mu + sig * stats.t.ppf(a, nu) * np.sqrt((nu - 2) / nu)
    cond = am.conditional_volatility
    ms = MarkovRegression(px["r_nifty"].iloc[-1500:], k_regimes=2, switching_variance=True).fit(disp=False)
    turb = int(np.argmax([ms.params[f"sigma2[{i}]"] for i in range(2)]))
    p_turb = ms.smoothed_marginal_probabilities[turb]
    return dict(sigma=sig, ann_vol=sig * np.sqrt(252), long_run_vol=float(r.std() * np.sqrt(252)), var95=q(0.05), var99=q(0.01),
                cond_vol=cond * np.sqrt(252), p_turb=p_turb, p_turb_now=float(p_turb.iloc[-1]),
                state_vol={"calm": float(np.sqrt(ms.params[f"sigma2[{1 - turb}]"]) * np.sqrt(252)), "turbulent": float(np.sqrt(ms.params[f"sigma2[{turb}]"]) * np.sqrt(252))})


# ------------------------------------------------------------------ forecast diary
DIARY_COLS = ["as_of", "recorded_at", "source", "nifty_close", "gold_close"] + [f"{n}_pred" for n in NAMES]


def load_diary():
    if os.path.exists(DIARY):
        d = pd.read_csv(DIARY, parse_dates=["as_of"])
        return d[DIARY_COLS]
    return pd.DataFrame(columns=DIARY_COLS)


def _row(px, source):
    fc = forecast(px)
    return {"as_of": px.index[-1], "recorded_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M"), "source": source,
            "nifty_close": fc["nifty"], "gold_close": fc["gold"], **{f"{n}_pred": fc[n]["pred"] for n in NAMES}}


def record_forecasts(px, backfill=True):
    """Add today's forecasts (replacing an earlier entry for the same date) and, the first time, the
    forecasts for each trading day after the models' training data ended (made only with data up to that day)."""
    d = load_diary(); rows = []
    trained = pd.Timestamp(META["trained_through"])
    if backfill:
        have = set(d["as_of"]) if len(d) else set()
        for t in px.index[px.index > trained][:-1]:
            if t not in have: rows.append(_row(px.loc[:t], "backfilled (after training cutoff)"))
    rows.append(_row(px, "live"))
    new = pd.DataFrame(rows)
    d = pd.concat([d[~d["as_of"].isin(new["as_of"])], new]).sort_values("as_of") if len(d) else new.sort_values("as_of")
    os.makedirs(os.path.dirname(DIARY), exist_ok=True)
    d.to_csv(DIARY, index=False, float_format="%.5f")
    return d


def score_diary(d, px):
    """Attach what actually happened (log returns in %) where the outcome is known."""
    if not len(d): return d
    pos = {t: i for i, t in enumerate(px.index)}
    def ret(col, t, h):
        i = pos.get(pd.Timestamp(t))
        return np.nan if i is None or i + h >= len(px) else float(100 * np.log(px[col].iloc[i + h] / px[col].iloc[i]))
    d = d.copy()
    for n, (col, h) in {"nifty5": ("nifty", 5), "nifty1": ("nifty", 1), "gold5": ("gold", 5), "gold1": ("gold", 1)}.items():
        d[f"{n}_actual"] = [ret(col, t, h) for t in d["as_of"]]
    d["spread5_actual"] = d["nifty5_actual"] - d["gold5_actual"]
    return d


def history_of_signals(px, days=150, names=("nifty5", "gold5")):
    """The forecasts each model would have made on each of the last `days` dates (data up to that date only)."""
    cols = {}
    ts = list(range(max(len(px) - days, 60), len(px) + 1))
    for n in names:
        Xs = np.stack([window(n, px.iloc[:t]) for t in ts]); cols[n] = run_scaled(n, Xs)
    return pd.DataFrame(cols, index=px.index[[t - 1 for t in ts]])
