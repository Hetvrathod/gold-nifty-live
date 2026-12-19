"""Gold-Nifty live forecasting dashboard.   Run:  streamlit run app.py"""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from plotly.subplots import make_subplots
import live_model as lm

NAVY, GOLD, GREEN, RED, GREY, DGOLD = "#14213D", "#C9A227", "#2E7D6B", "#B5452F", "#5B6B7F", "#8A6508"
st.set_page_config(page_title="Gold-Nifty Live Forecast", page_icon="🪙", layout="wide")
st.markdown(f"""<style>
.block-container {{padding-top: 1.6rem;}}
h1, h2, h3, h4 {{font-family: Cambria, Georgia, serif; color: {NAVY};}}
.card {{background: #EEF1F5; border-radius: 10px; padding: 14px 18px; height: 100%; min-height: 205px;}}
.card.gold {{background: #F3E7C2;}} .card.green {{background: #DDE9E5;}} .card.red {{background: #F6E0DA;}}
.card .k {{font-size: 0.82rem; color: {GREY}; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;}}
.card .v {{font-size: 1.9rem; font-weight: 700; color: {NAVY}; font-family: Cambria, Georgia, serif; line-height: 1.25;}}
.card .s {{font-size: 0.93rem; color: #1E232B; margin-top: 4px;}}
.card .t {{font-size: 0.8rem; color: {GREY}; margin-top: 8px;}}
.banner {{background: {NAVY}; color: white; border-radius: 8px; padding: 10px 16px; font-size: 0.95rem;}}
.banner b {{color: {GOLD};}}
.note {{font-size: 0.85rem; color: {GREY};}}
</style>""", unsafe_allow_html=True)
LAYOUT = dict(plot_bgcolor="white", margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=-0.18), hoverlabel=dict(bgcolor="white"))
pct = lambda x: f"{x:+.2f}%"


@st.cache_data(ttl=300, show_spinner="Fetching the latest prices...")
def load():
    return lm.fetch_prices()


@st.cache_data(ttl=900, show_spinner=False)
def load_vix():
    return lm.fetch_vix()


@st.cache_data(ttl=900, show_spinner="Fitting the risk models...")
def risk(px):
    return lm.risk_panel(px)


@st.cache_data(ttl=300, show_spinner=False)
def signal_history(px):
    return lm.history_of_signals(px, days=150)


def info(col, label, value, sub):
    col.metric(label, value); col.caption(sub)


def card(col, key, value, sub, foot="", tone=""):
    col.markdown(f'<div class="card {tone}"><div class="k">{key}</div><div class="v">{value}</div><div class="s">{sub}</div><div class="t">{foot}</div></div>',
                 unsafe_allow_html=True)


def skill_note(name):
    t = lm.META["track"].get(name, {})
    if name in ("nifty5",):
        return (f"Tuned LSTM with gold, the study's best model. Out of sample 2019-26: R² {t['r2_vs_zero']:+.1f}% vs no change; "
                f"'up' calls right {t['hit_when_up']:.0f}% of the time (the Nifty rose in {t['base_rate_up']:.0f}% of 5-day spells): trust the size of the move more than the arrow.")
    return (f"Out of sample 2019-26: R² {t['r2_vs_zero']:+.2f}% vs no change, i.e. <b>no better than assuming no change</b>. "
            "Shown for completeness; treat as indicative only.")


# ---------------------------------------------------------------- sidebar and data
with st.sidebar:
    st.markdown("### Gold-Nifty Live")
    if st.button("Refresh prices and forecasts", width="stretch", type="primary"):
        st.cache_data.clear(); st.session_state.pop("recorded", None)
    px, source, note = load()
    st.caption(f"**Source:** {source}")
    st.caption(note)
    st.caption(f"Models trained on data to {lm.META['trained_through']}")
    st.divider()
    st.caption("Research tool from the IBR study *Predictive Analytics in Finance: gold rate fluctuations and the Indian equity market*. "
               "Forecasts are statistical estimates with modest accuracy, not investment advice.")

fc = lm.forecast(px)
if st.session_state.get("recorded") != str(fc["as_of"]):           # forecast diary: one entry per trading day
    try:
        lm.record_forecasts(px); st.session_state["recorded"] = str(fc["as_of"])
    except OSError:
        pass
n5, n1, g5, g1, s5, gr = fc["nifty5"], fc["nifty1"], fc["gold5"], fc["gold1"], fc["spread5"], fc["gold_rally"]

# ---------------------------------------------------------------- header and cards
st.title("Gold and the Nifty 50: live forecast")
st.markdown(f'<div class="banner"><b>As of {fc["as_of"]:%d %b %Y}</b> &nbsp;|&nbsp; {note} &nbsp;|&nbsp; '
            f'Nifty 50 <b>{fc["nifty"]:,.2f}</b> ({pct(px["r_nifty"].iloc[-1])}) &nbsp;|&nbsp; Gold BeES <b>₹{fc["gold"]:,.2f}</b> ({pct(px["r_gold"].iloc[-1])})</div>',
            unsafe_allow_html=True)
st.write("")
c1, c2, c3 = st.columns(3)
card(c1, "Nifty 50, next 5 days", f"{'▲' if n5['signal'] == 'UP' else '▼'} {pct(n5['pred'])} &nbsp;<span style='font-size:1.1rem'>≈ {n5['price']:,.0f}</span>",
     f"80% range {pct(n5['lo'])} to {pct(n5['hi'])} ({n5['price_lo']:,.0f} to {n5['price_hi']:,.0f})", skill_note("nifty5"), "green" if n5["signal"] == "UP" else "red")
card(c2, "Nifty 50, next trading day", f"{n1['price']:,.0f}", f"Expected {pct(n1['pred'])}; 80% range {n1['price_lo']:,.0f} to {n1['price_hi']:,.0f}", skill_note("nifty1"))
card(c3, "Gold-rally warning", "ON" if gr["warning"] else "off", f"Gold's last 20 days: <b>{pct(gr['g20'])}</b> (quintile {gr['quintile']} of 5)",
     f"Historically the Nifty's next 5 days averaged {pct(gr['next5'])} in this quintile, against "
     + (f"{pct(gr['all_q'][0])} after gold's sharpest falls." if gr["quintile"] == 5 else f"{pct(gr['all_q'][4])} after gold's sharpest rallies.") +
     " A sharp gold rally is the study's risk-off warning.", "red" if gr["warning"] else "")
st.write("")
c4, c5, c6 = st.columns(3)
card(c4, "Gold BeES, next 5 days", f"{'▲' if g5['signal'] == 'UP' else '▼'} {pct(g5['pred'])} &nbsp;<span style='font-size:1.1rem'>≈ ₹{g5['price']:,.2f}</span>",
     f"80% range {pct(g5['lo'])} to {pct(g5['hi'])} (₹{g5['price_lo']:,.2f} to ₹{g5['price_hi']:,.2f})", skill_note("gold5"), "gold")
card(c5, "Gold BeES, next trading day", f"₹{g1['price']:,.2f}", f"Expected {pct(g1['pred'])}; 80% range ₹{g1['price_lo']:,.2f} to ₹{g1['price_hi']:,.2f}", skill_note("gold1"), "gold")
ts = s5["track"]; n20, g20 = px["r_nifty"].iloc[-20:].sum(), px["r_gold"].iloc[-20:].sum()
card(c6, "Gold vs Nifty, next 5 days", f"{s5['leader']} ahead" if abs(s5["pred"]) >= 0.25 else "Too close to call",
     f"Nifty minus gold: <b>{pct(s5['pred'])}</b>. Last 20 days: Nifty {pct(n20)}, gold {pct(g20)}",
     f"<b>No tested edge:</b> out of sample 2019-26 it picked the better asset {ts['direction_hit']:.0f}% of the time, a coin toss. Shown for comparison only.")
st.write("")

tabs = st.tabs(["Forecast charts", "Why this forecast", "What-if", "Market risk", "Forecast diary", "Prices", "Recent signals", "Track record and method"])


# ---------------------------------------------------------------- 1. forecast charts
def forecast_fig(col, f5, f1, title, color, money=""):
    last = px.iloc[-45:]; p0 = float(px[col].iloc[-1])
    fut = pd.bdate_range(px.index[-1] + pd.Timedelta(days=1), periods=5); xs = [px.index[-1]] + list(fut)
    path = p0 * np.exp(np.linspace(f5["pred"] / 5, f5["pred"], 5) / 100)
    lo = p0 * np.exp(np.linspace(f5["lo"] / 5, f5["lo"], 5) / 100); hi = p0 * np.exp(np.linspace(f5["hi"] / 5, f5["hi"], 5) / 100)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=last.index, y=last[col], name=title.split(":")[0], line=dict(color=color, width=2)))
    fig.add_trace(go.Scatter(x=xs + xs[::-1], y=[p0] + list(hi) + list(lo[::-1]) + [p0], fill="toself", fillcolor="rgba(201,162,39,0.25)", mode="lines",
                             line=dict(width=0), name="80% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=[p0] + list(path), name="5-day forecast", line=dict(color=DGOLD, width=2.5, dash="dash"), mode="lines+markers"))
    fig.add_trace(go.Scatter(x=[fut[0]], y=[f1["price"]], name="next-day forecast", mode="markers", marker=dict(color=RED, size=10, symbol="diamond")))
    fig.update_layout(height=420, title=title, yaxis=dict(gridcolor="#E5E8EE", tickprefix=money), xaxis=dict(gridcolor="#F2F4F7"), **LAYOUT)
    return fig


with tabs[0]:
    a, b = st.columns(2)
    a.plotly_chart(forecast_fig("nifty", n5, n1, "Nifty 50: last 45 days and forecast", NAVY), width="stretch")
    b.plotly_chart(forecast_fig("gold", g5, g1, "Gold BeES: last 45 days and forecast", GOLD, "₹"), width="stretch")
    st.caption("Shaded bands hold 80% of each model's out-of-sample errors in 2019-2026; paths are straight-line interpolations to the 5-day forecast. "
               "In testing only the Nifty 5-day model beat a no-change forecast; the gold and next-day forecasts did not.")

# ---------------------------------------------------------------- 2. why this forecast
with tabs[1]:
    pick = st.radio("Explain", ["Nifty 50, next 5 days", "Gold BeES, next 5 days", "Gold vs Nifty, next 5 days"], horizontal=True)
    name = {"Nifty 50, next 5 days": "nifty5", "Gold BeES, next 5 days": "gold5", "Gold vs Nifty, next 5 days": "spread5"}[pick]
    at = lm.attribution(name, px)
    a, b = st.columns([1, 1.6])
    parts = at["parts"]
    wf = go.Figure(go.Waterfall(x=["Average-day<br>forecast"] + [k.replace(" history", "<br>history") for k in parts] + ["Today's<br>forecast"],
                                measure=["absolute"] + ["relative"] * len(parts) + ["total"], y=[at["baseline"]] + list(parts.values()) + [at["forecast"]],
                                text=[pct(at["baseline"])] + [pct(v) for v in parts.values()] + [pct(at["forecast"])], textposition="outside",
                                increasing=dict(marker=dict(color=GREEN)), decreasing=dict(marker=dict(color=RED)), totals=dict(marker=dict(color=NAVY)),
                                connector=dict(line=dict(color="#C8CED8"))))
    wf.update_layout(height=400, title="Where the forecast comes from", yaxis=dict(gridcolor="#E5E8EE", ticksuffix="%"), showlegend=False, **{k: v for k, v in LAYOUT.items() if k != "legend"})
    a.plotly_chart(wf, width="stretch")
    D = at["days"]
    bar = go.Figure(go.Bar(x=D["date"], y=D["effect"], marker_color=[GREEN if v > 0 else RED for v in D["effect"]],
                           customdata=np.stack([D["nifty_ret"], D["gold_ret"]], 1),
                           hovertemplate="%{x|%d %b}<br>effect on forecast %{y:+.3f} pts<br>Nifty that day %{customdata[0]:+.2f}%<br>gold that day %{customdata[1]:+.2f}%<extra></extra>"))
    bar.update_layout(height=400, title="Which past days moved the forecast (hover for that day's moves)", yaxis=dict(gridcolor="#E5E8EE", title="change in forecast, % points"), **LAYOUT)
    b.plotly_chart(bar, width="stretch")
    top = D.reindex(D["effect"].abs().sort_values(ascending=False).index).head(3)
    st.markdown("**Biggest influences:** " + "; ".join(f"{r.date:%d %b} (Nifty {pct(r.nifty_ret)}, gold {pct(r.gold_ret)}) moved it {r.effect:+.2f} pts" for r in top.itertuples()) + ".")
    st.caption("The split is an exact Shapley decomposition: the average-day forecast uses each input's training-period average; the two history bars share the "
               "difference fairly and add up exactly to today's forecast. Each day's bar is the change in the forecast if that day had been an average day.")

# ---------------------------------------------------------------- 3. what-if
with tabs[2]:
    st.markdown("Imagine the next few trading days, then see what the models would forecast for the **5 days after that**.")
    a, b, c = st.columns(3)
    gm = a.slider("Gold's move over those days (%)", -10.0, 10.0, 5.0, 0.5)
    nm = b.slider("Nifty's move over those days (%)", -10.0, 10.0, 0.0, 0.5)
    k = c.slider("Number of days", 1, 5, 5)
    sc = lm.scenario(px, gm, nm, k)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nifty 5-day forecast after the scenario", pct(sc["nifty5"]), f"{sc['nifty5'] - n5['pred']:+.2f} pts vs today")
    m2.metric("Gold 5-day forecast after the scenario", pct(sc["gold5"]), f"{sc['gold5'] - g5['pred']:+.2f} pts vs today")
    info(m3, "Gold-rally warning", "ON" if sc["rally"]["warning"] else "off", f"gold 20-day {pct(sc['rally']['g20'])}")
    m4.metric("Scenario ends", f"{sc['end_date']:%d %b %Y}")
    rc = lm.response_curve(px, nm, k)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rc["gold_move"], y=rc["nifty5"], mode="lines+markers", line=dict(color=NAVY, width=2.5), name="Nifty 5-day forecast"))
    fig.add_trace(go.Scatter(x=[gm], y=[sc["nifty5"]], mode="markers", marker=dict(color=GOLD, size=14, symbol="diamond", line=dict(color="black", width=1)), name="your scenario"))
    fig.add_hline(y=n5["pred"], line_dash="dot", line_color=GREY, annotation_text="today's forecast", annotation_position="top left")
    fig.update_layout(height=420, title=f"How the Nifty forecast responds to gold's move (Nifty {pct(nm)} over {k} day{'s' if k > 1 else ''})",
                      xaxis=dict(title="Gold's hypothetical move (%)", ticksuffix="%", gridcolor="#F2F4F7"), yaxis=dict(title="Nifty 5-day forecast", ticksuffix="%", gridcolor="#E5E8EE"), **LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.caption("Moves are spread evenly over the chosen days and fed to the same trained networks. The curve shows the non-linear pattern the study found: "
               "the forecast is highest when gold is calm and falls after large gold moves, especially sharp rallies. It shows what the model has learned, not a guarantee.")

# ---------------------------------------------------------------- 4. market risk
with tabs[3]:
    rk = risk(px); vix = load_vix()
    a, b, c, d = st.columns(4)
    if vix is not None and len(vix) > 20:
        pctile = 100 * (vix.iloc[-252:] <= vix.iloc[-1]).mean()
        info(a, "India VIX", f"{vix.iloc[-1]:.2f}", f"{pctile:.0f}th percentile of the past year")
    else:
        info(a, "India VIX", "n/a", "not available from Yahoo right now")
    info(b, "Nifty volatility forecast (GJR-GARCH)", f"{rk['ann_vol']:.1f}% a year", f"long-run {rk['long_run_vol']:.1f}%")
    info(c, "1-day Value-at-Risk, 95%", f"{rk['var95']:.2f}%", f"≈ {fc['nifty'] * (np.exp(rk['var95'] / 100) - 1):,.0f} Nifty points; 99%: {rk['var99']:.2f}%")
    state = "Turbulent" if rk["p_turb_now"] > 0.5 else "Calm"
    info(d, "Market state (Markov-switching)", state, f"{100 * rk['p_turb_now']:.0f}% chance of turbulent")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4],
                        subplot_titles=("Nifty volatility, annualised (%)", "Probability of the turbulent state"))
    cv = rk["cond_vol"].iloc[-504:]
    fig.add_trace(go.Scatter(x=cv.index, y=cv, name="GJR-GARCH volatility", line=dict(color=NAVY, width=1.8)), 1, 1)
    if vix is not None:
        v2 = vix[vix.index >= cv.index[0]]
        fig.add_trace(go.Scatter(x=v2.index, y=v2, name="India VIX", line=dict(color=GOLD, width=1.5)), 1, 1)
    pt = rk["p_turb"].iloc[-504:]
    fig.add_trace(go.Scatter(x=pt.index, y=pt, name="turbulent probability", fill="tozeroy", line=dict(color=RED, width=1), fillcolor="rgba(181,69,47,0.25)"), 2, 1)
    fig.update_layout(height=520, **LAYOUT); fig.update_yaxes(gridcolor="#E5E8EE"); fig.update_yaxes(range=[0, 1], row=2, col=1)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Risk models re-estimated on the latest data each time you refresh. In the study, GJR-GARCH-t gave better Value-at-Risk than neural networks, "
               f"and India VIX was the most useful input for volatility; gold added nothing to risk forecasts. Typical volatility: calm state "
               f"{rk['state_vol']['calm']:.0f}%, turbulent state {rk['state_vol']['turbulent']:.0f}% a year.")

# ---------------------------------------------------------------- 5. forecast diary
with tabs[4]:
    dia = lm.score_diary(lm.load_diary(), px)
    st.markdown("Every time the dashboard runs, it saves that day's forecasts; once the real prices arrive they are scored here. "
                "This builds a **live track record** that no backtest can fake.")
    if len(dia):
        done5 = dia.dropna(subset=["nifty5_actual"]); done1 = dia.dropna(subset=["nifty1_actual"])
        a, b, c, d = st.columns(4)
        info(a, "Forecast days recorded", len(dia), f"{(dia.source == 'live').sum()} live, {(dia.source != 'live').sum()} backfilled")
        if len(done5):
            a5 = 100 * ((done5.nifty5_pred > 0) == (done5.nifty5_actual > 0)).mean()
            e5, z5 = np.sqrt(((done5.nifty5_actual - done5.nifty5_pred) ** 2).mean()), np.sqrt((done5.nifty5_actual ** 2).mean())
            info(b, "Nifty 5-day: direction right", f"{a5:.0f}%", f"{len(done5)} scored")
            c.metric("Nifty 5-day: error vs no-change", f"{e5:.2f} vs {z5:.2f}", "model better" if e5 < z5 else "no-change better", delta_color="normal" if e5 < z5 else "inverse")
        if len(done1):
            a1 = 100 * ((done1.gold1_pred > 0) == (done1.gold1_actual > 0)).mean()
            info(d, "Gold next day: direction right", f"{a1:.0f}%", f"{len(done1)} scored")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=dia["as_of"], y=dia["nifty5_actual"], name="Nifty's actual next 5 days", marker_color="#B9C3D0"))
        fig.add_trace(go.Scatter(x=dia["as_of"], y=dia["nifty5_pred"], name="forecast made that day", mode="lines+markers", line=dict(color=NAVY, width=2)))
        fig.add_trace(go.Scatter(x=dia["as_of"], y=dia["gold5_pred"], name="gold 5-day forecast", mode="lines+markers", line=dict(color=GOLD, width=1.5, dash="dot")))
        fig.add_trace(go.Bar(x=dia["as_of"], y=dia["gold5_actual"], name="gold's actual next 5 days", marker_color="rgba(201,162,39,0.45)"))
        fig.add_hline(y=0, line_color="black", line_width=0.8)
        fig.update_layout(height=400, barmode="group", title="Diary: forecasts against what happened (5-day horizon, %)", yaxis=dict(gridcolor="#E5E8EE", ticksuffix="%"), **LAYOUT)
        st.plotly_chart(fig, width="stretch")
        show = dia[["as_of", "source", "nifty_close", "nifty5_pred", "nifty5_actual", "nifty1_pred", "nifty1_actual", "gold_close", "gold5_pred", "gold5_actual", "spread5_pred", "spread5_actual"]].copy()
        show["as_of"] = show["as_of"].dt.strftime("%d %b %Y")
        st.dataframe(show.iloc[::-1].round(3), hide_index=True, width="stretch")
        st.download_button("Download the diary (CSV)", lm.load_diary().to_csv(index=False).encode(), "forecast_diary.csv", "text/csv")
        st.caption(f"'Backfilled' rows are the forecasts the saved models make for each trading day after their training data ended ({lm.META['trained_through']}), "
                   "using only prices up to that day, so they are genuinely out of sample. 'Live' rows are saved as you use the dashboard; a day's entry is replaced "
                   "if you run it again the same day. The diary is kept in diary/forecast_diary.csv.")

# ---------------------------------------------------------------- 6. prices
with tabs[5]:
    win = st.radio("Window", ["3 months", "6 months", "1 year", "2 years", "5 years"], index=2, horizontal=True)
    n = {"3 months": 63, "6 months": 126, "1 year": 252, "2 years": 504, "5 years": 1260}[win]
    p = px.iloc[-n:]; idx = 100 * p[["nifty", "gold"]] / p[["nifty", "gold"]].iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=idx.index, y=idx["nifty"], name="Nifty 50", line=dict(color=NAVY, width=2)))
    fig.add_trace(go.Scatter(x=idx.index, y=idx["gold"], name="Gold BeES", line=dict(color=GOLD, width=2)))
    fig.update_layout(height=380, title=f"Indexed to 100, last {win}", yaxis=dict(gridcolor="#E5E8EE"), **LAYOUT)
    st.plotly_chart(fig, width="stretch")
    corr = px["r_nifty"].rolling(60).corr(px["r_gold"]).iloc[-n:]
    fig2 = go.Figure(go.Scatter(x=corr.index, y=corr, line=dict(color=GREY, width=1.8), name="60-day correlation"))
    fig2.add_hline(y=0, line_color="black", line_width=0.8)
    fig2.update_layout(height=260, title="60-day correlation of daily gold and Nifty returns", yaxis=dict(gridcolor="#E5E8EE"), **LAYOUT)
    st.plotly_chart(fig2, width="stretch")
    a, b, c = st.columns(3)
    a.metric("Nifty 50, period return", f"{idx['nifty'].iloc[-1] - 100:+.1f}%")
    b.metric("Gold BeES, period return", f"{idx['gold'].iloc[-1] - 100:+.1f}%")
    c.metric("Correlation now (60 days)", f"{corr.iloc[-1]:+.2f}")

# ---------------------------------------------------------------- 7. recent signals
with tabs[6]:
    H = signal_history(px); trained = pd.Timestamp(lm.META["trained_through"])
    which = st.radio("Asset", ["Nifty 50", "Gold BeES"], horizontal=True)
    col, key, colr = ("nifty", "nifty5", NAVY) if which == "Nifty 50" else ("gold", "gold5", DGOLD)
    real = 100 * np.log(px[col].shift(-5) / px[col]).reindex(H.index)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=H.index, y=real, name=f"{which}'s actual next 5 days", marker_color="#B9C3D0"))
    fig.add_trace(go.Scatter(x=H.index, y=H[key], name="5-day forecast made that day", line=dict(color=colr, width=2.2)))
    fig.add_vrect(x0=H.index[0], x1=min(trained, H.index[-1]), fillcolor="#EEF1F5", opacity=0.6, line_width=0, layer="below",
                  annotation_text="inside the training data", annotation_position="top left")
    fig.add_hline(y=0, line_color="black", line_width=0.8)
    fig.update_layout(height=420, title="Forecasts the model would have made on recent days, against what happened", yaxis=dict(gridcolor="#E5E8EE", ticksuffix="%"), **LAYOUT)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Days in the grey area (to {trained:%d %b %Y}) were part of the training data, so they are not a fair test; the forecast diary and the track-record tab are.")

# ---------------------------------------------------------------- 8. track record
with tabs[7]:
    T = lm.META["track"]
    rows = [("Nifty, next 5 days (tuned LSTM with gold)", "nifty5"), ("Nifty, next day (core LSTM)", "nifty1"), ("Gold, next 5 days (LSTM)", "gold5"),
            ("Gold, next day (LSTM)", "gold1"), ("Gold vs Nifty, next 5 days (spread LSTM)", "spread5")]
    tab = pd.DataFrame([{"Model": r, "Forecasts": T[k]["n"], "R² vs no-change %": T[k]["r2_vs_zero"], "Direction right %": T[k]["direction_hit"],
                         "Market went up %": T[k]["base_rate_up"], "Right when 'up' %": T[k]["hit_when_up"], "Right when 'down' %": T[k]["hit_when_down"],
                         "80% error range": f"{T[k]['err_q10']:+.2f}% to {T[k]['err_q90']:+.2f}%"} for r, k in rows])
    st.markdown("#### Out-of-sample track record, 2019-2026")
    st.dataframe(tab.round(2), hide_index=True, width="stretch")
    st.markdown(f"""
#### How it works
- **Data:** daily closes of the Nifty 50 and Gold BeES from Yahoo Finance. During NSE hours the latest row is today's live price, so forecasts update through the day.
- **Models:** two-layer LSTM networks, each averaging five trained copies, reading the last {lm.META['models']['nifty5']['LB']} days (Nifty 5-day model) or 20 days (others) of returns.
- **Testing:** every number in the table comes from walk-forward testing: each year's forecasts were made by models trained only on earlier years.
- **What the study found:** gold carries a real but modest signal for the Nifty over 5-20 days (it beat 20 of 20 placebo tests), mainly as a risk-off warning after
  sharp gold rallies. One-day forecasts, gold forecasts and the gold-vs-Nifty comparison were no better than assuming no change. No model beats the market reliably.
- **Explanations:** exact two-group Shapley values and day-by-day occlusion on the same networks. **Risk:** GJR-GARCH(1,1) with Student-t errors and a two-state Markov-switching model.
- **Not investment advice.** Use it to explore the research, not to trade.
""")
