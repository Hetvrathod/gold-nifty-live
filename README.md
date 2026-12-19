# Gold-Nifty Live Forecast dashboard

A small web dashboard that runs on your own laptop. It downloads the latest Nifty 50 and Gold BeES prices from Yahoo Finance and applies the models from the IBR study *Predictive Analytics in Finance: Analyzing the Impact of Gold Rate Fluctuations on the Indian Equity Market Using Machine Learning Models*. While the NSE is open, the latest price is today's live price, so the forecasts update during the day.

## What it shows

**Six forecast cards**, each with its 80% range and its tested out-of-sample record (2019-2026):

| Card | Model | Tested record |
|---|---|---|
| Nifty 50, next 5 days | Tuned LSTM with gold, the study's best model | R² +3.2% vs no change; the only model that beat no-change |
| Nifty 50, next day | Core LSTM | no better than no change |
| Gold BeES, next 5 days / next day | LSTMs on gold and Nifty returns | no better than no change |
| Gold vs Nifty, next 5 days | LSTM on the Nifty-minus-gold return | picked the better asset 49% of the time: no edge |
| Gold-rally warning | Threshold effect from the study | on when gold's 20-day return is in its top fifth |

**Tabs**
- **Forecast charts:** the Nifty 50 and Gold BeES side by side, last 45 days, with the 5-day forecast path, its 80% band and the next-day forecast.
- **Why this forecast:** how much of a forecast comes from gold's history vs the Nifty's own (an exact Shapley split), and which past days moved it most.
- **What-if:** sliders for gold's and the Nifty's move over the next 1-5 days, and the model's forecast for the week after; a curve shows how the Nifty forecast responds to gold.
- **Market risk:** India VIX, a GJR-GARCH-t volatility forecast with 95% and 99% one-day Value-at-Risk, and the Markov-switching probability of a turbulent market.
- **Forecast diary:** saves each day's forecasts to `diary/forecast_diary.csv` and scores them once the real prices arrive: a live, growing track record. The first run also backfills the days since the models' training data ended (genuinely out of sample). Download it as CSV.
- **Prices, Recent signals, Track record and method.**

**This is a research tool, not investment advice.** The study found the gold signal real but modest; no model beats the market reliably.

## Run it on Windows (HP Victus)

1. **Python 3.10 or newer.** If you don't have it, install it from python.org and tick *Add Python to PATH* during setup.
2. **Unzip** this folder, for example to `Documents\Gold_Nifty_Live`.
3. **Install the libraries** (once). Open *Command Prompt* in the folder (type `cmd` in the Explorer address bar and press Enter), then run:
   ```
   python -m pip install -r requirements.txt
   ```
4. **Start the dashboard:** double-click `run_dashboard.bat`, or run `python -m streamlit run app.py`. It opens in your browser at http://localhost:8501. Close the black window to stop it.
5. Click **Refresh prices and forecasts** in the sidebar for new prices (they are cached for 5 minutes).

Without internet access, the dashboard falls back to the study's bundled data (to 23 Nov 2026) and says so at the top.

## Retrain the models (optional)

The models are already trained, on the study's data from January 2016 to 23 November 2026. To retrain them, for example on newer data appended to `data/history.csv`:
```
python -m pip install -r requirements-train.txt
python train_live.py
```
Training (including walk-forward tests of the gold and gold-vs-Nifty models) takes about 20-40 minutes on a laptop CPU. The dashboard itself needs no PyTorch: it runs the trained networks in NumPy.

If you already installed the libraries for the earlier version, run the install command again: this version adds `scipy`, `statsmodels` and `arch` for the risk tab.

On Streamlit Community Cloud the diary file is reset whenever the app restarts; on your laptop it keeps growing.

## Files

| File | Purpose |
|---|---|
| `app.py` | The dashboard (Streamlit) |
| `live_model.py` | Price download with offline fallback, NumPy LSTM inference, forecasts, explanations, scenarios, risk models, forecast diary |
| `train_live.py` | Trains and exports the three models; computes their walk-forward track records |
| `models/` | Trained weights (5 seeds per model), scaling, track records |
| `data/history.csv` | The study's dataset, 2016-2026 (offline fallback and training data) |
