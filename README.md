# U.S. Portfolio Monitoring System

A self-running, **rule-based** dashboard for monitoring U.S. stocks and ETFs.
Pulls **real** market data (yfinance), computes momentum / trend / risk signals,
issues deterministic Buy/Hold/Reduce/Exit decisions, manages a portfolio, and
saves recommendation history.

> **No AI dependency in production.** Claude was used only to write this code.
> The deployed system runs entirely on Python + Streamlit + yfinance and does
> **not** call any AI API or require any subscription to operate.

---

## Core principle: real data or nothing

The system **never invents** prices, valuations, signals, or recommendations.
If data is missing, stale, or invalid, it returns:

```
Data unavailable — recommendation blocked.
```

This is enforced structurally. The data layer returns either a verified value
(with source + timestamp) or an explicit block. Every engine checks that before
computing, so a missing data point can only ever become a **block**, never a guess.

---

## Features

- Live U.S. market data via **yfinance** (free, no key)
- Editable watchlist (indices, sector ETFs, any U.S. stock/ETF)
- Signals: 1M/3M/6M/12M returns, price vs SMA50/SMA200, relative strength vs
  SPY & QQQ, annualized volatility, max drawdown, volume anomaly
- Deterministic decisions: **ACCUMULATE / HOLD / WATCH / REDUCE / EXIT** (+ BLOCKED)
- Portfolio: upload/enter holdings, valuation, gain/loss, allocation %, rebalancing
- Risk: per-ticker risk score, concentration, portfolio volatility, stress tests
- Portfolio Health Score (1–100) + regime (Bullish/Neutral/Defensive/High Risk/Crisis)
- Recommendation history saved to a database
- CSV exports for signals, portfolio, rebalancing, and history
- SQLite locally, PostgreSQL automatically on Railway

---

## Folder structure

```
portfolio-system/
├── app.py                  # Streamlit dashboard (entry point)
├── requirements.txt
├── Procfile                # Railway/Heroku start command
├── railway.json            # Railway build + start config
├── README.md
├── .env.example
├── .streamlit/config.toml  # server settings for deployment behind a proxy
├── src/
│   ├── data_fetcher.py     # ONLY external-data boundary (yfinance) + provenance
│   ├── signal_engine.py    # pure rule-based signal math
│   ├── risk_engine.py      # per-ticker + portfolio risk, stress tests
│   ├── portfolio_engine.py # valuation, rebalancing, health score
│   ├── decision_engine.py  # deterministic decision rules + audit trail
│   ├── database.py         # SQLite/PostgreSQL persistence
│   └── utils.py            # data-validity contract + helpers
├── data/
│   ├── sample_watchlist.csv
│   └── sample_holdings.csv
└── exports/.gitkeep
```

---

## Local setup

```bash
# 1. clone your repo, then:
cd portfolio-system

# 2. create a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. run
streamlit run app.py
```

Open the URL Streamlit prints (default http://localhost:8501).
Locally it uses a SQLite file `portfolio.db` (auto-created).

---

## How to use

**Edit watchlist** — *Watchlist Signals* page → "Edit watchlist" expander. Add or
remove any U.S. ticker. The default seed covers SPY, QQQ, DIA, IWM and major
sector ETFs.

**Upload holdings** — *Portfolio Holdings* page → upload a CSV with columns:

```
ticker,quantity,avg_cost,target_weight
AAPL,50,150.00,20
```

(`target_weight` is optional but enables rebalancing suggestions.) You can also
add holdings one at a time in the UI. A sample file is in `data/sample_holdings.csv`.

---

## How signals are calculated

All from the real daily Close series:

| Signal | Definition |
|---|---|
| Returns | trailing 1M≈21, 3M≈63, 6M≈126, 12M≈252 sessions |
| SMA50 / SMA200 | simple moving averages; price-vs-MA as % above/below |
| Relative strength | excess 6M return vs SPY and vs QQQ (percentage points) |
| Volatility | stdev of daily returns × √252, as % |
| Max drawdown | largest peak-to-trough decline, as % |
| Volume anomaly | latest volume ÷ trailing 20-day average volume |
| Momentum score | 0–100 blend of available returns + relative strength |
| Trend score | 0–100 from trend status, nudged by distance above SMA50 |
| Risk score | 0–100 from volatility + drawdown (+ volume spikes) |

If a metric can't be computed (insufficient history, missing benchmark), it is
`None` — not zero, not a guess — and the decision engine treats that accordingly.

---

## How decisions are made (deterministic rules)

Evaluated in order; first match wins. Most protective rules first:

1. **EXIT** — price < SMA200 **and** relative strength vs SPY is negative
2. **REDUCE** — momentum weak **and** price < SMA50
3. **ACCUMULATE** — Strong Uptrend (price>SMA50>SMA200) **and** positive 3M/6M returns beating SPY
4. **HOLD** — constructive trend, but momentum not strong enough to add
5. **WATCH** — mixed/inconclusive signals
6. **BLOCKED** — any required input missing or stale

Each decision is presented in four sections: **verified data → calculated signals
→ interpretation → recommendation**, with source, data timestamp, price used, the
exact rule that fired, and the reason.

---

## Railway deployment

### 1. Create a GitHub repo
```bash
cd portfolio-system
git init
git add .
git commit -m "Initial commit: portfolio monitoring system"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

### 2. Connect to Railway
1. Go to railway.app → **New Project** → **Deploy from GitHub repo**.
2. Pick your repo. Railway detects Python (Nixpacks) and reads `railway.json`.
3. It installs `requirements.txt` and starts with the command in `Procfile` /
   `railway.json`, binding Streamlit to `$PORT` and `0.0.0.0`.

### 3. (Optional) Add PostgreSQL
1. In your project → **New** → **Database** → **PostgreSQL**.
2. Railway sets `DATABASE_URL` automatically. The app detects it and switches
   from SQLite to PostgreSQL with no code changes. (Railway's `postgres://`
   prefix is normalized to `postgresql://` for you.)

### 4. Environment variables
None are required. `DATABASE_URL` is the only one the core system reads, and
Railway provides it automatically if you add the PostgreSQL service.

### 5. Deploy
Railway builds and deploys on every push to `main`. Click the generated domain.

---

## Troubleshooting (Railway)

| Symptom | Cause | Fix |
|---|---|---|
| App builds but won't open / 502 | Streamlit bound to localhost | Already handled: start command uses `--server.address=0.0.0.0 --server.port=$PORT`. Don't remove these. |
| "Application failed to respond" | Wrong port | Railway injects `$PORT`; ensure you didn't hardcode 8501. |
| Build fails on `psycopg2` | Missing build tools | We use `psycopg2-binary` (prebuilt wheels) to avoid this. |
| `DATABASE_URL` errors with `postgres://` | SQLAlchemy needs `postgresql://` | Handled in `database.py` (auto-normalized). |
| CORS / XSRF errors in browser | Proxy in front of Streamlit | Handled via `.streamlit/config.toml` and start flags. |
| Data shows "BLOCKED" | yfinance rate-limited or bad symbol | Expected behavior — refresh later or check the ticker. The system blocks rather than guesses. |
| Slow first load | Live data fetch | Results cache for 10 minutes; subsequent loads are fast. |

---

## Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `DATABASE_URL` | No | Use PostgreSQL if set; otherwise SQLite. Railway sets it automatically. |
| `FINNHUB_API_KEY` | No | Phase 7 optional data source. |
| `FMP_API_KEY` | No | Phase 7 optional data source. |
| `ALPHAVANTAGE_API_KEY` | No | Phase 7 optional data source. |

---

## Future improvements (optional, non-breaking)

These plug into the existing `DataResult` interface in `data_fetcher.py` without
changing any engine:

- Additional data sources: Finnhub, Financial Modeling Prep, Alpha Vantage
  (used as fallbacks/cross-checks behind the same provenance contract)
- Email / Telegram alerts on decision changes
- Scheduled daily refresh (Railway cron)
- Authentication + user accounts + admin dashboard
- Sector exposure and correlation-based risk once a fundamentals source is added

---

## Disclaimer

This is a monitoring and analysis tool, not investment advice. All decisions are
mechanical outputs of the documented rules applied to public market data. Verify
independently before acting.

---

## Telegram alerts + daily auto-refresh (optional)

The system can ping you on Telegram when a decision **changes** (e.g. a holding
goes `HOLD → EXIT`). This is optional and fully self-contained — no AI involved.

### One-time setup
1. In Telegram, message **@BotFather** → `/newbot` → copy the **bot token**.
2. Send your new bot any message (so it can reply to you).
3. Open `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and copy
   the `"chat":{"id": ...}` number — that's your **chat ID**.
4. Set two variables — locally in `.env`, or on Railway under the service's
   **Variables** tab:
   ```
   TELEGRAM_BOT_TOKEN=123456:ABC...
   TELEGRAM_CHAT_ID=987654321
   ```

If these are blank, alerts are silently disabled and everything else still works.

### Three ways to trigger it
- **Manual button** — *Risk Dashboard* page → "Run alerts now".
- **Locally / on demand** — `python scheduler.py` (runs one full pass, alerts on changes).
- **Railway cron (automatic daily)**:
  1. In your Railway project → **New** → **Cron Service** (or a second service
     pointing at the same repo).
  2. Set its **start command** to: `python scheduler.py`
  3. Set the **schedule** (cron syntax), e.g. `0 21 * * 1-5` = 21:00 UTC on
     weekdays (after the U.S. close).
  4. Give it the same `DATABASE_URL` + Telegram variables so it shares the
     watchlist and remembers what it already alerted on.

Only meaningful changes are sent — you won't get the same message every day.
