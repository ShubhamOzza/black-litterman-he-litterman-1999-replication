"""Download and cache the backtest data: seven country ETFs (Yahoo), the 3-month T-bill (FRED) and World Bank
market capitalisations (used only as a check on the drifted cap weights)."""
from __future__ import annotations

import io

import pandas as pd
import requests

from .config import load_config, path

ISO = {"AUS": "AUL", "CAN": "CAN", "FRA": "FRA", "DEU": "GER", "JPN": "JAP", "GBR": "UKG", "USA": "USA"}


def _end(cfg: dict) -> pd.Timestamp:
    return pd.Period(cfg["data"]["last_month"], "M").end_time.normalize()


def etf_prices(cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Month-end adjusted close (total return) and close (price only), one column per country."""
    cfg = cfg or load_config()
    f = path("data/country_etfs_monthly.csv")
    tickers = cfg["data"]["tickers"]
    need = _end(cfg)
    if f.exists() and not cfg["data"]["refresh"]:
        monthly = pd.read_csv(f, index_col=0, header=[0, 1], parse_dates=True)
        if monthly.index.max() < need:
            monthly = None
    else:
        monthly = None
    if monthly is None:
        import yfinance as yf
        raw = yf.download(list(tickers.values()), start=cfg["data"]["download_start"],
                          end=(need + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), auto_adjust=False, progress=False)
        monthly = raw[["Adj Close", "Close"]].resample("ME").last()
        monthly.to_csv(f)
    to_country = {v: k for k, v in tickers.items()}
    order = list(tickers)
    total = monthly["Adj Close"].rename(columns=to_country)[order].loc[:need]
    price = monthly["Close"].rename(columns=to_country)[order].loc[:need]
    return total, price


def tbill(cfg: dict | None = None) -> pd.Series:
    """FRED TB3MS in percent a year, indexed at month end."""
    cfg = cfg or load_config()
    f = path("data/tb3ms.csv")
    sid = cfg["data"]["risk_free"]["id"]
    if not f.exists() or cfg["data"]["refresh"] or pd.read_csv(f, index_col=0, parse_dates=True).index.max() < \
            pd.Period(cfg["data"]["last_month"], "M").start_time:
        txt = requests.get(cfg["data"]["fred_url"] + sid, timeout=60).text
        pd.read_csv(io.StringIO(txt), index_col=0, parse_dates=True).to_csv(f)
    s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    s.index = s.index + pd.offsets.MonthEnd(0)
    return s.astype(float)


def world_bank(cfg: dict | None = None) -> pd.DataFrame:
    """Stock-market capitalisation in current dollars by country and year (CM.MKT.LCAP.CD)."""
    cfg = cfg or load_config()
    f = path("data/worldbank_market_cap.csv")
    wb = cfg["data"]["world_bank"]
    if not f.exists() or cfg["data"]["refresh"]:
        url = "https://api.worldbank.org/v2/country/" + ";".join(ISO) + "/indicator/" + wb["indicator"]
        js = requests.get(url, params={"format": "json", "per_page": 500, "date": wb["years"]}, timeout=60).json()
        rows = [(ISO[r["countryiso3code"]], int(r["date"]), r["value"]) for r in js[1]]
        (pd.DataFrame(rows, columns=["country", "year", "usd"]).pivot(index="year", columns="country", values="usd")
         [list(ISO.values())].to_csv(f))
    return pd.read_csv(f, index_col=0)
