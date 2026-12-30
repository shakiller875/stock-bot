"""Daily alert: up to 30 S&P 500 stocks 0-3% above their 50, 150 or 200 day average.
Sends to Telegram, or prints if TELEGRAM_TOKEN / TELEGRAM_CHAT_ID are not set.
"""
import io
import os

import pandas as pd
import requests

MAX_STOCKS = 30
MAX_ABOVE = 0.03  # how far above an average a stock may be (0.03 = 3%)
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def sp500_tickers():
    r = requests.get(WIKI, headers={"User-Agent": "stock-alert/1.0"}, timeout=30)
    r.raise_for_status()
    table = pd.read_html(io.StringIO(r.text))[0]
    return [s.replace(".", "-") for s in table["Symbol"]]


def screen(closes):
    """closes: {ticker: Series of daily closes}. Returns (date, total matches, top rows)."""
    last_date = max(c.index[-1] for c in closes.values())
    rows = []
    for ticker, c in closes.items():
        if len(c) < 200 or c.index[-1] != last_date:
            continue
        price = c.iloc[-1]
        dists = {n: price / c.tail(n).mean() - 1 for n in (50, 150, 200)}
        near = {n: d for n, d in dists.items() if 0 <= d <= MAX_ABOVE}
        if near:
            n = min(near, key=near.get)  # the closest qualifying average
            rows.append((near[n], ticker, price, n))
    rows.sort()  # closest to an average first
    return last_date, len(rows), rows[:MAX_STOCKS]


def build_message(closes):
    last_date, total, rows = screen(closes)
    lines = [
        f"מניות עד {MAX_ABOVE:.0%} מעל ממוצע 50/150/200, סגירת {last_date:%d/%m/%Y}",
        f"עברו את הסינון: {total}. מוצגות {len(rows)}, הקרובות ביותר לממוצע:",
        "",
    ]
    lines += [f"{t}: {p:.2f}$ (+{d:.1%} מממוצע {n})" for d, t, p, n in rows]
    lines.append("\nסינון טכני אוטומטי, לא ייעוץ השקעות.")
    return "\n".join(lines)


def download():
    import yfinance as yf

    tickers = sp500_tickers()
    data = yf.download(tickers, period="2y", auto_adjust=True, progress=False)["Close"]
    closes = {t: data[t].dropna() for t in data.columns}
    closes = {t: c for t, c in closes.items() if len(c)}
    if len(closes) < 0.9 * len(tickers):
        raise RuntimeError(f"Only {len(closes)} of {len(tickers)} stocks downloaded")
    return closes


def send(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        print(text)
        return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=30)
    if not r.ok:  # do not print the URL, it contains the token
        raise RuntimeError(f"Telegram error {r.status_code}: {r.text}")


if __name__ == "__main__":
    send(build_message(download()))
