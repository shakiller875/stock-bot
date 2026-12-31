"""Daily S&P 500 chart screener with Telegram alerts.

python stock_alert.py            -> daily alert (+ saves history.csv)
python stock_alert.py backtest   -> test the same rules on about 5 years
"""
import datetime as dt
import io
import os
import sys
from zoneinfo import ZoneInfo

import pandas as pd
import requests

PER_AVERAGE = 10   # stocks shown for each moving average
EXCLUDE = {"PTC"}  # agreed to be acquired, price barely moves
MAX_ABOVE = 0.03   # up to 3% above the 50 / 150 / 200 day average
STOP_ATR = 1.5     # stop = price - 1.5 * ATR
TARGET_ATR = 3.0   # target = price + 3 * ATR
HOLD_DAYS = 10     # backtest: maximum holding period (trading days)
COST = 0.002       # backtest: round trip fees and slippage
TOP_PER_DAY = 5    # backtest: how many of the top ranked are bought each day
EARNINGS_DAYS = 14
HISTORY = "history.csv"
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


# ---------- data ----------
def sp500_tickers():
    r = requests.get(WIKI, headers={"User-Agent": "stock-alert/1.0"}, timeout=30)
    r.raise_for_status()
    return [s.replace(".", "-") for s in pd.read_html(io.StringIO(r.text))[0]["Symbol"]]


def drop_open_day(df, now=None):
    """Remove today's bar while the US market has not closed yet."""
    now = now or dt.datetime.now(ZoneInfo("America/New_York"))
    if len(df) and df.index[-1].date() == now.date() and now.hour < 17:
        return df.iloc[:-1]
    return df


def download(period):
    import yfinance as yf

    tickers = sp500_tickers()
    raw = yf.download(tickers + ["SPY"], period=period, auto_adjust=True,
                      group_by="ticker", progress=False)
    frames = {}
    for t in tickers + ["SPY"]:
        if t in raw.columns.get_level_values(0):
            df = drop_open_day(raw[t].dropna())
            if len(df):
                frames[t] = df
    if "SPY" not in frames or len(frames) < 0.9 * len(tickers):
        raise RuntimeError(f"Only {len(frames)} of {len(tickers)} stocks downloaded")
    return frames.pop("SPY"), frames


# ---------- rules (used by both the alert and the backtest) ----------
def indicators(df):
    c, v = df["Close"], df["Volume"]
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 * gain / (gain + loss)
    prev = c.shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    dists = pd.DataFrame({50: c / s50 - 1, 150: c / s150 - 1, 200: c / s200 - 1})
    near = dists.where((dists >= 0) & (dists <= MAX_ABOVE))
    out = df[["Open", "High", "Low", "Close"]].copy()
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["dist"] = near.min(axis=1)  # empty = not close to any average
    out["avg"] = near.fillna(9).idxmin(axis=1)
    out["rsi"] = rsi
    for n in (50, 150, 200):
        out[f"d{n}"] = near[n]
    checks = [
        (20, (c > s50) & (c > s150) & (c > s200), "מעל 3 הממוצעים"),
        (20, (s50 > s150) & (s150 > s200), "ממוצעים בסדר עולה"),
        (15, s200 > c.shift(20).rolling(200).mean(), "ממוצע 200 עולה"),
        (15, out["dist"] <= 0.015, "צמודה לממוצע"),
        (10, rsi.between(45, 65), "RSI טוב"),
        (10, c > c.shift(5), "עלתה בשבוע"),
        (10, v > v.shift().rolling(20).mean(), "נפח גבוה"),
    ]
    out["score"] = sum(points * ok.astype(int) for points, ok, _ in checks)
    for _, ok, name in checks:
        out[name] = ok
    out.loc[s200.isna(), "dist"] = float("nan")
    return out


REASONS = ["מעל 3 הממוצעים", "ממוצעים בסדר עולה", "ממוצע 200 עולה",
           "צמודה לממוצע", "RSI טוב", "עלתה בשבוע", "נפח גבוה"]


def label(score):
    return "🟢 חזק" if score >= 75 else "🟡 בינוני" if score >= 55 else "🔴 חלש"


def market_ok(spy):
    return spy["Close"] > spy["Close"].rolling(200).mean()


# ---------- daily alert ----------
def earnings_note(ticker, today):
    try:
        import yfinance as yf

        dates = yf.Ticker(ticker).calendar.get("Earnings Date") or []
        coming = sorted(d for d in dates if d >= today)
        if not coming:
            return "❔ מועד דוח לא ידוע"
        if (coming[0] - today).days <= EARNINGS_DAYS:
            return f"⚠️ דוח ב-{coming[0]:%d/%m}"
        return ""
    except Exception as e:  # missing data must not stop the alert
        print(f"{ticker}: no earnings date ({type(e).__name__})")
        return "❔ מועד דוח לא ידוע"


def pick(frames):
    """Rank the stocks that passed the filter on the latest trading day."""
    last_date = max(f.index[-1] for f in frames.values())
    rows = []
    for t, df in frames.items():
        if t in EXCLUDE or df.index[-1] != last_date or len(df) < 200:
            continue
        r = indicators(df).iloc[-1]
        if pd.notna(r["dist"]):
            rows.append((t, r))
    rows.sort(key=lambda x: (-x[1]["score"], x[1]["dist"]))
    # 200 and 150 choose first (fewer candidates); no stock appears twice
    groups, used = {}, set()
    for n in (200, 150, 50):
        near = [(t, r) for t, r in rows if t not in used and pd.notna(r[f"d{n}"])]
        near.sort(key=lambda x: (-x[1]["score"], x[1][f"d{n}"]))
        groups[n] = near[:PER_AVERAGE]
        used.update(t for t, _ in groups[n])
    return last_date, len(rows), groups


def tracking_summary(history, frames):
    """What happened to past alerts after 5 and 10 trading days."""
    lines = []
    for days in (5, 10):
        results = []
        for h in history.itertuples():
            df = frames.get(h.ticker)
            if df is None:
                continue
            day = pd.Timestamp(h.date)
            if day not in df.index:
                continue
            i = df.index.get_loc(day)
            if i + days < len(df):
                results.append((df["Close"].iloc[i + days] / df["Close"].iloc[i] - 1, h.score))
        if results:
            r = pd.DataFrame(results, columns=["ret", "score"])
            text = f"אחרי {days} ימים: {len(r)} התראות, ממוצע {r.ret.mean():+.1%}, עלו {(r.ret > 0).mean():.0%}"
            for name, group in (("ציון 75+", r[r.score >= 75]), ("מתחת ל-75", r[r.score < 75])):
                if len(group):
                    text += f" | {name}: {group.ret.mean():+.1%}"
            lines.append(text)
    return lines


def load_history():
    if os.path.exists(HISTORY):
        return pd.read_csv(HISTORY)
    return pd.DataFrame(columns=["date", "ticker", "price", "score", "stop", "target"])


def build_alert(spy, frames, history, earnings=earnings_note):
    last_date, total, groups = pick(frames)
    today = dt.date.today()
    lines = [f"סגירת {last_date:%d/%m/%Y}. עברו את הסינון: {total}, מוצגות {sum(map(len, groups.values()))}."]
    if market_ok(spy).iloc[-1]:
        lines.append("✅ השוק: S&P 500 מעל ממוצע 200")
    else:
        lines.append("⛔ אזהרה: S&P 500 מתחת לממוצע 200. עדיף לא להיכנס או לצמצם.")
    new = []
    for n in (50, 150, 200):
        rows = groups[n]
        lines.append(f"\n━━ ממוצע {n}: {len(rows)} מניות ━━")
        for i, (t, r) in enumerate(rows, 1):
            price = r["Close"]
            stop, target = price - STOP_ATR * r["atr"], price + TARGET_ATR * r["atr"]
            reasons = ", ".join(name for name in REASONS if r[name])
            lines.append(
                f"\n{i}. {t} {price:.2f}$ | ציון {r['score']}% {label(r['score'])} {earnings(t, today)}\n"
                f"סטופ {stop:.2f}$ | יעד {target:.2f}$\n"
                f"+{r[f'd{n}']:.1%} מממוצע {n} | {reasons}"
            )
            new.append((f"{last_date:%Y-%m-%d}", t, round(price, 2), int(r["score"]), round(stop, 2), round(target, 2)))
    summary = tracking_summary(history, frames)
    lines.append("\n📊 מעקב אחרי התראות קודמות:\n" + ("\n".join(summary) or "עוד אין מספיק ימים."))
    lines.append("\nהציון אינו סיכוי לרווח. לא ייעוץ השקעות.")
    new = pd.DataFrame(new, columns=history.columns)
    merged = new if history.empty else pd.concat([history, new])
    return "\n".join(lines), merged.drop_duplicates(["date", "ticker"])


# ---------- backtest ----------
def simulate(df, i, spy, hold=HOLD_DAYS, levels=True):
    """Buy at the open after day i. Returns (exit index, return, SPY return) or None."""
    if i + hold >= len(df):
        return None
    o, h, low, c = (df[k].values for k in ("Open", "High", "Low", "Close"))
    entry = o[i + 1]
    stop = c[i] - STOP_ATR * df["atr"].values[i] if levels else 0
    target = c[i] + TARGET_ATR * df["atr"].values[i] if levels else float("inf")
    if entry <= stop or entry >= target:  # gapped past the levels: no trade
        return None
    for j in range(i + 1, i + 1 + hold):
        if low[j] <= stop:  # pessimistic: stop is checked first
            price = min(stop, o[j])
            break
        if h[j] >= target:
            price = max(target, o[j])
            break
    else:
        price = c[j]
    start, end = df.index[i + 1], df.index[j]
    spy_ret = spy["Close"].asof(end) / spy["Open"].asof(start) - 1
    return j, price / entry - 1 - COST, spy_ret


def run_group(data, candidates, spy, hold, levels):
    """Returns a DataFrame of trades: day, stock return, SPY return over the same days."""
    busy, trades = {}, []
    for day, group in candidates.groupby("day"):
        bought = 0
        for row in group.sort_values(["score", "dist"], ascending=[False, True]).itertuples():
            if bought == TOP_PER_DAY:
                break
            if busy.get(row.ticker, -1) >= row.i:  # already holding it
                continue
            result = simulate(data[row.ticker], row.i, spy, hold, levels)
            if result:
                busy[row.ticker] = result[0]
                trades.append((day,) + result[1:])
                bought += 1
    return pd.DataFrame(trades, columns=["day", "ret", "spy"])


def describe(t):
    if t.empty:
        return "אין עסקאות"
    return f"מניות {t.ret.mean():+.2%} | S&P {t.spy.mean():+.2%} | ברווח {(t.ret > 0).mean():.0%}"


def backtest(spy, frames):
    data, parts = {}, []
    for t, df in frames.items():
        if len(df) < 250:
            continue
        data[t] = indicators(df)
        c = data[t][["score", "dist"]].assign(i=range(len(df)), ticker=t, day=df.index)
        parts.append(c.dropna(subset=["dist"]))
    cand = pd.concat(parts, ignore_index=True)
    strong = cand[cand.score >= 75]
    lines = [f"בדיקת החזקה {cand.day.min():%m/%Y} עד {cand.day.max():%m/%Y}",
             f"ציון 75+, ממוצע לעסקה אחרי עלות {COST:.1%}"]
    for levels, title in ((True, "עם סטופ ויעד"), (False, "בלי סטופ ויעד")):
        for hold in (10, 20, 60):
            t = run_group(data, strong, spy, hold, levels)
            early, late = t[t.day < "2024-01-01"], t[t.day >= "2024-01-01"]
            lines.append(f"\n{title}, {hold} ימים:\nעד 2023: {describe(early)}\nמ-2024: {describe(late)}")
    lines.append("\nהתוצאה אופטימית: נבדקו רק מניות שנמצאות היום במדד.")
    return "\n".join(lines)


def send(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (token and chat):
        print(text)
        return
    parts = [""]
    for block in text.split("\n\n"):
        if len(parts[-1]) + len(block) > 3500:
            parts.append("")
        parts[-1] += block + "\n\n"
    for part in parts:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat, "text": part}, timeout=30)
        if not r.ok:  # do not print the URL, it contains the token
            raise RuntimeError(f"Telegram error {r.status_code}: {r.text}")


if __name__ == "__main__":
    if "backtest" in sys.argv:
        send(backtest(*download("7y")))
    else:
        message, history = build_alert(*download("2y"), load_history())
        send(message)
        history.to_csv(HISTORY, index=False)
