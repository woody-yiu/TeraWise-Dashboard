"""3B monthly revenue deadline and same-period MOPS fallback."""

import csv
import io
import math
from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import requests


TAIPEI = ZoneInfo("Asia/Taipei")
DEADLINE_TIME = time(17, 35)
MOPS_CSV = "https://mopsov.twse.com.tw/nas/t21/{market}/t21sc03_{year}_{month}.csv"
MOPS_FIELDS = {"資料年月", "公司代號", "營業收入-去年同月增減(%)"}


def is_revenue_deadline(date, next_trading_day):
    """Use the general tenth-day cutoff, rolled to an open TWSE session."""
    date = pd.Timestamp(date).normalize()
    if date.day < 10:
        return False
    return date == next_trading_day(date.replace(day=9))


def scheduled_slot_allowed(date, now, deadline, deadline_slot=False):
    if deadline:
        return deadline_slot and now.date() == pd.Timestamp(date).date() and now.time() >= DEADLINE_TIME
    return not deadline_slot


def _read_mops_csv(content, period):
    rows = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if not MOPS_FIELDS.issubset(rows.fieldnames or []):
        raise ValueError("MOPS revenue fields unavailable")
    yoy = {}
    conflicts = set()
    for row in rows:
        if (row["資料年月"] or "").strip() != period:
            continue
        stock_id = (row["公司代號"] or "").strip().upper()
        try:
            value = float((row["營業收入-去年同月增減(%)"] or "").replace(",", "").strip())
        except ValueError:
            continue
        if not stock_id or not math.isfinite(value):
            continue
        if stock_id in yoy and yoy[stock_id] != value:
            conflicts.add(stock_id)
        yoy[stock_id] = value
    return {stock_id: value for stock_id, value in yoy.items() if stock_id not in conflicts}


def supplement_revenue(finlab_row, signal_date, candidates, fetch=None):
    """Fill missing candidate values from the official prior-month reports."""
    month = pd.Timestamp(signal_date).to_period("M") - 1
    year = month.year - 1911
    period = f"{year}/{month.month:02d}"
    row = finlab_row.reindex(candidates).copy()
    missing = row.index[row.isna()]
    official = {}
    unavailable = []
    if len(missing):
        fetch = fetch or requests.get
        for market in ("sii", "otc"):
            url = MOPS_CSV.format(market=market, year=year, month=month.month)
            try:
                response = fetch(url, timeout=(5, 15))
                response.raise_for_status()
                values = _read_mops_csv(response.content, period)
                if not values:
                    raise ValueError(f"no records for {period}")
                official[market] = values
            except (requests.RequestException, ValueError, csv.Error) as exc:
                unavailable.append(market)
                print(f"MOPS 月營收無法取得 {market} {period}: {type(exc).__name__}: {exc}")
    filled = {}
    for stock_id in missing:
        values = {market[stock_id] for market in official.values() if stock_id in market}
        if len(values) == 1:
            filled[stock_id] = values.pop()
            row.at[stock_id] = filled[stock_id]
    audit = {
        "period": str(month),
        "checked_at": datetime.now(TAIPEI).isoformat(timespec="seconds"),
        "official_yoy": filled,
        "missing": row.index[row.isna()].tolist(),
        "unavailable_markets": unavailable,
    }
    return row, audit
