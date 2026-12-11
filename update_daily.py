
import os
import json
import subprocess
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import warnings
import hashlib
import math
import re
from pathlib import Path
import importlib.metadata as package_metadata
from finlab import login, data
import firebase_admin
from firebase_admin import credentials
from firebase_admin import firestore
import requests
from new_noble_notification import build_plan, format_plan, load_positions, sync_positions
from revenue_deadline import DEADLINE_TIME, TAIPEI, is_revenue_deadline, scheduled_slot_allowed, supplement_revenue

# Explicit strategy semantics and a shared, public-only cache state.
SIGNAL_RULES_VERSION = "strategy03b_liq20_20261211_v2"
LIQUIDITY_20D_START = pd.Timestamp("2026-12-11")
LIQUIDITY_DAYS = 20
SIGNAL_SYNC_START_DATE = pd.Timestamp("2026-11-11")
WEBSITE_STATE_FILE = Path(__file__).with_name("website_update_state.json")
TWSE_TAIEX_HISTORY_URL = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST"


def _read_website_state():
    try:
        with WEBSITE_STATE_FILE.open(encoding="utf-8") as handle:
            value = json.load(handle)
        return value if value.get("schema_version") == 1 else {}
    except (OSError, ValueError, AttributeError):
        return {}


def _write_json_atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes((json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _signal_cache_hash(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _signal_input_fingerprint(end_date):
    digest = hashlib.sha256()
    settings = {
        "rules_version": SIGNAL_RULES_VERSION, "frozen_before": LIQUIDITY_20D_START.strftime("%Y-%m-%d"),
        "pandas": pd.__version__,
        "numpy": np.__version__, "finlab": package_metadata.version("finlab"),
        "weights": weights, "n_days": N_DAYS, "min_liq_pct": MIN_LIQ_PCT, "liquidity_days": LIQUIDITY_DAYS,
        "min_turnover": MIN_TURNOVER_TWD, "top_groups": TOP_GROUPS,
        "top_stocks": TOP_STOCKS, "ma_period": 120, "ma_min_periods": 90,
        "common_cols": common_cols.tolist(), "all_themes": list(all_themes),
    }
    digest.update(json.dumps(settings, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(
        theme_raw[["key_date", "stock_id", "category"]], index=True).values.tobytes())
    for frame in (ret, turnover, liquidity_turnover, inst_buy_yday,
                  inst_concentration, rev_yoy, ma200):
        digest.update(pd.util.hash_pandas_object(
            frame.loc[:pd.Timestamp(end_date)], index=True).values.tobytes())
    return digest.hexdigest()


def _market_filter_pass(value, average):
    try:
        value, average = float(value), float(average)
        return all(math.isfinite(x) and x > 0 for x in (value, average)) and value >= average
    except (TypeError, ValueError):
        return False


def _twse_month_closes(month, target_date):
    response = requests.get(TWSE_TAIEX_HISTORY_URL,
                            params={"date": month.strftime("%Y%m%d"), "response": "json"},
                            headers={"User-Agent": "TeraWise-Dashboard/1.0"},
                            timeout=(5, 15))
    response.raise_for_status()
    payload = response.json()
    fields = [str(value).strip() for value in payload.get("fields", [])]
    if payload.get("stat") != "OK" or "日期" not in fields or "收盤指數" not in fields:
        raise ValueError("TWSE TAIEX closing report is not available")
    date_column, price_column = fields.index("日期"), fields.index("收盤指數")
    closes = {}
    for row in payload.get("data", []):
        parts = re.fullmatch(r"(\d{2,4})/(\d{1,2})/(\d{1,2})", str(row[date_column]).strip())
        if not parts:
            raise ValueError("Invalid TWSE trading date")
        year, month_number, day = map(int, parts.groups())
        date = pd.Timestamp(year=year + 1911 if year < 1911 else year,
                            month=month_number, day=day)
        if date.to_period("M") != month.to_period("M") or date > target_date:
            continue
        value = float(str(row[price_column]).replace(",", ""))
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid TWSE TAIEX closing value")
        if date in closes and closes[date] != value:
            raise ValueError("Conflicting TWSE closing values")
        closes[date] = value
    return pd.Series(closes, dtype=float).sort_index()


def complete_market_benchmark(frame, target_date, trading_calendar, fetch_month=None, now=None):
    """Append verified TWSE TAIEX price-index closes; never fill a missing trading day."""
    target_date = pd.Timestamp(target_date).normalize()
    clean = frame.copy()
    clean.index = pd.DatetimeIndex(pd.to_datetime(clean.index)).normalize()
    clean = clean[~clean.index.duplicated(keep="first")].sort_index()
    clean.iloc[:, 0] = pd.to_numeric(clean.iloc[:, 0], errors="coerce")
    series = clean.iloc[:, 0].astype(float)
    series = series.where(np.isfinite(series) & (series > 0))
    valid = series.dropna().loc[:target_date]
    report = {"verified": False, "source": "FinLab", "signal_date": target_date.strftime("%Y-%m-%d"),
              "data_date": valid.index[-1].strftime("%Y-%m-%d") if len(valid) else None,
              "period": 200, "close": None, "ma200": None, "overlap_verified": 0,
              "checked_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")}
    try:
        calendar = pd.DatetimeIndex(trading_calendar).normalize().sort_values().unique()
        expected = calendar[calendar <= target_date][-200:]
        if len(expected) != 200 or target_date not in expected:
            raise ValueError("Trading calendar has fewer than 200 observations or lacks signal date")
        missing = expected.difference(valid.index)
        if len(missing):
            if len(valid) < 199:
                raise ValueError("FinLab history has fewer than 199 valid observations")
            now = now or datetime.now(timezone(timedelta(hours=8)))
            if target_date.date() == now.date() and now.hour < 14:
                raise ValueError("Official closing verification is not available before 14:00 Taipei")
            start = min(missing[0], valid.index[-1]).to_period("M")
            months = pd.period_range(start, target_date.to_period("M"), freq="M")
            if len(months) > 12:
                raise ValueError("Benchmark gap exceeds the 12-month fallback limit")
            fetch_month = fetch_month or _twse_month_closes
            pieces = [fetch_month(month.to_timestamp(), target_date) for month in months]
            official = pd.concat(pieces).sort_index()
            official = official[~official.index.duplicated(keep="first")]
            official = official.loc[:target_date]
            if official.empty or not np.isfinite(official).all() or not (official > 0).all():
                raise ValueError("TWSE closing observations are empty or invalid")
            overlap = valid.index.intersection(official.index)
            if not len(overlap) or not np.allclose(valid.loc[overlap], official.loc[overlap], atol=0.02, rtol=0):
                raise ValueError("TWSE and FinLab overlapping closes disagree")
            if not missing.isin(official.index).all():
                raise ValueError("TWSE report does not cover all missing trading dates")
            series = series.reindex(series.index.union(missing))
            series.loc[missing] = official.loc[missing]
            series = series.sort_index()
            report.update(source="TWSE官方備援＋FinLab歷史", source_url=TWSE_TAIEX_HISTORY_URL,
                          overlap_verified=len(overlap))
        actual = series.loc[:target_date].dropna().tail(200)
        if not actual.index.equals(expected):
            raise ValueError("Benchmark 200-day window does not match the trading calendar")
        value, average = float(actual.iloc[-1]), float(actual.mean())
        if not (math.isfinite(value) and value > 0 and math.isfinite(average) and average > 0):
            raise ValueError("Benchmark close or 200MA is invalid")
        result = series.to_frame(name=clean.columns[0])
        report.update(verified=True, data_date=target_date.strftime("%Y-%m-%d"),
                      close=value, ma200=average)
        print("BENCHMARK_VERIFIED", json.dumps(report, ensure_ascii=False))
        return result, report
    except Exception as error:
        report["reason"] = f"{type(error).__name__}: {error}"
        print("BENCHMARK_UNVERIFIED", json.dumps(report, ensure_ascii=False))
        return clean, report


warnings.filterwarnings('ignore')

# 1. Login
token = os.environ.get("FINLAB_TOKEN", "97Y21Yf07Tokqp6rnUxsQKHbc4j+HosTsqE5DNh2oWLA9n+pxaCibJSKUK190ocZ#vip_m")

# 2. Parameters
DASHBOARD_VALIDATE_ONLY = os.environ.get("DASHBOARD_VALIDATE_ONLY") == "1"
SUPPRESS_NOTIFICATIONS = DASHBOARD_VALIDATE_ONLY or os.environ.get("SUPPRESS_NOTIFICATIONS") == "1"
TEST_MODE = DASHBOARD_VALIDATE_ONLY # 設為 True 時，僅在本地運算並產出 index_offline.html，不會發送通知或上傳雲端
VALIDATE_NOTIFICATION_ONLY = os.environ.get("VALIDATE_NOTIFICATION_ONLY") == "1"
if VALIDATE_NOTIFICATION_ONLY:
    TEST_MODE = True
FORCE_RECALCULATE = False # 設為 True 時，將忽略快取，重新計算所有歷史訊號（更改策略參數時請設為 True）
N_DAYS = 5
MIN_LIQ_PCT = 0.6
TOP_GROUPS = 20           
TOP_STOCKS = 50           
PORTFOLIO_SIZE = 15

# 2026-08-07 起改為每月 10-15 日之間的交易日分批進場；此前交易邏輯維持不變。
STAGGERED_ENTRY_START_DATE = pd.Timestamp('2026-08-07')
TWSE_HOLIDAY_API = 'https://www.twse.com.tw/holidaySchedule/holidaySchedule'
TWSE_HOLIDAY_FALLBACK = {
    2026: {
        '2026-01-01',
        '2026-02-12', '2026-02-13', '2026-02-16', '2026-02-17',
        '2026-02-18', '2026-02-19', '2026-02-20', '2026-02-27',
        '2026-04-03', '2026-04-06', '2026-05-01', '2026-06-19',
        '2026-09-25', '2026-09-28', '2026-10-09', '2026-10-26',
        '2026-12-25',
    }
}
_twse_holiday_cache = {}
NOTIFY_DATE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '.last_notify_date'
)


def read_last_notify_date():
    """讀取可跨 GitHub Actions 執行保留的 Telegram 通知日期。"""
    try:
        if not os.path.exists(NOTIFY_DATE_FILE):
            return None
        with open(NOTIFY_DATE_FILE, 'r', encoding='utf-8') as notify_file:
            return notify_file.read().strip() or None
    except Exception as notify_file_error:
        print(f"⚠️ 無法讀取本地通知記錄: {notify_file_error}")
        return None


def write_last_notify_date(date_str):
    """以原子替換方式更新通知日期，避免留下只寫一半的鎖檔。"""
    temp_path = f"{NOTIFY_DATE_FILE}.tmp"
    try:
        with open(temp_path, 'w', encoding='utf-8') as notify_file:
            notify_file.write(date_str or '')
        os.replace(temp_path, NOTIFY_DATE_FILE)
        return True
    except Exception as notify_file_error:
        print(f"⚠️ 無法寫入本地通知記錄: {notify_file_error}")
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
        return False


def get_twse_holidays(year):
    """讀取證交所年度休市日；官方 API 失敗時使用內建備援。"""
    year = int(year)
    if year in _twse_holiday_cache:
        return _twse_holiday_cache[year]

    holidays = {
        pd.Timestamp(date_str).normalize()
        for date_str in TWSE_HOLIDAY_FALLBACK.get(year, set())
    }
    try:
        response = requests.get(
            TWSE_HOLIDAY_API,
            params={'response': 'json', 'queryYear': year},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get('stat') != 'ok':
            raise ValueError(f"TWSE API stat={payload.get('stat')}")

        official_holidays = set()
        for row in payload.get('data', []):
            if len(row) < 2:
                continue
            date = pd.Timestamp(row[0]).normalize()
            name = str(row[1])
            # 「開始交易日」與「最後交易日」是說明性公告，當天仍有交易。
            if '開始交易日' in name or '最後交易日' in name:
                continue
            if date.weekday() < 5:
                official_holidays.add(date)

        if official_holidays:
            holidays = official_holidays
        print(f"已載入證交所 {year} 年休市日，共 {len(holidays)} 日。")
    except Exception as holiday_error:
        fallback_note = '使用內建備援' if holidays else '退回週一至週五估算'
        print(f"無法載入證交所 {year} 年休市日，{fallback_note}: {holiday_error}")

    _twse_holiday_cache[year] = holidays
    return holidays


def estimated_twse_trading_days(start_date, end_date):
    """以平日為基礎，排除證交所已公告休市日。"""
    dates = pd.bdate_range(start_date, end_date)
    holidays = set()
    for year in range(pd.Timestamp(start_date).year, pd.Timestamp(end_date).year + 1):
        holidays.update(get_twse_holidays(year))
    return pd.DatetimeIndex([date for date in dates if date.normalize() not in holidays])


def next_estimated_twse_trading_day(date):
    """取得指定日期後第一個非週末、非已公告休市的日期。"""
    candidate = pd.Timestamp(date).normalize() + timedelta(days=1)
    while candidate.weekday() >= 5 or candidate in get_twse_holidays(candidate.year):
        candidate += timedelta(days=1)
    return candidate


schedule_now = datetime.now(TAIPEI)
schedule_date = pd.Timestamp(schedule_now.date())
revenue_deadline = is_revenue_deadline(schedule_date, next_estimated_twse_trading_day)
deadline_slot = os.environ.get("REVENUE_DEADLINE_SLOT") == "1"
if os.environ.get("REVENUE_SCHEDULE_CHECK") == "1":
    should_run = scheduled_slot_allowed(schedule_date, schedule_now, revenue_deadline, deadline_slot)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"run_update={str(should_run).lower()}\n")
    print(f"REVENUE_SCHEDULE_CHECK {schedule_now.isoformat()} deadline={revenue_deadline} run={should_run}")
    raise SystemExit(0)

if revenue_deadline and schedule_now.time() < DEADLINE_TIME:
    SUPPRESS_NOTIFICATIONS = True


def build_window_buy_quota(trading_dates, portfolio_size=PORTFOLIO_SIZE):
    """將每月 10-15 日間的實際交易日平均分配建倉檔數。"""
    dates = pd.DatetimeIndex(trading_dates).normalize().sort_values().unique()
    quotas = {}
    date_series = pd.Series(dates, index=dates)

    for (_, _), month_dates in date_series.groupby(
        [date_series.index.year, date_series.index.month]
    ):
        eligible_dates = [d for d in month_dates.tolist() if 10 <= d.day <= 15]
        if not eligible_dates:
            continue

        base_quota, remainder = divmod(portfolio_size, len(eligible_dates))
        for position, entry_date in enumerate(eligible_dates):
            quotas[pd.Timestamp(entry_date).normalize()] = (
                base_quota + (1 if position < remainder else 0)
            )

    return quotas


def get_entry_quota(entry_date, exact_quotas=None, portfolio_size=PORTFOLIO_SIZE):
    """取得單日分批額度；未來日期尚無行情時，以週一至週五估算。"""
    entry_date = pd.Timestamp(entry_date).normalize()
    if entry_date < STAGGERED_ENTRY_START_DATE or not 10 <= entry_date.day <= 15:
        return 0
    if exact_quotas is not None and entry_date in exact_quotas:
        return int(exact_quotas[entry_date])

    estimated_dates = list(estimated_twse_trading_days(
        entry_date.replace(day=10), entry_date.replace(day=15)
    ))
    if entry_date not in estimated_dates:
        return 0

    base_quota, remainder = divmod(portfolio_size, len(estimated_dates))
    position = estimated_dates.index(entry_date)
    return base_quota + (1 if position < remainder else 0)

STOP_LOSS_PCT = 0.10
FIXED_HOLDING_DAYS = 40
COOLING_OFF_DAYS = 5

# Weights
weights = {"ret": 1.5, "turnover": 1.0, "inst": 1.0, "conc": 1.0}

login(token)
print("正在抓取並對齊資料...")
close_unadj = data.get("price:收盤價")
open_unadj = data.get("price:開盤價")
close_adj = data.get("etl:adj_close")
open_adj = data.get("etl:adj_open")
volume = data.get("price:成交股數")
benchmark = data.get('taiex_total_index:收盤指數')
benchmark = benchmark[~benchmark.index.duplicated(keep='first')]
if DASHBOARD_VALIDATE_ONLY and os.environ.get("DASHBOARD_TEST_BENCHMARK_LAG") == "1":
    benchmark = benchmark.loc[benchmark.index < close_adj.index[-1]]
notification_raw_close = close_unadj
notification_raw_open = open_unadj
notification_adj_close = close_adj

# --- 1. 處理「多重標籤」 (Multi-Label Mapping) ---
print("處理多重題材標籤 (混合動態版：早期回填 + 近期逐日更新)...")
theme_raw = data.get("security_industry_themes").copy()
cat_raw = data.get("security_categories").copy()

# 轉換日期格式
theme_raw['key_date'] = pd.to_datetime(theme_raw['key_date']).dt.normalize()

# 💎 核心魔法：兩段式時空切換 (歷史凍結 -> 現實校正 -> 未來動態)
# 1. 歷史凍結區：擷取 2026-01-01 快照，時空穿越到 2010 年。
# 作用：讓 2012 ~ 2026-04-26 的回測，永遠鎖死在 1/1 的標籤狀態。
snapshot_1_date = pd.to_datetime('2026-01-01')
snapshot_1 = theme_raw[theme_raw['key_date'] <= snapshot_1_date].sort_values('key_date').drop_duplicates('stock_id', keep='last').copy()
snapshot_1['key_date'] = pd.to_datetime('2010-01-01')

# 2. 現實校正點：擷取今天 (2026-04-26) 的「真實最新狀態」，設定在 2026-04-27 觸發。
# 作用：當迴圈跑到 4/27，矩陣會瞬間覆蓋成 Finlab 真正的最新狀態 (把 1/1~4/26 之間所有 Finlab 的隱藏更新一次補齊)。
snapshot_2_date = pd.to_datetime('2026-04-25')
snapshot_2 = theme_raw[theme_raw['key_date'] <= snapshot_2_date].sort_values('key_date').drop_duplicates('stock_id', keep='last').copy()
snapshot_2['key_date'] = pd.to_datetime('2026-04-26')

# 3. 未來動態區：保留今天之後的新更新。
# 作用：4/27 之後的每一天，只要 Finlab 有發佈新標籤，就逐日動態替換。
future_updates = theme_raw[theme_raw['key_date'] > snapshot_2_date].copy()

# 合併三段時空並排序
theme_raw = pd.concat([snapshot_1, snapshot_2, future_updates]).sort_values('key_date')


# 準備名稱與顯示用對照表 (維持最新標籤僅供最終 Dashboard 顯示用)
name_mapper = theme_raw.drop_duplicates("stock_id", keep="last").set_index("stock_id")["name"]
notification_name_mapper = name_mapper.copy()
cat_mapper = cat_raw.drop_duplicates("stock_id", keep="last").set_index("stock_id")["category"]

# 提取所有曾經出現過的股票，確立基礎 Universe
theme_all_stocks = theme_raw['stock_id'].unique()

# 解析字串為 List
def parse_themes(x):
    try:
        if isinstance(x, str):
            clean_str = x.replace("[", "").replace("]", "").replace("'", "").replace('"', "")
            return [t.strip() for t in clean_str.split(",") if t.strip() != ""]
        return []
    except:
        return []

theme_raw['theme_list'] = theme_raw['category'].apply(parse_themes)
all_themes = theme_raw['theme_list'].explode().dropna().unique()
all_themes = [t for t in all_themes if t != ""]

# 3. 對齊所有資料的欄位 (寬鬆模式: 以收盤價為主)
print("資料對齊與處理...")
foreign = data.get('institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)')
trust = data.get('institutional_investors_trading_summary:投信買賣超股數')
dealer = data.get('institutional_investors_trading_summary:自營商買賣超股數(自行買賣)')
rev_yoy = data.get("monthly_revenue:去年同月增減(%)")

# 定義核心 Universe
common_cols = (close_adj.columns
               .intersection(volume.columns)
               .intersection(theme_all_stocks)
               .intersection(cat_mapper.index)) 

close_unadj = close_unadj[common_cols]
open_unadj = open_unadj[common_cols]
close_adj = close_adj[common_cols]
open_adj = open_adj[common_cols]

# 選股訊號專用價格 (6/10 前用未還原，6/10 起用還原)
close_signal = close_unadj.copy()
close_signal.loc[close_signal.index >= '2026-06-10'] = close_adj.loc[close_adj.index >= '2026-06-10']

# 回測/實戰交易專用價格 (全還原)
close_trade = close_adj.copy()
open_trade = open_adj.copy()

volume = volume[common_cols]
cat_mapper = cat_mapper[common_cols]
name_mapper = name_mapper.reindex(common_cols).fillna("") 

# 寬鬆處理其他數據
trust = trust.reindex(columns=common_cols, fill_value=0)
dealer = dealer.reindex(columns=common_cols, fill_value=0)
foreign = foreign.reindex(columns=common_cols, fill_value=0) 
monthly_yoy = rev_yoy.reindex(columns=common_cols)
rev_yoy = monthly_yoy.reindex(close_adj.index, method='ffill')

inst_total = (trust + dealer).reindex(close_adj.index)
inst_buy_yday = inst_total.shift(2)
inst_concentration = inst_total.shift(2) / volume.replace(0, np.nan)

# 1. 舊版邏輯 (維持歷史不變，基於未還原價格)
ma200_old = close_unadj.rolling(200).mean()
# 2. 改良版邏輯 (修復減資 nan 問題，基於未還原價格)
ma200_new = close_unadj.ffill().rolling(200, min_periods=150).mean()
# 3. 結合兩者 (未還原版)
ma200_unadj_combined = ma200_old.copy()
ma200_unadj_combined.loc[ma200_unadj_combined.index >= '2026-05-13'] = ma200_new.loc[ma200_new.index >= '2026-05-13']

# 4. 還原價格版的 MA200 (6/10 至 6/30 使用)
ma200_adj_new = close_adj.ffill().rolling(200, min_periods=150).mean()

# 5. 還原價格版的 MA120 (7/1 之後使用)
ma120_adj_new = close_adj.ffill().rolling(120, min_periods=90).mean()

# 6. 最終選股用 MA 濾網 (7/1 起儲存的是 120MA 值)
ma200 = ma200_unadj_combined.copy()
ma200.loc[(ma200.index >= '2026-06-10') & (ma200.index < '2026-07-01')] = ma200_adj_new.loc[(ma200_adj_new.index >= '2026-06-10') & (ma200_adj_new.index < '2026-07-01')]
ma200.loc[ma200.index >= '2026-07-01'] = ma120_adj_new.loc[ma120_adj_new.index >= '2026-07-01']

print("計算「動態多重標籤」產業選股訊號 (逐日推進矩陣)...")
ret_unadj = close_unadj.ffill().pct_change(N_DAYS, fill_method=None)
ret_adj = close_adj.ffill().pct_change(N_DAYS, fill_method=None)
ret = ret_unadj.copy()
ret.loc[ret.index >= '2026-06-10'] = ret_adj.loc[ret_adj.index >= '2026-06-10']

turnover = close_unadj * volume
# 以訊號日切換；首個 20 日均額包含切換日前的 19 個交易日。
liquidity_turnover = turnover.rolling(5).mean()
new_liquidity_dates = turnover.index >= LIQUIDITY_20D_START
liquidity_turnover.loc[new_liquidity_dates] = turnover.rolling(LIQUIDITY_DAYS, min_periods=LIQUIDITY_DAYS).mean().loc[new_liquidity_dates]

# 新版流動性濾網切換日期 (此日期之前沿用舊版邏輯，此日期起套用新版)
LIQ_UPGRADE_DATE = pd.Timestamp('2026-07-09')
MIN_TURNOVER_TWD = 250_000_000  # 新版絕對門檻：單日均量 2.5 億


SIGNAL_CACHE_FILE = "historical_signals.json"
selected_stocks_signal = {}
computed_signal_dates = set()
cache_loaded = False
valid_index = close_adj.index.intersection(inst_buy_yday.index)
if deadline_slot and (valid_index.empty or valid_index[-1] != schedule_date):
    raise SystemExit("月營收截止日需當日行情，尚未更新")
deadline_signal_date = (
    schedule_date
    if revenue_deadline and schedule_now.time() >= DEADLINE_TIME and schedule_date == valid_index[-1]
    else None
)
benchmark, benchmark_info = complete_market_benchmark(
    benchmark, valid_index[-1], close_adj.index)
benchmark_ma200 = benchmark.rolling(200).mean()
# Keep historical gates unchanged; new decisions require 200 actual trading days.
aligned_benchmark_ma200 = benchmark.reindex(close_adj.index).rolling(200).mean()
new_gate_dates = benchmark_ma200.index.intersection(close_adj.index)
new_gate_dates = new_gate_dates[new_gate_dates >= SIGNAL_SYNC_START_DATE]
benchmark_ma200.loc[new_gate_dates] = aligned_benchmark_ma200.loc[new_gate_dates]
if not benchmark_info["verified"] and valid_index[-1] >= SIGNAL_SYNC_START_DATE:
    benchmark_ma200.loc[valid_index[-1]] = np.nan
website_state = _read_website_state()
deadline_rankings = website_state.get("revenue_deadline_rankings", {})
current_input_fingerprint = _signal_input_fingerprint(valid_index[-1])
cached_data = {}
frozen_signals = {}
frozen_dates = set()
if os.path.exists(SIGNAL_CACHE_FILE):
    try:
        with open(SIGNAL_CACHE_FILE, encoding="utf-8") as handle:
            cached_data = json.load(handle)
        if not isinstance(cached_data, dict) or any(not isinstance(v, list) for v in cached_data.values()):
            raise ValueError("Invalid existing historical signal format")
        parsed_cache = {pd.Timestamp(d): stocks for d, stocks in cached_data.items()}
        frozen_signals = {d: stocks for d, stocks in parsed_cache.items() if d < LIQUIDITY_20D_START}
        frozen_dates = {d for d in valid_index if d < SIGNAL_SYNC_START_DATE} | set(frozen_signals)
        # 已發布的空名單也要凍結；舊本機快取未涵蓋的日期仍可按當時規則補算。
        published = website_state.get("signals", {})
        if published.get("cache_sha256") == _signal_cache_hash(cached_data):
            frozen_dates.update(pd.Timestamp(d) for d in published.get("computed_dates", [])
                                if pd.Timestamp(d) < LIQUIDITY_20D_START)
    except Exception as error:
        raise RuntimeError("Existing historical cache cannot be read; refusing to rewrite history") from error
selected_stocks_signal = dict(frozen_signals)
computed_signal_dates = set(frozen_dates)
if cached_data and not FORCE_RECALCULATE:
    try:
        metadata = website_state.get("signals", {})
        cache_end = pd.Timestamp(metadata["last_data_date"])
        if (metadata.get("rules_version") == SIGNAL_RULES_VERSION
                and metadata.get("frozen_before") == LIQUIDITY_20D_START.strftime("%Y-%m-%d")
                and cache_end <= valid_index[-1]
                and metadata.get("cache_sha256") == _signal_cache_hash(cached_data)
                and metadata.get("input_fingerprint") == (
                    current_input_fingerprint if cache_end == valid_index[-1]
                    else _signal_input_fingerprint(cache_end))):
            selected_stocks_signal.update({d: stocks for d, stocks in parsed_cache.items()
                                           if LIQUIDITY_20D_START <= d <= cache_end})
            computed_signal_dates.update(pd.Timestamp(d) for d in metadata["computed_dates"]
                                         if LIQUIDITY_20D_START <= pd.Timestamp(d) <= cache_end)
            cache_loaded = True
            print("SIGNAL_CACHE_VERIFIED", cache_end.strftime("%Y-%m-%d"))
        else:
            print("SIGNAL_CACHE_REBUILD_ACTIVE_ONLY rules or input data changed")
    except Exception as error:
        selected_stocks_signal = dict(frozen_signals)
        computed_signal_dates = set(frozen_dates)
        print("SIGNAL_CACHE_REBUILD_ACTIVE_ONLY", type(error).__name__)
current_theme_matrix = pd.DataFrame(0, index=common_cols, columns=all_themes)
theme_update_idx = 0
theme_raw_records = theme_raw[['key_date', 'stock_id', 'theme_list']].to_dict('records')
new_signals_calculated = False
deadline_audit = None
for saved_date, snapshot in deadline_rankings.items():
    date = pd.Timestamp(saved_date)
    if (SIGNAL_SYNC_START_DATE <= date < valid_index[-1] and date in valid_index and date not in frozen_dates
            and (date < LIQUIDITY_20D_START or snapshot.get("rules_version") == SIGNAL_RULES_VERSION)):
        selected_stocks_signal[date] = snapshot["ranking"]
        computed_signal_dates.add(date)
if deadline_signal_date is not None and deadline_signal_date not in frozen_dates:
    selected_stocks_signal.pop(deadline_signal_date, None)
    computed_signal_dates.discard(deadline_signal_date)

for date in valid_index[valid_index >= '2011-12-01']:
    
    # 1. 推進日期：更新當天的標籤 (即使有快取也需推進，維持矩陣狀態正確)
    while theme_update_idx < len(theme_raw_records) and theme_raw_records[theme_update_idx]['key_date'] <= date:
        rec = theme_raw_records[theme_update_idx]
        sid = rec['stock_id']
        if sid in current_theme_matrix.index:
            current_theme_matrix.loc[sid] = 0 # 清除該股票舊標籤
            for t in rec['theme_list']:       # 貼上新標籤
                if t in current_theme_matrix.columns:
                    current_theme_matrix.at[sid, t] = 1
        theme_update_idx += 1

    # 如果這天的訊號已經在快取裡，就跳過耗時的指標計算
    if date in computed_signal_dates:
        continue
    computed_signal_dates.add(date)
        
    new_signals_calculated = True

    # 防呆：如果全市場沒標籤就跳過
    if current_theme_matrix.sum().sum() == 0:
        continue
        
    # 2. 計算「當天」的產業指標 (利用矩陣相乘實現極速運算)
    day_ret = ret.loc[date].fillna(0)
    day_turnover = turnover.loc[date].fillna(0)
    day_inst = inst_buy_yday.loc[date].fillna(0)
    day_conc = inst_concentration.loc[date].fillna(0)
    
    # 💎 防護機制：剔除當下還沒有任何股票的「未來幽靈產業」，確保排名分母與歷史完全一致
    active_themes = current_theme_matrix.columns[current_theme_matrix.sum(axis=0) > 0]
    active_matrix = current_theme_matrix[active_themes]
    
    g_sum_ret = day_ret @ active_matrix
    g_sum_turnover = day_turnover @ active_matrix
    g_sum_inst = day_inst @ active_matrix
    g_sum_conc = day_conc @ active_matrix
    
    # 計算有有效資料的股票數量以求平均
    has_data_ret = (~ret.loc[date].isna()).astype(int)
    has_data_conc = (~inst_concentration.loc[date].isna()).astype(int)
    g_count_ret = has_data_ret @ active_matrix
    g_count_conc = has_data_conc @ active_matrix
    
    g_mean_ret = g_sum_ret / g_count_ret.replace(0, np.nan)
    g_mean_conc = g_sum_conc / g_count_conc.replace(0, np.nan)
    
    # 3. 結算當天產業評分
    g_score = (g_mean_ret.rank(pct=True) * weights["ret"] +
               g_sum_turnover.rank(pct=True) * weights["turnover"] +
               g_sum_inst.rank(pct=True) * weights["inst"] +
               g_mean_conc.rank(pct=True) * weights["conc"])
    
    # 找出前 TOP_GROUPS 個強勢產業
    is_top = g_score.rank(ascending=False) <= TOP_GROUPS
    strong_themes = is_top[is_top].index.tolist()

    
    if not strong_themes: continue
    
    # 4. 選出候選股票
    candidates = current_theme_matrix[strong_themes].sum(axis=1)
    stocks_in_groups = candidates[candidates > 0].index.tolist()

    if date == deadline_signal_date:
        yoy, deadline_audit = supplement_revenue(
            monthly_yoy.reindex([date]).iloc[0], date, stocks_in_groups
        )
        print("REVENUE_DEADLINE", json.dumps(deadline_audit, ensure_ascii=False))
    else:
        yoy = rev_yoy.loc[date, stocks_in_groups]
    
    try:
        df = pd.DataFrame({
            "ret": ret.loc[date, stocks_in_groups],
            "turnover": turnover.loc[date, stocks_in_groups],
            "liquidity_turnover": liquidity_turnover.loc[date, stocks_in_groups],
            "inst": inst_buy_yday.loc[date, stocks_in_groups],
            "conc": inst_concentration.loc[date, stocks_in_groups],
            "yoy": yoy
        }).dropna()
    except: continue
    
    if df.empty: continue

    # ── 流動性濾網：7/9 前用舊版，7/9 起用新版 ──────────────────────────
    if date >= LIQ_UPGRADE_DATE:
        # 7/9 起用 5 日均額，12/11 起用 20 日均額；相對及絕對門檻一致。
        liq_cut = df["liquidity_turnover"].quantile(1 - MIN_LIQ_PCT)
        df = df[(df["liquidity_turnover"] >= liq_cut) &
                (df["liquidity_turnover"] >= MIN_TURNOVER_TWD) &
                (df["inst"] > 0) & (df["conc"] > 0) & (df["yoy"] > 0)]
    else:
        # 舊版：用單日成交額做相對門檻（前 60%）
        liq_cut = df["turnover"].quantile(1 - MIN_LIQ_PCT)
        df = df[(df["turnover"] >= liq_cut) & (df["inst"] > 0) & (df["conc"] > 0) & (df["yoy"] > 0)]
    # ─────────────────────────────────────────────────────────────────────
    
    if df.empty: continue
    df["score"] = (df["ret"].rank(pct=True) * weights["ret"] +
                  df["turnover"].rank(pct=True) * weights["turnover"] +
                  df["inst"].rank(pct=True) * weights["inst"] +
                  df["conc"].rank(pct=True) * weights["conc"])
    
    # MA200 濾網
    current_ma200 = ma200.loc[date]
    current_close = close_signal.loc[date]
    valid_stocks = df.index.intersection(current_ma200.index).intersection(current_close.index)
    df = df.loc[valid_stocks]
    df = df[current_close[df.index] > current_ma200[df.index]]
    
    selected_stocks_signal[date] = df.sort_values("score", ascending=False).head(TOP_STOCKS).index.tolist()

# Store only public signal/benchmark state; validation never writes files.
save_data = {d.strftime("%Y-%m-%d"): stocks for d, stocks in selected_stocks_signal.items()}
website_state.update(schema_version=1)
if deadline_audit is not None:
    deadline_rankings[deadline_signal_date.strftime("%Y-%m-%d")] = {
        "ranking": selected_stocks_signal.get(deadline_signal_date, []),
        "rules_version": SIGNAL_RULES_VERSION,
        **deadline_audit,
    }
    website_state["revenue_deadline_rankings"] = deadline_rankings
website_state["signals"] = {
    "rules_version": SIGNAL_RULES_VERSION,
    "last_data_date": pd.Timestamp(valid_index[-1]).strftime("%Y-%m-%d"),
    "frozen_before": LIQUIDITY_20D_START.strftime("%Y-%m-%d"),
    "frozen_history_sha256": _signal_cache_hash({d.strftime("%Y-%m-%d"): stocks for d, stocks in frozen_signals.items()}),
    "input_fingerprint": current_input_fingerprint,
    "cache_sha256": _signal_cache_hash(save_data),
    "computed_dates": [d.strftime("%Y-%m-%d") for d in sorted(computed_signal_dates)],
}
website_state["benchmark"] = {k: v for k, v in benchmark_info.items() if k != "checked_at"}
if not TEST_MODE:
    if new_signals_calculated or not cache_loaded:
        _write_json_atomic(SIGNAL_CACHE_FILE, save_data)
    _write_json_atomic(WEBSITE_STATE_FILE, website_state)

print("訊號計算完成。")

# --- 終極實戰時序版：收盤判定，次日開盤賣出 ---
print(f"執行回測 (目標持股 {PORTFOLIO_SIZE} 檔，僅限每月 10-15 號進場)...【修正版：次日開盤賣出】")

INITIAL_CAPITAL = 10_000_000
CASH = INITIAL_CAPITAL
PORTFOLIO = []         # 當前持倉
PENDING_EXITS = []     # 標記為「待賣出」的股票列表
TRADE_LOG = []
NAV_HISTORY = []
last_buy_date = {}

backtest_dates = close_trade.index.intersection(valid_index)
backtest_dates = backtest_dates[backtest_dates >= '2012-01-01']

# 當月窗口尚未走完時，行情索引沒有未來日期；先以平日補齊，避免首日誤配全部額度。
quota_trading_dates = backtest_dates
if len(backtest_dates) > 0:
    latest_trade_date = pd.Timestamp(backtest_dates[-1]).normalize()
    current_window_end = latest_trade_date.replace(day=15)
    if latest_trade_date < current_window_end:
        estimated_remaining_dates = estimated_twse_trading_days(
            latest_trade_date.replace(day=10), current_window_end
        )
        quota_trading_dates = backtest_dates.union(estimated_remaining_dates)
window_buy_quota = build_window_buy_quota(quota_trading_dates)

# Fix: Fill NaNs for valuation purposes
close_ffill = close_trade.ffill()

for i, today in enumerate(backtest_dates):
    yesterday = backtest_dates[i-1] if i > 0 else None
    
    # --- [1] 上午開盤：處理昨晚被標記的「待賣出」股票 ---
    failed_exits = []
    for p in PENDING_EXITS:
        sell_price = open_trade.at[today, p['stock_id']]
        if pd.isna(sell_price): 
            sell_price = close_trade.at[today, p['stock_id']] # 若無開盤價則以今日收盤代替
            
        sell_price_unadj = open_unadj.at[today, p['stock_id']]
        if pd.isna(sell_price_unadj):
            sell_price_unadj = close_unadj.at[today, p['stock_id']]

        # 防呆：若價格仍為 NaN 則跳過
        if pd.isna(sell_price):
            failed_exits.append(p)
            continue

        revenue = sell_price * p['shares']
        fee = revenue * (0.001425 * 0.1 + 0.003) 
        CASH += (revenue - fee)
        
        entry_price_unadj = p.get('entry_price_unadj', p['entry_price'])
        
        TRADE_LOG.append({
            'stock_id': p['stock_id'], 'entry_date': p['entry_date'], 'exit_date': today,
            'entry_price': round(p['entry_price'], 2), 'exit_price': round(sell_price, 2),
            'entry_price_unadj': round(entry_price_unadj, 2), 'exit_price_unadj': round(sell_price_unadj, 2),
            'ret': (revenue - fee - p['cost']) / p['cost'], 'exit_reason': p['reason']
        })
    
    PENDING_EXITS = [] # 執行完畢，清空待賣清單，此時空位才真正釋放
    if failed_exits:
        PORTFOLIO.extend(failed_exits)
    
    # --- [2] 上午開盤：進場邏輯 (檢查空位併補貨) ---
    if yesterday is not None:
        market_pass = True
        bm_yesterday = benchmark.at[yesterday, benchmark.columns[0]] if yesterday in benchmark.index else np.nan
        bm_ma_yesterday = benchmark_ma200.at[yesterday, benchmark_ma200.columns[0]] if yesterday in benchmark_ma200.index else np.nan
        if yesterday >= SIGNAL_SYNC_START_DATE:
            market_pass = _market_filter_pass(bm_yesterday, bm_ma_yesterday)
        elif pd.notna(bm_yesterday) and pd.notna(bm_ma_yesterday) and bm_yesterday < bm_ma_yesterday:
            market_pass = False
        
        is_entry_window = 10 <= today.day <= 15

        if market_pass and is_entry_window:
            available_slots = PORTFOLIO_SIZE - len(PORTFOLIO)
            if today >= STAGGERED_ENTRY_START_DATE:
                daily_buy_quota = window_buy_quota.get(
                    pd.Timestamp(today).normalize(), 0
                )
                slots_to_fill = min(available_slots, daily_buy_quota)
            else:
                # 切換日前保留原本一次補滿的規則，避免改寫過去交易紀錄。
                slots_to_fill = available_slots
            if slots_to_fill > 0:
                signals = selected_stocks_signal.get(yesterday, [])
                for sid in signals:
                    if slots_to_fill <= 0: break
                    if any(p['stock_id'] == sid for p in PORTFOLIO): continue
                    if pd.isna(open_trade.at[today, sid]): continue
                    
                    curr_ma = ma200.at[yesterday, sid]
                    curr_close = close_signal.at[yesterday, sid]
                    if pd.isna(curr_ma) or curr_close <= curr_ma: 
                        continue
                    
                    lbd = last_buy_date.get(sid)
                    if lbd and (close_trade.index.get_loc(yesterday) - close_trade.index.get_loc(lbd)) <= COOLING_OFF_DAYS: 
                        continue
                    
                    holdings_val = sum(close_trade.at[today, pp['stock_id']] * pp['shares'] if pd.notna(close_trade.at[today, pp['stock_id']]) else pp['entry_price'] * pp['shares'] for pp in PORTFOLIO)
                    
                    if pd.isna(CASH): CASH = 0
                    target_value = min((CASH + holdings_val) / PORTFOLIO_SIZE, CASH * 0.98)
                    entry_price = open_trade.at[today, sid]
                    
                    entry_price_unadj = open_unadj.at[today, sid]
                    if pd.isna(entry_price_unadj):
                        entry_price_unadj = close_unadj.at[today, sid]
                    
                    # 買入計算防呆 (開放零股)
                    cost_per_share = entry_price * (1 + 0.001425 * 0.1)
                    if pd.isna(target_value) or pd.isna(cost_per_share) or cost_per_share == 0:
                        continue

                    # 計算能買的「股數 (Shares)」
                    shares = int(target_value / cost_per_share)
                    
                    if shares > 0:
                        cost = shares * cost_per_share
                        CASH -= cost
                        PORTFOLIO.append({
                            'stock_id': sid, 'entry_date': today, 'entry_price': entry_price, 
                            'entry_price_unadj': entry_price_unadj,
                            'shares': shares, 'cost': cost, 'entry_idx': i
                        })
                        last_buy_date[sid] = today
                        slots_to_fill -= 1

    # --- [3] 下午收盤：結算淨值與判定明日賣出清單 ---
    # Use close_ffill to handle suspended stocks
    current_holdings_value = sum(close_ffill.at[today, p['stock_id']] * p['shares'] for p in PORTFOLIO)
    current_nav = CASH + current_holdings_value
    
    new_active_portfolio = []
    for p in PORTFOLIO:
        curr_price = close_trade.at[today, p['stock_id']]
        exit_reason = None
        if pd.notna(curr_price):
            if curr_price < p['entry_price'] * (1 - STOP_LOSS_PCT): 
                exit_reason = "Stop Loss"
            elif (i - p['entry_idx']) >= FIXED_HOLDING_DAYS: 
                exit_reason = "Time Exit"
        if exit_reason:
            p['reason'] = exit_reason
            PENDING_EXITS.append(p)
        else:
            new_active_portfolio.append(p)
    PORTFOLIO = new_active_portfolio

    NAV_HISTORY.append({
        'date': today, 'nav': current_nav, 'cash': CASH, 'holdings_count': len(PORTFOLIO)
    })

df_nav = pd.DataFrame(NAV_HISTORY).set_index('date')
print("✅ 實戰模型修正完成：今日收盤觸發，次日開盤賣出。")

df_nav['return'] = df_nav['nav'].pct_change()
df_nav['peak'] = df_nav['nav'].cummax()
df_nav['drawdown'] = (df_nav['nav'] - df_nav['peak']) / df_nav['peak']

# --- 終極自動化：數據分析 + 訊號補回 + 雲端發布 ---
print(f"🚀 啟動 TeraWise 雲端發布流程 [{datetime.now().strftime('%Y-%m-%d %H:%M')}]...")

# 1. 基礎指標計算
last_data_date = df_nav.index[-1].strftime('%Y-%m-%d')
last_prices = close_trade.iloc[-1]
last_prices_unadj = close_unadj.iloc[-1]

daily_ret = df_nav['nav'].pct_change().dropna()
total_days = (df_nav.index[-1] - df_nav.index[0]).days
if total_days < 1: total_days = 1

# 2. 年化報酬 (CAGR)
ann_ret = (df_nav['nav'].iloc[-1] / df_nav['nav'].iloc[0]) ** (365 / total_days) - 1

# 3. 年化波動率
ann_vol = daily_ret.std() * np.sqrt(252)

# 4. 夏普比率 (Sharpe Ratio)
risk_free_rate = 0.02 
ann_arithmetic_mean = daily_ret.mean() * 252
sharpe = (ann_arithmetic_mean - risk_free_rate) / ann_vol if ann_vol != 0 else 0

# 5. 其他指標
ann_downside_deviation = np.sqrt((daily_ret.clip(upper=0)**2).mean()) * np.sqrt(252)
mdd_val = abs(df_nav['drawdown'].min())
calmar = ann_ret / mdd_val if mdd_val != 0 else 0
downside_ret = daily_ret[daily_ret < 0]
ann_downside_vol = downside_ret.std() * np.sqrt(252)
sortino = (ann_ret - risk_free_rate) / ann_downside_vol if ann_downside_vol != 0 else 0

# 2. 交易勝報比統計
trade_stats = {"win_rate": 0, "avg_win": 0, "avg_loss": 0, "profit_factor": 0, "total_trades": 0}
if TRADE_LOG:
    rets = [t['ret'] for t in TRADE_LOG]
    wins = [r for r in rets if r > 0]; losses = [r for r in rets if r <= 0]
    trade_stats = {
        "win_rate": round(len(wins)/len(rets)*100, 2), 
        "avg_win": round(np.mean(wins)*100, 2) if wins else 0,
        "avg_loss": round(np.mean(losses)*100, 2) if losses else 0, 
        "profit_factor": round(sum(wins)/abs(sum(losses)), 2) if losses and sum(losses)!=0 else 0,
        "total_trades": len(rets)
    }

# 3. 處理持倉細節
curr_holdings_data = []
sector_counter = {}
all_holdings = PORTFOLIO + PENDING_EXITS
if all_holdings:
    for p in all_holdings:
        sid = p['stock_id']
        name = name_mapper.get(sid, sid)
        cat = cat_mapper.get(sid, "其他")
        sector_counter[cat] = sector_counter.get(cat, 0) + 1
        pnl = (last_prices[sid] / p['entry_price'] - 1)
        
        days_held = len(backtest_dates) - 1 - p['entry_idx']
        remaining = FIXED_HOLDING_DAYS - days_held
        expected_exit = backtest_dates[-1] + pd.tseries.offsets.BusinessDay(remaining)
        
        curr_holdings_data.append({
            "stock_id": sid, "name": f"{name}", "category": cat,
            "entry_date": p['entry_date'].strftime('%Y-%m-%d'),
            "expect_exit": expected_exit.strftime('%Y-%m-%d'), 
            "entry_price": round(p.get('entry_price_unadj', p['entry_price']), 2), 
            "current_price": round(last_prices_unadj[sid], 2),
            "current_date": last_data_date,
            "pnl": round(pnl * 100, 2)
        })
sector_pie = [{"name": k, "value": v} for k, v in sector_counter.items()]

# 4. 補回最近 5 日選股訊號
recent_signals_data = []
if 'selected_stocks_signal' in locals() and selected_stocks_signal:
    signal_dates = sorted(selected_stocks_signal.keys())[-5:]
    for d in reversed(signal_dates):
        stocks = selected_stocks_signal[d][:5]
        row_data = {"date": d.strftime("%Y-%m-%d"), "stocks": []}
        for i, sid in enumerate(stocks):
            name = name_mapper.get(sid, "")
            cat = cat_mapper.get(sid, "Unknown")
            row_data["stocks"].append(f"{i+1}. {sid} {name} ({cat})")
        recent_signals_data.append(row_data)

# 5. 產生「近期基金操作日誌」
recent_ops = []
seen_buys = set()
if TRADE_LOG:
    for t in TRADE_LOG:
        name = name_mapper.get(t['stock_id'], str(t['stock_id']))
        recent_ops.append({
            "date": t['exit_date'].strftime('%Y-%m-%d'), "action": "賣出",
            "stock_id": t['stock_id'], "name": f"{name}",
            "price": round(t.get('exit_price_unadj', t['exit_price']), 2), "reason": t['exit_reason'],
            "pnl": round(t['ret'] * 100, 2),
            "entry_info": f"({t['entry_date'].strftime('%m/%d')} 以 {round(t.get('entry_price_unadj', t['entry_price']), 2)} 買入)"
        })
        key = (t['stock_id'], t['entry_date'])
        if key not in seen_buys:
            recent_ops.append({
                "date": t['entry_date'].strftime('%Y-%m-%d'), "action": "買入",
                "stock_id": t['stock_id'], "name": f"{name}",
                "price": round(t.get('entry_price_unadj', t['entry_price']), 2), "reason": "訊號進場",
                "pnl": "-", "entry_info": ""
            })
            seen_buys.add(key)
if PORTFOLIO:
    for p in PORTFOLIO:
        key = (p['stock_id'], p['entry_date'])
        if key not in seen_buys:
            name = name_mapper.get(p['stock_id'], str(p['stock_id']))
            recent_ops.append({
                "date": p['entry_date'].strftime('%Y-%m-%d'), "action": "買入",
                "stock_id": p['stock_id'], "name": f"{name}",
                "price": round(p.get('entry_price_unadj', p['entry_price']), 2), "reason": "訊號進場",
                "pnl": "-", "entry_info": ""
            })
            seen_buys.add(key)
recent_ops.sort(key=lambda x: x['date'], reverse=True)

# 6. 熱圖分析
temp_trades = []
if TRADE_LOG:
    for t in TRADE_LOG:
        temp_trades.append({'sid': t['stock_id'], 'in': pd.to_datetime(t['entry_date']), 'out': pd.to_datetime(t['exit_date'])})
if PORTFOLIO:
    for p in PORTFOLIO:
        temp_trades.append({'sid': p['stock_id'], 'in': pd.to_datetime(p['entry_date']), 'out': pd.to_datetime('2099-12-31')})
df_full_t = pd.DataFrame(temp_trades)
sector_series = pd.Series(cat_mapper)
major_sectors = sector_series.value_counts()[sector_series.value_counts() >= 10].index
monthly_groups = df_nav.resample('M') 
heatmap_data = {}
prev_nav = None
for date, group in monthly_groups:
    if len(group) < 1: continue
    yr, mo = str(date.year), date.month
    start_nav = prev_nav if prev_nav is not None else group['nav'].iloc[0]
    m_ret = (group['nav'].iloc[-1] / start_nav - 1) * 100
    prev_nav = group['nav'].iloc[-1]
    test_day = group.index[-1]
    m_stock_rets = (close_trade.loc[test_day] / close_trade.loc[group.index[0]] - 1)
    val_s = m_stock_rets.index.intersection(cat_mapper.keys())
    m_perf = m_stock_rets[val_s].groupby(cat_mapper).median()
    m_major = m_perf[m_perf.index.isin(major_sectors)]
    market_top = m_major.idxmax() if not m_major.empty else "N/A"
    port_top = "現金"
    if not df_full_t.empty:
        active = df_full_t[(df_full_t['in'] <= test_day) & (df_full_t['out'] >= test_day)]
        if not active.empty:
            possible = active['sid'].map(cat_mapper).value_counts()
            if not possible.empty:
                port_top = possible.idxmax()
    if yr not in heatmap_data: heatmap_data[yr] = {}
    heatmap_data[yr][mo] = {"ret": round(m_ret, 2), "market_top": market_top, "port_top": port_top}

# 7. 歷史平倉明細
historical_trades = []
if TRADE_LOG:
    for t in sorted(TRADE_LOG, key=lambda x: x['exit_date'], reverse=True)[:50]:
        name = name_mapper.get(t['stock_id'], str(t['stock_id']))
        historical_trades.append({
            "stock_id": t['stock_id'], "name": f"{name}",
            "category": cat_mapper.get(t['stock_id'], "其他"), "entry_date": t['entry_date'].strftime('%Y-%m-%d'),
            "exit_date": t['exit_date'].strftime('%Y-%m-%d'), "entry_price": round(t.get('entry_price_unadj', t['entry_price']), 2),
            "exit_price": round(t.get('exit_price_unadj', t['exit_price']), 2), "ret": round(t['ret'], 4), "exit_reason": t['exit_reason']
        })

# 8. 建構封包並發布
bm_aligned = benchmark.reindex(df_nav.index).ffill()
bm_col = bm_aligned.columns[0]

# Time adjustment for display
tz = timezone(timedelta(hours=8))
last_update_str = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")

dashboard_data = {
    "summary": { 
        "last_update": last_update_str,
        "data_date": pd.Timestamp(valid_index[-1]).strftime("%Y-%m-%d"),
        "signal_rules_version": SIGNAL_RULES_VERSION,
        "signal_input_fingerprint": current_input_fingerprint,
        "benchmark_status": benchmark_info,
        "sharpe": round(sharpe, 2), 
        "sortino": round(sortino, 2),
        "downside_risk": round(ann_downside_deviation * 100, 2), 
        "calmar": round(calmar, 2), 
        "ann_ret": round(ann_ret * 100, 2) 
    },
    "trade_stats": trade_stats,
    "current_holdings": curr_holdings_data,
    "recent_signals": recent_signals_data,
    "trades": historical_trades,
    "operations": recent_ops[:50],
    "sectors": sector_pie,
    "heatmap": heatmap_data,
    "history": [{ "date": d.strftime("%Y-%m-%d"), "nav": round(v, 2), "benchmark": round(bm_aligned.at[d, bm_col], 2), "mdd": round(m * 100, 2) } for d, v, m in zip(df_nav.index, df_nav['nav'], df_nav['drawdown']) ]
}

if DASHBOARD_VALIDATE_ONLY:
    print("DASHBOARD_VALIDATED", json.dumps({
        "signal_date": pd.Timestamp(valid_index[-1]).strftime("%Y-%m-%d"),
        "rules_version": SIGNAL_RULES_VERSION,
        "input_fingerprint": current_input_fingerprint,
        "latest_rank": selected_stocks_signal.get(valid_index[-1], []),
        "signal_cache_sha256": website_state["signals"]["cache_sha256"],
        "frozen_history_sha256": website_state["signals"]["frozen_history_sha256"],
        "frozen_signal_dates": len(frozen_signals),
        "signal_dates": len(selected_stocks_signal),
        "computed_dates": len(computed_signal_dates),
        "benchmark": benchmark_info,
        "versions": {name: package_metadata.version(name) for name in ("finlab", "pandas", "numpy")},
    }, ensure_ascii=False))
    if not benchmark_info["verified"]:
        raise SystemExit("Benchmark validation failed: " + benchmark_info.get("reason", "unknown"))
    raise SystemExit(0)

# --- Telegram 每日選股通知 ---
print("檢查是否需要發送 Telegram 通知...")
try:
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not SUPPRESS_NOTIFICATIONS and tg_token and tg_chat_id:
        # HTML 安全字元轉義函數，避免特殊字元 (&, <, >) 導致 Telegram API 報錯
        def escape_html(text):
            return str(text).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

        last_date = df_nav.index[-1]

        # 1. 整理今日前五名選股訊號
        top5_msgs = []
        signals_today = selected_stocks_signal.get(last_date, [])[:5]
        for i, sid in enumerate(signals_today):
            name = escape_html(name_mapper.get(sid, str(sid)))
            cat = escape_html(cat_mapper.get(sid, "其他"))
            top5_msgs.append(f"{i+1}. {sid} {name} ({cat})")

        # 雙重防呆：版本庫日期檔為主要備援，Firebase 為跨環境同步鎖。
        # GitHub Actions 會在每次成功執行後提交日期檔，因此 Firebase 暫時異常時也不會重複發送。
        notify_db = None
        today_str = last_date.strftime('%Y-%m-%d')
        resend_date = os.environ.get("TELEGRAM_RESEND_SIGNAL_DATE", "").strip()
        if resend_date and resend_date != today_str:
            raise SystemExit("補發日期與最新訊號日期不符，停止發送")
        local_notify_date = read_last_notify_date()
        already_notified = local_notify_date == today_str
        if already_notified:
            print(f"💡 本地通知記錄顯示 {today_str} 已發送。")
        try:
            firebase_cert_tg = os.environ.get("FIREBASE_SERVICE_ACCOUNT")
            if firebase_cert_tg and (not TEST_MODE or VALIDATE_NOTIFICATION_ONLY):
                cert_dict_tg = json.loads(firebase_cert_tg)
                if not firebase_admin._apps:
                    cred_tg = credentials.Certificate(cert_dict_tg)
                    firebase_admin.initialize_app(cred_tg)
                notify_db = firestore.client()
                notify_ref = notify_db.collection("quant_fund").document("notify_metadata")
                notify_doc = notify_ref.get()
                firebase_notify_date = (
                    notify_doc.to_dict().get("last_notify_date")
                    if notify_doc.exists else None
                )
                if firebase_notify_date == today_str:
                    already_notified = True
                    print(f"💡 Firebase 通知記錄顯示 {today_str} 已發送。")
                    if not TEST_MODE and local_notify_date != today_str and write_last_notify_date(today_str):
                        local_notify_date = today_str
                        print(f"✅ 已同步本地通知記錄: {today_str}")
                elif already_notified and not TEST_MODE:
                    notify_ref.set({"last_notify_date": today_str}, merge=True)
                    print(f"✅ 已同步 Firebase 通知記錄: {today_str}")
        except Exception as e_notify_read:
            print(f"⚠️ 無法讀取 Firebase 通知記錄，改用本地通知記錄判斷: {e_notify_read}")

        if resend_date:
            if notify_db is None:
                raise SystemExit("補發需要 Firebase 防重送紀錄，停止發送")
            already_notified = False
        if VALIDATE_NOTIFICATION_ONLY:
            already_notified = False

        # 客戶資料只用於私人 Telegram，不放入 dashboard_data 或公開 HTML。
        # 即使沒有前五強，也要能通知客戶賣出或顯示持倉同步異常。
        client_message = ""
        client_plan_valid = False
        if not already_notified:
            try:
                client_snapshot = load_positions(notify_db)
                if notify_db is not None and not TEST_MODE and not os.environ.get("GITHUB_ACTIONS"):
                    sync_positions(client_snapshot, notify_db)
                client_buy_date = next_estimated_twse_trading_day(last_date)
                client_window = estimated_twse_trading_days(
                    client_buy_date.replace(day=10), client_buy_date.replace(day=15)
                )
                client_quota = build_window_buy_quota(client_window).get(client_buy_date, 0)
                client_plan = build_plan(
                    client_snapshot,
                    signal_date=last_date, buy_date=client_buy_date,
                    raw_close=notification_raw_close,
                    raw_open=notification_raw_open,
                    adj_close=notification_adj_close,
                    candidates=selected_stocks_signal.get(last_date),
                    daily_quota=client_quota,
                    moving_average=ma200.loc[last_date],
                    signal_close=close_signal.loc[last_date],
                    benchmark_close=benchmark.reindex([last_date]).iloc[0, 0],
                    benchmark_average=benchmark_ma200.reindex([last_date]).iloc[0, 0],
                )
                client_message = format_plan(client_plan, notification_name_mapper)
                client_plan_valid = True
            except Exception as client_error:
                # 異常不可被當成「無買賣」，並保留原本每日選股報告。
                client_message = (
                    "\n⚠️ New Noble 買賣清單暫缺，待資料更新。"
                )
                print(f"⚠️ New Noble 通知資料檢查未通過: {type(client_error).__name__}: {client_error}")

        if resend_date and not client_plan_valid:
            raise SystemExit("買賣清單驗證失敗，停止補發")
        if VALIDATE_NOTIFICATION_ONLY and (not client_plan_valid or client_plan.get("buy_blocked_reason")):
            raise SystemExit("完整通知驗證失敗，未發送或更新通知紀錄")

        # 2. 每個訊號日發送一次；選股、客戶買賣共用原本去重鎖。
        if not already_notified:
            msg = f"📊 <b>每日選股｜{last_date:%Y-%m-%d}</b>\n"
            if top5_msgs:
                msg += "\n".join(top5_msgs) + "\n"
            msg += client_message
            import hashlib
            message_sha256 = hashlib.sha256(msg.encode()).hexdigest()
            if TEST_MODE:
                print("💡 [測試模式] 跳過發送 Telegram 通知")
                if VALIDATE_NOTIFICATION_ONLY:
                    print("FULL_NOTIFICATION_VALIDATED", today_str,
                          "top5", len(top5_msgs), "sells", len(client_plan["sells"]),
                          "buys", len(client_plan["buys"]),
                          "sha256", message_sha256)
                else:
                    print(client_message)
            else:
                url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
                payload = {
                    "chat_id": tg_chat_id,
                    "text": msg,
                    "parse_mode": "HTML"
                }

                resend_ref = None
                if resend_date:
                    if os.environ.get("TELEGRAM_EXPECTED_MESSAGE_SHA256", "") != message_sha256:
                        raise SystemExit("補發內容與已驗證版本不符，停止發送")
                    # 同日補發以原子 create 預約一次，逾時也不會盲目重送。
                    from google.api_core.exceptions import AlreadyExists
                    resend_ref = notify_db.collection("private_client_notifications").document(
                        f"telegram_resend_{today_str}"
                    )
                    try:
                        resend_ref.create({"status": "sending", "signal_date": today_str,
                                           "message_sha256": message_sha256})
                    except AlreadyExists:
                        raise SystemExit("當日補發已有紀錄，停止重複發送")

                # 先建立本地鎖；若無法建立鎖，寧可跳過本次，也不要冒著重複發送的風險。
                if not write_last_notify_date(today_str):
                    print("⚠️ 無法建立 Telegram 去重鎖，為避免重複發送，跳過本次通知。")
                else:
                    try:
                        res = requests.post(url, json=payload, timeout=30)
                    except Exception:
                        # Telegram 根本未回應時解除本次鎖，讓後續排程可以重試。
                        write_last_notify_date(local_notify_date)
                        raise

                    if res.status_code == 200 and res.json().get("ok") is True:
                        if resend_ref is not None:
                            resend_ref.update({"status": "sent", "message_id": res.json()["result"]["message_id"]})
                        print("✅ Telegram 選股通知發送成功！")
                        print(f"✅ 本地通知記錄已更新: {today_str}")
                        # 寫入 Firebase，讓其他執行環境也能辨識已發送狀態。
                        if notify_db:
                            try:
                                notify_db.collection("quant_fund").document("notify_metadata").set(
                                    {"last_notify_date": today_str}, merge=True
                                )
                                print(f"✅ Firebase 通知記錄已更新: {today_str}")
                            except Exception as e_notify_write:
                                print(f"⚠️ 無法寫入 Firebase 通知記錄，將由本地通知記錄防止重送: {e_notify_write}")
                    else:
                        # API 明確回覆失敗時解除鎖，保留下一個排程重試的機會。
                        write_last_notify_date(local_notify_date)
                        print(f"⚠️ Telegram 發送失敗，狀態碼: {res.status_code}, {res.text}")
        elif already_notified:
            print("💡 今日已發送過選股通知，為避免打擾跳過發送。")
        else:
            print("今日無選股訊號，跳過發送通知。")
    else:
        print("Telegram suppressed for this run." if SUPPRESS_NOTIFICATIONS else "Telegram credentials unavailable; skipping notification.")
except Exception as e:
    print(f"⚠️ Telegram 執行時發生錯誤: {e}")

# --- Firebase Firestore Upload ---
if TEST_MODE:
    print("💡 [測試模式] 跳過上傳至 Firebase Firestore")
else:
    print("Uploading data to Firebase Firestore...")
    try:
        firebase_cert = os.environ.get("FIREBASE_SERVICE_ACCOUNT")
        if firebase_cert:
            cert_dict = json.loads(firebase_cert)
            if not firebase_admin._apps:
                cred = credentials.Certificate(cert_dict)
                firebase_admin.initialize_app(cred)
            
            db = firestore.client()
            safe_data = json.loads(json.dumps(dashboard_data)) # Ensure pure python types
            db.collection("quant_fund").document("dashboard_data").set(safe_data)
            print("✅ Firebase Firestore update successful.")
        else:
            print("⚠️ FIREBASE_SERVICE_ACCOUNT not found. Skipping Firestore update.")
    except Exception as e:
        print(f"⚠️ Failed to update Firestore: {e}")

# 產生純前端 HTML (無需注入靜態資料)
current_dir = os.path.dirname(os.path.abspath(__file__))
template_path = os.path.join(current_dir, 'dashboard.html')
index_path = os.path.join(current_dir, 'index.html')
offline_path = os.path.join(current_dir, 'index_offline.html')

if os.path.exists(template_path):
    import shutil
    shutil.copyfile(template_path, index_path)
    print("Dashboard HTML copied to index.html (Frontend Firebase managed).")
    
    # --- 產生離線版測試網頁 (index_offline.html) ---
    try:
        with open(template_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        # 阻擋 Firebase Auth 與連線 (避免產生 SyntaxError)
        html_content = html_content.replace('auth.onAuthStateChanged(user => {', '/* Offline Bypass */ void(user => {')
        
        # 注入本地的 dashboard_data 並直接啟動
        safe_data_json = json.dumps(json.loads(json.dumps(dashboard_data)), ensure_ascii=False)
        offline_script = f"""
        <script>
            console.log("Offline Mode Enabled");
            document.getElementById('login-screen').style.display = 'none';
            document.getElementById('main-dashboard').style.display = 'block';
            fundData = {safe_data_json};
            setTimeout(init, 100);
        </script>
        </body>
        """
        html_content = html_content.replace('</body>', offline_script)
        
        with open(offline_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print("✅ 已產生本地離線測試版網頁: index_offline.html")
    except Exception as e:
        print(f"⚠️ 產生離線網頁失敗: {e}")

# GitHub 自動同步
if not os.environ.get("GITHUB_ACTIONS") and not TEST_MODE:
    print("📤 [Local Mode] 正在同步全功能數據至雲端...")
    repo_dir = current_dir
    try:
        os.chdir(repo_dir)
        # 建立檔案以避免 git add 找不到報錯
        if not os.path.exists(".last_notify_date"):
            with open(".last_notify_date", "w") as f: pass
        subprocess.run(["git", "add", "index.html", "update_daily.py", ".last_notify_date", "historical_signals.json", "website_update_state.json"], check=True)
        if subprocess.run(["git", "diff", "--staged", "--quiet"]).returncode != 0:
             subprocess.run(["git", "commit", "-m", f"Dashboard Logic Strict Fix: {datetime.now().strftime('%Y-%m-%d %H:%M')}"], check=True)
             subprocess.run(["git", "push", "origin", "main"], check=True)
             print(f"✨ 發布成功！瀏覽網址: https://woody-yiu.github.io/TeraWise-Dashboard/")
        else:
             print("無變更需要提交。")
    except Exception as e:
        print(f"⚠️ 自動發布失敗: {e}")
elif TEST_MODE:
    print("💡 [測試模式] 跳過 GitHub 自動同步")
