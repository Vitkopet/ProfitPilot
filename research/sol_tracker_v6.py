"""
SOL/USDT tracker v6.

Нове відносно v5 (P0 за код-рев'ю + kill switch):
 1. Max drawdown рахується від СТАРТОВОГО капіталу (раніше перша збиткова угода не враховувалась),
    а dd_intra додатково враховує MAE кожної угоди (найгіршу точку позиції).
 2. Перевищення max_dd - ЖОРСТКИЙ FAIL gate (soft-gate його не пом'якшує).
 3. Невирішені позиції не видаляються. Якщо позицію неможливо вирішити - halt і ручне рішення:
    --close-position ЦІНА або --cancel-position (лише коли вхід ще не зафіксовано).
    Пошкоджений portfolio_v6.json більше не перетворюється мовчки на новий портфель.
 4. Параметри угоди (entry, SL, TP, ATR, horizon, комісії) фіксуються при вході й не залежать від
    подальших змін конфігу чи перерахунку ATR.
 5. Сумісність ML: модель заморожена на своєму наборі ознак (+ хеш, версії sklearn/numpy).
    Якщо дані не покривають набір або в останньому рядку NaN - NO-TRADE; планове перенавчання на
    деградованих даних відкладається (--force-retrain дозволяє змінити набір ознак свідомо).
 6. Максимальний вік кешу зовнішніх даних (funding_max_age_h, daily_max_age_h): застарілий кеш не
    використовується -> ознака зникає -> NO-TRADE, а не тиха робота на старих даних.
 7. Kill switch: kill_dd (просадка від піку -> halt до --resume-portfolio) і kill_day_loss (денний
    збиток -> пауза до кінця UTC-доби). Аудит: reports/live_events.csv.
 8. MFE/MAE і середній R (R = net / відстань до SL) для кожної угоди й у таблиці OOS.
 9. Косметика: day_of_week замість застарілого dayofweek; час свічки у звіті = відкриття і закриття.

Залежності: pip install requests pandas numpy scikit-learn joblib  (опційно: matplotlib, yfinance)

Приклади:
    python sol_tracker_v6.py --loop --allow-short --risk-pct 0.005 --equity 2000
    python sol_tracker_v6.py --resume-portfolio        # зняти kill switch (пік скидається до поточного equity)
    python sol_tracker_v6.py --close-position 73.25    # ручне закриття невирішеної позиції
    python sol_tracker_v6.py --cancel-position         # скасувати позицію, вхід якої ще не зафіксовано

Не фінансова порада. Це paper-симуляція: пройдений gate лише допускає до наступного етапу перевірки.
"""
import argparse
import hashlib
import json
import pickle
import time
import traceback
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (brier_score_loss, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

CACHE = Path(".cache_sol")
REPORTS = Path("reports")
LOG = Path("signals_log_v6.csv")
PF_FILE = CACHE / "portfolio_v6.json"

KL_URLS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]
TIME_URLS = [
    "https://data-api.binance.vision/api/v3/time",
    "https://api.binance.com/api/v3/time",
]
INTERVAL_SEC = {"15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400}
LABEL = {1: "label_L", -1: "label_S"}


@dataclass
class Cfg:
    interval: str = "1h"
    horizon: int = 4            # макс. тривалість угоди, свічок (і горизонт мітки)
    bars: int = 3000
    fee: float = 0.001          # комісія за кожну сторону
    slippage: float = 0.0005    # прослизання за кожну сторону
    spread: float = 0.0004      # повний спред; половина сплачується на кожній стороні
    sl_atr: float = 1.5
    tp_atr: float = 2.5
    thr: float = 0.55           # поріг P(угода у плюс)
    min_score: int = 2          # мін. |скор| технічних правил (з ±4)
    funding_max: float = 0.0003
    model: str = "logit"        # logit | hgb
    allow_short: bool = False
    risk_pct: float = 0.01      # ризик на угоду (до SL) як частка equity
    max_pos: float = 1.0        # макс. частка equity в позиції (>1 = плече)
    equity: float = 1000.0      # СТАРТОВИЙ equity paper-портфеля, USDT
    soft_gate: bool = False
    soft_mult: float = 0.5
    n_folds: int = 6
    min_train_frac: float = 0.4
    min_trades: int = 30
    min_pf: float = 1.1
    max_dd: float = 0.25
    min_auc: float = 0.55
    min_pos_folds: float = 0.5
    retrain_every: int = 24     # свічок між перенавчаннями
    max_gap_frac: float = 0.01  # макс. частка пропущених свічок
    max_stale_bars: float = 2.0  # макс. вік останньої закритої свічки, інтервалів
    model_funding: bool = True  # враховувати funding у PnL симуляції
    cooldown_bars: int = 2      # свічок без входів після збиткової угоди (0 = вимкнено)
    max_consec_losses: int = 3  # збитків підряд до паузи (0 = вимкнено)
    streak_pause_bars: int = 24  # тривалість паузи після серії збитків, свічок
    disable_after_fails: int = 3  # невдалих gate підряд до вимкнення сторони (0 = ніколи)
    reprobe_every: int = 10     # раз на стільки перенавчань перевіряти вимкнену сторону
    funding_max_age_h: float = 10.0  # макс. вік кешу funding, годин (ставка змінюється раз на 8 год)
    daily_max_age_h: float = 72.0    # макс. вік кешу денних даних (F&G, TVL, macro), годин
    kill_dd: float = 0.15       # просадка портфеля від піку -> halt до --resume-portfolio (0 = вимкнено)
    kill_day_loss: float = 0.05  # збиток за UTC-добу -> пауза до кінця доби (0 = вимкнено)


def ensure_dirs():
    CACHE.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)


def name_of(side):
    return "LONG" if side == 1 else "SHORT"


# ============================ HTTP / КЕШ ============================
def http_get(urls, params=None, tries=4, timeout=10):
    urls = [urls] if isinstance(urls, str) else urls
    last = None
    for attempt in range(tries):
        for u in urls:
            try:
                r = requests.get(u, params=params, timeout=timeout)
                if r.status_code in (418, 429):
                    time.sleep(10 * (attempt + 1))
                r.raise_for_status()
                return r.json()
            except Exception as e:
                last = e
        time.sleep(2 ** attempt)
    raise RuntimeError(last)


def _pload(f):
    with open(f, "rb") as fh:
        return pickle.load(fh)


def _pdump(val, f):
    with open(f, "wb") as fh:
        pickle.dump(val, fh)


def cached(key, ttl, fn, max_age=None):
    """TTL-кеш на диску. Якщо джерело недоступне, стару копію використовуємо лише до max_age секунд
    (None = без обмеження); застаріла копія НЕ повертається - викликач отримує None."""
    ensure_dirs()
    f = CACHE / f"{key}.pkl"
    age = time.time() - f.stat().st_mtime if f.exists() else None
    if age is not None and age < ttl:
        try:
            return _pload(f)
        except Exception:
            pass
    val = fn()
    if val is not None:
        _pdump(val, f)
        return val
    if age is None:
        return None
    if max_age is not None and age > max_age:
        print(f"[!] {key}: джерело недоступне, кеш застарілий ({age/3600:.1f} год > {max_age/3600:.1f} год) - не використовується")
        return None
    try:
        v = _pload(f)
    except Exception:
        return None
    print(f"[!] {key}: джерело недоступне, використано кеш віком {age/3600:.1f} год")
    return v


def server_now_ms():
    try:
        return int(http_get(TIME_URLS, tries=2)["serverTime"])
    except Exception:
        return int(time.time() * 1000)


# ============================ СВІЧКИ ============================
def _frame(data):
    df = pd.DataFrame(data).iloc[:, :7]
    df.columns = ["t", "open", "high", "low", "close", "volume", "close_time"]
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["close_time"] = df["close_time"].astype("int64")
    df.index = pd.to_datetime(df["t"].astype("int64"), unit="ms")
    df.index.name = "time"
    return df.drop(columns="t")


def fetch_range(symbol, interval, start_ms, total):
    frames = []
    if start_ms is None:  # назад від теперішнього
        end = None
        while sum(len(f) for f in frames) < total:
            params = {"symbol": symbol, "interval": interval, "limit": 1000}
            if end:
                params["endTime"] = end
            data = http_get(KL_URLS, params)
            if not data:
                break
            f = _frame(data)
            frames.append(f)
            end = int(f.index[0].value // 10**6) - 1
            if len(data) < 1000:
                break
        frames = frames[::-1]
    else:  # інкрементально вперед
        cur = start_ms
        while True:
            data = http_get(KL_URLS, {"symbol": symbol, "interval": interval,
                                      "limit": 1000, "startTime": cur})
            if not data:
                break
            f = _frame(data)
            frames.append(f)
            cur = int(f["close_time"].iloc[-1]) + 1
            if len(data) < 1000:
                break
    return pd.concat(frames) if frames else None


def load_klines(symbol, interval, total, now_ms):
    """Інкрементальний кеш. Незакриті свічки відкидаються й НЕ зберігаються."""
    ensure_dirs()
    f = CACHE / f"{symbol}_{interval}.csv"
    old = None
    if f.exists():
        try:
            old = pd.read_csv(f, index_col=0, parse_dates=True)
        except Exception:
            old = None
    if old is not None and len(old) < total * 0.98:
        old = None
    start = int(old["close_time"].iloc[-1]) + 1 if old is not None and len(old) else None
    new = fetch_range(symbol, interval, start, total)
    parts = [x for x in (old, new) if x is not None and len(x)]
    if not parts:
        raise RuntimeError(f"немає даних для {symbol}")
    df = pd.concat(parts)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["close_time"] < now_ms]
    df.tail(total + 500).to_csv(f)
    return df.tail(total)


# ============================ ЗОВНІШНІ ФАКТОРИ ============================
def _funding():
    try:
        data = http_get("https://fapi.binance.com/fapi/v1/fundingRate",
                        {"symbol": "SOLUSDT", "limit": 1000})
        s = pd.Series([float(x["fundingRate"]) for x in data],
                      index=pd.to_datetime([x["fundingTime"] for x in data], unit="ms").round("min"))
        return s[~s.index.duplicated()].sort_index()
    except Exception as e:
        print(f"[!] funding недоступний: {e}")
        return None


def _fng():
    try:
        data = http_get("https://api.alternative.me/fng/", {"limit": 500, "format": "json"})["data"]
        s = pd.Series([float(x["value"]) for x in data],
                      index=pd.to_datetime([int(x["timestamp"]) for x in data], unit="s").normalize())
        return s[~s.index.duplicated()].sort_index()
    except Exception as e:
        print(f"[!] Fear&Greed недоступний: {e}")
        return None


def _tvl():
    try:
        data = http_get("https://api.llama.fi/v2/historicalChainTvl/Solana")
        s = pd.Series([float(x["tvl"]) for x in data],
                      index=pd.to_datetime([x["date"] for x in data], unit="s").normalize())
        return s[~s.index.duplicated()].sort_index()
    except Exception as e:
        print(f"[!] TVL недоступний: {e}")
        return None


def _dominance():
    try:
        return float(http_get("https://api.coingecko.com/api/v3/global")["data"]["market_cap_percentage"]["btc"])
    except Exception:
        return None


def _macro():
    try:
        import yfinance as yf
    except ImportError:
        return {}
    out = {}
    for name, tk in [("nasdaq", "^IXIC"), ("dxy", "DX-Y.NYB")]:
        try:
            s = yf.download(tk, period="2y", interval="1d", progress=False)["Close"].squeeze()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            out[name] = s.dropna()
        except Exception as e:
            print(f"[!] {name} недоступний: {e}")
    return out


def daily_to_intraday(s, index):
    """Денний ряд -> свічки зі зсувом на 1 день (без підглядання у майбутнє)."""
    s = s.copy()
    s.index = s.index + pd.Timedelta(days=1)
    return s.reindex(index.union(s.index)).ffill().reindex(index)


# ============================ ОЗНАКИ ============================
def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def trend_feats(df, prefix=""):
    c = df["close"]
    out = pd.DataFrame(index=df.index)
    out[prefix + "ret1"] = c.pct_change()
    out[prefix + "ret3"] = c.pct_change(3)
    out[prefix + "ret12"] = c.pct_change(12)
    out[prefix + "ema_ratio"] = c.ewm(span=9, adjust=False).mean() / c.ewm(span=21, adjust=False).mean() - 1
    return out


BASE = ["ret1", "ret3", "ret12", "ema_ratio", "rsi", "macd_hist", "atr_pct", "vol_z"]


def rule_score(r):
    """-4..+4. Додатний = за лонг, від'ємний = за шорт (дзеркально)."""
    s = 1 if r["ema9"] > r["ema21"] else -1
    s += 1 if r["macd_hist"] > 0 else -1
    s += 1 if r["rsi"] < 30 else (-1 if r["rsi"] > 70 else 0)
    bt = r.get("btc_ema_ratio", np.nan)
    s += 1 if (pd.notna(bt) and bt > 0) else -1
    return s


def entry_signal(row, p, cfg, side=1):
    """ЄДИНЕ правило входу: бектест і live."""
    s = rule_score(row)
    if side == 1 and s < cfg.min_score:
        return False
    if side == -1 and s > -cfg.min_score:
        return False
    if not (p >= cfg.thr):
        return False
    f = row.get("funding", np.nan)
    if pd.notna(f):
        if side == 1 and f > cfg.funding_max:
            return False
        if side == -1 and f < -cfg.funding_max:
            return False
    return True


def position_size(atr_pct, cfg, mult=1.0):
    """Частка equity: ризик risk_pct до SL, обмежений max_pos."""
    stop_frac = cfg.sl_atr * atr_pct
    if not (stop_frac > 0):
        return 0.0
    return float(min(cfg.max_pos, cfg.risk_pct / stop_frac) * mult)


# ============================ СИМУЛЯЦІЯ УГОДИ ============================
def funding_per_bar(index, funding, cfg):
    """fund[k] = сума ставок funding, що розраховуються на закритті свічки k
    (open_k < t_funding <= open_k + dt). Позиція, яка тримається через подію, платить side*rate."""
    fund = np.zeros(len(index))
    if funding is None or len(funding) == 0 or len(index) == 0:
        return fund
    idx = index.values.astype("datetime64[ns]").astype("int64")
    ts = funding.index.values.astype("datetime64[ns]").astype("int64")
    dt = INTERVAL_SEC[cfg.interval] * 10**9
    k = np.searchsorted(idx, ts, side="left") - 1
    kk = np.clip(k, 0, None)
    valid = (k >= 0) & (ts <= idx[kk] + dt)
    np.add.at(fund, kk[valid], funding.to_numpy(dtype=float)[valid])
    return fund


def cost_dict(cfg):
    return {"fee": cfg.fee, "slippage": cfg.slippage, "spread": cfg.spread, "model_funding": cfg.model_funding}


def entry_levels(side, o_entry, atr_abs, sl_atr, tp_atr, slippage, spread):
    """Ціна входу (з прослизанням і половиною спреду) та рівні SL/TP."""
    half = spread / 2
    if side == 1:
        entry = o_entry * (1 + slippage + half)
        return entry, entry - sl_atr * atr_abs, entry + tp_atr * atr_abs
    entry = o_entry * (1 - slippage - half)
    return entry, entry + sl_atr * atr_abs, entry - tp_atr * atr_abs


def exec_trade(side, j0, entry, sl, tp, last_full, A, costs, partial=False):
    """Спільне ядро симуляції (бектест, мітки, live). j0 - перша свічка утримання (вхід по entry на її
    open), last_full - індекс свічки тайм-ауту. SL має пріоритет над TP в одній свічці; гепи на відкритті
    виконуються по open. Funding (A["fund"], якщо costs["model_funding"]) зараховується за свічки,
    які позиція провела повністю (для тайм-ауту - включно з закриттям останньої).
    partial=False: None, якщо угода ще не завершилась у даних. partial=True (live): SL/TP, що
    спрацювали раніше за тайм-аут, закривають угоду зараз; None = ще триває.
    MAE/MFE - максимальний несприятливий/сприятливий хід від entry (частки), R = net / відстань до SL."""
    o, h, l, c = A["o"], A["h"], A["l"], A["c"]
    n = len(o)
    if j0 > n - 1:
        return None
    if last_full > n - 1:
        if not partial:
            return None
        last = n - 1
    else:
        last = last_full
    half = costs["spread"] / 2
    exit_px, reason, j_exit = None, "time", last
    lows, highs = [], []
    for j in range(j0, last + 1):
        hit = None
        if side == 1:
            if j > j0 and o[j] <= sl:
                hit = (o[j], "sl_gap")
            elif j > j0 and o[j] >= tp:
                hit = (o[j], "tp_gap")
            elif l[j] <= sl:
                hit = (sl, "sl")
            elif h[j] >= tp:
                hit = (tp, "tp")
        else:
            if j > j0 and o[j] >= sl:
                hit = (o[j], "sl_gap")
            elif j > j0 and o[j] <= tp:
                hit = (o[j], "tp_gap")
            elif h[j] >= sl:
                hit = (sl, "sl")
            elif l[j] <= tp:
                hit = (tp, "tp")
        if hit is not None:
            exit_px, reason = hit
            j_exit = j
            if reason.endswith("_gap"):
                lows.append(exit_px)
                highs.append(exit_px)
            elif reason == "sl":      # далі за стоп позиція не доходить: екстремум обмежений рівнем SL
                if side == 1:
                    lows.append(sl)
                    highs.append(entry)
                else:
                    highs.append(sl)
                    lows.append(entry)
            else:                     # tp
                if side == 1:
                    highs.append(tp)
                    lows.append(l[j])
                else:
                    lows.append(tp)
                    highs.append(h[j])
            break
        lows.append(l[j])
        highs.append(h[j])
    if exit_px is None:
        if last < last_full:
            return None  # live: час ще не вичерпано, SL/TP не спрацювали
        exit_px = c[last]
    lo, hi = (min(lows), max(highs)) if lows else (entry, entry)
    if side == 1:
        mae, mfe = max(0.0, (entry - lo) / entry), max(0.0, (hi - entry) / entry)
        net = exit_px * (1 - costs["slippage"] - half) / entry - 1 - 2 * costs["fee"]
    else:
        mae, mfe = max(0.0, (hi - entry) / entry), max(0.0, (entry - lo) / entry)
        net = 1 - exit_px * (1 + costs["slippage"] + half) / entry - 2 * costs["fee"]
    fa = A.get("fund")
    if costs["model_funding"] and fa is not None:
        lf = j_exit if reason == "time" else j_exit - 1
        if lf >= j0:
            net -= side * float(np.sum(fa[j0:lf + 1]))
    risk = abs(entry - sl) / entry
    r = net / risk if risk > 0 else float("nan")
    return dict(net=net, j=j_exit, reason=reason, mae=mae, mfe=mfe, r=r, entry=entry, sl=sl, tp=tp, j0=j0)


def simulate_full(i, A, cfg, side=1, partial=False):
    """Сигнал на закритті свічки i -> вхід на open i+1, SL/TP за ATR, тайм-аут через horizon."""
    n = len(A["o"])
    if i + 1 > n - 1 or np.isnan(A["atr"][i]):
        return None
    entry, sl, tp = entry_levels(side, A["o"][i + 1], A["atr"][i], cfg.sl_atr, cfg.tp_atr,
                                 cfg.slippage, cfg.spread)
    return exec_trade(side, i + 1, entry, sl, tp, i + cfg.horizon, A, cost_dict(cfg), partial)


def simulate_trade(i, A, cfg, side=1, partial=False):
    """Скорочена форма simulate_full: (net, exit_idx, reason) або None."""
    r = simulate_full(i, A, cfg, side, partial)
    return None if r is None else (r["net"], r["j"], r["reason"])


def build_features(sol, btc, eth, funding, fg, tvl, macro, cfg):
    d = sol[["open", "high", "low", "close", "volume"]].copy()
    c = d["close"]
    d = d.join(trend_feats(d))
    d["rsi"] = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    d["atr_pct"] = atr(d) / c
    d["vol_z"] = (d["volume"] - d["volume"].rolling(50).mean()) / d["volume"].rolling(50).std()
    d["ema9"] = c.ewm(span=9, adjust=False).mean()
    d["ema21"] = c.ewm(span=21, adjust=False).mean()
    d["_i"] = np.arange(len(d), dtype=float)

    d = d.join(trend_feats(btc, "btc_").reindex(d.index)).join(trend_feats(eth, "eth_").reindex(d.index))
    d["btc_ret1_lag1"] = d["btc_ret1"].shift(1)
    d["btc_ret1_lag2"] = d["btc_ret1"].shift(2)
    d["rel_strength"] = d["ret12"] - d["btc_ret12"]
    d["corr48"] = d["ret1"].rolling(48).corr(d["btc_ret1"])
    d["beta48"] = d["ret1"].rolling(48).cov(d["btc_ret1"]) / d["btc_ret1"].rolling(48).var()
    extra = ["btc_ret1", "btc_ret3", "btc_ret12", "btc_ema_ratio", "btc_ret1_lag1", "btc_ret1_lag2",
             "eth_ret1", "eth_ret12", "rel_strength", "corr48", "beta48"]

    hr = d.index.hour + d.index.minute / 60
    d["hour_sin"] = np.sin(2 * np.pi * hr / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hr / 24)
    d["weekend"] = (d.index.day_of_week >= 5).astype(float)
    extra += ["hour_sin", "hour_cos", "weekend"]

    if funding is not None:
        d["funding"] = funding.reindex(d.index.union(funding.index)).ffill().reindex(d.index)
        d["funding_chg"] = d["funding"].diff(3)
        extra += ["funding", "funding_chg"]
    if fg is not None:
        d["fear_greed"] = daily_to_intraday(fg, d.index)
        extra.append("fear_greed")
    if tvl is not None:
        d["tvl_chg7d"] = daily_to_intraday(tvl.pct_change(7), d.index)
        extra.append("tvl_chg7d")
    for name, s in (macro or {}).items():
        d[f"{name}_ret5d"] = daily_to_intraday(s.pct_change(5), d.index)
        extra.append(f"{name}_ret5d")

    A = {"o": d["open"].to_numpy(), "h": d["high"].to_numpy(), "l": d["low"].to_numpy(),
         "c": d["close"].to_numpy(), "atr": (d["atr_pct"] * d["close"]).to_numpy(),
         "t": d.index.to_numpy()}
    A["fund"] = funding_per_bar(d.index, funding, cfg)

    for side in (1, -1):
        lab = np.full(len(d), np.nan)
        for i in range(len(d)):
            r = simulate_trade(i, A, cfg, side)
            if r is not None:
                lab[i] = 1.0 if r[0] > 0 else 0.0
        d[LABEL[side]] = lab

    dropped = [e for e in extra if e in d and d[e].notna().mean() <= 0.8]
    extra = [e for e in extra if e in d and d[e].notna().mean() > 0.8]
    return d, BASE, BASE + extra, A, dropped


# ============================ МОДЕЛІ ============================
class HGBTimeES(BaseEstimator, ClassifierMixin):
    """HistGradientBoosting з early stopping по ХРОНОЛОГІЧНОМУ validation-блоку
    (останні 20%, між train і validation - purge на gap рядків)."""

    def __init__(self, gap=4, max_iter=300, lr=0.05):
        self.gap = gap
        self.max_iter = max_iter
        self.lr = lr

    def _hgb(self, n_iter):
        return HistGradientBoostingClassifier(
            max_iter=n_iter, learning_rate=self.lr, max_depth=3, min_samples_leaf=50,
            l2_regularization=1.0, early_stopping=False, random_state=0)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n = len(X)
        cut = int(n * 0.8)
        tr_end = max(cut - self.gap, 0)
        best = 60
        if tr_end >= 100 and len(np.unique(y[:tr_end])) == 2 and len(np.unique(y[cut:])) == 2:
            m = self._hgb(self.max_iter).fit(X[:tr_end], y[:tr_end])
            losses = [log_loss(y[cut:], pr[:, 1], labels=[0, 1]) for pr in m.staged_predict_proba(X[cut:])]
            best = int(np.argmin(losses)) + 1
        self.best_iter_ = best
        self.model_ = self._hgb(best).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))


def make_model(cfg):
    if cfg.model == "hgb":
        return HGBTimeES(gap=cfg.horizon)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.3))


# ============================ WALK-FORWARD ============================
def fold_ranges(d, cfg):
    n = len(d)
    edges = np.linspace(int(n * cfg.min_train_frac), n, cfg.n_folds + 1).astype(int)
    return [(k, int(edges[k]), int(edges[k + 1])) for k in range(cfg.n_folds) if edges[k + 1] > edges[k]]


def train_slice(d, a, side, cfg):
    """Рядки навчання з purge: мітка i використовує дані до i+horizon."""
    idx = d["_i"].to_numpy()
    return d[d["_i"] <= idx[a] - 1 - cfg.horizon].dropna(subset=[LABEL[side]])


def walk_forward(d, feats, cfg, side=1):
    p = pd.Series(np.nan, index=d.index)
    fold = pd.Series(-1, index=d.index)
    lab = LABEL[side]
    for k, a, b in fold_ranges(d, cfg):
        train = train_slice(d, a, side, cfg)
        if train[lab].nunique() < 2 or len(train) < 100:
            continue
        m = make_model(cfg).fit(train[feats], train[lab])
        p.iloc[a:b] = m.predict_proba(d.iloc[a:b][feats])[:, 1]
        fold.iloc[a:b] = k
    return p, fold


def run_backtest(d, p, fold, A, cfg, side=1):
    trades, busy, eq = [], -1, 1.0
    guard = RiskGuard(cfg)
    for (ts, row), pp, fo in zip(d.iterrows(), p.to_numpy(), fold.to_numpy()):
        if np.isnan(pp):
            continue
        i = int(row["_i"])
        if i < busy:
            continue
        if not guard.allowed(ts):
            continue
        if not entry_signal(row, pp, cfg, side):
            continue
        res = simulate_full(i, A, cfg, side)
        if res is None:
            continue
        net, j, reason = res["net"], res["j"], res["reason"]
        size = position_size(row["atr_pct"], cfg)
        ret = size * net
        eq *= 1 + ret
        exit_ts = pd.Timestamp(A["t"][j])
        guard.on_close(exit_ts, ret)
        trades.append({"time": ts, "exit_time": exit_ts, "side": name_of(side),
                       "p": float(pp), "size": size, "net_unit": net, "ret": ret,
                       "mae": res["mae"], "mfe": res["mfe"], "r": res["r"],
                       "reason": reason, "fold": int(fo), "equity": eq})
        busy = j
    return pd.DataFrame(trades)


def drawdowns(tr):
    """(dd_close, dd_intra). Крива equity починається зі СТАРТОВОГО капіталу 1.0, тому збиток першої
    угоди враховується. dd_intra додатково враховує найгіршу точку кожної позиції: equity_до * (1 - size * MAE)
    (MAE береться від ціни входу, без комісій - це наближення)."""
    r = tr["ret"].to_numpy(dtype=float)
    eq = np.r_[1.0, np.cumprod(1 + r)]
    peak = np.maximum.accumulate(eq)
    dd_close = float((eq / peak - 1).min())
    mae = tr["mae"].to_numpy(dtype=float) if "mae" in tr else np.zeros(len(r))
    size = tr["size"].to_numpy(dtype=float) if "size" in tr else np.ones(len(r))
    trough = eq[:-1] * (1 - size * np.nan_to_num(mae))
    dd_intra = min(dd_close, float((trough / peak[:-1] - 1).min()))
    return dd_close, dd_intra


def trade_metrics(tr, hold):
    base = dict(n=0, win=0.0, avg=0.0, total=0.0, pf=0.0, dd=0.0, dd_intra=0.0, pos_folds=0.0, folds=0,
                avg_r=0.0, avg_mae=0.0, avg_mfe=0.0, hold=hold)
    if tr.empty:
        return base
    r = tr["ret"]
    eq = (1 + r).cumprod()
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    by_fold = tr.groupby("fold")["ret"].apply(lambda x: (1 + x).prod() - 1)
    dd_close, dd_intra = drawdowns(tr)
    base.update(n=len(r), win=float((tr["net_unit"] > 0).mean()), avg=float(r.mean()),
                total=float(eq.iloc[-1] - 1),
                pf=float(gains / losses) if losses > 0 else float("inf"),
                dd=dd_close, dd_intra=dd_intra,
                pos_folds=float((by_fold > 0).mean()), folds=len(by_fold),
                avg_r=float(tr["r"].mean()) if "r" in tr else 0.0,
                avg_mae=float(tr["mae"].mean()) if "mae" in tr else 0.0,
                avg_mfe=float(tr["mfe"].mean()) if "mfe" in tr else 0.0)
    return base


def model_quality(y, p, thr):
    m = y.notna() & p.notna()
    yy, pp = y[m].astype(int), p[m]
    q = dict(n=int(m.sum()), base=float(yy.mean()) if len(yy) else np.nan,
             auc=np.nan, brier=np.nan, bss=np.nan, prec=np.nan, rec=np.nan, n_pred=0, bins=None)
    if len(yy) == 0 or yy.nunique() < 2:
        return q
    q["auc"] = float(roc_auc_score(yy, pp))
    q["brier"] = float(brier_score_loss(yy, pp))
    q["bss"] = 1 - q["brier"] / (q["base"] * (1 - q["base"]))
    pred = (pp >= thr).astype(int)
    q["n_pred"] = int(pred.sum())
    q["prec"] = float(precision_score(yy, pred, zero_division=0))
    q["rec"] = float(recall_score(yy, pred, zero_division=0))
    b = pd.cut(pp, [0, .4, .45, .5, .55, .6, 1.0])
    q["bins"] = pd.DataFrame({"p": pp, "y": yy, "b": b}).groupby("b", observed=True).agg(
        n=("y", "size"), pred=("p", "mean"), real=("y", "mean"))
    return q


def evaluate(d, feats, A, cfg, side=1):
    p, fold = walk_forward(d, feats, cfg, side)
    oos = p.notna()
    tr = run_backtest(d, p, fold, A, cfg, side)
    if oos.any():
        i0 = int(d.loc[oos, "_i"].iloc[0])
        hold = A["c"][-1] / A["o"][i0 + 1] - 1 - 2 * cfg.fee
    else:
        hold = 0.0
    return dict(p=p, trades=tr, m=trade_metrics(tr, hold),
                q=model_quality(d[LABEL[side]], p, cfg.thr), n_oos=int(oos.sum()),
                t0=d.index[oos.to_numpy()][0] if oos.any() else None)


def gate(m, q, cfg):
    """Повертає ('pass'|'soft'|'fail', причини). Жорсткі провали ніколи не пом'якшуються.
    Просадка (з урахуванням MAE) - жорсткий критерій."""
    hard, soft = [], []
    if m["n"] < cfg.min_trades:
        hard.append(f"мало OOS-угод: {m['n']} < {cfg.min_trades}")
    if m["total"] <= 0:
        hard.append(f"OOS-результат не додатний ({m['total']*100:+.2f}% equity)")
    if not (q["auc"] >= cfg.min_auc):
        hard.append(f"ROC-AUC {q['auc']:.3f} < {cfg.min_auc}" if pd.notna(q["auc"]) else "ROC-AUC не визначено")
    if not (q["bss"] > 0):
        hard.append("Brier не краще за базову частоту")
    if m["dd_intra"] < -cfg.max_dd:
        hard.append(f"просадка (з урахуванням MAE) {m['dd_intra']*100:.1f}% глибша за -{cfg.max_dd*100:.0f}%")
    if m["pf"] < cfg.min_pf:
        (soft if m["pf"] >= 1.0 else hard).append(f"profit factor {m['pf']:.2f} < {cfg.min_pf}")
    if m["folds"] and m["pos_folds"] < cfg.min_pos_folds:
        soft.append(f"прибуткових фолдів {m['pos_folds']*100:.0f}% < {cfg.min_pos_folds*100:.0f}%")
    if hard:
        return "fail", hard + soft
    if soft:
        return ("soft" if cfg.soft_gate else "fail"), soft
    return "pass", []


# ============================ ВАЖЛИВІСТЬ ОЗНАК ============================
def perm_importance(model, X, y, n_rep=5, seed=0):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for c in X.columns:
        drops = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out[c] = float(np.mean(drops))
    return base, pd.Series(out).sort_values(ascending=False)


def print_importance(dd, feats, cfg, side, final_model):
    lab = LABEL[side]
    fr = fold_ranges(dd, cfg)
    if not fr:
        return
    _, a, b = fr[-1]
    train = train_slice(dd, a, side, cfg)
    test = dd.iloc[a:b].dropna(subset=[lab])
    if train[lab].nunique() < 2 or test[lab].nunique() < 2:
        return
    m = make_model(cfg).fit(train[feats], train[lab])
    base_auc, imp = perm_importance(m, test[feats], test[lab].astype(int))
    print(f"Permutation importance (падіння AUC, останній OOS-фолд, AUC {base_auc:.3f}): "
          + ", ".join(f"{n} {v:+.3f}" for n, v in imp.head(6).items()))
    if cfg.model == "logit":
        coefs = pd.Series(final_model.named_steps["logisticregression"].coef_[0], index=feats)
        top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(5)
        print("Коефіцієнти logit (стандартизовані): " + ", ".join(f"{n} {v:+.2f}" for n, v in top.items()))


# ============================ ЯКІСТЬ ДАНИХ ============================
def data_quality(d, dd, cfg, now_ms, last_close_ms, feats, dropped=()):
    sec = INTERVAL_SEC[cfg.interval]
    ok, notes = True, []
    steps = d.index.to_series().diff().dropna() / pd.Timedelta(seconds=sec)
    missing = int((steps - 1).clip(lower=0).round().sum())
    frac = missing / (len(d) + missing) if len(d) else 1.0
    if missing:
        notes.append(f"пропущено свічок: {missing} ({frac*100:.2f}%)")
    if frac > cfg.max_gap_frac:
        ok = False
        notes.append("  ! забагато пропусків")
    age = (now_ms - last_close_ms) / 1000 / sec
    notes.append(f"вік останньої закритої свічки: {age:.2f} інтервалу")
    if age > cfg.max_stale_bars:
        ok = False
        notes.append("  ! дані застарілі")
    if len(dd) == 0 or dd.index[-1] != d.index[-1]:
        ok = False
        notes.append("  ! остання свічка має NaN в ознаках (аналіз був би на старих даних)")
    nan = d[list(feats)].tail(500).isna().mean()
    bad = nan[nan > 0.05]
    if len(bad):
        notes.append("NaN>5% (останні 500): " + ", ".join(f"{k} {v*100:.0f}%" for k, v in bad.items()))
    notes.append(f"відкинуто рядків через NaN/прогрів: {len(d) - len(dd)} з {len(d)}")
    if dropped:
        notes.append("виключено ознаки (покриття <80%): " + ", ".join(dropped))
    return ok, notes


# ============================ GUARD / HEALTH / PAPER-ПОРТФЕЛЬ ============================
class RiskGuard:
    """Cooldown після збиткової угоди + пауза після серії збитків підряд.
    Працює в timestamps відкриття свічок, тому однаково в бектесті та live.
    Вхід на свічці з відкриттям ts дозволений, якщо ts >= blocked_until
    (blocked_until = відкриття свічки виходу + N свічок)."""

    def __init__(self, cfg, blocked_until=None, streak=0):
        self.cfg = cfg
        self.dt = pd.Timedelta(seconds=INTERVAL_SEC[cfg.interval])
        self.blocked_until = blocked_until
        self.streak = streak

    def allowed(self, ts):
        return self.blocked_until is None or pd.Timestamp(ts) >= self.blocked_until

    def _block(self, until):
        if self.blocked_until is None or until > self.blocked_until:
            self.blocked_until = until

    def on_close(self, exit_ts, ret):
        exit_ts = pd.Timestamp(exit_ts)
        if ret < 0:
            self.streak += 1
            if self.cfg.cooldown_bars > 0:
                self._block(exit_ts + self.cfg.cooldown_bars * self.dt)
            if self.cfg.max_consec_losses > 0 and self.streak >= self.cfg.max_consec_losses:
                self._block(exit_ts + self.cfg.streak_pause_bars * self.dt)
                self.streak = 0
        else:
            self.streak = 0

    @classmethod
    def from_pf(cls, pf, cfg):
        bu = pd.Timestamp(pf["blocked_until"]) if pf.get("blocked_until") else None
        return cls(cfg, bu, int(pf.get("streak", 0)))

    def to_pf(self, pf):
        pf["blocked_until"] = None if self.blocked_until is None else self.blocked_until.isoformat()
        pf["streak"] = int(self.streak)


def new_health():
    return {"fail_streak": 0, "disabled": False, "since_probe": 0}


def should_evaluate(h, cfg):
    """Вимкнена сторона не оцінюється, окрім пробної перевірки раз на reprobe_every перенавчань."""
    if cfg.disable_after_fails <= 0 or not h["disabled"]:
        return True
    return h["since_probe"] >= cfg.reprobe_every


def health_skip(h):
    h["since_probe"] += 1


def update_health(h, status, cfg):
    """status - результат реальної оцінки (pass|soft|fail).
    Повертає: enabled | disabled | reenabled | probe_failed."""
    if cfg.disable_after_fails <= 0:
        return "enabled"
    if status in ("pass", "soft"):
        was = h["disabled"]
        h.update(fail_streak=0, disabled=False, since_probe=0)
        return "reenabled" if was else "enabled"
    if h["disabled"]:
        h["since_probe"] = 0
        return "probe_failed"
    h["fail_streak"] += 1
    if h["fail_streak"] >= cfg.disable_after_fails:
        h.update(disabled=True, since_probe=0)
        return "disabled"
    return "enabled"


def new_pf(cfg):
    return {"equity": float(cfg.equity), "start_equity": float(cfg.equity), "peak": float(cfg.equity),
            "position": None, "streak": 0, "blocked_until": None, "n_closed": 0,
            "halted": None, "paused_until": None, "day": None, "day_start_equity": float(cfg.equity)}


def load_pf(cfg, reset=False):
    """Пошкоджений файл портфеля НЕ замінюється новим мовчки: це б обнулило equity і втратило позицію."""
    ensure_dirs()
    if not reset and PF_FILE.exists():
        try:
            with open(PF_FILE, encoding="utf-8") as f:
                pf = json.load(f)
        except Exception as e:
            raise RuntimeError(f"{PF_FILE} не прочитано ({e}). Перевірте файл вручну; "
                               f"щоб почати заново, запустіть з --reset-portfolio")
        for k, v in new_pf(cfg).items():
            pf.setdefault(k, v)
        return pf
    return new_pf(cfg)


def save_pf(pf):
    ensure_dirs()
    tmp = PF_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(pf, f, indent=1)
    tmp.replace(PF_FILE)


def append_csv(path, row):
    ensure_dirs()
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def log_event(event, detail, bar_time=None):
    append_csv(REPORTS / "live_events.csv",
               {"time": pd.Timestamp.now("UTC").isoformat(), "bar_time": bar_time, "event": event, "detail": detail})


def _halt(pf, reason, ts):
    if not pf.get("halted"):
        pf["halted"] = {"reason": reason, "since": pd.Timestamp(ts).isoformat()}


def roll_day(pf, ts):
    day = pd.Timestamp(ts).strftime("%Y-%m-%d")
    if pf.get("day") != day:
        pf["day"] = day
        pf["day_start_equity"] = float(pf["equity"])


def kill_eval(pf, ts, cfg):
    """Kill switch. kill_dd: просадка від піку -> halt до --resume-portfolio. kill_day_loss: збиток за
    UTC-добу -> пауза до кінця доби. Повертає список нових подій (event, detail). Відкриту позицію
    не чіпає: її закриють SL/TP/тайм-аут."""
    ev = []
    dd = pf["equity"] / pf["peak"] - 1
    if cfg.kill_dd > 0 and dd <= -cfg.kill_dd and not pf.get("halted"):
        reason = f"просадка {dd*100:.1f}% від піку >= {cfg.kill_dd*100:.1f}%"
        pf["halted"] = {"reason": reason, "since": pd.Timestamp(ts).isoformat()}
        ev.append(("KILL_SWITCH", reason))
    if cfg.kill_day_loss > 0:
        dl = pf["equity"] / pf["day_start_equity"] - 1
        if dl <= -cfg.kill_day_loss:
            until = pd.Timestamp(ts).normalize() + pd.Timedelta(days=1)
            cur = pd.Timestamp(pf["paused_until"]) if pf.get("paused_until") else None
            if cur is None or until > cur:
                pf["paused_until"] = until.isoformat()
                ev.append(("DAY_LOSS_PAUSE", f"збиток за добу {dl*100:.1f}% >= {cfg.kill_day_loss*100:.1f}%: входи призупинено до {until}"))
    return ev


def _close_bookkeeping(pf, pos, net, exit_ts, reason, cfg, extra=None):
    ret = float(pos["size"] * net)
    before = float(pf["equity"])
    pf["equity"] = before * (1 + ret)
    pf["peak"] = max(float(pf["peak"]), pf["equity"])
    pf["n_closed"] = int(pf.get("n_closed", 0)) + 1
    g = RiskGuard.from_pf(pf, cfg)
    g.on_close(exit_ts, ret)
    g.to_pf(pf)
    pf["position"] = None
    trade = {"signal_time": pos["signal_time"], "entry_time": pos.get("entry_time"),
             "exit_time": pd.Timestamp(exit_ts).isoformat(), "side": name_of(pos["side"]), "p": pos.get("p"),
             "size": pos["size"], "entry_price": pos.get("entry_price"), "sl": pos.get("sl"), "tp": pos.get("tp"),
             "net_unit": float(net), "ret": ret, "reason": reason,
             "equity_before": before, "equity_after": pf["equity"]}
    if extra:
        trade.update(extra)
    return trade


def portfolio_update(pf, d, A, cfg):
    """Рухає paper-позицію за закритими свічками, використовуючи ЗБЕРЕЖЕНІ при вході параметри
    (entry, SL, TP, horizon, комісії), а не поточний конфіг. Повертає (trade|None, status):
    flat | pending | open | closed | unresolved. Позиція НІКОЛИ не видаляється автоматично:
    якщо її не можна вирішити - halt і ручне рішення (--close-position / --cancel-position)."""
    pos = pf.get("position")
    if not pos:
        return None, "flat"
    pr = pos["params"]
    dt = pd.Timedelta(seconds=INTERVAL_SEC[pr["interval"]])
    entry_ts = pd.Timestamp(pos["signal_time"]) + dt
    if entry_ts > d.index[-1]:
        return None, "pending"
    j0 = int(d.index.get_indexer([entry_ts])[0])
    if j0 < 0:
        _halt(pf, "відкриту позицію неможливо вирішити: свічки входу немає у вікні даних (потрібне ручне рішення)",
              d.index[-1])
        return None, "unresolved"
    if pos.get("entry_price") is None:   # перша свічка після сигналу: фіксуємо вхід і рівні
        entry, sl, tp = entry_levels(pos["side"], float(A["o"][j0]), pos["atr_abs"], pr["sl_atr"], pr["tp_atr"],
                                     pr["slippage"], pr["spread"])
        pos.update(entry_time=entry_ts.isoformat(), entry_price=float(entry), sl=float(sl), tp=float(tp))
    last_full = j0 + int(pr["horizon"]) - 1
    res = exec_trade(pos["side"], j0, pos["entry_price"], pos["sl"], pos["tp"], last_full, A, pr, partial=True)
    if res is None:
        return None, "open"
    exit_ts = pd.Timestamp(A["t"][res["j"]])
    trade = _close_bookkeeping(pf, pos, res["net"], exit_ts, res["reason"], cfg,
                               {"mae": res["mae"], "mfe": res["mfe"], "r": res["r"]})
    return trade, "closed"


def portfolio_try_open(pf, ts, side, size, p, mult, cfg, atr_abs):
    """Відкриває paper-позицію, якщо немає відкритої, kill switch/пауза/guard дозволяють.
    Параметри угоди фіксуються тут. Повертає (ok, причина)."""
    if pf.get("halted"):
        return False, f"KILL SWITCH: {pf['halted']['reason']}"
    if pf.get("position"):
        return False, "позиція вже відкрита"
    pu = pf.get("paused_until")
    if pu and pd.Timestamp(ts) < pd.Timestamp(pu):
        return False, f"денний ліміт збитку: пауза до {pu}"
    g = RiskGuard.from_pf(pf, cfg)
    if not g.allowed(ts):
        return False, f"cooldown/пауза до {g.blocked_until}"
    if not size > 0:
        return False, "нульовий розмір"
    if not (atr_abs is not None and atr_abs > 0):
        return False, "ATR недоступний"
    pf["position"] = {
        "signal_time": pd.Timestamp(ts).isoformat(), "side": int(side), "size": float(size),
        "p": float(p), "mult": float(mult), "atr_abs": float(atr_abs),
        "params": {"sl_atr": cfg.sl_atr, "tp_atr": cfg.tp_atr, "horizon": cfg.horizon, "interval": cfg.interval,
                   "fee": cfg.fee, "slippage": cfg.slippage, "spread": cfg.spread,
                   "model_funding": cfg.model_funding},
        "entry_time": None, "entry_price": None, "sl": None, "tp": None}
    return True, "ok"


def manual_close(pf, price, now_ts, cfg):
    """Ручне закриття позиції за фактичною ціною. Funding не враховується."""
    pos = pf.get("position")
    if not pos:
        raise ValueError("немає відкритої позиції")
    if pos.get("entry_price") is None:
        raise ValueError("вхід ще не зафіксовано: позицію можна лише скасувати (--cancel-position)")
    net = pos["side"] * (float(price) / pos["entry_price"] - 1) - 2 * pos["params"]["fee"]
    risk = abs(pos["entry_price"] - pos["sl"]) / pos["entry_price"]
    return _close_bookkeeping(pf, pos, net, now_ts, "manual", cfg,
                              {"mae": float("nan"), "mfe": float("nan"), "r": net / risk if risk > 0 else float("nan")})


def manual_cancel(pf):
    """Скасування позиції, вхід якої ще не зафіксовано (PnL не виникає)."""
    pos = pf.get("position")
    if not pos:
        raise ValueError("немає відкритої позиції")
    if pos.get("entry_price") is not None:
        raise ValueError("вхід уже зафіксовано: закрийте позицію за ціною (--close-position ЦІНА)")
    pf["position"] = None
    return pos


def resume_portfolio(pf):
    """Знімає halt і денну паузу; пік скидається до поточного equity (інакше halt спрацював би одразу)."""
    was = (pf.get("halted"), pf.get("paused_until"))
    pf["halted"], pf["paused_until"] = None, None
    pf["peak"] = float(pf["equity"])
    return was


def manual_command(cfg, ns):
    pf = load_pf(cfg)
    now_ts = pd.Timestamp.now("UTC").tz_localize(None)
    try:
        if ns.close_position is not None:
            trade = manual_close(pf, ns.close_position, now_ts, cfg)
            append_csv(REPORTS / "live_trades.csv", trade)
            log_event("MANUAL_CLOSE", f"ціна {ns.close_position}; {pc(trade['ret'])} equity")
            print(f"Позицію закрито вручну за {ns.close_position}: {pc(trade['ret'])} equity, "
                  f"equity {trade['equity_after']:.2f}")
        if ns.cancel_position:
            pos = manual_cancel(pf)
            log_event("MANUAL_CANCEL", f"скасовано позицію із сигналу {pos['signal_time']}")
            print(f"Позицію із сигналу {pos['signal_time']} скасовано (вхід не фіксувався, PnL немає)")
        if ns.resume_portfolio:
            was = resume_portfolio(pf)
            log_event("RESUME", f"було halted={was[0]}, paused_until={was[1]}; пік скинуто до {pf['equity']:.2f}")
            print(f"Kill switch/паузу знято; пік скинуто до поточного equity {pf['equity']:.2f}")
    except ValueError as e:
        print("Помилка:", e)
        raise SystemExit(1)
    save_pf(pf)


# ============================ СУМІСНІСТЬ ОЗНАК ML ============================
def env_versions():
    return {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}


def feat_hash(feats):
    return hashlib.sha1("|".join(feats).encode("utf-8")).hexdigest()[:12]


def check_features(state, dd):
    """Модель заморожена на своєму наборі ознак. Повертає (ok, причина). Не ок, якщо хеш не збігається,
    ознаки відсутні або в останньому рядку NaN (HGB тихо проковтнув би NaN і дав хибний прогноз)."""
    feats = state["feats"]
    if state.get("feat_hash") != feat_hash(feats):
        return False, "хеш набору ознак не збігається зі збереженим станом"
    if len(dd) == 0:
        return False, "немає даних"
    missing = [f for f in feats if f not in dd.columns]
    if missing:
        return False, "відсутні ознаки: " + ", ".join(missing)
    nan = [f for f in feats if pd.isna(dd[f].iloc[-1])]
    if nan:
        return False, "NaN в останньому рядку: " + ", ".join(nan)
    return True, ""


# ============================ СТАН / РІШЕННЯ ============================
def cfg_key(cfg):
    skip = {"equity", "retrain_every", "kill_dd", "kill_day_loss", "funding_max_age_h", "daily_max_age_h"}
    return json.dumps({k: v for k, v in asdict(cfg).items() if k not in skip}, sort_keys=True)


def load_state():
    f = CACHE / "state_v6.joblib"
    if not f.exists():
        return None
    try:
        st = joblib.load(f)
    except Exception as e:
        print(f"[!] state_v6.joblib не прочитано ({e}); модель буде перенавчено")
        return None
    cur, old = env_versions(), st.get("versions") or {}
    bad = [k for k in ("sklearn", "numpy") if old.get(k) != cur[k]]
    if bad:
        print("[!] версії бібліотек змінились (" + ", ".join(f"{k} {old.get(k)} -> {cur[k]}" for k in bad)
              + "); збережену модель відкинуто, буде перенавчання")
        return None
    return st


def decide(row, probs, gates, cfg, dq_ok=True):
    """Єдине рішення. probs/gates: {side: ...}. Повертає (decision, side, формальний_сигнал, множник).
    Закритий gate або погані дані завжди дають NO-TRADE."""
    if not dq_ok:
        return "NO-TRADE", 0, False, 0.0
    sides = list(probs)
    sigs = {s: entry_signal(row, probs[s], cfg, s) for s in sides}
    for s in sides:
        if sigs[s]:
            st = gates[s]
            if st == "pass":
                return name_of(s), s, True, 1.0
            if st == "soft":
                return name_of(s), s, True, cfg.soft_mult
            return "NO-TRADE", s, True, 0.0
    open_ = any(gates[s] in ("pass", "soft") for s in sides)
    return ("WAIT" if open_ else "NO-TRADE"), 0, False, 0.0


def log_decision(ts, row, probs, score, decision, sig, gates, size, action="-", equity=float("nan")):
    new = not LOG.exists()
    action = str(action).replace(",", ";")
    with open(LOG, "a", encoding="utf-8") as f:
        if new:
            f.write("bar_time,close,p_long,p_short,score,funding,formal_signal,gate_long,gate_short,"
                    "decision,size,action,equity\n")
        f.write(f"{ts},{row['close']:.4f},{probs.get(1, float('nan')):.4f},{probs.get(-1, float('nan')):.4f},"
                f"{score},{row.get('funding', np.nan)},{int(sig)},{gates.get(1, '-')},{gates.get(-1, '-')},"
                f"{decision},{size:.4f},{action},{equity:.2f}\n")


# ============================ ЗВІТИ ============================
def pc(x):
    return f"{x*100:+.1f}%"


def lag_line(d):
    parts = [f"k={k}:{d['ret1'].corr(d['btc_ret1'].shift(k)):+.3f}" for k in range(5)]
    return "Лаг BTC->SOL (кореляція ret SOL(t) з BTC(t-k)): " + " ".join(parts)


def print_eval_table(nm, rb, rf):
    print(f"\nOOS {nm}: {rf['n_oos']} свічок з {rf['t0']} (однакові для обох моделей)")
    print(f"{'модель':<18}{'AUC':>6}{'BSS':>7}{'угод':>6}{'win%':>6}{'PF':>6}{'avgR':>7}{'equity':>8}{'DD інтра':>10}{'+фолдів':>9}")
    for name, r in (("тільки SOL", rb), ("+ зовнішні", rf)):
        m, q = r["m"], r["q"]
        print(f"{name:<18}{q['auc']:>6.3f}{q['bss']:>7.3f}{m['n']:>6}{m['win']*100:>6.0f}"
              f"{m['pf']:>6.2f}{m['avg_r']:>7.2f}{pc(m['total']):>8}{pc(m['dd_intra']):>10}{m['pos_folds']*100:>8.0f}%")
    m = rf["m"]
    print(f"{'hold long (довідка)':<18}{'':>37}{pc(m['hold']):>8}")
    if m["n"]:
        print(f"Повна модель: середній MAE {m['avg_mae']*100:.2f}% | MFE {m['avg_mfe']*100:.2f}% | "
              f"DD по закритих {pc(m['dd'])} | DD з MAE {pc(m['dd_intra'])}")


def print_calibration(q, cfg):
    print(f"\nКалібрування: precision={q['prec']:.2f} recall={q['rec']:.2f} при P>={cfg.thr} "
          f"({q['n_pred']} сигналів); базова частота плюсових угод {q['base']*100:.1f}%")
    if q["bins"] is not None:
        print("  інтервал P      угод   пророк.  факт")
        for b, r in q["bins"].iterrows():
            print(f"  {str(b):<14}{int(r['n']):>6}{r['pred']*100:>8.1f}%{r['real']*100:>7.1f}%")


def save_reports(nm, res, cfg, ts, status):
    ensure_dirs()
    tr, q, m = res["trades"], res["q"], res["m"]
    tr.to_csv(REPORTS / f"trades_{nm}_latest.csv", index=False)
    if not tr.empty:
        tr[["exit_time", "equity"]].to_csv(REPORTS / f"equity_{nm}_latest.csv", index=False)
    if q["bins"] is not None:
        q["bins"].to_csv(REPORTS / f"calibration_{nm}_latest.csv")
    if HAS_MPL:
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        bins = q["bins"]
        ax[0].plot([0, 1], [0, 1], "--", color="gray")
        if bins is not None and len(bins):
            ax[0].plot(bins["pred"], bins["real"], "o-")
            for _, r in bins.iterrows():
                ax[0].annotate(f"n={int(r['n'])}", (r["pred"], r["real"]), fontsize=7)
        ax[0].set_xlim(0, 1)
        ax[0].set_ylim(0, 1)
        ax[0].set_xlabel("прогноз P")
        ax[0].set_ylabel("фактична частота")
        ax[0].set_title(f"Калібрування {nm}")
        if not tr.empty:
            ax[1].plot(pd.to_datetime(tr["exit_time"]), tr["equity"])
        ax[1].set_title(f"OOS equity {nm}")
        ax[1].tick_params(axis="x", rotation=30)
        fig.tight_layout()
        fig.savefig(REPORTS / f"{nm}_latest.png", dpi=120)
        plt.close(fig)
    hist = REPORTS / "retrain_history.csv"
    new = not hist.exists()
    with open(hist, "a") as f:
        if new:
            f.write("bar_time,side,model,n_trades,equity_ret,pf,max_dd,auc,bss,status\n")
        f.write(f"{ts},{nm},{cfg.model},{m['n']},{m['total']:.5f},{m['pf']:.3f},{m['dd_intra']:.4f},"
                f"{q['auc']:.4f},{q['bss']:.4f},{status}\n")


def retrain(dd, base, full, A, cfg, health=None):
    health = {} if health is None else health
    sides = [1, -1] if cfg.allow_short else [1]
    models, gates, why = {}, {}, {}
    ts = dd.index[-1]
    for side in sides:
        nm, lab = name_of(side), LABEL[side]
        h = health.setdefault(side, new_health())
        if not should_evaluate(h, cfg):
            health_skip(h)
            left = max(cfg.reprobe_every - h["since_probe"], 0) + 1
            gates[side] = "off"
            why[side] = [f"сторону вимкнено після {cfg.disable_after_fails} невдалих перевірок підряд"]
            print(f"\n--- {nm}: ВИМКНЕНО динамічно (пробна перевірка через {left} перенавчань) ---")
            continue
        print(f"\n--- {nm}: перенавчання та OOS-перевірка (модель: {cfg.model}) ---")
        rb = evaluate(dd, base, A, cfg, side)
        rf = evaluate(dd, full, A, cfg, side)  # ті самі dd -> ті самі свічки й фолди
        print_eval_table(nm, rb, rf)
        print_calibration(rf["q"], cfg)
        status, w = gate(rf["m"], rf["q"], cfg)
        label = {"pass": "ПРОЙДЕНО", "soft": f"ЧАСТКОВО (розмір x{cfg.soft_mult})", "fail": "НЕ ПРОЙДЕНО"}[status]
        print(f"\nGate {nm}: {label}")
        for x in w:
            print("  -", x)
        event = update_health(h, status, cfg)
        if event == "disabled":
            print(f"  ! {nm} ВИМКНЕНО: gate не пройдено {h['fail_streak']} перенавчань підряд; "
                  f"пробна перевірка раз на {cfg.reprobe_every} перенавчань")
        elif event == "probe_failed":
            print(f"  пробна перевірка {nm} не пройдена: сторона залишається вимкненою")
        elif event == "reenabled":
            print(f"  {nm}: пробна перевірка пройдена, сторону знову ввімкнено")
        elif status == "fail" and cfg.disable_after_fails > 0:
            print(f"  fail {h['fail_streak']}/{cfg.disable_after_fails} підряд")
        off = event in ("disabled", "probe_failed")
        save_reports(nm, rf, cfg, ts, status + ("/off" if off else ""))
        if off:
            gates[side], why[side] = "off", w
            continue
        train = dd.dropna(subset=[lab])
        model = make_model(cfg).fit(train[full], train[lab])
        if cfg.model == "hgb":
            print(f"HGB: early stopping -> {model.best_iter_} ітерацій")
        print_importance(dd, full, cfg, side, model)
        models[side], gates[side], why[side] = model, status, w
    if HAS_MPL:
        print(f"\nЗвіти збережено в {REPORTS}/ (trades, equity, calibration, *_latest.png, retrain_history.csv)")
    else:
        print(f"\nЗвіти збережено в {REPORTS}/ (CSV; для PNG встановіть matplotlib)")
    return dict(key=cfg_key(cfg), models=models, feats=list(full), feat_hash=feat_hash(full),
                versions=env_versions(), trained_at=ts, gates=gates, why=why, health=health)


def analyze(cfg, force=False, reset_pf=False):
    ensure_dirs()
    now = server_now_ms()
    sol = load_klines("SOLUSDT", cfg.interval, cfg.bars, now)
    btc = load_klines("BTCUSDT", cfg.interval, cfg.bars, now)
    eth = load_klines("ETHUSDT", cfg.interval, cfg.bars, now)
    funding = cached("funding", 1800, _funding, cfg.funding_max_age_h * 3600)
    fg = cached("fng", 6 * 3600, _fng, cfg.daily_max_age_h * 3600)
    tvl = cached("tvl", 6 * 3600, _tvl, cfg.daily_max_age_h * 3600)
    macro = cached("macro", 6 * 3600, _macro, cfg.daily_max_age_h * 3600)
    dom = cached("dominance", 1800, _dominance, 6 * 3600)

    d, base, full, A, dropped = build_features(sol, btc, eth, funding, fg, tvl, macro, cfg)
    dd = d.dropna(subset=full + ["ema9", "ema21", "atr_pct"])
    dq_ok, dq_notes = data_quality(d, dd, cfg, now, int(sol["close_time"].iloc[-1]), full, dropped)
    if len(dd) < 500:
        raise RuntimeError(f"замало даних після очищення: {len(dd)} рядків")
    last_ts, last = dd.index[-1], dd.iloc[-1]
    state = load_state()
    pf = load_pf(cfg, reset_pf)
    if reset_pf:
        save_pf(pf)
        print(f"Портфель скинуто: стартовий equity {pf['equity']:.2f} USDT")

    key_ok = state is not None and state["key"] == cfg_key(cfg)
    if key_ok and state.get("last_bar") == last_ts and not force:
        print(f"[{pd.Timestamp.now('UTC'):%H:%M:%S}] нової закритої свічки немає (остання {last_ts}), пропуск")
        return

    compat_ok, compat_why = (check_features(state, dd) if key_ok else (True, ""))
    need = force or not key_ok or int((dd.index > state["trained_at"]).sum()) >= cfg.retrain_every
    if need and not force and key_ok and not compat_ok:
        print(f"[!] планове перенавчання відкладено: {compat_why}. Модель лишається замороженою, "
              f"доки дані не повернуться (--force-retrain дозволяє змінити набір ознак свідомо)")
        need = False

    dt = pd.Timedelta(seconds=INTERVAL_SEC[cfg.interval])
    print(f"\n=== SOLUSDT [{cfg.interval}] остання ЗАКРИТА свічка: відкриття {last_ts}, закрита {last_ts + dt} UTC ===")
    ctx = [f"ціна {last['close']:.3f}", f"RSI {last['rsi']:.1f}", f"ATR {last['atr_pct']*100:.2f}%",
           f"BTC12 {pc(last['btc_ret12'])}", f"SOL12 {pc(last['ret12'])}",
           f"corr48 {last['corr48']:.2f}", f"beta48 {last['beta48']:.2f}"]
    if dom:
        ctx.append(f"dom.BTC {dom:.1f}%")
    if "funding" in dd and pd.notna(last["funding"]):
        ctx.append(f"funding {last['funding']*100:.4f}%")
    if "fear_greed" in dd and pd.notna(last["fear_greed"]):
        ctx.append(f"F&G {last['fear_greed']:.0f}")
    if "tvl_chg7d" in dd and pd.notna(last["tvl_chg7d"]):
        ctx.append(f"TVL7д {pc(last['tvl_chg7d'])}")
    print(" | ".join(ctx))
    print("Якість даних:", "OK" if dq_ok else "ПРОБЛЕМА")
    for n in dq_notes:
        print("  ", n)
    if cfg.model_funding:
        if funding is None or len(funding) == 0:
            print("   funding НЕ моделюється в PnL (немає даних): результати без цієї вартості")
        else:
            cov = float((dd.index >= funding.index.min()).mean())
            print(f"   funding у PnL: з {funding.index.min()} (покриття {cov*100:.0f}% свічок"
                  + ("; решта без funding" if cov < 0.999 else "") + ")")

    # --- paper-портфель: нова доба, закриття вирішеної позиції, kill switch ---
    was_halted = bool(pf.get("halted"))
    roll_day(pf, last_ts)
    trade, pstatus = portfolio_update(pf, d, A, cfg)
    if trade:
        append_csv(REPORTS / "live_trades.csv", trade)
        print(f"\nPaper: {trade['side']} закрито ({trade['reason']}): {pc(trade['net_unit'])} на одиницю, "
              f"R {trade['r']:+.2f}, {pc(trade['ret'])} equity; equity {trade['equity_before']:.2f} -> "
              f"{trade['equity_after']:.2f} USDT")
    if pstatus == "unresolved":
        print("\n!!! Paper: відкриту позицію неможливо вирішити. Її НЕ видалено; нові входи заблоковано. "
              "Вручну: --close-position ЦІНА або --cancel-position, потім --resume-portfolio")
    if pf.get("halted") and not was_halted:
        log_event("HALT", pf["halted"]["reason"], last_ts)
    for ev, detail in kill_eval(pf, last_ts, cfg):
        print(f"\n!!! {ev}: {detail}")
        log_event(ev, detail, last_ts)

    if need:
        print(lag_line(dd))
        if key_ok and set(state["feats"]) != set(full):
            plus, minus = sorted(set(full) - set(state["feats"])), sorted(set(state["feats"]) - set(full))
            print(f"[!] набір ознак змінюється при перенавчанні: +{plus} -{minus}")
        prev = state.get("health", {}) if key_ok else {}
        state = retrain(dd, base, full, A, cfg, prev)
        compat_ok, compat_why = True, ""

    probs = {}
    if compat_ok:
        probs = {s: float(m.predict_proba(dd[state["feats"]].iloc[[-1]])[0, 1]) for s, m in state["models"].items()}
    else:
        print(f"\n[!] модель зараз не може прогнозувати: {compat_why}")
    score = rule_score(last)
    decision, side, sig, mult = decide(last, probs, state["gates"], cfg, dq_ok and compat_ok)

    print(f"\nСкор правил {score:+d} (long >= {cfg.min_score}, short <= -{cfg.min_score})")
    for s, g in state["gates"].items():
        if g == "off":
            print(f"{name_of(s)}: ВИМКНЕНО динамічно (gate не проходив {cfg.disable_after_fails} перенавчань підряд)")
        elif s in probs:
            print(f"P({name_of(s)}: угода у плюс) = {probs[s]*100:.1f}% (поріг {cfg.thr*100:.0f}%) | gate: {g}")
    f = last.get("funding", np.nan)
    if pd.notna(f):
        if f > cfg.funding_max:
            print(f"Фільтр funding: {f*100:.4f}% > {cfg.funding_max*100:.3f}% -> лонг заборонено")
        if f < -cfg.funding_max:
            print(f"Фільтр funding: {f*100:.4f}% < -{cfg.funding_max*100:.3f}% -> шорт заборонено")
    print(f"\n>>> РІШЕННЯ: {decision}")
    size, action = 0.0, "-"
    if decision in ("LONG", "SHORT"):
        atr_abs = float(last["atr_pct"] * last["close"])
        sl = last["close"] - side * cfg.sl_atr * atr_abs
        tp = last["close"] + side * cfg.tp_atr * atr_abs
        size = position_size(last["atr_pct"], cfg, mult)
        notional = size * pf["equity"]
        print(f"    вхід на open наступної свічки; SL ~{sl:.3f}, TP ~{tp:.3f}, тайм-аут {cfg.horizon} св.")
        print(f"    розмір: {size*100:.1f}% поточного equity ({pf['equity']:.2f}) = {notional:.0f} USDT "
              f"(~{notional/last['close']:.3f} SOL); ризик до SL ~{size*cfg.sl_atr*last['atr_pct']*pf['equity']:.2f} USDT"
              + (f" (soft-gate x{mult})" if mult < 1 else ""))
        ok, why_not = portfolio_try_open(pf, last_ts, side, size, probs[side], mult, cfg, atr_abs)
        action = "OPEN" if ok else f"SKIP: {why_not}"
        print("    paper: " + ("позицію відкрито, параметри зафіксовано" if ok else f"вхід пропущено - {why_not}"))
    elif decision == "NO-TRADE":
        if not (dq_ok and compat_ok):
            print("    причина: " + ("проблеми з даними (див. вище)" if not dq_ok else compat_why))
        for s in state["gates"]:
            if state["gates"][s] == "fail":
                print(f"    {name_of(s)}: стратегія не пройшла OOS-перевірку:")
                for w in state["why"][s]:
                    print("      -", w)

    # --- підсумок портфеля ---
    dd_now = pf["equity"] / pf["peak"] - 1
    print(f"\nPaper-портфель: equity {pf['equity']:.2f} USDT ({pc(pf['equity']/pf['start_equity']-1)} від старту "
          f"{pf['start_equity']:.0f}), просадка від піку {pc(dd_now)}, закрито угод {pf['n_closed']}")
    pos = pf.get("position")
    if pos:
        fixed = (f"entry {pos['entry_price']:.3f}, SL {pos['sl']:.3f}, TP {pos['tp']:.3f}"
                 if pos.get("entry_price") else "вхід на open наступної свічки")
        print(f"  відкрита: {name_of(pos['side'])} із сигналу {pos['signal_time']}, розмір {pos['size']*100:.1f}% equity; {fixed}")
    g = RiskGuard.from_pf(pf, cfg)
    if g.blocked_until is not None and g.blocked_until > last_ts:
        print(f"  нові входи заблоковано до {g.blocked_until} (cooldown/серія збитків)")
    if g.streak:
        print(f"  поточна серія збитків: {g.streak}/{cfg.max_consec_losses}")
    if pf.get("halted"):
        print(f"  !!! KILL SWITCH активний: {pf['halted']['reason']} (з {pf['halted']['since']}); "
              f"нові входи заблоковано до --resume-portfolio")
    if pf.get("paused_until") and pd.Timestamp(pf["paused_until"]) > last_ts:
        print(f"  денний ліміт збитку: входи призупинено до {pf['paused_until']}")

    append_csv(REPORTS / "live_equity.csv",
               {"bar_time": last_ts, "equity": round(pf["equity"], 4), "peak": round(pf["peak"], 4),
                "drawdown": round(dd_now, 5), "position": name_of(pos["side"]) if pos else "",
                "halted": int(bool(pf.get("halted")))})
    save_pf(pf)
    state["last_bar"] = last_ts
    joblib.dump(state, CACHE / "state_v6.joblib")
    log_decision(last_ts, last, probs, score, decision, sig, state["gates"], size, action, pf["equity"])


def sleep_until_next_close(cfg):
    sec = INTERVAL_SEC[cfg.interval]
    now = time.time()
    time.sleep(max(1.0, (now // sec + 1) * sec + 5 - now))


# ============================ CLI ============================
def build_cfg(ns):
    vals = {}
    if ns.config:
        vals.update(json.load(open(ns.config)))
    names = {f.name for f in fields(Cfg)}
    for f in fields(Cfg):
        v = getattr(ns, f.name)
        if v is not None:
            vals[f.name] = v
    unknown = set(vals) - names
    if unknown:
        raise SystemExit(f"невідомі параметри конфігу: {sorted(unknown)}")
    cfg = Cfg(**vals)
    if cfg.interval not in INTERVAL_SEC:
        raise SystemExit(f"interval має бути одним із {list(INTERVAL_SEC)}")
    if cfg.model not in ("logit", "hgb"):
        raise SystemExit("model має бути logit або hgb")
    return cfg


def main():
    ap = argparse.ArgumentParser(description="SOL/USDT tracker v6")
    for f in fields(Cfg):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            ap.add_argument(flag, type=f.type, default=None)
    ap.add_argument("--config", help="JSON-файл з параметрами (CLI має пріоритет)")
    ap.add_argument("--dump-config", action="store_true", help="надрукувати параметри та вийти")
    ap.add_argument("--loop", action="store_true", help="працювати постійно, прокидатись на закритті свічки")
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--reset-portfolio", action="store_true", help="скинути paper-портфель до --equity")
    ap.add_argument("--resume-portfolio", action="store_true", help="зняти kill switch/денну паузу (пік = поточний equity)")
    ap.add_argument("--close-position", type=float, default=None, metavar="ЦІНА", help="закрити відкриту позицію вручну за ціною")
    ap.add_argument("--cancel-position", action="store_true", help="скасувати позицію, вхід якої ще не зафіксовано")
    ns = ap.parse_args()
    cfg = build_cfg(ns)
    if ns.dump_config:
        print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
        return
    if ns.resume_portfolio or ns.close_position is not None or ns.cancel_position:
        manual_command(cfg, ns)
        return

    first = True
    while True:
        try:
            analyze(cfg, force=ns.force_retrain and first, reset_pf=ns.reset_portfolio and first)
        except Exception as e:
            print("Помилка:", e)
            traceback.print_exc()
            if ns.loop:
                time.sleep(30)
                continue
        first = False
        if not ns.loop:
            break
        sleep_until_next_close(cfg)


if __name__ == "__main__":
    main()
