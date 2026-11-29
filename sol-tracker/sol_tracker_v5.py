"""
SOL/USDT tracker v5.

Нове відносно v4:
 1. Paper-портфель з ЖИВИМ equity (.cache_sol/portfolio_v5.json). Сигнал відкриває paper-позицію,
    наступні свічки закривають її за тими самими SL/TP/тайм-аут правилами, equity оновлюється після
    кожної угоди, розмір нових позицій рахується від ПОТОЧНОГО equity. --equity = стартовий капітал,
    --reset-portfolio скидає портфель. Реальних ордерів скрипт не ставить.
    Історія: reports/live_trades.csv і reports/live_equity.csv.
 2. Funding у PnL симуляції (--no-model-funding вимикає). Позиція, що перетинає розрахунок funding,
    платить або отримує ставку: лонг платить при funding>0, шорт отримує. Це наближення:
    подія зараховується свічці, на закритті якої вона розраховується; при виході за SL/TP усередині
    свічки подія на її закритті не враховується; свічки до початку історії funding (API віддає
    ~1000 подій) рахуються без funding.
 3. Cooldown і серія збитків (RiskGuard), спільні для бектесту та live: cooldown_bars свічок без входів
    після збиткової угоди; після max_consec_losses збитків підряд - пауза streak_pause_bars свічок.
    Значення 0 вимикає відповідну частину.
 4. Динамічне вимкнення сторони: disable_after_fails невдалих gate підряд -> сторона вимкнена (не
    торгується й не оцінюється); раз на reprobe_every перенавчань іде пробна перевірка,
    її проходження повертає сторону.
 5. Юніт-тести: test_sol_tracker_v5.py (SL/TP/gap, short, partial/live-режим, funding, guard,
    health, портфель).

Залишається з v4: тільки закриті свічки, walk-forward з purge, gate, logit/hgb, short, soft-gate,
важливість ознак, моніторинг даних, конфіг через CLI/JSON.

Залежності: pip install requests pandas numpy scikit-learn joblib  (опційно: matplotlib, yfinance)

Приклади:
    python sol_tracker_v5.py --loop --allow-short --risk-pct 0.005 --equity 2000
    python sol_tracker_v5.py --reset-portfolio
    python sol_tracker_v5.py --cooldown-bars 0 --max-consec-losses 0   # без guard

Не фінансова порада. Це paper-симуляція: пройдений gate лише допускає до наступного етапу перевірки.
"""
import argparse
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
LOG = Path("signals_log_v5.csv")
PF_FILE = CACHE / "portfolio_v5.json"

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


def cached(key, ttl, fn):
    """TTL-кеш на диску; при збої джерела повертає застарілий кеш."""
    ensure_dirs()
    f = CACHE / f"{key}.pkl"
    if f.exists() and time.time() - f.stat().st_mtime < ttl:
        try:
            return pickle.load(open(f, "rb"))
        except Exception:
            pass
    val = fn()
    if val is not None:
        pickle.dump(val, open(f, "wb"))
        return val
    if f.exists():
        try:
            return pickle.load(open(f, "rb"))
        except Exception:
            return None
    return None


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


def simulate_trade(i, A, cfg, side=1, partial=False):
    """Сигнал на закритті свічки i -> вхід на open i+1. SL/TP за ATR, тайм-аут через horizon.
    Якщо SL і TP в одній свічці - вважаємо SL; гепи на відкритті виконуються по open.
    Funding (A["fund"], якщо cfg.model_funding) зараховується за свічки, які позиція провела повністю
    (для тайм-ауту - включно з закриттям останньої свічки).
    partial=False (бектест/мітки): None, якщо угода ще не завершилась у даних.
    partial=True (live): SL/TP, що спрацювали раніше за horizon, закривають угоду вже зараз;
    None означає 'очікує входу' або 'ще триває'.
    Повертає (net_return_на_одиницю, exit_idx, reason) або None."""
    o, h, l, c, atr_abs = A["o"], A["h"], A["l"], A["c"], A["atr"]
    n = len(o)
    if i + 1 > n - 1 or np.isnan(atr_abs[i]):
        return None
    full_end = i + cfg.horizon
    if full_end > n - 1:
        if not partial:
            return None
        last = n - 1
    else:
        last = full_end
    half = cfg.spread / 2
    a = atr_abs[i]
    if side == 1:
        entry = o[i + 1] * (1 + cfg.slippage + half)
        sl, tp = entry - cfg.sl_atr * a, entry + cfg.tp_atr * a
    else:
        entry = o[i + 1] * (1 - cfg.slippage - half)
        sl, tp = entry + cfg.sl_atr * a, entry - cfg.tp_atr * a
    exit_px, reason, j_exit = None, "time", last
    for j in range(i + 1, last + 1):
        if side == 1:
            if j > i + 1:
                if o[j] <= sl:
                    exit_px, reason, j_exit = o[j], "sl_gap", j
                    break
                if o[j] >= tp:
                    exit_px, reason, j_exit = o[j], "tp_gap", j
                    break
            if l[j] <= sl:
                exit_px, reason, j_exit = sl, "sl", j
                break
            if h[j] >= tp:
                exit_px, reason, j_exit = tp, "tp", j
                break
        else:
            if j > i + 1:
                if o[j] >= sl:
                    exit_px, reason, j_exit = o[j], "sl_gap", j
                    break
                if o[j] <= tp:
                    exit_px, reason, j_exit = o[j], "tp_gap", j
                    break
            if h[j] >= sl:
                exit_px, reason, j_exit = sl, "sl", j
                break
            if l[j] <= tp:
                exit_px, reason, j_exit = tp, "tp", j
                break
    if exit_px is None:
        if last < full_end:
            return None  # live: час ще не вичерпано, SL/TP не спрацювали
        exit_px = c[last]
    if side == 1:
        net = exit_px * (1 - cfg.slippage - half) / entry - 1 - 2 * cfg.fee
    else:
        net = 1 - exit_px * (1 + cfg.slippage + half) / entry - 2 * cfg.fee
    fa = A.get("fund")
    if cfg.model_funding and fa is not None:
        last_full = j_exit if reason == "time" else j_exit - 1
        if last_full >= i + 1:
            net -= side * float(np.sum(fa[i + 1:last_full + 1]))
    return net, j_exit, reason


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
        r = simulate_trade(i, A, cfg, side)
        if r is None:
            continue
        net, j, reason = r
        size = position_size(row["atr_pct"], cfg)
        ret = size * net
        eq *= 1 + ret
        exit_ts = pd.Timestamp(A["t"][j])
        guard.on_close(exit_ts, ret)
        trades.append({"time": ts, "exit_time": exit_ts, "side": name_of(side),
                       "p": float(pp), "size": size, "net_unit": net, "ret": ret,
                       "reason": reason, "fold": int(fo), "equity": eq})
        busy = j
    return pd.DataFrame(trades)


def trade_metrics(tr, hold):
    base = dict(n=0, win=0.0, avg=0.0, total=0.0, pf=0.0, dd=0.0, pos_folds=0.0, folds=0, hold=hold)
    if tr.empty:
        return base
    r = tr["ret"]
    eq = (1 + r).cumprod()
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    by_fold = tr.groupby("fold")["ret"].apply(lambda x: (1 + x).prod() - 1)
    base.update(n=len(r), win=float((tr["net_unit"] > 0).mean()), avg=float(r.mean()),
                total=float(eq.iloc[-1] - 1),
                pf=float(gains / losses) if losses > 0 else float("inf"),
                dd=float((eq / eq.cummax() - 1).min()),
                pos_folds=float((by_fold > 0).mean()), folds=len(by_fold))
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
    """Повертає ('pass'|'soft'|'fail', причини). Жорсткі провали ніколи не пом'якшуються."""
    hard, soft = [], []
    if m["n"] < cfg.min_trades:
        hard.append(f"мало OOS-угод: {m['n']} < {cfg.min_trades}")
    if m["total"] <= 0:
        hard.append(f"OOS-результат не додатний ({m['total']*100:+.2f}% equity)")
    if not (q["auc"] >= cfg.min_auc):
        hard.append(f"ROC-AUC {q['auc']:.3f} < {cfg.min_auc}" if pd.notna(q["auc"]) else "ROC-AUC не визначено")
    if not (q["bss"] > 0):
        hard.append("Brier не краще за базову частоту")
    if m["pf"] < cfg.min_pf:
        (soft if m["pf"] >= 1.0 else hard).append(f"profit factor {m['pf']:.2f} < {cfg.min_pf}")
    if m["dd"] < -cfg.max_dd:
        soft.append(f"просадка {m['dd']*100:.1f}% глибша за -{cfg.max_dd*100:.0f}%")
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
            "position": None, "streak": 0, "blocked_until": None, "n_closed": 0}


def load_pf(cfg, reset=False):
    ensure_dirs()
    if not reset and PF_FILE.exists():
        try:
            with open(PF_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[!] portfolio_v5.json не прочитано ({e}); створюю новий портфель")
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


def portfolio_update(pf, d, A, cfg):
    """Рухає paper-позицію за закритими свічками. Повертає (trade|None, status):
    flat | pending (вхід на open наступної свічки ще попереду) | open | closed | lost."""
    pos = pf.get("position")
    if not pos:
        return None, "flat"
    i = int(d.index.get_indexer([pd.Timestamp(pos["signal_time"])])[0])
    if i < 0:  # сигнальна свічка вийшла за вікно даних - PnL порахувати неможливо
        pf["position"] = None
        return None, "lost"
    r = simulate_trade(i, A, cfg, pos["side"], partial=True)
    if r is None:
        return None, ("pending" if i + 1 > len(d) - 1 else "open")
    net, j, reason = r
    ret = float(pos["size"] * net)
    before = float(pf["equity"])
    pf["equity"] = before * (1 + ret)
    pf["peak"] = max(float(pf["peak"]), pf["equity"])
    pf["n_closed"] = int(pf.get("n_closed", 0)) + 1
    exit_ts = pd.Timestamp(A["t"][j])
    g = RiskGuard.from_pf(pf, cfg)
    g.on_close(exit_ts, ret)
    g.to_pf(pf)
    pf["position"] = None
    trade = {"signal_time": pos["signal_time"], "entry_time": pd.Timestamp(A["t"][i + 1]).isoformat(),
             "exit_time": exit_ts.isoformat(), "side": name_of(pos["side"]), "p": pos.get("p"),
             "size": pos["size"], "net_unit": float(net), "ret": ret, "reason": reason,
             "equity_before": before, "equity_after": pf["equity"]}
    return trade, "closed"


def portfolio_try_open(pf, ts, side, size, p, mult, cfg):
    """Відкриває paper-позицію, якщо немає відкритої і guard дозволяє. Повертає (ok, причина)."""
    if pf.get("position"):
        return False, "позиція вже відкрита"
    g = RiskGuard.from_pf(pf, cfg)
    if not g.allowed(ts):
        return False, f"cooldown/пауза до {g.blocked_until}"
    if not size > 0:
        return False, "нульовий розмір"
    pf["position"] = {"signal_time": pd.Timestamp(ts).isoformat(), "side": int(side),
                      "size": float(size), "p": float(p), "mult": float(mult)}
    return True, "ok"


# ============================ СТАН / РІШЕННЯ ============================
def cfg_key(cfg):
    skip = {"equity", "retrain_every"}
    return json.dumps({k: v for k, v in asdict(cfg).items() if k not in skip}, sort_keys=True)


def load_state():
    f = CACHE / "state_v5.joblib"
    if f.exists():
        try:
            return joblib.load(f)
        except Exception:
            return None
    return None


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
    print(f"{'модель':<18}{'AUC':>6}{'BSS':>7}{'угод':>6}{'win%':>6}{'PF':>6}{'equity':>8}{'DD':>8}{'+фолдів':>9}")
    for name, r in (("тільки SOL", rb), ("+ зовнішні", rf)):
        m, q = r["m"], r["q"]
        print(f"{name:<18}{q['auc']:>6.3f}{q['bss']:>7.3f}{m['n']:>6}{m['win']*100:>6.0f}"
              f"{m['pf']:>6.2f}{pc(m['total']):>8}{pc(m['dd']):>8}{m['pos_folds']*100:>8.0f}%")
    print(f"{'hold long (довідка)':<18}{'':>24}{pc(rf['m']['hold']):>8}")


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
        f.write(f"{ts},{nm},{cfg.model},{m['n']},{m['total']:.5f},{m['pf']:.3f},{m['dd']:.4f},"
                f"{q['auc']:.4f},{q['bss']:.4f},{status}\n")


def retrain(dd, base, full, A, cfg, health=None):
    health = {} if health is None else health
    sides = [1, -1] if cfg.allow_short else [1]
    models, gates, why, shadow = {}, {}, {}, {}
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
            shadow[side] = make_model(cfg).fit(dd.dropna(subset=[lab])[full], dd.dropna(subset=[lab])[lab])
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
            tr_ = dd.dropna(subset=[lab])
            shadow[side] = make_model(cfg).fit(tr_[full], tr_[lab])  # shadow: лише для журналу, торгівлі не стосується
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
    return dict(key=cfg_key(cfg), models=models, feats=full, trained_at=ts, gates=gates, why=why,
                health=health, shadow=shadow)


def analyze(cfg, force=False, reset_pf=False):
    ensure_dirs()
    now = server_now_ms()
    sol = load_klines("SOLUSDT", cfg.interval, cfg.bars, now)
    btc = load_klines("BTCUSDT", cfg.interval, cfg.bars, now)
    eth = load_klines("ETHUSDT", cfg.interval, cfg.bars, now)
    funding = cached("funding", 1800, _funding)
    fg = cached("fng", 6 * 3600, _fng)
    tvl = cached("tvl", 6 * 3600, _tvl)
    macro = cached("macro", 6 * 3600, _macro)
    dom = cached("dominance", 1800, _dominance)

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

    if state and state.get("last_bar") == last_ts and state["key"] == cfg_key(cfg) and not force:
        print(f"[{pd.Timestamp.now('UTC'):%H:%M:%S}] нової закритої свічки немає (остання {last_ts}), пропуск")
        return

    need = (force or state is None or state["key"] != cfg_key(cfg)
            or int((dd.index > state["trained_at"]).sum()) >= cfg.retrain_every
            or any(g == "off" and s not in state.get("shadow", {}) for s, g in state["gates"].items()))

    print(f"\n=== SOLUSDT [{cfg.interval}] остання ЗАКРИТА свічка: {last_ts} UTC ===")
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

    # --- paper-портфель: закриваємо позицію, якщо вона вже вирішилась ---
    trade, pstatus = portfolio_update(pf, d, A, cfg)
    if trade:
        append_csv(REPORTS / "live_trades.csv", trade)
        print(f"\nPaper: {trade['side']} закрито ({trade['reason']}): {pc(trade['net_unit'])} на одиницю, "
              f"{pc(trade['ret'])} equity; equity {trade['equity_before']:.2f} -> {trade['equity_after']:.2f} USDT")
    elif pstatus == "lost":
        print("\n[!] Paper: сигнальна свічка відкритої позиції вийшла за вікно даних, позицію скасовано без PnL")

    if need:
        print(lag_line(dd))
        prev = state.get("health", {}) if state and state["key"] == cfg_key(cfg) else {}
        state = retrain(dd, base, full, A, cfg, prev)

    X_last = dd[state["feats"]].iloc[[-1]]
    probs = {s: float(m.predict_proba(X_last)[0, 1]) for s, m in state["models"].items()}
    shadow_p = {s: float(m.predict_proba(X_last)[0, 1]) for s, m in state.get("shadow", {}).items() if s not in probs}
    score = rule_score(last)
    decision, side, sig, mult = decide(last, probs, state["gates"], cfg, dq_ok)  # shadow-прогнози в рішенні не беруть участі

    print(f"\nСкор правил {score:+d} (long >= {cfg.min_score}, short <= -{cfg.min_score})")
    for s, g in state["gates"].items():
        if g == "off":
            sp = shadow_p.get(s)
            print(f"{name_of(s)}: ВИМКНЕНО динамічно (gate не проходив {cfg.disable_after_fails} перенавчань підряд)"
                  + (f"; shadow P={sp*100:.1f}% (лише для журналу)" if sp is not None else ""))
        else:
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
        a = last["atr_pct"] * last["close"]
        sl = last["close"] - side * cfg.sl_atr * a
        tp = last["close"] + side * cfg.tp_atr * a
        size = position_size(last["atr_pct"], cfg, mult)
        notional = size * pf["equity"]
        print(f"    вхід на open наступної свічки; SL ~{sl:.3f}, TP ~{tp:.3f}, тайм-аут {cfg.horizon} св.")
        print(f"    розмір: {size*100:.1f}% поточного equity ({pf['equity']:.2f}) = {notional:.0f} USDT "
              f"(~{notional/last['close']:.3f} SOL); ризик до SL ~{size*cfg.sl_atr*last['atr_pct']*pf['equity']:.2f} USDT"
              + (f" (soft-gate x{mult})" if mult < 1 else ""))
        ok, why_not = portfolio_try_open(pf, last_ts, side, size, probs[side], mult, cfg)
        action = "OPEN" if ok else f"SKIP: {why_not}"
        print("    paper: " + ("позицію відкрито" if ok else f"вхід пропущено - {why_not}"))
    elif decision == "NO-TRADE":
        if not dq_ok:
            print("    причина: проблеми з даними (див. вище)")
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
        print(f"  відкрита: {name_of(pos['side'])} із сигналу {pos['signal_time']}, розмір {pos['size']*100:.1f}% equity")
    g = RiskGuard.from_pf(pf, cfg)
    if g.blocked_until is not None and g.blocked_until > last_ts:
        print(f"  нові входи заблоковано до {g.blocked_until} (cooldown/серія збитків)")
    if g.streak:
        print(f"  поточна серія збитків: {g.streak}/{cfg.max_consec_losses}")

    append_csv(REPORTS / "live_equity.csv",
               {"bar_time": last_ts, "equity": round(pf["equity"], 4), "peak": round(pf["peak"], 4),
                "drawdown": round(dd_now, 5), "position": name_of(pos["side"]) if pos else ""})
    save_pf(pf)
    state["last_bar"] = last_ts
    joblib.dump(state, CACHE / "state_v5.joblib")
    log_decision(last_ts, last, {**shadow_p, **probs}, score, decision, sig, state["gates"], size, action, pf["equity"])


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
    ap = argparse.ArgumentParser(description="SOL/USDT tracker v5")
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
    ns = ap.parse_args()
    cfg = build_cfg(ns)
    if ns.dump_config:
        print(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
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
