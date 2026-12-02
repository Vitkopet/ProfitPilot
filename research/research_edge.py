"""
Чи існує в стратегії трекера хоч якась перевага (edge)? Дослідницький скрипт поверх sol_tracker_v6.

Що робить
 1. Завантажує довгу історію (за замовчуванням 3 роки): klines SOL/BTC/ETH з пагінацією, funding з
    пагінацією по startTime (кількість подій на добу може змінюватись - враховується за часом подій).
 2. Walk-forward (розширюване вікно, перенавчання кожні --refit-days днів, purge) -> чесні OOS-прогнози.
 3. Порівнює на ОДНИХ І ТИХ САМИХ OOS-свічках, з однаковими витратами, SL/TP, cooldown і funding:
      ml_rules    - справжня стратегія (ML + правила + funding-фільтр)
      ml_topq     - ML + правила, але вхід за рангом: топ-N% прогнозів періоду (не залежить від калібрування p;
                    потрібен, бо поріг p>=0.55 на реальних даних майже не спрацьовує)
      ml_only     - лише ML (без технічних правил)
      rules_only  - лише правила (БЕЗ ML)
      hold        - купив і тримав
      random      - Random Control: випадкові входи тієї ж кількості, тих самих сторони/виходів/витрат
      ml_perm     - ML-пермутація: прогнози ML блоково перемішуються в часі (ізолює внесок ML)
    p-value = частка прогонів Монте-Карло не гірших за реальний результат.
 4. Фінальний HOLDOUT: останні --holdout-days днів. Параметри НЕ підганяються під нього; скрипт веде
    журнал запусків і попереджає, якщо холдаут уже оцінювався з іншими параметрами (тоді він не чистий).
 5. Вердикт лише за HOLDOUT, з порогом alpha (за замовчуванням 0.01: порівнянь кілька).

Запуск (з окремої теки, не з теки живого трекера):
    python research_edge.py                       # 3 роки, холдаут 365 днів, 2000 прогонів MC
    python research_edge.py --years 2 --mc 5000 --config cfg.json

Нічого не торгує і не змінює стан трекера. Мережа потрібна лише для завантаження історії.
Не фінансова порада: відсутність edge - теж результат; наявність за цим тестом - лише привід для форвардної перевірки.
"""
import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import sol_tracker_v6 as m

FUND_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
STRATS = ("ml_rules", "ml_topq", "ml_only", "rules_only")
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ============================ ДАНІ ============================
def fetch_funding_history(symbol, start_ms, end_ms, page=1000, max_pages=60):
    """Funding з пагінацією вперед по startTime (за один запит - до 1000 подій)."""
    rows, cur = [], int(start_ms)
    for _ in range(max_pages):
        data = m.http_get(FUND_URL, {"symbol": symbol, "startTime": cur, "endTime": int(end_ms), "limit": page})
        if not data:
            break
        rows += data
        last = int(data[-1]["fundingTime"])
        if len(data) < page or last >= end_ms:
            break
        cur = last + 1
    if not rows:
        return None
    s = pd.Series([float(x["fundingRate"]) for x in rows],
                  index=pd.to_datetime([int(x["fundingTime"]) for x in rows], unit="ms").round("min"))
    return s[~s.index.duplicated()].sort_index()


def _fng_all():
    try:
        data = m.http_get("https://api.alternative.me/fng/", {"limit": 0, "format": "json"})["data"]
        s = pd.Series([float(x["value"]) for x in data],
                      index=pd.to_datetime([int(x["timestamp"]) for x in data], unit="s").normalize())
        return s[~s.index.duplicated()].sort_index()
    except Exception as e:
        say(f"[!] Fear&Greed недоступний, ознаку не використовуємо: {e}")
        return None


def load_all(cfg, years, use_external):
    now = m.server_now_ms()
    sol, btc, eth = (m.load_klines(s, cfg.interval, cfg.bars, now) for s in ("SOLUSDT", "BTCUSDT", "ETHUSDT"))
    start = int(sol.index[0].value // 10**6) - 3 * 24 * 3600 * 1000
    try:
        funding = fetch_funding_history("SOLUSDT", start, now)
    except Exception as e:
        say(f"[!] funding недоступний: {e}")
        funding = None
    fg = tvl = None
    if use_external:
        fg = _fng_all()
        tvl = m._tvl()
    return now, sol, btc, eth, funding, fg, tvl


# ============================ ШВИДКИЙ БЕКТЕСТ НА ПЕРЕДОБЧИСЛЕНИХ УГОДАХ ============================
def precompute_sim(dd, A, cfg, side):
    """Результат угоди з входом після свічки k не залежить від історії -> рахуємо один раз."""
    n = len(dd)
    idx = dd["_i"].to_numpy()
    out = {k: np.full(n, np.nan) for k in ("net", "mae", "mfe", "r")}
    out["j"] = np.full(n, -1, dtype=int)
    out["reason"] = np.array([""] * n, dtype=object)
    for k in range(n):
        res = m.simulate_full(int(idx[k]), A, cfg, side)
        if res is None:
            continue
        out["net"][k], out["mae"][k], out["mfe"][k], out["r"][k] = res["net"], res["mae"], res["mfe"], res["r"]
        out["j"][k] = res["j"]
        out["reason"][k] = res["reason"]
    return out


def bt_core(dd, sim, cfg, cand, ts_all, atrp, idx):
    """Та сама логіка, що в run_backtest (busy, RiskGuard, розмір), але лише по кандидатах-свічках."""
    guard = m.RiskGuard(cfg)
    busy, keep = -1, []
    rets, sizes = [], []
    for k in cand:
        net = sim["net"][k]
        if not np.isfinite(net):
            continue
        i = int(idx[k])
        if i < busy:
            continue
        if not guard.allowed(ts_all[i]):
            continue
        j = int(sim["j"][k])
        size = m.position_size(atrp[k], cfg)
        ret = size * net
        guard.on_close(ts_all[j], ret)
        keep.append(k)
        rets.append(ret)
        sizes.append(size)
        busy = j
    return np.array(keep, dtype=int), np.array(rets), np.array(sizes)


def trades_df(dd, sim, keep, rets, sizes, ts_all, side, p=None, fold=None):
    if len(keep) == 0:
        return pd.DataFrame(columns=["time", "exit_time", "side", "p", "size", "net_unit", "ret", "mae", "mfe",
                                     "r", "reason", "fold", "equity"])
    j = sim["j"][keep]
    return pd.DataFrame({
        "time": dd.index[keep], "exit_time": [ts_all[x] for x in j], "side": m.name_of(side),
        "p": p[keep] if p is not None else np.nan, "size": sizes, "net_unit": sim["net"][keep], "ret": rets,
        "mae": sim["mae"][keep], "mfe": sim["mfe"][keep], "r": sim["r"][keep], "reason": sim["reason"][keep],
        "fold": fold[keep] if fold is not None else 0, "equity": np.cumprod(1 + rets)})


def rule_arrays(dd, cfg):
    """Векторизована версія rule_score + funding-фільтра з entry_signal (перевіряється тестом)."""
    s = np.where(dd["ema9"] > dd["ema21"], 1, -1) + np.where(dd["macd_hist"] > 0, 1, -1)
    s = s + np.where(dd["rsi"] < 30, 1, np.where(dd["rsi"] > 70, -1, 0))
    bt = dd["btc_ema_ratio"] if "btc_ema_ratio" in dd else pd.Series(np.nan, index=dd.index)
    s = s + np.where(bt > 0, 1, -1)
    f = dd["funding"].to_numpy(dtype=float) if "funding" in dd else np.full(len(dd), np.nan)
    ok = {1: ~(f > cfg.funding_max), -1: ~(f < -cfg.funding_max)}      # NaN -> дозволено (як в entry_signal)
    score_ok = {1: s >= cfg.min_score, -1: s <= -cfg.min_score}
    return s, ok, {sd: score_ok[sd] & ok[sd] for sd in (1, -1)}


# ============================ СТАТИСТИКА ============================
def stat_arrays(net, ret):
    if len(ret) == 0:
        return np.nan, np.nan, np.nan
    g, l = ret[ret > 0].sum(), -ret[ret < 0].sum()
    return float(np.mean(net)), float(np.prod(1 + ret) - 1), (float(g / l) if l > 0 else float("inf"))


def metrics(tr):
    if tr.empty:
        return dict(n=0, win=np.nan, mean=np.nan, total=np.nan, pf=np.nan, dd=np.nan, avg_r=np.nan)
    mean, total, pf = stat_arrays(tr["net_unit"].to_numpy(), tr["ret"].to_numpy())
    return dict(n=len(tr), win=float((tr["net_unit"] > 0).mean()), mean=mean, total=total, pf=pf,
                dd=m.drawdowns(tr)[1], avg_r=float(tr["r"].mean()))


def boot_ci(x, rng, n_boot=2000, q=(2.5, 97.5)):
    x = np.asarray(x, dtype=float)
    if len(x) < 5:
        return np.nan, np.nan
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(means, q[0])), float(np.percentile(means, q[1]))


def block_bootstrap_auc(y, s, block, rng, n_boot=1000):
    y, s = np.asarray(y), np.asarray(s)
    n = len(y)
    starts = np.arange(0, n, block)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(starts, size=len(starts), replace=True)
        ii = np.concatenate([np.arange(a, min(a + block, n)) for a in pick])[:n]
        if len(np.unique(y[ii])) < 2:
            continue
        out.append(roc_auc_score(y[ii], s[ii]))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)


def pvalue(null, obs, higher_better=True):
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if len(null) == 0 or not np.isfinite(obs):
        return np.nan
    hits = (null >= obs).sum() if higher_better else (null <= obs).sum()
    return float((1 + hits) / (len(null) + 1))


# ============================ КОНТРОЛЬНІ ТЕСТИ (Монте-Карло) ============================
def mc_random(dd, sim, cfg, pm, n_target, n_mc, rng, ts_all, atrp, idx):
    """Random Control: випадкові входи в тих самих сторонах/виходах/витратах, та сама кількість угод."""
    pos = np.flatnonzero(pm & np.isfinite(sim["net"]))
    if n_target == 0 or len(pos) == 0:
        return None
    q = min(1.0, 2.5 * n_target / len(pos))
    res = np.full((n_mc, 3), np.nan)
    short = 0
    for r in range(n_mc):
        cand = pos[rng.random(len(pos)) < q]
        keep, rets, _ = bt_core(dd, sim, cfg, cand, ts_all, atrp, idx)
        if len(keep) > n_target:
            sel = np.sort(rng.choice(len(keep), n_target, replace=False))
            keep, rets = keep[sel], rets[sel]
        elif len(keep) < n_target:
            short += 1
        res[r] = stat_arrays(sim["net"][keep], rets)
    return dict(stats=res, shortfall=short / n_mc)


def mc_ml_perm(dd, sim, cfg, pm, p, gate_mask, n_mc, rng, ts_all, atrp, idx, block, thr=None):
    """Блокова пермутація прогнозів ML у часі: та сама частота/розподіл p, але без зв'язку з ринком."""
    pos = np.flatnonzero(pm & ~np.isnan(p))
    if len(pos) < 2 * block:
        return None
    chunks = np.array_split(pos, max(2, int(np.ceil(len(pos) / block))))
    res = np.full((n_mc, 3), np.nan)
    for r in range(n_mc):
        order = rng.permutation(len(chunks))
        pperm = np.concatenate([p[chunks[o]] for o in order])
        cand = pos[gate_mask[pos] & (pperm >= (cfg.thr if thr is None else thr))]
        keep, rets, _ = bt_core(dd, sim, cfg, cand, ts_all, atrp, idx)
        res[r] = stat_arrays(sim["net"][keep], rets)
    return dict(stats=res)


def null_line(title, null, obs):
    st = null["stats"]
    mean, total = st[:, 0], st[:, 1]
    lo, med, hi = (np.nanpercentile(mean, q) * 100 for q in (5, 50, 95))
    return (f"    {title}: сер. net/угода у випадковості {med:+.3f}% [5-95%: {lo:+.3f}; {hi:+.3f}] | "
            f"p(середній net)={pvalue(mean, obs[0]):.4f}, p(сумарний)={pvalue(total, obs[1]):.4f}")


# ============================ ПРОТОКОЛ ХОЛДАУТУ ============================
def cfg_hash(cfg, extra):
    return hashlib.sha256(json.dumps({**asdict(cfg), **extra}, sort_keys=True, default=str).encode()).hexdigest()[:12]


def ledger(outdir, h, run_time, hold_start, hold_end):
    f = outdir / "research_runs.csv"
    prev = pd.read_csv(f, parse_dates=["hold_start", "hold_end"]) if f.exists() else pd.DataFrame(
        columns=["run_time", "cfg_hash", "hold_start", "hold_end"])
    overlap = prev[(prev["hold_start"] < hold_end) & (prev["hold_end"] > hold_start) & (prev["cfg_hash"] != h)]
    row = pd.DataFrame([{"run_time": run_time, "cfg_hash": h, "hold_start": hold_start, "hold_end": hold_end}])
    pd.concat([prev, row]).to_csv(f, index=False)
    return int(overlap["cfg_hash"].nunique())


# ============================ ОСНОВНИЙ АНАЛІЗ ============================
def analyze_side(side, dd, A, cfg, full, args, rng, hold_start, ts_all, outdir, rows):
    nm = m.name_of(side)
    lab = m.LABEL[side]
    idx = dd["_i"].to_numpy()
    atrp = dd["atr_pct"].to_numpy()
    times = dd.index
    n_oos0 = int(len(dd) * (1 - cfg.min_train_frac))
    bpd = 86400 // m.INTERVAL_SEC[cfg.interval]
    cfg_r = replace(cfg, n_folds=max(2, int(round(n_oos0 / (args.refit_days * bpd)))))
    p_s, fold_s = m.walk_forward(dd, full, cfg_r, side)
    p, fold = p_s.to_numpy(), fold_s.to_numpy()
    oos = ~np.isnan(p)
    if not oos.any():
        say(f"\n=== {nm}: немає OOS-прогнозів ===")
        return
    pm = {"DEV": oos & (times < hold_start), "HOLDOUT": oos & (times >= hold_start)}
    sim = precompute_sim(dd, A, cfg, side)
    score, fund_ok, base_ok = rule_arrays(dd, cfg)
    thr_q, topq = {}, np.zeros(len(dd), bool)
    for per in pm:
        if pm[per].any():
            thr_q[per] = float(np.quantile(p[pm[per]], 1 - args.topq))   # ранг серед прогнозів періоду, без міток
            topq |= pm[per] & (p >= thr_q[per])
    cands = {"ml_rules": base_ok[side] & (p >= cfg.thr) & oos,
             "ml_topq": base_ok[side] & topq,
             "ml_only": fund_ok[side] & (p >= cfg.thr) & oos,
             "rules_only": base_ok[side] & oos}
    gate_masks = {"ml_rules": base_ok[side], "ml_topq": base_ok[side], "ml_only": fund_ok[side]}
    y = dd[lab].to_numpy()
    say(f"\n{'=' * 78}\n{nm}: OOS з {times[oos][0]} ({int(oos.sum())} свічок), фолдів {cfg_r.n_folds}, "
        f"DEV {int(pm['DEV'].sum())} св., HOLDOUT {int(pm['HOLDOUT'].sum())} св.\n{'=' * 78}")

    # --- якість прогнозу ---
    aucs = {}
    for per in ("DEV", "HOLDOUT"):
        mk = pm[per] & ~np.isnan(y)
        if mk.sum() < 100 or len(np.unique(y[mk])) < 2:
            continue
        a_ml = roc_auc_score(y[mk], p[mk])
        lo, hi = block_bootstrap_auc(y[mk], p[mk], 24, rng)
        sc = score[mk] * side
        a_ru = roc_auc_score(y[mk], sc) if np.std(sc) > 0 else np.nan
        aucs[per] = (a_ml, lo, hi)
        say(f"  AUC {per:<8} ML {a_ml:.3f} [95% ДІ {lo:.3f}; {hi:.3f}] | правила {a_ru:.3f} | "
            f"базова частота плюсових {y[mk].mean()*100:.1f}% (n={int(mk.sum())})")

    # --- стратегії на OOS (суцільний прогін, поділ за часом входу) ---
    real = {}
    for name in STRATS:
        keep, rets, sizes = bt_core(dd, sim, cfg, np.flatnonzero(cands[name]), ts_all, atrp, idx)
        real[name] = trades_df(dd, sim, keep, rets, sizes, ts_all, side, p, fold)
    real["ml_rules"].to_csv(outdir / f"trades_ml_rules_{nm}.csv", index=False)

    say(f"\n  {'стратегія':<11}{'період':<9}{'угод':>5}{'win%':>6}{'сер.net/угода':>15}{'95% ДІ':>20}"
        f"{'PF':>6}{'сумарно':>9}{'DD*':>8}{'сер.R':>7}")
    stats_obs = {}
    for name in STRATS:
        for per in ("DEV", "HOLDOUT"):
            tr = real[name]
            tr = tr[(tr["time"] < hold_start) if per == "DEV" else (tr["time"] >= hold_start)]
            ms = metrics(tr)
            lo, hi = boot_ci(tr["net_unit"].to_numpy(), rng)
            stats_obs[(name, per)] = (ms, tr, lo, hi)
            if ms["n"] == 0:
                say(f"  {name:<11}{per:<9}{0:>5}  (угод немає)")
            else:
                say(f"  {name:<11}{per:<9}{ms['n']:>5}{ms['win']*100:>6.0f}{ms['mean']*100:>+14.3f}%"
                    f"{(f'[{lo*100:+.2f}; {hi*100:+.2f}]' if np.isfinite(lo) else '[мало угод]'):>20}{ms['pf']:>6.2f}{ms['total']*100:>+8.1f}%"
                    f"{ms['dd']*100:>+7.1f}%{ms['avg_r']:>+7.2f}")
            rows.append(dict(side=nm, strategy=name, period=per, **ms, ci_lo=lo, ci_hi=hi))
    for per in ("DEV", "HOLDOUT"):
        k = np.flatnonzero(pm[per])
        if len(k):
            i0, i1 = int(idx[k[0]]), int(idx[k[-1]])
            hold = A["c"][i1] / A["o"][i0 + 1] - 1 - 2 * cfg.fee if i0 + 1 < len(A["o"]) else np.nan
            if side == -1:
                hold = -(A["c"][i1] / A["o"][i0 + 1] - 1) - 2 * cfg.fee
            say(f"  {'hold':<11}{per:<9}{'':>5}  {'(купив і тримав)' if side == 1 else '(короткий hold)'}"
                f"{'':>22}{hold*100:>+17.1f}% за період")
    say("  DD* = просадка з урахуванням MAE всередині угод; ДІ - bootstrap по угодах")

    # --- контрольні тести ---
    say(f"\n  Контрольні тести (Монте-Карло, {args.mc} прогонів; p = частка випадкових прогонів не гірших за реальність)")
    verdict_in = {}
    for per in ("DEV", "HOLDOUT"):
        say(f"  [{per}]")
        for name in STRATS:
            ms, tr, lo, hi = stats_obs[(name, per)]
            if ms["n"] < 5:
                say(f"    {name}: замало угод ({ms['n']}) для контрольних тестів")
                continue
            obs = (ms["mean"], ms["total"])
            rc = mc_random(dd, sim, cfg, pm[per], ms["n"], args.mc, rng, ts_all, atrp, idx)
            pr = pvalue(rc["stats"][:, 0], obs[0]) if rc else np.nan
            if rc:
                say(null_line(f"{name} vs random", rc, obs) + (f" (недобір угод у {rc['shortfall']*100:.0f}% прогонів)"
                                                             if rc["shortfall"] > 0.05 else ""))
            pp = np.nan
            if name in gate_masks:
                pc_ = mc_ml_perm(dd, sim, cfg, pm[per], p, gate_masks[name], args.mc, rng, ts_all, atrp, idx,
                                 block=bpd * 2, thr=thr_q.get(per) if name == "ml_topq" else None)
                if pc_:
                    pp = pvalue(pc_["stats"][:, 0], obs[0])
                    say(null_line(f"{name} vs ML-пермутація", pc_, obs))
            verdict_in[(name, per)] = (pr, pp)
            rows.append(dict(side=nm, strategy=name, period=per, p_random=pr, p_ml_perm=pp))

    # --- стабільність за кварталами ---
    say("\n  Стабільність (кожні 90 днів OOS): сер. net/угода, % (кількість угод)")
    t0 = times[oos][0]
    for name in ("ml_rules", "rules_only"):
        tr = real[name]
        if tr.empty:
            continue
        g = tr.groupby(((tr["time"] - t0).dt.days // 90))["net_unit"].agg(["mean", "size"])
        say(f"    {name:<11}" + " ".join(f"{r['mean']*100:+.2f}({int(r['size'])})" for _, r in g.iterrows()))

    # --- вердикт ---
    auc_h = aucs.get("HOLDOUT", (np.nan, np.nan, np.nan))
    for name in ("ml_rules", "ml_topq"):
        ms, tr, lo, hi = stats_obs[(name, "HOLDOUT")]
        pr, pp = verdict_in.get((name, "HOLDOUT"), (np.nan, np.nan))
        crit = [("достатньо угод у холдауті (>= %d)" % args.min_trades, ms["n"] >= args.min_trades),
                ("середній net/угода > 0 (95% ДІ нижня межа > 0)", bool(np.isfinite(lo) and lo > 0)),
                (f"p(random control) <= {args.alpha}", bool(np.isfinite(pr) and pr <= args.alpha)),
                (f"p(ML-пермутація) <= {args.alpha}", bool(np.isfinite(pp) and pp <= args.alpha)),
                ("AUC холдауту: нижня межа ДІ > 0.5", bool(np.isfinite(auc_h[1]) and auc_h[1] > 0.5))]
        say(f"\n  ВЕРДИКТ {nm} ({name}, лише HOLDOUT):")
        for t, ok in crit:
            say(f"    [{'+' if ok else '-'}] {t}")
        n_ok = sum(ok for _, ok in crit)
        if ms["n"] < args.min_trades:
            msg = "замало угод у холдауті для висновку (це не 'немає edge', а 'недостатньо даних')"
        elif n_ok == len(crit):
            msg = "ознаки edge підтверджені холдаутом: це привід для форвардної перевірки, а не для живої торгівлі"
        elif n_ok >= 3:
            msg = "часткові ознаки: не всі критерії виконано, edge не доведено"
        else:
            msg = "підтвердження edge немає: результат не відрізняється від випадковості"
        say(f"    => {msg}")
        rows.append(dict(side=nm, strategy="VERDICT_" + name, period="HOLDOUT", n_criteria_ok=n_ok, verdict=msg))


def build_cfg(ns):
    raw = json.load(open(ns.config)) if ns.config else {}
    bpd = 86400 // m.INTERVAL_SEC[raw.get("interval", "1h")]
    raw.setdefault("min_train_frac", 0.3)
    raw["allow_short"] = True
    raw["bars"] = int(ns.years * 365 * bpd) + 200
    if ns.model:
        raw["model"] = ns.model
    return m.Cfg(**raw)


def main():
    ap = argparse.ArgumentParser(description="Пошук edge: Random Control, Rules Only, holdout")
    ap.add_argument("--years", type=float, default=3.0)
    ap.add_argument("--holdout-days", type=int, default=365)
    ap.add_argument("--refit-days", type=int, default=30)
    ap.add_argument("--mc", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--topq", type=float, default=0.2, help="частка найвищих прогнозів для ml_topq")
    ap.add_argument("--min-trades", type=int, default=30)
    ap.add_argument("--config", help="JSON з параметрами Cfg (не підганяйте їх під холдаут)")
    ap.add_argument("--model", choices=["logit", "hgb"])
    ap.add_argument("--no-external", action="store_true", help="не використовувати Fear&Greed/TVL")
    ap.add_argument("--workdir", default="research_data")
    ap.add_argument("--outdir", default="research_out")
    ap.add_argument("--sides", choices=["long", "both"], default="both")
    ap.add_argument("--ignore-dq", action="store_true")
    ns = ap.parse_args()

    work, outdir = Path(ns.workdir), Path(ns.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    m.CACHE = work / ".cache"
    m.ensure_dirs()
    cfg = build_cfg(ns)
    rng = np.random.default_rng(ns.seed)

    now, sol, btc, eth, funding, fg, tvl = load_all(cfg, ns.years, not ns.no_external)
    d, base, full, A, dropped = m.build_features(sol, btc, eth, funding, fg, tvl, {}, cfg)
    dd = d.dropna(subset=full + ["ema9", "ema21", "atr_pct"])
    ok, notes = m.data_quality(d, dd, cfg, now, int(sol["close_time"].iloc[-1]), full, dropped)
    say(f"Історія: {d.index[0]} .. {d.index[-1]} ({len(d)} свічок, після прогріву {len(dd)}); ознак {len(full)}")
    for n in notes:
        say("  ", n)
    if funding is not None:
        say(f"  funding: {len(funding)} подій з {funding.index.min()} (покриття "
            f"{float((dd.index >= funding.index.min()).mean())*100:.0f}% свічок)")
    if not ok and not ns.ignore_dq:
        raise SystemExit("якість даних не пройшла перевірку (--ignore-dq, щоб продовжити свідомо)")

    hold_end = dd.index[-1]
    hold_start = hold_end - pd.Timedelta(days=ns.holdout_days)
    h = cfg_hash(cfg, dict(years=ns.years, holdout_days=ns.holdout_days, refit=ns.refit_days,
                           external=not ns.no_external))
    prev = ledger(outdir, h, str(pd.Timestamp.now("UTC")), hold_start, hold_end)
    say(f"Протокол: HOLDOUT = {hold_start} .. {hold_end} ({ns.holdout_days} днів), конфіг {h}")
    if prev:
        say(f"  [!] ЦЕЙ холдаут уже оцінювався з {prev} іншим(и) конфігом(ами). Після підгонки параметрів під нього "
            f"він більше не незалежний: результат вважайте оптимістичним.")
    if len(dd) * (1 - cfg.min_train_frac) < 2 * ns.holdout_days * 24:
        say("  [!] історії замало для відокремлення DEV і HOLDOUT (збільшіть --years або зменште --holdout-days)")

    if ns.alpha < 1 / (ns.mc + 1):
        say(f"  [!] при --mc {ns.mc} найменший можливий p = {1/(ns.mc+1):.4f} > alpha {ns.alpha}: збільште --mc")
    ts_all = [pd.Timestamp(x) for x in A["t"]]
    rows = []
    for side in ((1,) if ns.sides == "long" else (1, -1)):
        analyze_side(side, dd, A, cfg, full, ns, rng, hold_start, ts_all, outdir, rows)
    pd.DataFrame(rows).to_csv(outdir / "summary.csv", index=False)
    say("\nПам'ятайте: перевірено кілька стратегій і сторін, тому окремий низький p міг бути випадковістю "
        f"(поріг alpha={ns.alpha} враховує це лише частково). Після будь-якої зміни параметрів холдаут перестає бути чистим.")
    (outdir / "report.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
