"""
Форвардна оцінка прогнозів трекера: журнал signals_log_v5.csv (p_long/p_short пишуться щогодини
моделлю, що існувала НА ТОЙ МОМЕНТ) проти реальних результатів угод, обчислених за свічками, які
з'явились пізніше. Це справжній out-of-sample тест без підгонки.

Порівнюється: ML-прогноз, лише правила (колонка score) і випадковість (AUC 0.5).
Довірчі інтервали (99%, бо порівнянь кілька) - блоковий bootstrap (сусідні свічки перекриваються через horizon, тому
звичайний bootstrap занижував би невизначеність).

Запуск (з окремої робочої теки з копією signals_log_v5.csv; кеш створюється в поточній теці):
    python eval_forward.py
    python eval_forward.py --config cfg.json --min-samples 300

Мітка = угода (SL/TP/тайм-аут з усіма витратами та funding) закрилась у плюс - та сама, що в навчанні.
Свічки без завершеної угоди (останні horizon) пропускаються.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

import sol_tracker_v5 as m


def block_bootstrap_auc(y, s, block, n_boot=2000, seed=0):
    """99% інтервал AUC (запас на кілька порівнянь: ML/правила x long/short); блоки сусідніх спостережень зберігають залежність між перекритими угодами."""
    y, s = np.asarray(y), np.asarray(s)
    n = len(y)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = np.arange(0, n, block)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(st, min(st + block, n)) for st in pick])[:n]
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], s[idx]))
    if not out:
        return float("nan"), float("nan")
    return float(np.percentile(out, 0.5)), float(np.percentile(out, 99.5))


def verdict(n, auc, lo, hi, min_samples, min_auc=0.55):
    if n < min_samples:
        return f"замало даних для висновку ({n} < {min_samples}); продовжуйте збирати"
    if lo > 0.5 and auc < min_auc:
        return f"AUC статистично вище 0.5, але нижче практичного порогу gate ({min_auc}): для торгівлі після витрат замало"
    if lo > 0.5:
        return "AUC значуще вище 0.5 і вище порогу gate: є ознаки прогнозної сили (це ще не доказ прибутковості після витрат)"
    if hi < 0.5:
        return "AUC значуще нижче 0.5: прогноз гірший за випадковість"
    return "AUC статистично не відрізняється від 0.5: підтвердження прогнозної сили немає"


def evaluate_side(name, y, p, score, block, cfg, min_samples):
    print(f"\n--- {name}: n={len(y)}, базова частота плюсових угод {y.mean()*100:.1f}% ---")
    if len(np.unique(y)) < 2:
        print("  лише один клас у мітках: оцінка неможлива")
        return
    for title, s in (("ML (p)", p), ("Лише правила (score)", score)):
        if s is None or np.nanstd(s) == 0:
            print(f"  {title}: немає варіації")
            continue
        auc = roc_auc_score(y, s)
        lo, hi = block_bootstrap_auc(y, s, block)
        print(f"  {title:<22} AUC {auc:.3f}  99% ДІ [{lo:.3f}; {hi:.3f}]  -> {verdict(len(y), auc, lo, hi, min_samples, cfg.min_auc)}")
    base = y.mean()
    brier = brier_score_loss(y, p)
    bss = 1 - brier / (base * (1 - base))
    print(f"  ML: Brier {brier:.4f}, BSS {bss:+.3f} (>0 краще за базову частоту) | середній прогноз {p.mean()*100:.1f}% vs факт {base*100:.1f}%")
    hi_mask = p >= cfg.thr
    if hi_mask.any():
        print(f"  сигнали p>={cfg.thr}: {int(hi_mask.sum())}, частка плюсових {y[hi_mask].mean()*100:.1f}%")
    else:
        print(f"  сигналів p>={cfg.thr} не було")
    bins = pd.cut(p, [0, .3, .4, .5, .6, 1.0])
    cal = pd.DataFrame({"p": p, "y": y, "b": bins}).groupby("b", observed=True).agg(n=("y", "size"), pred=("p", "mean"), real=("y", "mean"))
    print("  калібрування: " + "; ".join(f"{str(i)} n={int(r.n)} прогноз {r.pred*100:.0f}% факт {r.real*100:.0f}%" for i, r in cal.iterrows()))


def forecast_groups(log, side):
    direction = "long" if side == 1 else "short"
    p = "p_" + direction
    gate = log["gate_" + direction]
    for title, mask in (("основна модель (pass/soft/fail)", gate.isin(["pass", "soft", "fail"])),
                        ("тіньова модель (off; без торгівлі)", gate.eq("off"))):
        yield title, log.loc[mask & log[p].notna(), [p, "score"]]


def main():
    ap = argparse.ArgumentParser(description="Форвардна оцінка signals_log_v5.csv")
    ap.add_argument("--log", default=str(m.LOG))
    ap.add_argument("--config", help="JSON з параметрами, з якими працював трекер")
    ap.add_argument("--min-samples", type=int, default=200)
    ns = ap.parse_args()
    cfg = m.Cfg(**(json.load(open(ns.config)) if ns.config else {}))

    raw = pd.read_csv(ns.log)
    raw["bar_time"] = pd.to_datetime(raw["bar_time"], utc=True)
    print(f"Повторних записів: {raw.bar_time.duplicated().sum()}; використовуємо перший")
    lg = raw.drop_duplicates("bar_time", keep="first").set_index("bar_time").sort_index()
    if lg.empty:
        raise SystemExit("журнал порожній")
    now = m.server_now_ms()
    sol, btc, eth = (m.load_klines(s, cfg.interval, cfg.bars, now) for s in ("SOLUSDT", "BTCUSDT", "ETHUSDT"))
    funding = m.cached("funding", 1800, m._funding)
    d, _, _, arrays, _ = m.build_features(sol, btc, eth, funding, None, None, {}, cfg)  # мітки не залежать від F&G/TVL/macro

    print(f"Журнал: {len(lg)} прогнозів з {lg.index[0]} до {lg.index[-1]}; свічки до {d.index[-1]}")
    # Індекс свічки в v5 - UTC без tz або з tz залежно від джерела.
    d.index = pd.to_datetime(d.index, utc=True)
    if cfg.model_funding and (funding is None or not len(funding)):
        print("Увага: немає funding; результати без цієї складової витрат")
    for title, mask in (("SHORT score <= -2", lg.score <= -2), ("SHORT score = -3", lg.score == -3)):
        returns = []
        exit_idx = -1
        eligible = 0
        for i in d.index.get_indexer(lg.index[mask]):
            if i < 0:
                continue
            result = m.simulate_trade(i, arrays, cfg, side=-1)
            if result is None:
                continue
            eligible += 1
            if i < exit_idx:
                continue
            net, exit_idx, _ = result
            returns.append(net)
        print(f"{title}: записів={int(mask.sum())}, з відомим результатом={eligible}, "
              f"входів без перекриття={len(returns)}")
        if returns:
            r = np.asarray(returns)
            print(f"  середній net на одиницю позиції={r.mean():+.2%}; прибуткових={(r > 0).mean():.1%}")
    block = max(2, 2 * cfg.horizon)
    for side, pcol, lab in ((1, "p_long", "label_L"), (-1, "p_short", "label_S")):
        if pcol not in lg or lg[pcol].notna().sum() == 0:
            continue
        for title, records in forecast_groups(lg, side):
            name = f"{m.name_of(side)} — {title}"
            j = records.join(d[lab], how="inner").dropna()
            if j.empty:
                print(f"\n--- {name}: прогнозів={len(records)}, оцінених=0 ---")
                continue
            score = (j["score"] * side).to_numpy(dtype=float)
            evaluate_side(name, j[lab].to_numpy(dtype=int), j[pcol].to_numpy(dtype=float),
                          score, block, cfg, ns.min_samples)
    print("\nПам'ятайте: перевіряється кілька метрик (ML/правила x long/short), тому окремий \"значущий\" результат може бути випадковістю.\n"
          "Шукайте стабільність: повторіть оцінку через тиждень на нових даних, не змінюючи модель і параметри посеред збору.")


if __name__ == "__main__":
    main()
