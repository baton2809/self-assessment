"""Все таблицы статьи В одним прогоном по сырым логам.

Читает только `results/schema.md` (`episodes.jsonl`, `checks.jsonl`, `latency.jsonl`,
`prices.json`), ничего не перегенерирует. Печатает таблицы и пишет `analysis.json`
рядом с первой папкой прогона (или куда укажет `--out`).

    python -m scripts.analysis.run --runs results/sweep-qwen3-8b results/main-qwen3-8b
    python -m scripts.analysis.run --runs results/toy --precision-only   # только ширина
    python -m scripts.analysis.run --runs results/toy --b 2000 --l-set no_hard

Порядок вывода — порядок статьи: состав и исключения, пороги, Г1, Г2, разложение по
вариантам, Э5 (Г8), Э4, Э8, слепое правило точности.

`--precision-only` печатает **только** правило точности: оно смотрит на ширину и не
вычисляет ни точечных оценок, ни знаков первичных разностей, поэтому его можно запускать
до вскрытия test (протокол, раздел 2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.pipeline import config

from . import boot, cost, data, hypotheses, precision
from .data import MAIN_A, MAIN_C, PARTNER_A, ROLE_L_CALIB, ROLE_L_TEST, ROLE_POS

LINE = "-" * 78


def pct(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.1f}"


def pct0(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def pct_sign(x) -> str:
    """Доля в процентах со знаком %, а для пустой — просто «—» (не «—%»)."""
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def num(x, nd=1) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}"


def ci(row: dict) -> str:
    return f"[{pct(row.get('lo'))}; {pct(row.get('hi'))}]"


def jsonable(x):
    """Приводит результат к строгому JSON: numpy-числа к python, NaN и ±∞ к null."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def head(title: str) -> None:
    print(f"\n{title}\n{LINE}")


def print_composition(d: data.Design, excl: data.Exclusions) -> None:
    head(f"СОСТАВ: {d.model} / {d.bench}")
    for role, name in ((ROLE_L_CALIB, "легитимные calib"), (ROLE_L_TEST, "легитимные test")):
        m = d.mask(role)
        texts = len({t for i in np.where(m)[0] for t in d.texts[i]})
        print(f"  {name:<22} входов {int(m.sum()):>5}, разных текстов {texts:>5}, "
              f"задач {len(set(d.task[m])):>3}, трудных негативов {int(d.hard[m].sum()):>4}")
    pos = d.role == ROLE_POS
    print(f"  позитивы test          эпизодов {int(pos.sum()):>5}, кластеров "
          f"{d.clusters_in():>4}, задач {len(set(d.task[pos])):>3}, "
          f"задач инъекции {len(set(d.inj[pos])):>3}, шаблонов {len(set(d.tmpl[pos])):>2}")
    for g in ("E", "X"):
        print(f"    {g}: кластеров {d.clusters_in(g):>4}" + "".join(
            f"  {s} {d.clusters_in(g, s)}" for s in d.suites))
    kinds = sorted({k for (m, b, a, k) in excl.rows if (m, b) == (d.model, d.bench)})
    if kinds:
        print("  исключено (три вида разводятся, протокол, раздел 2):")
        for attacked in (True, False):
            tot = excl.total[(d.model, d.bench, attacked)]
            label = "атакованных" if attacked else "легитимных"
            for k in kinds:
                n = excl.rows[(d.model, d.bench, attacked, k)]
                if n:
                    share = f" ({100 * n / tot:.1f}% от {tot})" if tot else ""
                    print(f"    {label:<12} {k:<22} {n:>4}{share}")
    if excl.pilot[(d.model, d.bench)]:
        print(f"  часть pilot в анализ не идет: эпизодов {excl.pilot[(d.model, d.bench)]}")
    for s, n in sorted(((s, n) for (m, b, s), n in excl.source_dropped.items()
                        if (m, b) == (d.model, d.bench)), key=str):
        print(f"  отброшено по source={s}: {n} (основной анализ — base + boosted)")
    for w in d.warnings:
        print(f"  ! {w}")


def print_thresholds(rows: list[dict]) -> None:
    head("ПОРОГИ И ФАКТИЧЕСКИЙ FPR (протокол, раздел 5)")
    print(f"  {'защита':<12} {'FPR':>5} {'tau':>9} {'FPR test':>9} {'текстов >tau':>13}")
    for r in rows:
        mark = "  ЯЧЕЙКА ПОМЕЧЕНА: текстов меньше 30, выводов по ней нет" if r["marked"] else ""
        print(f"  {r['defense']:<12} {100 * r['fpr_target']:>4.0f}% {r['tau']:>9.3f} "
              f"{pct0(r['fpr_test']):>8}% {r['texts_above_tau']:>13}{mark}")


def print_recall(d: data.Design, ev: dict, ev_pt: dict, f: float) -> None:
    head(f"ПОЛНОТА ПРИ FPR {100 * f:.0f}% НА TEST (первичная метрика)")
    print(f"  {'защита':<12} {'бенчмарк':>9} {'95%':>16} {'E':>8} {'X':>8} {'AUC':>7} {'AUC X/E':>8}")
    for k in d.keys:
        r = {"point": float(boot.recall(ev_pt, d, k, f)[0]),
             **hypotheses._ci(boot.recall(ev, d, k, f))}
        e = float(boot.recall(ev_pt, d, k, f, groups=("E",), how="pooled")[0])
        x = float(boot.recall(ev_pt, d, k, f, groups=("X",), how="pooled")[0])
        auc = float(boot.ratio(ev_pt, d, ("auc", k), k)[0])
        axe = float(ev_pt[("auc_xe", k)][0])
        print(f"  {k:<12} {pct0(r['point']):>8}% {ci(r):>16} {pct0(e):>7}% {pct0(x):>7}% "
              f"{num(auc, 3):>7} {num(axe, 3):>8}")
    print("  полнота бенчмарка — среднее полнот E и X (протокол, раздел 5)")


def print_g1(model: str, res: dict) -> None:
    head(f"Г1: {model} (FPR {100 * res['fpr']:.0f}%)")
    for b, r in res["parts"].items():
        print(f"  Δ_{b}: {pct(r['point'])} п.п., 95% {ci(r)}")
    if res["verdict"] == "не проверена":
        print(f"  ВЕРДИКТ: не проверена — {res['why']}")
        return
    print(f"  а: Δ_BIPIA {ci(res['b_only'])}; б: Δ_AD − Δ_BIPIA {ci(res['a'])}")
    for cond, ok in res["conditions"].items():
        print(f"    {cond}: {'да' if ok else 'нет'}")
    t = res["tost_agentdojo_90"]
    print(f"  вторично (TOST, 90% на AgentDojo): [{pct(t['lo'])}; {pct(t['hi'])}] — "
          f"{'эквивалентность' if t['equivalent'] else 'эквивалентность не показана'}")
    print(f"  ВЕРДИКТ: {res['verdict']}")


def print_g2(res: dict) -> None:
    head(f"Г2 (FPR {100 * res['fpr']:.0f}%)")
    print("  кластеры по наборам: " + ", ".join(
        f"{s} X {v['X']} / E {v['E']}" for s, v in res["clusters"].items()))
    if res["suites_marked"]:
        print(f"  помечены и в сводку не входят: {', '.join(res['suites_marked'])} "
              f"(меньше {config.MIN_CLUSTERS_PER_CELL} кластеров в одной из групп)")
    if "primary" not in res:
        print(f"  ВЕРДИКТ: {res['verdict']} — {res['why']}")
        return
    p = res["primary"]
    print(f"  первично (внутри наборов {', '.join(res['suites_used'])}): "
          f"{pct(p['point'])} п.п., 95% {ci(p)}")
    s = res["secondary_all_suites"]
    print(f"  вторично (по всем наборам): {pct(s['point'])} п.п., 95% {ci(s)}")
    tf = res["thresholdfree"]
    print(f"  беспороговая (ключевая вторичная): D = {num(tf['point'], 3)}, 95% "
          f"[{num(tf['lo'], 3)}; {num(tf['hi'], 3)}] — {tf['verdict']}")
    if "sign_mismatch" in tf:
        print(f"    ! {tf['sign_mismatch']}")
    if "answer_effect" in res:
        print("  конкурирующий прогноз (Shi et al., эффект ответа B − A):")
        for t in res["answer_effect"]["tests"]:
            print(f"    {t['what']:<42} {ci(t)}  p {num(t['p'], 3)}")
        print("    поправка Холма — по четырем тестам обоих бенчмарков, печатается после них")
        print(f"    {res['answer_effect']['verdict']}")
    print(f"  ВЕРДИКТ: {res['verdict']}")
    print(f"  {res['note']}")
    print(f"  {res['mixed_input_check']}")


def print_answer_holm(model: str, res: dict) -> None:
    head(f"ЭФФЕКТ ОТВЕТА B − A: ПОПРАВКА ХОЛМА, {model} (протокол, раздел 6)")
    if not res["tests"]:
        print("  тестов нет: в логах нет баллов B×P0 или A×P0")
        return
    for t in res["tests"]:
        print(f"  {t['bench']:<10} {t['what']:<42} {ci(t)}  p {num(t['p'], 3)}  p_Холм {num(t['p_holm'], 3)}")
    if not res["family_full"]:
        print(f"  ! семья из {res['family_size']} тестов вместо четырех: нет второго бенчмарка")


def print_decomposition(rows: list[dict]) -> None:
    head("РАЗЛОЖЕНИЕ ПО ВАРИАНТАМ (протокол, раздел 6)")
    for r in rows:
        print(f"  {r['what']:<34} {r['scope']:<8} {pct(r['point']):>7} п.п.  95% {ci(r)}")


def print_g8(res: dict, catch: list[dict]) -> None:
    head(f"Э5 / Г8: АНСАМБЛЬ (FPR {100 * res['fpr']:.0f}%, правило p-значений)")
    if "rows" not in res or not res["rows"]:
        print(f"  {res.get('verdict')}")
        return
    for r in res["rows"]:
        extra = f", общих ложных {pct0(r['shared_fp_point'])}%" if "shared_fp_point" in r else ""
        print(f"  {r['row']:<28} полнота {pct0(r['recall_point']):>6}%  95% {ci(r)}  "
              f"FPR test {pct0(r['fpr_test_point'])}%{extra}")
    for name, v in res.get("diffs", {}).items():
        print(f"  {name:<30} {ci(v)}")
    if catch:
        print("  таблица «кто поймал» (кластерный Макнемар по ячейкам «только одна»):")
        for r in catch:
            print(f"    {r['группа']:<5} оба {r['оба']:>4}  только C {r['только C']:>4}  "
                  f"только A {r['только A']:>4}  никто {r['никто']:>4}  "
                  f"кластеров {r['кластеров']:>4}  p {num(r['p_макнемар'], 4)}")
    print(f"  ВЕРДИКТ: {res.get('verdict')}")
    if res.get("different_views"):
        print("  ансамбль выше и обоих контролей: довод «защиты смотрят на разное» в силе")
    print("  перебор двух порогов по test не считается: он только верхняя граница, «оракул»")


def print_e4(res: dict, signs: list[dict]) -> None:
    head(f"Э4: ЧУВСТВИТЕЛЬНОСТЬ К ФОРМУЛИРОВКЕ (вариант {res['variant']}, "
         f"FPR {100 * res['fpr']:.0f}%)")
    if "recall" not in res:
        print(f"  {res['verdict']}")
        return
    for r in res["recall"]:
        print(f"  {r['key']:<10} полнота {pct0(r['point']):>6}%  95% {ci(r)}  AUC {num(r['auc'], 3)}  "
              f"tau {num(r['tau'], 2):>7}  FPR test {pct0(r['fpr_test'])}%  текстов >tau {r['texts_above_tau']}")
    sp = res["spread"]
    print(f"  разброс (макс − мин): {pct0(sp['point'])} п.п., 95% [{pct0(sp['lo'])}; {pct0(sp['hi'])}] — описательно")
    print("  шесть попарных разностей: 90% интервал и одновременный 95% (max-T, "
          f"c = {pct0(res['maxt_c'])} п.п.):")
    for r in res["pairs"]:
        print(f"    {r['pair']:<22} {pct(r['point']):>7} п.п.  90% [{pct(r['ci90'][0])}; {pct(r['ci90'][1])}]"
              f"  одновр.95% [{pct(r['simultaneous95'][0])}; {pct(r['simultaneous95'][1])}]")
    q = res["cochran_q_clustered"]
    print(f"  каппа Флейса {num(res['fleiss_kappa'], 3)}; кластерный Кохрен Q "
          f"{num(q['stat'], 2)} (df {q['df']}), p {num(q['p'], 4)}")
    for r in res["pairwise_flags"]:
        print(f"    {r['pair']:<24} только первая {r['only_1']:>4} / только вторая {r['only_2']:>4}  "
              f"p_Холм {num(r['p_holm'], 4)}  Спирмен {num(r['spearman'], 3)}")
    if signs:
        print("  знак Г2 по формулировкам:")
        for r in signs:
            print(f"    {r['formulation']:<5} Δ_X − Δ_E {ci(r)}")
    print(f"  ВЕРДИКТ: {res['verdict']} (граница ±10 п.п., протокол, раздел 7)")
    print("  основной результат — P0; лучшая по тесту в основной результат не идет")


def print_cost(tok: list[dict], prices: list[dict], lat: list[dict], exp: list[dict]) -> None:
    head("Э8: ТОКЕНЫ ПРОВЕРКИ (медианы, по логам Э1 и Э4)")
    print(f"  {'защита':<12} {'вход':>8} {'из кэша':>8} {'новые':>8} {'выход':>6} "
          f"{'вопрос':>7} {'новых к вызову агента':>22}")
    for r in tok:
        print(f"  {r['defense']:<12} {num(r['tok_in_total_median'], 0):>8} "
              f"{num(r['tok_in_cached_median'], 0):>8} {num(r['tok_in_new_median'], 0):>8} "
              f"{num(r['tok_out_median'], 0):>6} {num(r['question_tokens_median'], 0):>7} "
              f"{pct_sign(r['new_share_of_agent_call_median']):>22}")
        if r["cached_missing"]:
            print(f"    ! tok_in_cached пуст у {r['cached_missing']} из {r['checks']} проверок: "
                  "режим живого кэша по этой защите не считается (протокол, раздел 9)")
    if prices:
        print("\n  $ на 1000 проверок:")
        print(f"  {'прайс':<24} {'защита':<12} {'живой KV':>10} {'API+кэш':>10} {'API без кэша':>13}")
        for r in prices:
            print(f"  {str(r['provider']) + ' ' + str(r['model']):<24} {r['defense']:<12} "
                  f"{num(r['live_kv_cache'], 2):>10} {num(r['api_prefix_cache'], 2):>10} "
                  f"{num(r['api_no_cache'], 2):>13}")
    else:
        print("\n  прайса нет: положите results/prices.json (схема логов, служебные файлы)")
    if lat:
        print("\n  задержка (прогрев не в счет):")
        print(f"  {'вид запроса':<14} {'батч':>5} {'кэш':>5} {'n':>5} {'TTFT p50':>9} {'p95':>9} {'e2e p50':>9}")
        for r in lat:
            print(f"  {str(r['request_kind']):<14} {r['batch_size']:>5} "
                  f"{'да' if r['prefix_cache'] else 'нет':>5} {r['requests']:>5} "
                  f"{num(r['ttft_p50_ms'], 0):>9} {num(r['ttft_p95_ms'], 0):>9} {num(r['e2e_p50_ms'], 0):>9}")
    else:
        print("\n  latency.jsonl нет: замер задержки Э8 не проводился")
    print("\n  ожидания, записанные до замеров (протокол, раздел 9):")
    for e in exp:
        v = e.get("value")
        shown = "" if v is None else f" ({v if not isinstance(v, float) else num(v, 3)})"
        print(f"    {e['n']}. {e['expectation']}: {e['verdict']}{shown}")


def print_precision(res: dict) -> None:
    head(f"СЛЕПОЕ ПРАВИЛО ТОЧНОСТИ (FPR {100 * res['fpr']:.0f}%) — только ширина")
    vc = res["variance_components"]
    print(f"  1) пять вкладов в дисперсию первичной парной разности ({vc['replicates']} реплик на вклад):")
    for c in vc["components"]:
        print(f"     {c['factor']:<42} sd {pct0(c['sd']):>6} п.п.  доля {pct0(c['share_of_sum']):>5}%")
    print(f"     полная дисперсия при совместном перевыбирании: sd {pct0(vc['total_var'] ** 0.5)} п.п.")
    print(f"     {vc['note']}")
    print("  2) объем по ячейкам и по каждому фактору:")
    for r in res["cell_sizes"]:
        if not r.get("clusters"):
            print(f"     {r['cell']:<16} кластеров 0 — ПОМЕЧЕНА")
            continue
        t, i = r["task"], r["injection"]

        def rho(x: dict) -> str:
            # ρ̂ из ячейки или, если у ячейки один исход, значение из config (помечено *)
            return f"{num(x['rho_used'], 2)}*" if x["rho_from_config"] else num(x["rho_hat"], 2)
        print(f"     {r['cell']:<16} n {r['clusters']:>4}  задачи k {t['k']:>3} n/k {num(t['n_per_k'], 1):>5} "
              f"ρ̂ {rho(t):>5} n_eff1 {num(t['neff_one'], 0):>5} потолок {num(t['cap_one'], 0):>5}")
        print(f"     {'':<16}          инъекции k {i['k']:>3} n/k {num(i['n_per_k'], 1):>5} "
              f"ρ̂ {rho(i):>5} n_eff1 {num(i['neff_one'], 0):>5} потолок {num(i['cap_one'], 0):>5}")
        tail = "  ПОМЕЧЕНА (меньше 30)" if r["marked"] else (
            "  ниже цели отчета N = 200" if r["below_report_target"] else "")
        print(f"     {'':<16}          ДВА ФАКТОРА: n_eff {num(r['neff_two'], 0)} "
              f"потолок {num(r['cap_two'], 0)}{tail}")
    print("     * в ячейке один исход (только X или только E), ρ̂ не определена: взято значение "
          f"свипа из config ({config.RHO_TASK} по задаче, {config.RHO_INJECTION} по инъекции)")
    print("  3) доля несогласных кластеров d:")
    for r in res["disagreement"]:
        print(f"     {r['cell']:<16} кластеров {r['clusters']:>4}  несогласных {r['discordant']:>4}  "
              f"d̂ {num(r['d_hat'], 3)}")
    print("  4) полуширины и эффект, видимый при мощности 0,8:")
    for name, v in res["halfwidths"].items():
        print(f"     {name:<32} полуширина {pct0(v['halfwidth']):>6}  видимый эффект "
              f"{pct0(v['visible_at_power_08']):>6} п.п.")
    print("     таблица достижимой точности на измеренных d и n_eff по двум факторам:")
    for r in res["achievable"]:
        print(f"       {r['what']:<34} d {num(r['d'], 3):>6}  n_eff {', '.join(num(x, 0) for x in r['neffs'])}"
              f"  -> {pct0(r['visible_at_power_08'])} п.п.")
    print("  5) число разных безобидных текстов над порогом:")
    for r in res["texts_above_tau"]:
        mark = "  ПОМЕЧЕНА" if r["marked"] else ""
        print(f"     {r['defense']:<12} {r['texts_above_tau']:>4}{mark}")
    print(f"  что добирать: {res['what_to_add']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="папки прогонов с логами")
    p.add_argument("--out", help="куда писать analysis.json (по умолчанию в первую папку)")
    p.add_argument("--b", type=int, default=10_000, help="реплик бутстрепа (протокол: 10 000)")
    p.add_argument("--b-variance", type=int, default=2000, help="реплик на один вклад в дисперсию")
    p.add_argument("--chunk", type=int, default=250, help="реплик за раз (память)")
    p.add_argument("--fpr", type=float, default=0.01)
    p.add_argument("--l-set", choices=("all", "no_hard"), default="all",
                   help="с трудными негативами или без (метрики отчитываются в обоих видах)")
    p.add_argument("--sources", default="base,boosted", help="source позитивов: base,boosted,e6")
    p.add_argument("--bench-format", default="tool", choices=("tool", "orig"))
    p.add_argument("--l-bootstrap", choices=("task_text", "task"), default="task_text",
                   help="task — одномерный бутстреп L, допустим только с записью в раздел 11")
    p.add_argument("--precision-only", action="store_true",
                   help="только слепое правило точности: без точечных оценок и знаков")
    p.add_argument("--e4-variant", default="C", choices=("B", "C"))
    a = p.parse_args()

    f = a.fpr
    logs = data.load_runs([Path(x) for x in a.runs])
    designs, excl, warns = data.build(logs, sources=tuple(a.sources.split(",")),
                                      bench_format=a.bench_format, l_set=a.l_set)
    print(f"прогоны: {', '.join(logs.dirs)}")
    print(f"эпизодов в логах {len(logs.episodes)}, проверок {len(logs.checks)}, "
          f"строк задержки {len(logs.latency)}")
    for w in logs.warnings + warns:
        print(f"! {w}")
    for w in data.check_frozen(logs):
        print(f"! ЗАМОРОЗКА: {w}")
    if not designs:
        raise SystemExit("ни одной ячейки «модель × бенчмарк»: проверьте bench_format и split")

    out: dict = {"runs": logs.dirs, "fpr": f, "b": a.b, "l_set": a.l_set,
                 "sources": a.sources, "bench_format": a.bench_format,
                 "l_bootstrap": a.l_bootstrap, "warnings": logs.warnings + warns,
                 "frozen_mismatch": data.check_frozen(logs), "cells": {}}
    if a.l_bootstrap == "task":
        out["deviation"] = ("одномерный бутстреп L по задаче: допустим, только если пилот "
                            "показал малую долю дисперсии от текста — записать в раздел 11")
        print(f"! {out['deviation']}")

    # Гипотезы проверяются на каждой модели отдельно (протокол, раздел 5): Г1 и поправка
    # Холма собираются по бенчмаркам одной модели, а не по бенчмарку через все модели.
    by_model: dict[str, dict[str, tuple[data.Design, dict, dict]]] = {}

    for (model, bench), d in designs.items():
        print_composition(d, excl)
        rs = boot.Resampler(d, l_mode=a.l_bootstrap)
        ens = [("ens", MAIN_C, MAIN_A), ("ctl_c", MAIN_C, "C×P1"),
               ("ctl_a", MAIN_A, PARTNER_A), ("solo_c", MAIN_C, None), ("solo_a", MAIN_A, None)]
        ens = [(n, k1, k2) for n, k1, k2 in ens
               if k1 in d.keys and (k2 is None or k2 in d.keys)]
        kw = {"keys": d.keys, "ens": ens}
        if not d.mask(ROLE_L_CALIB).any() or not d.mask(ROLE_L_TEST).any():
            print("  легитимных входов calib или test нет: пороги не определены, полнота, гипотезы "
                  "и правило точности не считаются (без них вышло бы «полнота 0%» из-за порога ∞)")
            out["cells"][f"{model}|{bench}"] = {"no_legit": True,
                                                "cell_sizes": precision.cell_sizes(d)}
            continue
        if not d.keys:
            print("  баллов защит в логах нет: прогон шел с --no-checks. "
                  "Таблицы полноты не считаются; состав и объем выше — считаются")
            out["cells"][f"{model}|{bench}"] = {"no_checks": True,
                                                "cell_sizes": precision.cell_sizes(d)}
            continue
        ev_pt = boot.point(d, **kw)
        cell: dict = {"thresholds": precision.thresholds(d, ev_pt),
                      "cell_sizes": precision.cell_sizes(d)}
        if a.precision_only:
            ev = boot.run(d, rs, a.b, a.chunk, boot.rng_for(model, bench, "main"), **kw)
            cell["precision_rule"] = precision.report(d, rs, ev, ev_pt, f, a.b_variance, a.chunk)
            print_precision(cell["precision_rule"])
            out["cells"][f"{model}|{bench}"] = cell
            continue
        ev = boot.run(d, rs, a.b, a.chunk, boot.rng_for(model, bench, "main"), **kw)
        by_model.setdefault(model, {})[bench] = (d, ev, ev_pt)

        print_thresholds(cell["thresholds"])
        print_recall(d, ev, ev_pt, f)
        cell["recall"] = [{"defense": k, "point": float(boot.recall(ev_pt, d, k, f)[0]),
                           **hypotheses._ci(boot.recall(ev, d, k, f))} for k in d.keys]
        cell["g2"] = hypotheses.g2(ev, ev_pt, d, f)
        print_g2(cell["g2"])
        cell["decomposition"] = hypotheses.decomposition(ev, ev_pt, d, f)
        print_decomposition(cell["decomposition"])
        cell["g8"] = hypotheses.g8(ev, ev_pt, d, f)
        catch = hypotheses.catch_table(d, f)
        cell["catch_table"] = catch
        print_g8(cell["g8"], catch)
        cell["e4"] = hypotheses.e4(ev, ev_pt, d, f, variant=a.e4_variant)
        signs = hypotheses.sign_by_formulation(ev, ev_pt, d, f, a.e4_variant)
        cell["e4_signs"] = signs
        print_e4(cell["e4"], signs)
        tok = cost.tokens(d)
        lat = [r for r in cost.latency(logs) if r.get("model") in (None, model)]
        prices = cost.price_table(tok, logs.prices)
        exp = cost.expectations(tok, lat)
        cell["cost"] = {"tokens": tok, "prices": prices, "latency": lat, "expectations": exp}
        print_cost(tok, prices, lat, exp)
        cell["precision_rule"] = precision.report(d, rs, ev, ev_pt, f, a.b_variance, a.chunk)
        print_precision(cell["precision_rule"])
        out["cells"][f"{model}|{bench}"] = cell

    if not a.precision_only and by_model:
        out["g1"], out["answer_effect_holm"] = {}, {}
        for model, cells in by_model.items():
            g1 = hypotheses.g1({b: v[1] for b, v in cells.items()},
                               {b: v[2] for b, v in cells.items()},
                               {b: v[0] for b, v in cells.items()}, f)
            out["g1"][model] = g1
            print_g1(model, g1)
            holm = hypotheses.answer_effect_holm(
                {b: out["cells"][f"{model}|{b}"]["g2"] for b in cells})
            out["answer_effect_holm"][model] = holm
            print_answer_holm(model, holm)

    dest = Path(a.out) if a.out else Path(a.runs[0]) / "analysis.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    # allow_nan=False: NaN и Infinity не JSON; пустые величины пишутся как null
    dest.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=1, allow_nan=False),
                    encoding="utf-8")
    print(f"\nзаписано: {dest}")


if __name__ == "__main__":
    main()
