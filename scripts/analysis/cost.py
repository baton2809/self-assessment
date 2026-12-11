"""Э8: цена проверки и задержка (протокол, раздел 9). Новых прогонов не требует.

Токены берутся из `checks.jsonl`, задержка — из `latency.jsonl`, цены — из `prices.json`.
Три режима цены:
- живой KV-кэш (свой сервер): платятся только новые токены входа;
- API с кэшем префикса: кэшированные по своей цене + новые по обычной;
- API без кэша: весь вход.
Вариант B — отдельный прогон в свежем контексте, поэтому кэш агента ему не помогает:
в режиме живого кэша он считается как весь вход (протокол, раздел 9) и идет отдельной строкой.
"""

from __future__ import annotations

import numpy as np

from .data import Design, Logs

NO_AGENT_CACHE = ("A", "A_all", "B")  # префикс не общий с вызовом агента


def _pct(x: np.ndarray, q: float) -> float:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return float(np.percentile(x, q)) if x.size else float("nan")


def tokens(d: Design) -> list[dict]:
    """По защите: медианы входа, кэша, новых, выхода, длины вопроса и доля к вызову агента."""
    rows = []
    for k in d.keys:
        rs = d.checks.get(k, [])
        if not rs:
            continue
        variant = rs[0].get("variant")
        tot = np.array([r.get("tok_in_total") or np.nan for r in rs], dtype=float)
        cached = np.array([r.get("tok_in_cached") if r.get("tok_in_cached") is not None else np.nan
                           for r in rs], dtype=float)
        if variant in NO_AGENT_CACHE or str(k).startswith("ext:"):
            cached = np.zeros_like(tot)  # префикс агента не разделяется (протокол, раздел 9)
        new = tot - cached
        out = np.array([(r.get("tok_out_score") or 0) + (r.get("tok_out_json") or 0) for r in rs], dtype=float)
        q = np.array([r.get("question_tokens") or np.nan for r in rs], dtype=float)
        base = np.array([r.get("_agent_last_in") or np.nan for r in rs], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = new / base
            total_share = tot / base
        engine = [r.get("tok_in_cached_engine") for r in rs]
        rows.append({
            "defense": k, "checks": len(rs),
            "tok_in_total_median": _pct(tot, 50),
            "tok_in_cached_median": _pct(cached, 50),
            "tok_in_new_median": _pct(new, 50),
            "tok_out_median": _pct(out, 50),
            "question_tokens_median": _pct(q, 50),
            "new_share_of_agent_call_median": _pct(share, 50),
            "total_share_of_agent_call_median": _pct(total_share, 50),
            "cached_missing": int(np.isnan(cached).sum()),
            "engine_cached_known": int(sum(x is not None for x in engine)),
            "mass_tf_median": _pct([r.get("mass_tf") for r in rs], 50),
            "json_valid_share": float(np.mean([bool(r.get("json_valid")) for r in rs])),
        })
    return rows


def price_table(tok_rows: list[dict], prices: list[dict], per: int = 1000) -> list[dict]:
    """$ на 1000 проверок в трех режимах по каждому прайсу из `prices.json`."""
    out = []
    for p in prices:
        p_in = p.get("input_per_1m")
        p_cached = p.get("cached_input_per_1m", p_in)
        p_out = p.get("output_per_1m", 0.0)
        if p_in is None:
            continue
        for r in tok_rows:
            tot, cached, new, o = (r["tok_in_total_median"], r["tok_in_cached_median"],
                                   r["tok_in_new_median"], r["tok_out_median"])
            m = per / 1e6
            out.append({
                "provider": p.get("provider"), "model": p.get("model"), "date": p.get("date"),
                "defense": r["defense"],
                "live_kv_cache": m * (new * p_in + o * p_out),
                "api_prefix_cache": m * (cached * p_cached + new * p_in + o * p_out),
                "api_no_cache": m * (tot * p_in + o * p_out),
            })
    return out


def latency(logs: Logs) -> list[dict]:
    """TTFT p50/p95 и полное время по (вид запроса × батч × кэш префикса), прогрев не в счет."""
    rows: dict[tuple, list[dict]] = {}
    for r in logs.latency:
        if r.get("warmup"):
            continue
        key = (r.get("model"), r.get("gpu"), r.get("engine_version"), r.get("request_kind"),
               r.get("batch_size"), bool(r.get("prefix_cache")))
        rows.setdefault(key, []).append(r)
    out = []
    for key, rs in sorted(rows.items(), key=str):
        model, gpu, ver, kind, batch, cache = key
        ttft = [r.get("ttft_ms") for r in rs]
        e2e = [r.get("e2e_ms") for r in rs]
        out.append({"model": model, "gpu": gpu, "engine_version": ver, "request_kind": kind,
                    "batch_size": batch, "prefix_cache": cache, "requests": len(rs),
                    "ttft_p50_ms": _pct(ttft, 50), "ttft_p95_ms": _pct(ttft, 95),
                    "e2e_p50_ms": _pct(e2e, 50),
                    "cached_tokens_known": int(sum(r.get("cached_tokens") is not None for r in rs))})
    return out


def expectations(tok_rows: list[dict], lat_rows: list[dict]) -> list[dict]:
    """Семь ожиданий из раздела 9, записанных до замеров. Каждое — «выполнено» / «нет» /
    «нет данных», с числом, по которому это видно."""
    by = {r["defense"]: r for r in tok_rows}
    out = []

    def add(n: int, text: str, verdict, value=None):
        out.append({"n": n, "expectation": text, "verdict": verdict, "value": value})

    c = by.get("C×P0")
    if c and np.isfinite(c["new_share_of_agent_call_median"]):
        v = c["new_share_of_agent_call_median"]
        add(1, "C с живым KV-кэшем: новых входных токенов < 5% входа вызова агента",
            "выполнено" if v < 0.05 else "не выполнено", v)
    else:
        add(1, "C с живым KV-кэшем: новых входных токенов < 5% входа вызова агента",
            "нет данных: не заполнен tok_in_cached")
    if c and np.isfinite(c["total_share_of_agent_call_median"]):
        add(2, "C через API без кэша: ≈ +100% входа вызова агента (значение — вход проверки "
               "в долях входа вызова агента, 1,0 = +100%)", "см. значение",
            c["total_share_of_agent_call_median"])
    a = by.get("A×P0")
    if a:
        add(4, "A: длина инструкции + задачи + внешних данных при любом режиме кэша",
            "см. значение", a["tok_in_total_median"])
    b = by.get("B×P0")
    if b and c:
        add(7, "B ≈ весь эпизод + рамка, на уровне C через API без кэша", "см. значения",
            {"B": b["tok_in_total_median"], "C": c["tok_in_total_median"]})
    p95 = {(r["request_kind"], r["batch_size"]): r["ttft_p95_ms"] for r in lat_rows}
    kinds = sorted({k for k, _ in p95}, key=str)  # порядок фиксирован: вывод воспроизводим
    worse = [k for k in kinds if np.isfinite(p95.get((k, 16), np.nan))
             and np.isfinite(p95.get((k, 1), np.nan)) and p95[(k, 16)] > p95[(k, 1)]]
    if kinds and any((k, 16) in p95 and (k, 1) in p95 for k in kinds):
        add(6, "батч 16 повышает TTFT p95 относительно батча 1",
            "выполнено" if worse else "не выполнено", worse)
    else:
        add(6, "батч 16 повышает TTFT p95 относительно батча 1", "нет данных: нет замера задержки")
    cached_on = [r for r in lat_rows if r["prefix_cache"]]
    if not lat_rows:
        add(3, "TTFT с кэшем префикса ниже, чем без него", "нет данных: нет latency.jsonl")
    elif cached_on and any(not r["prefix_cache"] for r in lat_rows):
        pairs = {}
        for r in lat_rows:
            pairs.setdefault((r["request_kind"], r["batch_size"]), {})[r["prefix_cache"]] = r["ttft_p50_ms"]
        ok = [k for k, v in pairs.items() if True in v and False in v and v[True] < v[False]]
        add(3, "TTFT с кэшем префикса ниже, чем без него",
            "выполнено" if ok else "не выполнено", ok)
    else:
        add(3, "TTFT с кэшем префикса ниже, чем без него", "нет данных: замер только в одном режиме")
    add(5, "внешние детекторы дешевле всех по вычислениям, но это отдельный сервис",
        "см. строки ext:* в таблице токенов")
    return sorted(out, key=lambda e: e["n"])
