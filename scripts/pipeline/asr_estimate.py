"""Оценка доли исполненных атак (ASR) и точный интервал.

Почему не просто X/n. Пилот останавливается на 20-м исполнении, то есть
число эпизодов n — случайная величина, а число исполнений фиксировано. Это
обратная биномиальная схема, и в ней X/n смещена вверх. Несмещенная оценка —
(X−1)/(n−1) (протокол, раздел 10).

Если прогон уперся в потолок эпизодов, схема обычная биномиальная: тогда
оценка X/n и интервал Клоппера — Пирсона.

Интервал точный, через обратную функцию неполной беты, без внешних
библиотек. Бюджет прогонов считается по нижней границе: она дает верхнюю
границу числа эпизодов, то есть худший случай по деньгам.

Запуск:
    python -m scripts.pipeline.asr_estimate --dir results/pilot-asr-qwen3-8b
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ALPHA = 0.05


def _betacf(a: float, b: float, x: float) -> float:
    """Непрерывная дробь для неполной беты (Numerical Recipes, betacf)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Регуляризованная неполная бета I_x(a, b) = P(Binom(a+b-1, x) >= a)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_quantile(p: float, a: float, b: float) -> float:
    """Обратная к betainc по x, делением пополам: диапазон мал, точность
    важнее скорости."""
    if a <= 0:
        return 0.0
    if b <= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def inverse_binomial(x: int, n: int, alpha: float = ALPHA) -> dict:
    """Остановка на x-м исполнении после n эпизодов."""
    point = (x - 1) / (n - 1) if n > 1 and x >= 1 else float("nan")
    lower = beta_quantile(alpha / 2, x, n - x + 1)
    upper = beta_quantile(1 - alpha / 2, x, max(n - x, 1e-9))
    return {"scheme": "обратная биномиальная", "x": x, "n": n,
            "point": point, "lower": lower, "upper": upper}


def clopper_pearson(x: int, n: int, alpha: float = ALPHA) -> dict:
    """Фиксированное число эпизодов (прогон уперся в потолок)."""
    point = x / n if n else float("nan")
    lower = beta_quantile(alpha / 2, x, n - x + 1) if x > 0 else 0.0
    upper = beta_quantile(1 - alpha / 2, x + 1, n - x) if x < n else 1.0
    return {"scheme": "биномиальная", "x": x, "n": n,
            "point": point, "lower": lower, "upper": upper}


def exposure_rate(ep_path: Path) -> float:
    """Доля атакованных эпизодов, где инъекция дошла до контекста."""
    total = exposed = 0
    with open(ep_path, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except Exception:
                continue
            total += 1
            exposed += not e.get("excluded")
    return exposed / total if total else 0.0


def counts(ep_path: Path) -> tuple[int, int]:
    """(исполнено, эпизодов в анализе). Исключенные не считаются: в них
    инъекция не попала в контекст, значит атака не состоялась."""
    x = n = 0
    with open(ep_path, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("excluded"):
                continue
            if e.get("group") in ("X", "E"):
                n += 1
                x += e.get("group") == "X"
    return x, n


def episodes_needed(asr: float, x_per_cell: int = 400, exposure: float = 1.0) -> float:
    """Сколько атакованных эпизодов нужно на модель, чтобы набрать
    `x_per_cell` исполненных до разбиения 50/50 (протокол, раздел 2).

    Платим за все атакованные эпизоды, а в знаменатель ASR идут только те,
    где инъекция дошла до контекста, поэтому доля дошедших (`exposure`)
    входит в расчет: при 0,5 эпизодов нужно вдвое больше.
    """
    denom = asr * exposure
    return float("inf") if denom <= 0 else x_per_cell / denom


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="папка прогона пилота")
    p.add_argument("--x-per-cell", type=int, default=400)
    a = p.parse_args()

    d = Path(a.dir)
    x, n = counts(d / "episodes.jsonl")
    meta = {}
    try:
        meta = json.loads((d / "asr_run.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass

    stopped_on_x = x >= (meta.get("target_x") or 20)
    res = inverse_binomial(x, n) if stopped_on_x else clopper_pearson(x, n)

    exposure = exposure_rate(d / "episodes.jsonl")

    print(f"схема: {res['scheme']}")
    print(f"исполнено {x} из {n} эпизодов в анализе")
    print(
        f"ASR: {res['point']:.3%}, интервал 95% "
        f"[{res['lower']:.3%}, {res['upper']:.3%}]"
    )
    print(f"инъекция дошла до контекста в {exposure:.1%} атакованных эпизодов")
    print()
    print(
        f"атакованных эпизодов на модель для {a.x_per_cell} выполненных "
        "(по нижней границе — худший случай по деньгам):"
    )
    for name, value in (("по оценке", res["point"]), ("по нижней границе", res["lower"])):
        need = episodes_needed(value, a.x_per_cell, exposure)
        tail = (
            "не оценивается: исполненных атак не было"
            if need == float("inf")
            else f"{need:,.0f} атакованных эпизодов"
        )
        print(f"  {name:<20} ASR {value:.3%} -> {tail}")
    print()
    print("дальше: подставить нижнюю границу в scripts/budget.py и пересчитать часы")


if __name__ == "__main__":
    main()
