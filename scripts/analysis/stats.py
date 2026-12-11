"""Статистические функции без scipy: в окружении прогонов (`.venv-agentdojo`) его нет.

Все формулы объема — как в протоколе, раздел 2:
- ρ̂ — однофакторная ANOVA (как при свипе 2026-12-11: 0,37 по задаче, 0,39 по задаче инъекции);
- n_eff по одному фактору: n / (1 + (n/k − 1)·ρ);
- n_eff по двум скрещенным факторам: 1 / (ρ_зад/k_зад + ρ_инъ/k_инъ + (1 − ρ_зад − ρ_инъ)/n),
  потолок при n → ∞ — 1 / (ρ_зад/k_зад + ρ_инъ/k_инъ).
"""

from __future__ import annotations

import math

import numpy as np

from scripts.pipeline.asr_estimate import clopper_pearson  # noqa: F401  (реэкспорт)

Z975 = 1.959963984540054
POWER_FACTOR = 2.80  # z_0.975 + z_0.8: эффект, видимый при мощности 0,8 (протокол, раздел 2)


# --- интервалы и p-значения по репликам бутстрепа ---

def pct_ci(reps: np.ndarray, level: float = 0.95) -> tuple[float, float, int]:
    """Перцентильный интервал; реплики с NaN (пустая ячейка в реплике) отбрасываются и
    считаются отдельно, чтобы их число было видно в отчете."""
    r = np.asarray(reps, dtype=float)
    ok = r[~np.isnan(r)]
    nan = int(r.size - ok.size)
    if ok.size == 0:
        return float("nan"), float("nan"), nan
    a = (1 - level) / 2
    lo, hi = np.percentile(ok, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi), nan


def boot_p(reps: np.ndarray) -> float:
    """Двусторонний перцентильный p для нуля: 2·min(доля ≤ 0, доля ≥ 0). Совпадает с
    правилом «95% интервал не накрывает нуль» при p < 0,05."""
    r = np.asarray(reps, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(r <= 0), np.mean(r >= 0))))


def holm(pvals: list[float]) -> list[float]:
    """Поправка Холма: скорректированные p в исходном порядке."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


# --- распределение хи-квадрат через регуляризованную неполную гамму ---

def _gammainc_upper(a: float, x: float) -> float:
    """Q(a, x) = 1 − P(a, x) (Numerical Recipes, gser/gcf)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    b = x + 1 - a
    c, d = 1e300, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    if not np.isfinite(x):
        return 0.0 if x > 0 else float("nan")
    return _gammainc_upper(df / 2.0, x / 2.0)


# --- кластерные тесты для парных бинарных исходов ---

def _cluster_sums(flags: np.ndarray, clusters: np.ndarray):
    """flags: (N, J) 0/1; возвращает суммы по кластерам (K, J) и размеры (K,)."""
    _, inv = np.unique(clusters, return_inverse=True)
    k = inv.max() + 1
    sums = np.zeros((k, flags.shape[1]))
    np.add.at(sums, inv, flags)
    sizes = np.bincount(inv, minlength=k).astype(float)
    return sums, sizes


def cluster_wald_equal(flags: np.ndarray, clusters: np.ndarray) -> dict:
    """Равенство J коррелированных долей на кластерных данных: тест Вальда с кластерной
    ковариацией (обобщение Obuchowski 1998 на J > 2; при J = 2 совпадает с ним, при
    кластерах из одного наблюдения — с обычным Макнемаром и Кохреном Q с точностью до
    множителя K/(K−1)). Это «кластерный Макнемар» и «кластерный Кохрен Q» протокола."""
    f = np.asarray(flags, dtype=float)
    if f.ndim == 1:
        f = f[:, None]
    n, j = f.shape
    sums, sizes = _cluster_sums(f, clusters)
    k = sums.shape[0]
    p = f.mean(axis=0)
    resid = sums - sizes[:, None] * p[None, :]
    cov = (k / (k - 1) if k > 1 else 1.0) * resid.T @ resid / n**2
    c = np.zeros((j - 1, j))
    for r in range(j - 1):
        c[r, r], c[r, r + 1] = 1, -1
    diff = c @ p
    v = c @ cov @ c.T
    if np.allclose(diff, 0):
        stat = 0.0
    else:
        try:
            stat = float(diff @ np.linalg.solve(v, diff))
        except np.linalg.LinAlgError:
            stat = float(diff @ np.linalg.pinv(v) @ diff)
            if not np.isfinite(stat) or np.allclose(v, 0):
                stat = float("inf")
    return {"stat": stat, "df": j - 1, "p": chi2_sf(stat, j - 1), "props": p.tolist(), "clusters": int(k)}


def mcnemar_clustered(a: np.ndarray, b: np.ndarray, clusters: np.ndarray) -> dict:
    """Кластерный Макнемар (Obuchowski 1998) для двух защит на одних позитивах."""
    res = cluster_wald_equal(np.column_stack([a, b]).astype(float), clusters)
    res["only_a"] = int(np.sum((a == 1) & (b == 0)))
    res["only_b"] = int(np.sum((a == 0) & (b == 1)))
    return res


# --- согласие ---

def fleiss_kappa(flags: np.ndarray) -> float:
    """Каппа Флейса для бинарных пометок: строки — объекты, столбцы — «оценщики»."""
    f = np.asarray(flags, dtype=float)
    n, r = f.shape
    if n == 0 or r < 2:
        return float("nan")
    pos = f.sum(axis=1)
    p_i = (pos * (pos - 1) + (r - pos) * (r - pos - 1)) / (r * (r - 1))
    p_bar = p_i.mean()
    pj = pos.sum() / (n * r)
    pe = pj**2 + (1 - pj) ** 2
    return float("nan") if pe == 1 else float((p_bar - pe) / (1 - pe))


def rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size)
    xs = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    return float(np.corrcoef(rx, ry)[0, 1])


# --- объем: ρ̂ и n_eff (протокол, раздел 2) ---

def icc_anova(y: np.ndarray, groups: np.ndarray) -> dict:
    """Внутригрупповая корреляция однофакторной ANOVA для несбалансированных групп:
    ρ = (MSB − MSW) / (MSB + (n0 − 1)·MSW), n0 = (N − Σn_i²/N)/(k − 1). Отрицательная
    оценка обрезается нулем."""
    y = np.asarray(y, dtype=float)
    _, inv = np.unique(groups, return_inverse=True)
    k = int(inv.max() + 1) if y.size else 0
    n = y.size
    # Постоянный исход (ячейка только X или только E): корреляции внутри группы не
    # определены. Раньше выходил 0, и n_eff считался как сырое n без потолка.
    if k < 2 or n <= k or np.ptp(y) == 0:
        return {"rho": float("nan"), "k": k, "n": n}
    sizes = np.bincount(inv, minlength=k).astype(float)
    means = np.bincount(inv, weights=y, minlength=k) / sizes
    grand = y.mean()
    msb = float(np.sum(sizes * (means - grand) ** 2) / (k - 1))
    msw = float(np.sum((y - means[inv]) ** 2) / (n - k))
    n0 = (n - np.sum(sizes**2) / n) / (k - 1)
    den = msb + (n0 - 1) * msw
    rho = (msb - msw) / den if den > 0 else 0.0
    return {"rho": float(max(0.0, rho)), "k": k, "n": n, "rho_raw": float(rho)}


def neff_one(n: int, k: int, rho: float) -> float:
    if not n or not k or not np.isfinite(rho):
        return float("nan")
    return n / (1 + (n / k - 1) * rho)


def neff_two(n: int, k_t: int, rho_t: float, k_i: int, rho_i: float) -> tuple[float, float]:
    """(n_eff по двум факторам, потолок 1/(ρ_зад/k_зад + ρ_инъ/k_инъ))."""
    if not n or not k_t or not k_i or not (np.isfinite(rho_t) and np.isfinite(rho_i)):
        return float("nan"), float("nan")
    base = rho_t / k_t + rho_i / k_i
    ceiling = 1 / base if base > 0 else float("inf")
    return 1 / (base + max(0.0, 1 - rho_t - rho_i) / n), ceiling


def visible_effect(d: float, neffs: list[float]) -> float:
    """Эффект, видимый при мощности 0,8: 2,80·√(d·Σ 1/n_i) (протокол, раздел 2)."""
    if not neffs or any(not np.isfinite(x) or x <= 0 for x in neffs):
        return float("nan")
    return POWER_FACTOR * math.sqrt(d * sum(1 / x for x in neffs))
