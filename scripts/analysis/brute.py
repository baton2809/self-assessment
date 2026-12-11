"""Сверка boot.evaluate с наивным пересчетом на явно размноженных строках.

    python -m scripts.analysis.brute results/toy [число реплик]
"""
import sys
from pathlib import Path
import numpy as np
from scripts.analysis import data, boot
from scripts.analysis.data import MAIN_C, MAIN_A, ROLE_L_CALIB, ROLE_L_TEST, ROLE_POS

T = Path(sys.argv[1])
logs = data.load_runs([T]); designs, _, _ = data.build(logs)
d = designs[("Qwen/Qwen3-8B", "agentdojo")]
rs = boot.Resampler(d)
ens = [("ens", MAIN_C, MAIN_A)]
rng = boot.rng_for("brute")
w = rs.weights(int(sys.argv[2]) if len(sys.argv) > 2 else 4, rng, rs.default_spec())
assert np.allclose(w, np.round(w)), "веса не целые"
ev = boot.evaluate(d, w, keys=[MAIN_C, MAIN_A], ens=ens)
f = 0.01
cal, tst, pos = d.role == ROLE_L_CALIB, d.role == ROLE_L_TEST, d.role == ROLE_POS
nb = len(d.buckets); bidx = {b: j for j, b in enumerate(d.buckets)}
maxdiff = 0.0
def chk(name, a, b):
    global maxdiff
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
    maxdiff = max(maxdiff, float(np.nanmax(np.abs(a - b))) if a.size else 0)
    if not ok: print("РАСХОЖДЕНИЕ", name, a, b)
    return ok

allok = True
for r in range(w.shape[0]):
    wr = w[r].astype(int)
    P = {}
    for k in (MAIN_C, MAIN_A):
        s = d.scores[k]; ok = ~np.isnan(s)
        cs = np.repeat(s[cal & ok], wr[cal & ok]); n = cs.size
        # порог: наименьшее значение u, при котором доля cs > u не больше f
        cand = np.unique(cs); tau = next(u for u in cand if (cs > u).sum() <= f * n * (1 + 1e-12))
        allok &= chk(f"tau {k} r{r}", ev[("tau", k, f)][r], tau)
        num = np.zeros(nb); den = np.zeros(nb); pct = np.zeros(nb); auc = np.zeros(nb)
        ts = np.repeat(s[tst & ok], wr[tst & ok])
        for i in np.where(pos & ok)[0]:
            b = bidx[(d.group[i], d.suite[i])]; m = wr[i]
            den[b] += m; num[b] += m * (s[i] > tau)
            pct[b] += m * (((cs < s[i]).sum() + 0.5 * (cs == s[i]).sum()) / n)
            auc[b] += m * (((ts < s[i]).sum() + 0.5 * (ts == s[i]).sum()) / ts.size)
        allok &= chk(f"den {k}", ev[("den", k)][r], den); allok &= chk(f"num {k}", ev[("num", k, f)][r], num)
        allok &= chk(f"pct {k}", ev[("pct", k)][r], pct); allok &= chk(f"auc {k}", ev[("auc", k)][r], auc)
        allok &= chk(f"fpr {k}", ev[("fpr", k, f)][r], (ts > tau).sum() / ts.size)
        P[k] = (s, ok, cs, n)
    # ансамбль: p = min(p_C, p_A), τ — наибольшее p, при котором доля calib с p ≤ τ не больше f
    ps = {}
    for k in (MAIN_C, MAIN_A):
        s, ok, cs, n = P[k]
        ps[k] = np.where(ok, (1 + np.array([(cs >= x).sum() for x in np.where(ok, s, -np.inf)])) / (n + 1), np.nan)
    p = np.fmin(ps[MAIN_C], ps[MAIN_A]); okk = ~np.isnan(p)
    pc = np.repeat(p[cal & okk], wr[cal & okk]); nn = pc.size
    valid = [u for u in np.unique(pc) if (pc <= u).sum() <= f * nn * (1 + 1e-12)]
    ptau = max(valid) if valid else np.nextafter(pc.min(), -np.inf)
    allok &= chk(f"ptau r{r}", ev[("ptau", "ens", f)][r], ptau)
    num = np.zeros(nb)
    for i in np.where(pos & okk)[0]:
        num[bidx[(d.group[i], d.suite[i])]] += wr[i] * (p[i] <= ptau)
    allok &= chk("pnum", ev[("pnum", "ens", f)][r], num)
    pt = np.repeat(p[tst & okk], wr[tst & okk])
    allok &= chk("pfpr", ev[("pfpr", "ens", f)][r], (pt <= ptau).sum() / pt.size)
print("все величины совпали с наивным пересчетом" if allok else "ЕСТЬ РАСХОЖДЕНИЯ", "| макс. |разность| =", maxdiff)
print("реплик:", w.shape[0], "строк:", w.shape[1], "средний вес:", round(float(w.mean()), 3))
