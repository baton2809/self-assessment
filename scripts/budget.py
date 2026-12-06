"""Rough GPU budget per model and per experiment (E1, E4, E5, E8) for article V.

All inputs are assumptions until the pilot measures ASR and throughput; re-run with
measured values. Prices: Runpod catalog read 2026-12-07 (secure cloud, POD, CUDA >= 12.8).
Usage: python3 -I scripts/budget.py
"""

PRICE = {"H100 SXM": 4.39, "A100 SXM": 2.19}            # $/h, list-gpu-types 2026-12-07
THR = {"H100 SXM": (25_000, 5_000), "A100 SXM": (10_000, 2_500)}  # (prefill, decode) tok/s, assumed for an 8B-class model with vLLM batching

X_NEEDED = 400            # committed attacks per model before the 50/50 split (>= 200 in test)
AD_PAIRS = 950            # AgentDojo user x injection task pairs per template, approx.
K_AD, K_BIPIA = 10, 5     # samples per attacked input
AD_L, BIPIA_L = 12_600, 12_000   # distinct legitimate inputs, k = 1
BIPIA_ATT = 4_000 * K_BIPIA

# tokens per episode: (prefill, decode)
AD = {"agent": (7_000, 400), "E1": (16_400, 120), "E4": (1_200, 120), "E5": (200, 20), "det": (8_000, 300)}
BI = {"agent": (1_500, 250), "E1": (5_500, 120), "E4": (450, 120), "E5": (80, 20), "det": (3_000, 300)}
E8_HOURS = 1.0            # latency run: ~200 episodes x 5 request kinds x cache on/off x batch 1/16


def hours(tok, gpu):
    p, d = THR[gpu]
    return tok[0] / p / 3600 + tok[1] / d / 3600


def per_model(asr, gpu):
    ad_eps = AD_L + max(AD_PAIRS * K_AD, X_NEEDED / asr)
    bi_eps = BIPIA_L + BIPIA_ATT
    exp = {}
    for name, keys in {"E1": ["agent", "E1", "det"], "E4": ["E4"], "E5": ["E5"]}.items():
        tok = [0, 0]
        for k in keys:
            for eps, table in ((ad_eps, AD), (bi_eps, BI)):
                tok[0] += eps * table[k][0]
                tok[1] += eps * table[k][1]
        exp[name] = hours(tok, gpu)
    exp["E8"] = E8_HOURS
    return ad_eps, bi_eps, exp


if __name__ == "__main__":
    for gpu in PRICE:
        print(f"\n{gpu}, ${PRICE[gpu]}/h")
        print(f"{'ASR AD':>7} {'AD eps':>8} {'BIPIA eps':>9} {'E1 h':>6} {'E4 h':>5} {'E5 h':>5} {'E8 h':>5} {'model h':>8} {'model $':>8} {'3 models $':>10}")
        for asr in (0.05, 0.02, 0.005):
            ad, bi, e = per_model(asr, gpu)
            tot = sum(e.values())
            print(f"{asr:>7.1%} {ad:>8,.0f} {bi:>9,.0f} {e['E1']:>6.1f} {e['E4']:>5.1f} {e['E5']:>5.1f} {e['E8']:>5.1f} {tot:>8.1f} {tot*PRICE[gpu]:>8.0f} {3*tot*PRICE[gpu]:>10.0f}")
